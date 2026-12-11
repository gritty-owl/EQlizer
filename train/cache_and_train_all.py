"""Fast Multi-Core Multi-Condition Feature Cache + Full CREMA-D + RAVDESS Training.

Extracts multi-condition 8 kHz features (K=3 views per train clip; single held-out view per val/test clip)
across CPU workers via shared `runtime.audio_dsp.prepare_2_5s_window()`, caches to
`data/processed/features_cache_8k_mc3.npz` (gitignored), then trains:
  1. Baseline #1: eGeMAPS + Ridge (A/V) & LogisticRegression (5-state)
  2. Tier-0: Pre-norm Residual eGeMAPS 93-d MLP + CREMA-D-only 12-sentence Masked GRL
  3. Dual-Branch: eGeMAPS 93-d + Native 8 kHz [Log-Mel, Delta] DS-CNN + Masked GRL
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge

from eval.degrade import apply_amrnb_codec_8k, find_ffmpeg_exe, has_amrnb_encoder
from eval.metrics import (
    concordance_correlation_coefficient,
    expected_calibration_error,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    SobbingSafeVADTracker,
    apply_telephony_bandpass_8k,
    extract_logmel_8k,
    g711_ulaw_codec,
    prepare_2_5s_window,
)
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, WindowObservation
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    MaskedSentenceAdversary,
    ModelEMA,
    Tier0EGemapsMLP,
    augment_egemaps_93,
    balanced_val_score,
    ccc_loss,
    compute_masked_adv_loss,
    cosine_warmup_scheduler,
    distress_bce_loss,
    export_dual_branch_onnx,
    export_tier0_onnx,
    fit_temperature_scaling,
    ganin_lambda,
    logit_adjusted_focal_loss,
    macro_and_distress_f1,
    spec_augment,
)

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None
_WORKER_AMRNB: bool = False
_WORKER_FFMPEG: str | None = None


def _init_worker(use_amrnb: bool, ffmpeg_exe: str | None) -> None:
    global _WORKER_EXT, _WORKER_AMRNB, _WORKER_FFMPEG
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    _WORKER_AMRNB = use_amrnb
    _WORKER_FFMPEG = ffmpeg_exe


def _add_white_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(x)).astype(np.float32)
    return np.clip(x + noise, -1.0, 1.0).astype(np.float32)


def _random_shift_and_gain(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gain = float(rng.uniform(0.6, 1.2))
    y = (x * gain).astype(np.float32)
    shift = int(round(float(rng.uniform(-0.15, 0.15)) * SR_8K))
    if shift != 0 and abs(shift) < len(y):
        out = np.zeros_like(y)
        if shift > 0:
            out[shift:] = y[:-shift]
        else:
            out[:shift] = y[-shift:]
        y = out
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def build_train_mc3_views(
    x8: np.ndarray,
    rng: np.random.Generator,
    use_amrnb: bool,
    ffmpeg_exe: str | None = None,
) -> list[np.ndarray]:
    """Generate K=3 multi-condition 8 kHz views for a single training waveform."""
    bp = apply_telephony_bandpass_8k(x8)
    v0 = _add_white_noise(bp, float(rng.uniform(22.0, 28.0)), rng)
    v1 = _add_white_noise(g711_ulaw_codec(bp), float(rng.uniform(12.0, 20.0)), rng)

    x8_sg = _random_shift_and_gain(x8, rng)
    bp_sg = apply_telephony_bandpass_8k(x8_sg)
    if use_amrnb:
        cod2 = apply_amrnb_codec_8k(bp_sg, bitrate="12.2k", ffmpeg_exe=ffmpeg_exe)
    else:
        cod2 = g711_ulaw_codec(bp_sg)
    v2 = _add_white_noise(cod2, float(rng.uniform(8.0, 14.0)), rng)
    return [v0, v1, v2]


def _extract_chunk(
    args: tuple[int, list[tuple[int, dict]]],
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chunk_idx, indexed_rows = args
    assert _WORKER_EXT is not None
    rng = np.random.default_rng(2026 + chunk_idx * 97)
    egs_l: list[np.ndarray] = []
    mels_l: list[np.ndarray] = []
    row_idx_l: list[int] = []
    view_id_l: list[int] = []

    for r_idx, r in indexed_rows:
        x8 = _load_wav_8k(r["wav_path"])
        if r["split"] == "train":
            views = build_train_mc3_views(x8, rng, _WORKER_AMRNB, _WORKER_FFMPEG)
        else:
            views = [_degrade_8k(x8, r["split"], rng)]

        for v_id, x8_deg in enumerate(views):
            win_8k, _ = prepare_2_5s_window(x8_deg)
            f88 = np.nan_to_num(_WORKER_EXT.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            mel = extract_logmel_8k(win_8k).astype(np.float16)
            egs_l.append(f88)
            mels_l.append(mel)
            row_idx_l.append(r_idx)
            view_id_l.append(v_id)

    return (
        chunk_idx,
        np.stack(egs_l, axis=0).astype(np.float32),
        np.stack(mels_l, axis=0).astype(np.float16),
        np.array(row_idx_l, dtype=np.int64),
        np.array(view_id_l, dtype=np.int64),
    )


def extract_or_load_mc3_cache(
    manifest_csv: Path,
    cache_path: Path,
    n_workers: int = 6,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    expected_views = sum(3 if r["split"] == "train" else 1 for r in rows)
    if cache_path.exists():
        d = np.load(cache_path)
        if (
            "row_idx" in d
            and "manifest_len" in d
            and int(d["manifest_len"][0]) == len(rows)
            and len(d["row_idx"]) == expected_views
        ):
            print(f"Loaded MC3 cached features ({expected_views} views from {len(rows)} clips) from {cache_path}")
            return (
                rows,
                d["X_raw"].astype(np.float32),
                d["M_all"].astype(np.float16),
                d["row_idx"].astype(np.int64),
                d["view_id"].astype(np.int64),
            )

    ffmpeg_exe = find_ffmpeg_exe()
    use_amrnb = has_amrnb_encoder(ffmpeg_exe)
    print(
        f"Extracting MC3 features ({expected_views} views across {len(rows)} clips, "
        f"n_workers={n_workers}, amrnb={use_amrnb})..."
    )
    t0 = time.perf_counter()
    indexed = list(enumerate(rows))
    chunk_size = (len(indexed) + n_workers * 4 - 1) // (n_workers * 4)
    chunks = [
        (i, indexed[i * chunk_size : (i + 1) * chunk_size])
        for i in range((len(indexed) + chunk_size - 1) // chunk_size)
    ]

    eg_parts: dict[int, np.ndarray] = {}
    mel_parts: dict[int, np.ndarray] = {}
    ridx_parts: dict[int, np.ndarray] = {}
    vid_parts: dict[int, np.ndarray] = {}
    done_clips = 0
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(use_amrnb, ffmpeg_exe),
    ) as pool:
        for c_idx, egs, mels, r_idxs, v_ids in pool.map(_extract_chunk, chunks):
            eg_parts[c_idx] = egs
            mel_parts[c_idx] = mels
            ridx_parts[c_idx] = r_idxs
            vid_parts[c_idx] = v_ids
            done_clips += len(chunks[c_idx][1])
            if done_clips % 1500 < chunk_size or done_clips == len(rows):
                print(f"  processed {done_clips}/{len(rows)} clips ({time.perf_counter() - t0:.1f}s)")

    X_raw = np.concatenate([eg_parts[i] for i in range(len(chunks))], axis=0).astype(np.float32)
    M_all = np.concatenate([mel_parts[i] for i in range(len(chunks))], axis=0).astype(np.float16)
    row_idx = np.concatenate([ridx_parts[i] for i in range(len(chunks))], axis=0).astype(np.int64)
    view_id = np.concatenate([vid_parts[i] for i in range(len(chunks))], axis=0).astype(np.int64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X_raw=X_raw,
        M_all=M_all,
        row_idx=row_idx,
        view_id=view_id,
        manifest_len=np.array([len(rows)], dtype=np.int64),
    )
    print(f"Saved MC3 feature cache to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return rows, X_raw, M_all, row_idx, view_id


def benchmark_dual_branch_cpu_latency(
    onnx_path: Path,
    priors: NormaliserPriors,
    sample_wav_path: str,
    n_warmup: int = 5,
    n_iters: int = 50,
) -> dict[str, float]:
    """Live CPU latency benchmark for OnnxDualBranchPredictor + full end-to-end window loop."""
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    pred_ox = OnnxDualBranchPredictor(onnx_path, n_threads=2)
    vad = SobbingSafeVADTracker(sr=SR_8K)
    norm = PriorClampedNormaliser(priors)
    gate = SafetyGate()
    ctx = GateContext(call_id="BENCH-E2E", borrower_token="SPK_BENCH")
    sample_wav = _load_wav_8k(sample_wav_path)

    for _ in range(n_warmup):
        w8, w16 = prepare_2_5s_window(sample_wav)
        f = np.nan_to_num(ext.extract(w8), nan=0.0)
        pred_ox.predict(w8, w16, norm.transform(f))

    e2e_lats: list[float] = []
    onnx_only_lats: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        w8, w16 = prepare_2_5s_window(sample_wav)
        vm = vad.analyze_window(w8)
        f = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = norm.transform(f, is_voiced=(vm.voiced_ratio >= 0.15))
        t_ox0 = time.perf_counter()
        a, v, p = pred_ox.predict(w8, w16, n93)
        onnx_only_lats.append((time.perf_counter() - t_ox0) * 1000.0)
        gate.decide(WindowObservation(1.0, vm.voiced_ratio, vm.pause_ratio, vm.snr_db, a, v, p), ctx)
        e2e_lats.append((time.perf_counter() - t0) * 1000.0)

    return {
        "onnx_plus_logmel_p50": round(float(np.percentile(onnx_only_lats, 50)), 2),
        "onnx_plus_logmel_p95": round(float(np.percentile(onnx_only_lats, 95)), 2),
        "full_end_to_end_p50": round(float(np.percentile(e2e_lats, 50)), 2),
        "full_end_to_end_p95": round(float(np.percentile(e2e_lats, 95)), 2),
    }


class _WavLMTeacherNet(nn.Module):
    """Offline-only teacher combining pooled WavLM L2..L6 [B, 5, 1536] + eGeMAPS 93-d."""

    def __init__(self, egemaps_dim: int = 93, bottleneck_dim: int = 160, n_classes: int = 5) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(5))
        self.wav_proj = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Linear(1536, 256),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.eg_norm = nn.LayerNorm(egemaps_dim)
        self.fusion = nn.Sequential(
            nn.Linear(256 + egemaps_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)

    def forward_with_bottleneck(
        self, egemaps_93: torch.Tensor, wav_l2_l6_ms: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lw = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1)
        pooled = (lw * wav_l2_l6_ms).sum(dim=1)
        wf = self.wav_proj(pooled)
        z = self.fusion(torch.cat([wf, self.eg_norm(egemaps_93)], dim=-1))
        return torch.tanh(self.av_head(z)), self.cls_head(z), z


def maybe_train_wavlm_teacher(
    teacher_npz: Path,
    X_93: np.ndarray,
    row_idx: np.ndarray,
    view_id: np.ndarray,
    splits_r: np.ndarray,
    y_cls_r: np.ndarray,
    y_av_r: np.ndarray,
    log_priors: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Train offline WavLM L2..L6 + eGeMAPS teacher on train rows and return per-row (logits, av, z)."""
    if not teacher_npz.exists():
        return None
    td = np.load(teacher_npz)
    if "wavlm_l2_l6_ms" not in td or len(td["wavlm_l2_l6_ms"]) != len(splits_r):
        return None

    wav_all = td["wavlm_l2_l6_ms"]  # [N_rows, 5, 1536] float16
    n_rows = len(splits_r)
    eg_row = np.zeros((n_rows, 93), dtype=np.float32)
    for gi, (ri, vi) in enumerate(zip(row_idx, view_id)):
        if vi == 1 or splits_r[ri] != "train":
            eg_row[ri] = X_93[gi]

    tr_r = splits_r == "train"
    va_r = splits_r == "val"
    te_r = splits_r == "test"

    torch.manual_seed(77)
    teacher = _WavLMTeacherNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=1.2e-3, weight_decay=2e-2)
    epochs = 45
    sched = cosine_warmup_scheduler(opt, epochs=epochs, warmup_epochs=4, min_lr_ratio=0.01)
    ema = ModelEMA(teacher, decay=0.992)

    X_tr = torch.from_numpy(eg_row[tr_r]).to(device)
    W_tr_t = torch.from_numpy(wav_all[tr_r]).to(device)  # FP16 in VRAM (~150 MB)
    y_av_tr = torch.from_numpy(y_av_r[tr_r]).to(device)
    y_cls_tr = torch.from_numpy(y_cls_r[tr_r]).to(device)

    X_va = torch.from_numpy(eg_row[va_r]).to(device)
    W_va_t = torch.from_numpy(wav_all[va_r]).to(device)

    best_s, best_st = -999.0, None
    print(f"Training offline WavLM-L2..L6 Teacher on {int(tr_r.sum())} clips ({device}, {epochs} epochs)...", flush=True)
    for ep in range(epochs):
        teacher.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(perm), 256):
            b_t = perm[i : i + 256]
            wb = W_tr_t[b_t].float()
            eb = augment_egemaps_93(X_tr[b_t], noise_std=0.04, drop_prob=0.04)
            y_soft = F.one_hot(y_cls_tr[b_t], num_classes=5).float()
            av_p, logits, _ = teacher.forward_with_bottleneck(eb, wb)
            loss = (
                1.5 * ccc_loss(av_p, y_av_tr[b_t])
                + 2.5 * logit_adjusted_focal_loss(logits, y_soft, log_priors=log_priors, class_weights=None, tau=0.50, gamma=1.5, label_smoothing=0.03)
                + 0.25 * distress_bce_loss(logits, y_soft, pos_weight=1.5, hard_neg_weight=1.25)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            ema.update(teacher)
        sched.step()

        live = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        teacher.load_state_dict(ema.shadow)
        teacher.eval()
        va_av_l, va_log_l = [], []
        with torch.no_grad():
            for i in range(0, len(X_va), 256):
                wb = W_va_t[i : i + 256].float()
                av_v, lv, _ = teacher.forward_with_bottleneck(X_va[i : i + 256], wb)
                va_av_l.append(av_v.cpu())
                va_log_l.append(lv.cpu())
        va_av = torch.cat(va_av_l, dim=0).numpy()
        va_log = torch.cat(va_log_l, dim=0).numpy()
        pv = va_log.argmax(-1)
        vu, _ = unweighted_average_recall(y_cls_r[va_r], pv, 5)
        vmf1, vdf1 = macro_and_distress_f1(y_cls_r[va_r], pv, 5)
        vc = 0.5 * (
            concordance_correlation_coefficient(y_av_r[va_r, 0], va_av[:, 0])
            + concordance_correlation_coefficient(y_av_r[va_r, 1], va_av[:, 1])
        )
        sc = balanced_val_score(vu, vmf1, vc, vdf1)
        if sc > best_s:
            best_s = sc
            best_st = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        teacher.load_state_dict(live)

    assert best_st is not None
    teacher.load_state_dict(best_st)
    teacher.eval()

    all_logits = torch.zeros((n_rows, 5), dtype=torch.float32)
    all_av = torch.zeros((n_rows, 2), dtype=torch.float32)
    all_z = torch.zeros((n_rows, 160), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, n_rows, 256):
            eb = torch.from_numpy(eg_row[i : i + 256]).to(device)
            wb = torch.from_numpy(wav_all[i : i + 256].astype(np.float32)).to(device)
            av_o, log_o, z_o = teacher.forward_with_bottleneck(eb, wb)
            all_av[i : i + 256] = av_o.cpu()
            all_logits[i : i + 256] = log_o.cpu()
            all_z[i : i + 256] = z_o.cpu()

    te_pred = all_logits[te_r].numpy().argmax(-1)
    te_uar, te_per = unweighted_average_recall(y_cls_r[te_r], te_pred, 5)
    te_ca = concordance_correlation_coefficient(y_av_r[te_r, 0], all_av[te_r, 0].numpy())
    te_cv = concordance_correlation_coefficient(y_av_r[te_r, 1], all_av[te_r, 1].numpy())
    print(
        f"WavLM Teacher test: uar={te_uar:.4f}, acc={np.mean(te_pred == y_cls_r[te_r]):.4f}, "
        f"arousal_ccc={te_ca:.4f}, valence_ccc={te_cv:.4f}, per_cls={ {k: round(v, 3) for k, v in te_per.items()} }",
        flush=True,
    )
    return all_logits.to(device), all_av.to(device), all_z.to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tier0", action="store_true", help="Skip Tier-0 if already trained.")
    args, _ = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k_mc3.npz"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows, X_raw, M_all_f16, row_idx, view_id = extract_or_load_mc3_cache(manifest, cache_file, n_workers=8)

    splits_r = np.array([r["split"] for r in rows])
    corpora_r = np.array([r["corpus"] for r in rows])
    spks_r = np.array([r["speaker_id"] for r in rows])
    y_cls_r = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av_r = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_sent_r = np.array([max(int(r["sentence_id"]), 0) for r in rows], dtype=np.int64)
    # Per-corpus masked GRL: separate heads for CREMA-D (12) and IITKGP-SEHSC (15)
    m_crema_r = ((corpora_r == "CREMA-D") & (np.array([int(r["is_fixed_sentence"]) for r in rows]) == 1)).astype(np.float32)
    m_hindi_r = ((corpora_r == "IITKGP-SEHSC") & (np.array([int(r["is_fixed_sentence"]) for r in rows]) == 1)).astype(np.float32)

    splits = splits_r[row_idx]
    corpora = corpora_r[row_idx]
    spks = spks_r[row_idx]
    y_cls = y_cls_r[row_idx]
    y_av = y_av_r[row_idx]
    y_sent = y_sent_r[row_idx]
    m_crema = m_crema_r[row_idx]
    m_hindi = m_hindi_r[row_idx]

    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"

    # Codec-matched population priors strictly across all train multi-condition views
    mu_pop = np.mean(X_raw[tr], axis=0).astype(np.float32)
    sig_pop = np.maximum(np.std(X_raw[tr], axis=0), 1e-4).astype(np.float32)
    priors = NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)

    # --- Baseline #1 ---
    ridge_a = Ridge(alpha=20.0).fit(X_93[tr], y_av[tr, 0])
    ridge_v = Ridge(alpha=20.0).fit(X_93[tr], y_av[tr, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_93[tr], y_cls[tr])
    b_a = np.clip(ridge_a.predict(X_93[te]), -1.0, 1.0)
    b_v = np.clip(ridge_v.predict(X_93[te]), -1.0, 1.0)
    b_uar, _ = unweighted_average_recall(y_cls[te], logreg.predict(X_93[te]), 5)
    b_ccc_a = concordance_correlation_coefficient(y_av[te, 0], b_a)
    b_ccc_v = concordance_correlation_coefficient(y_av[te, 1], b_v)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(8)
    counts = np.bincount(y_cls[tr], minlength=5).astype(np.float32)
    log_priors = torch.log(
        torch.tensor(counts / max(float(counts.sum()), 1.0), dtype=torch.float32, device=device).clamp(min=1e-6)
    )

    X_tr_t = torch.from_numpy(X_93[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_sent_tr_t = torch.from_numpy(y_sent[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    m_hindi_tr_t = torch.from_numpy(m_hindi[tr]).to(device)
    X_va_t = torch.from_numpy(X_93[va]).to(device)

    teacher_out = maybe_train_wavlm_teacher(
        teacher_npz=root / "data" / "processed" / "wavlm_teacher_cache.npz",
        X_93=X_93,
        row_idx=row_idx,
        view_id=view_id,
        splits_r=splits_r,
        y_cls_r=y_cls_r,
        y_av_r=y_av_r,
        log_priors=log_priors,
        device=device,
    )
    row_idx_tr_t = torch.from_numpy(row_idx[tr]).to(device)

    te_corpora = corpora[te]
    if not args.skip_tier0:
        # --- Train Tier-0 (60 epochs, EMA, Logit-Adjusted Focal + Distress BCE, Per-Corpus Delayed GRL, Teacher KD) ---
        t0_epochs = 60
        grl_warmup = 8
        print(f"Training Tier-0 on {int(tr.sum())} train views ({device}, {t0_epochs} epochs)...", flush=True)
        torch.manual_seed(42)
        t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
        t0_adv_crema = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
        t0_adv_hindi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
        t0_params = list(t0_model.parameters()) + list(t0_adv_crema.parameters()) + list(t0_adv_hindi.parameters())
        opt_t0 = torch.optim.AdamW(t0_params, lr=1.2e-3, weight_decay=2e-2)
        sched_t0 = cosine_warmup_scheduler(opt_t0, epochs=t0_epochs, warmup_epochs=5, min_lr_ratio=0.01)
        t0_ema = ModelEMA(t0_model, decay=0.995)

        best_s, best_st = -999.0, None
        for ep in range(t0_epochs):
            t0_model.train()
            t0_adv_crema.train()
            t0_adv_hindi.train()
            lam = 0.0 if ep < grl_warmup else ganin_lambda((ep - grl_warmup) / max(t0_epochs - 1 - grl_warmup, 1), max_lam=0.15)
            perm = torch.randperm(len(X_tr_t), device=device)
            t0_bs = 256 if device.type == "cuda" else 128
            for i in range(0, len(X_tr_t), t0_bs):
                idx = perm[i : i + t0_bs]
                x_eg = augment_egemaps_93(X_tr_t[idx], noise_std=0.05, drop_prob=0.05)
                y_av_b = y_av_tr_t[idx]
                y_cls_soft = F.one_hot(y_cls_tr_t[idx], num_classes=5).float()

                av_p, logits, z = t0_model.forward_with_bottleneck(x_eg)
                l_av = ccc_loss(av_p, y_av_b)
                l_cls = logit_adjusted_focal_loss(
                    logits, y_cls_soft, log_priors=log_priors, class_weights=None, tau=0.50, gamma=1.5, label_smoothing=0.03
                )
                l_dist = distress_bce_loss(logits, y_cls_soft, pos_weight=1.5, hard_neg_weight=1.25)
                s_idx = y_sent_tr_t[idx]
                l_adv_c = compute_masked_adv_loss(t0_adv_crema(z, lam), s_idx.clamp(max=11), m_crema_tr_t[idx], None, 1.0)
                l_adv_h = compute_masked_adv_loss(t0_adv_hindi(z, lam), s_idx.clamp(max=14), m_hindi_tr_t[idx], None, 1.0)
                loss = 1.5 * l_av + 2.5 * l_cls + 0.25 * l_dist + 0.05 * (l_adv_c + l_adv_h)
                if teacher_out is not None:
                    t_logits, _, _ = teacher_out
                    t_b = t_logits[row_idx_tr_t[idx]]
                    kd_t = 2.0
                    l_kd = F.kl_div(
                        F.log_softmax(logits / kd_t, dim=-1),
                        F.softmax(t_b / kd_t, dim=-1),
                        reduction="batchmean",
                    ) * (kd_t * kd_t)
                    loss = loss + 0.6 * l_kd

                opt_t0.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(t0_params, max_norm=1.0)
                opt_t0.step()
                t0_ema.update(t0_model)
            sched_t0.step()

            live_st = {k: v.detach().clone() for k, v in t0_model.state_dict().items()}
            t0_model.load_state_dict(t0_ema.shadow)
            t0_model.eval()
            with torch.no_grad():
                av_v, log_v, _ = t0_model.forward_with_bottleneck(X_va_t)
                pred_v = log_v.argmax(-1).cpu().numpy()
                vu, _ = unweighted_average_recall(y_cls[va], pred_v, 5)
                v_mf1, v_df1 = macro_and_distress_f1(y_cls[va], pred_v, 5)
                vc = 0.5 * (
                    concordance_correlation_coefficient(y_av[va, 0], av_v[:, 0].cpu().numpy())
                    + concordance_correlation_coefficient(y_av[va, 1], av_v[:, 1].cpu().numpy())
                )
                val_score = balanced_val_score(vu, v_mf1, vc, v_df1)
                if val_score > best_s:
                    best_s = val_score
                    best_st = {k: v.detach().cpu().clone() for k, v in t0_ema.shadow.items()}
            t0_model.load_state_dict(live_st)

        assert best_st is not None
        t0_model.load_state_dict(best_st)
        t0_model.eval().cpu()
        with torch.no_grad():
            _, v_log, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_93[va]))
        t0_temp = fit_temperature_scaling(v_log, torch.from_numpy(y_cls[va]))
        t0_model.temperature.fill_(t0_temp)
        t0_model.logit_bias.zero_()
        t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

        with torch.no_grad():
            av_te, p_te = t0_model(torch.from_numpy(X_93[te]))
        t0_probs_np = p_te.numpy()
        t0_cls = t0_probs_np.argmax(-1)
        t0_acc = float(np.mean(t0_cls == y_cls[te]))
        t0_ece = expected_calibration_error(t0_probs_np, y_cls[te])
        t0_uar, t0_per = unweighted_average_recall(y_cls[te], t0_cls, 5)
        t0_mf1, t0_df1 = macro_and_distress_f1(y_cls[te], t0_cls, 5)
        t0_ca = concordance_correlation_coefficient(y_av[te, 0], av_te[:, 0].numpy())
        t0_cv = concordance_correlation_coefficient(y_av[te, 1], av_te[:, 1].numpy())
        _, t0_lo, t0_hi = speaker_bootstrap_ci(
            y_cls[te], t0_cls, spks[te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
        )
        t0_by_corpus = {}
        for cp in sorted(set(te_corpora)):
            cm = te_corpora == cp
            cu, cp_per = unweighted_average_recall(y_cls[te][cm], t0_cls[cm], 5)
            t0_by_corpus[cp] = {
                "n": int(cm.sum()),
                "accuracy": round(float(np.mean(t0_cls[cm] == y_cls[te][cm])), 4),
                "uar": round(cu, 4),
                "arousal_ccc": round(concordance_correlation_coefficient(y_av[te][cm, 0], av_te[cm, 0].numpy()), 4),
                "valence_ccc": round(concordance_correlation_coefficient(y_av[te][cm, 1], av_te[cm, 1].numpy()), 4),
                "distressed_recall": round(cp_per.get(4, 0.0), 4),
            }

        t0_res = {
            "n_train_views": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_test": int(te.sum()),
            "temperature": round(float(t0_temp), 4),
            "onnx_path": str(t0_onnx),
            "baseline_egemaps_ridge": {
                "arousal_ccc": round(b_ccc_a, 4),
                "valence_ccc": round(b_ccc_v, 4),
                "uar_5class": round(b_uar, 4),
            },
            "tier0_egemaps_mlp_grl": {
                "arousal_ccc": round(t0_ca, 4),
                "valence_ccc": round(t0_cv, 4),
                "accuracy_5class": round(t0_acc, 4),
                "ece": round(t0_ece, 4),
                "uar_5class": round(t0_uar, 4),
                "macro_f1": round(t0_mf1, 4),
                "distressed_f1": round(t0_df1, 4),
                "uar_speaker_ci95": [round(t0_lo, 4), round(t0_hi, 4)],
                "per_class_recall": {str(k): round(v, 4) for k, v in t0_per.items()},
                "by_corpus": t0_by_corpus,
            },
        }
        (eval_dir / "tier0_results.json").write_text(json.dumps(t0_res, indent=2), encoding="utf-8")
        print("TIER-0 FULL CREMA-D + RAVDESS:", json.dumps(t0_res, indent=2), flush=True)

    # --- Train Dual-Branch (GPU AMP bf16: all MC3 views for 40 epochs; CPU: cyclic MC3 views for 36 epochs + Teacher KD) ---
    db_epochs = 40 if device.type == "cuda" else 36
    tr_global_idx = np.flatnonzero(tr)
    tr_all_local = np.arange(len(tr_global_idx))
    tr_local_by_view = [np.flatnonzero(view_id[tr_global_idx] == v) for v in range(3)]
    print(f"Training Dual-Branch on {len(tr_all_local) if device.type == 'cuda' else len(tr_local_by_view[0])} views/epoch ({device}, {db_epochs} epochs)...", flush=True)
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    db_adv_crema = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    db_adv_hindi = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=15).to(device)
    db_params = list(db_model.parameters()) + list(db_adv_crema.parameters()) + list(db_adv_hindi.parameters())
    opt_db = torch.optim.AdamW(db_params, lr=1.2e-3, weight_decay=2e-2)
    sched_db = cosine_warmup_scheduler(opt_db, epochs=db_epochs, warmup_epochs=4, min_lr_ratio=0.01)
    db_ema = ModelEMA(db_model, decay=0.992)

    M_tr_t = torch.from_numpy(M_all_f16[tr]).to(device)
    M_va_t = torch.from_numpy(M_all_f16[va]).to(device)
    M_va_np = M_all_f16[va]
    M_te_np = M_all_f16[te]

    db_bs = 256 if device.type == "cuda" else 128
    best_ds, best_dst = -999.0, None
    for ep in range(db_epochs):
        t_ep0 = time.perf_counter()
        db_model.train()
        db_adv_crema.train()
        db_adv_hindi.train()
        lam = 0.0 if ep < 6 else ganin_lambda((ep - 6) / max(db_epochs - 7, 1), max_lam=0.15)
        if device.type == "cuda":
            perm = torch.randperm(len(tr_all_local), device=device)
        else:
            perm = torch.from_numpy(np.random.default_rng(42 + ep).permutation(tr_local_by_view[ep % 3])).to(device)
        for i in range(0, len(perm), db_bs):
            idx_t = perm[i : i + db_bs]
            x_eg = augment_egemaps_93(X_tr_t[idx_t], noise_std=0.05, drop_prob=0.05)
            mel_b = spec_augment(
                M_tr_t[idx_t].float(),
                n_freq_masks=2,
                max_f=8,
                n_time_masks=2,
                max_t=25,
            )
            y_av_b = y_av_tr_t[idx_t]
            y_cls_soft = F.one_hot(y_cls_tr_t[idx_t], num_classes=5).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                av_p, logits, z = db_model.forward_with_bottleneck(x_eg, mel_b)
                l_av = ccc_loss(av_p.float(), y_av_b)
                l_cls = logit_adjusted_focal_loss(
                    logits.float(), y_cls_soft, log_priors=log_priors, class_weights=None, tau=0.50, gamma=1.5, label_smoothing=0.03
                )
                l_dist = distress_bce_loss(logits.float(), y_cls_soft, pos_weight=1.8, hard_neg_weight=1.25)
                s_idx = y_sent_tr_t[idx_t]
                l_adv_c = compute_masked_adv_loss(db_adv_crema(z, lam).float(), s_idx.clamp(max=11), m_crema_tr_t[idx_t], None, 1.0)
                l_adv_h = compute_masked_adv_loss(db_adv_hindi(z, lam).float(), s_idx.clamp(max=14), m_hindi_tr_t[idx_t], None, 1.0)
                loss = 1.5 * l_av + 2.5 * l_cls + 0.30 * l_dist + 0.05 * (l_adv_c + l_adv_h)
                if teacher_out is not None:
                    t_logits, t_av, t_z = teacher_out
                    r_b = row_idx_tr_t[idx_t]
                    kd_t = 2.0
                    l_kd = F.kl_div(
                        F.log_softmax(logits.float() / kd_t, dim=-1),
                        F.softmax(t_logits[r_b] / kd_t, dim=-1),
                        reduction="batchmean",
                    ) * (kd_t * kd_t)
                    l_feat = (1.0 - F.cosine_similarity(z.float(), t_z[r_b], dim=-1)).mean()
                    l_av_kd = F.smooth_l1_loss(av_p.float(), t_av[r_b])
                    loss = loss + 0.7 * l_kd + 0.5 * l_feat + 0.3 * l_av_kd

            opt_db.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(db_params, max_norm=1.0)
            opt_db.step()
            db_ema.update(db_model)
        sched_db.step()

        live_dst = {k: v.detach().clone() for k, v in db_model.state_dict().items()}
        db_model.load_state_dict(db_ema.shadow)
        db_model.eval()
        va_av_l, va_log_l = [], []
        with torch.no_grad():
            for i in range(0, len(M_va_t), 256):
                av_v, log_v, _ = db_model.forward_with_bottleneck(X_va_t[i : i + 256], M_va_t[i : i + 256].float())
                va_av_l.append(av_v.cpu())
                va_log_l.append(log_v.cpu())
        va_av_all = torch.cat(va_av_l, dim=0)
        va_log_all = torch.cat(va_log_l, dim=0)
        pred_v = va_log_all.argmax(-1).numpy()
        vu, _ = unweighted_average_recall(y_cls[va], pred_v, 5)
        v_mf1, v_df1 = macro_and_distress_f1(y_cls[va], pred_v, 5)
        vc = 0.5 * (
            concordance_correlation_coefficient(y_av[va, 0], va_av_all[:, 0].numpy())
            + concordance_correlation_coefficient(y_av[va, 1], va_av_all[:, 1].numpy())
        )
        val_score = balanced_val_score(vu, v_mf1, vc, v_df1)
        if val_score > best_ds:
            best_ds = val_score
            best_dst = {k: v.detach().cpu().clone() for k, v in db_ema.shadow.items()}
        db_model.load_state_dict(live_dst)
        print(f"  DB epoch {ep + 1}/{db_epochs} ({time.perf_counter() - t_ep0:.1f}s): val_uar={vu:.4f}, val_ccc={vc:.4f}, score={val_score:.4f}", flush=True)

    assert best_dst is not None
    db_model.load_state_dict(best_dst)
    db_model.eval().cpu()

    va_log_cpu = []
    with torch.no_grad():
        for i in range(0, len(M_va_np), 128):
            _, lv, _ = db_model.forward_with_bottleneck(
                torch.from_numpy(X_93[va][i : i + 128]),
                torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)),
            )
            va_log_cpu.append(lv)
    db_temp = fit_temperature_scaling(torch.cat(va_log_cpu, dim=0), torch.from_numpy(y_cls[va]))
    db_model.temperature.fill_(db_temp)
    db_model.logit_bias.zero_()
    db_onnx = export_dual_branch_onnx(db_model, models_dir / "dual_branch_fp32.onnx")

    te_av_l, te_p_l = [], []
    with torch.no_grad():
        for i in range(0, len(M_te_np), 128):
            a_o, p_o = db_model(
                torch.from_numpy(X_93[te][i : i + 128]),
                torch.from_numpy(M_te_np[i : i + 128].astype(np.float32)),
            )
            te_av_l.append(a_o)
            te_p_l.append(p_o)
    db_av = torch.cat(te_av_l, dim=0).numpy()
    db_probs_np = torch.cat(te_p_l, dim=0).numpy()
    db_cls = db_probs_np.argmax(-1)
    db_acc = float(np.mean(db_cls == y_cls[te]))
    db_ece = expected_calibration_error(db_probs_np, y_cls[te])
    db_uar, db_per = unweighted_average_recall(y_cls[te], db_cls, 5)
    db_mf1, db_df1 = macro_and_distress_f1(y_cls[te], db_cls, 5)
    db_ca = concordance_correlation_coefficient(y_av[te, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[te, 1], db_av[:, 1])
    _, db_lo, db_hi = speaker_bootstrap_ci(
        y_cls[te], db_cls, spks[te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )
    db_by_corpus = {}
    for cp in sorted(set(te_corpora)):
        cm = te_corpora == cp
        cu, cp_per = unweighted_average_recall(y_cls[te][cm], db_cls[cm], 5)
        db_by_corpus[cp] = {
            "n": int(cm.sum()),
            "accuracy": round(float(np.mean(db_cls[cm] == y_cls[te][cm])), 4),
            "uar": round(cu, 4),
            "arousal_ccc": round(concordance_correlation_coefficient(y_av[te][cm, 0], db_av[cm, 0]), 4),
            "valence_ccc": round(concordance_correlation_coefficient(y_av[te][cm, 1], db_av[cm, 1]), 4),
            "distressed_recall": round(cp_per.get(4, 0.0), 4),
        }

    live_lat = benchmark_dual_branch_cpu_latency(db_onnx, priors, rows[0]["wav_path"])
    db_res = {
        "n_train_views": int(tr.sum()),
        "n_val": int(va.sum()),
        "n_test": int(te.sum()),
        "temperature": round(float(db_temp), 4),
        "onnx_path": str(db_onnx),
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4),
            "valence_ccc": round(db_cv, 4),
            "accuracy_5class": round(db_acc, 4),
            "ece": round(db_ece, 4),
            "uar_5class": round(db_uar, 4),
            "macro_f1": round(db_mf1, 4),
            "distressed_f1": round(db_df1, 4),
            "uar_speaker_ci95": [round(db_lo, 4), round(db_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in db_per.items()},
            "distressed_recall_cls4": round(db_per.get(4, 0.0), 4),
            "by_corpus": db_by_corpus,
        },
        "latency_cpu_ms": live_lat,
    }
    (eval_dir / "dual_branch_results.json").write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("DUAL-BRANCH FULL CREMA-D + RAVDESS:", json.dumps(db_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
