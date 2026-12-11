"""Fast Multi-Core Multi-Condition Feature Cache + Group-DRO Training (Dual-Branch v2, Tier-0 v2 & Baseline #1).

Extracts all CREMA-D + RAVDESS + IITKGP-SEHSC clips with:
- 3 multi-condition telephony views per EN train clip (clean PSTN, moderate, harsh/partial-speech)
- 2 multi-condition views per HI train clip (6 sessions/speaker)
- 88-d openSMILE eGeMAPSv02 + 3-channel [Log-Mel, Delta, Delta-Delta] [3, 64, 251] (voiced CMVN)
- Zero-RMS coarse marginalized supervision for IITKGP sad/fear + dedicated Platt-calibrated binary distress head
- Group-DRO worst-subgroup checkpointing across gender, age_band (18-30 & 31-50), and language.
"""
from __future__ import annotations

import copy
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as sig
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.degrade import apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    WIN_SAMPLES_8K,
    apply_telephony_bandpass_8k,
    extract_logmel_deltas_8k,
    g711_alaw_codec,
    g711_ulaw_codec,
    prepare_2_5s_window_8k,
    sanitize_headroom_8k,
    select_active_2_5s_window,
)
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    MaskedSentenceAdversary,
    ModelEMA,
    Tier0EGemapsMLP,
    augment_egemaps_93,
    binary_distress_loss,
    calibrate_multitask_heads,
    ccc_loss,
    coarse_aware_ce_loss,
    cosine_warmup_scheduler,
    export_dual_branch_onnx,
    export_tier0_onnx,
    ganin_lambda,
    spec_augment_logmel,
)

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None
_WORKER_AMR: bool = False

SUPERVISION_MODE_TO_ID: dict[str, int] = {
    "fine_5class": 0,
    "coarse_sad_resigned_distressed": 1,
    "coarse_fear_stressed_distressed": 2,
}


def _init_worker(use_amr: bool) -> None:
    global _WORKER_EXT, _WORKER_AMR
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    _WORKER_AMR = use_amr


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    # 1-pole IIR pink/brownish tilt approximation
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = sig.lfilter(b, a, white).astype(np.float32)
    sd = float(np.std(pink))
    return (pink / max(sd, 1e-6)).astype(np.float32)


def _degrade_train_view_8k(
    x_8k: np.ndarray,
    view_idx: int,
    rng: np.random.Generator,
    use_amr: bool,
) -> tuple[np.ndarray, bool]:
    """Strictly disjoint train-only telephony views (never uses A-law, AMR-NB<=7.4k, babble, or PLC)."""
    x = sanitize_headroom_8k(x_8k)
    bp = apply_telephony_bandpass_8k(x)
    partial_crop = False

    if view_idx == 0:
        # Clean PSTN / high-SNR narrowband
        gain = float(rng.uniform(0.75, 1.25))
        cod = g711_ulaw_codec(np.clip(bp * gain, -0.98, 0.98)) if rng.random() < 0.50 else np.clip(bp * gain, -0.98, 0.98)
        snr_db = float(rng.uniform(28.0, 40.0))
        noise = rng.normal(0.0, 1.0, size=len(cod)).astype(np.float32)
    elif view_idx == 1:
        # Moderate telephony (G.711 u-law + occasional AMR-NB 12.2k)
        gain = float(rng.uniform(0.65, 1.35))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        if use_amr and rng.random() < 0.05:
            cod = apply_amrnb_codec_8k(scaled, bitrate="12.2k")
        else:
            cod = g711_ulaw_codec(scaled)
        snr_db = float(rng.uniform(12.0, 22.0))
        noise = _pink_noise(len(cod), rng) if rng.random() < 0.50 else rng.normal(0.0, 1.0, size=len(cod)).astype(np.float32)
    else:
        # Harsh / streaming-realistic (pink + spectral tilt + occasional partial-speech window)
        gain = float(rng.uniform(0.60, 1.40))
        cod = g711_ulaw_codec(np.clip(bp * gain, -0.98, 0.98))
        snr_db = float(rng.uniform(6.0, 12.0))
        noise = apply_telephony_bandpass_8k(_pink_noise(len(cod), rng))
        partial_crop = bool(rng.random() < 0.35)

    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = np.clip(cod + noise * (target_n_rms / max(n_rms, 1e-6)), -1.0, 1.0).astype(np.float32)
    return out, partial_crop


def _degrade_eval_view_8k(x_8k: np.ndarray, row_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Balanced 50% clean PSTN + 50% noisy G.711 A-law for val/test evaluation."""
    bp = apply_telephony_bandpass_8k(sanitize_headroom_8k(x_8k))
    cod = g711_alaw_codec(bp)
    snr_db = float(rng.uniform(28.0, 36.0)) if (row_idx % 2 == 0) else float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    noise = rng.normal(0.0, sig_rms / (10.0 ** (snr_db / 20.0)), size=len(cod)).astype(np.float32)
    return np.clip(cod + noise, -1.0, 1.0).astype(np.float32)


def _extract_chunk(args: tuple[int, list[tuple[int, int, dict]]]) -> tuple[int, np.ndarray, np.ndarray]:
    chunk_idx, sub_items = args
    assert _WORKER_EXT is not None
    rng = np.random.default_rng(2026 + chunk_idx * 97)
    egs = np.zeros((len(sub_items), 88), dtype=np.float32)
    mels = np.zeros((len(sub_items), 3, 64, 251), dtype=np.float16)
    for i, (orig_idx, view_idx, r) in enumerate(sub_items):
        x8 = _load_wav_8k(r["wav_path"], apply_peak_norm=False)
        if r["split"] == "train":
            x8_deg, partial_crop = _degrade_train_view_8k(x8, view_idx, rng, _WORKER_AMR)
            win_8k, _ = select_active_2_5s_window(x8_deg)
            if partial_crop:
                crop_n = int(rng.integers(int(1.2 * SR_8K), int(2.2 * SR_8K)))
                win_8k = prepare_2_5s_window_8k(win_8k[-crop_n:])
        else:
            x8_deg = _degrade_eval_view_8k(x8, orig_idx, rng)
            win_8k, _ = select_active_2_5s_window(x8_deg)
        egs[i] = np.nan_to_num(_WORKER_EXT.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0)
        mels[i] = extract_logmel_deltas_8k(win_8k).astype(np.float16)
    return chunk_idx, egs, mels


def extract_or_load_cache(
    manifest_csv: Path,
    cache_path: Path,
    n_workers: int = 6,
    n_en_views: int = 3,
    n_hi_views: int = 2,
):
    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))

    items: list[tuple[int, int, dict]] = []
    for orig_idx, r in enumerate(base_rows):
        if r["split"] == "train":
            n_v = n_hi_views if r["corpus"] == "IITKGP-SEHSC" else n_en_views
            for v_i in range(n_v):
                items.append((orig_idx, v_i, r))
        else:
            items.append((orig_idx, 0, r))

    rows = [it[2] for it in items]
    manifest_indices = np.array([it[0] for it in items], dtype=np.int32)

    if cache_path.exists():
        d = np.load(cache_path)
        if len(d["X_raw"]) == len(rows) and int(d.get("schema_v", 0)) == 5:
            print(f"Loaded cached v5 features ({len(rows)} rows) from {cache_path}")
            return rows, d["X_raw"].astype(np.float32), d["M_all"].astype(np.float16), d["manifest_indices"].astype(np.int32)

    use_amr = has_amrnb_encoder()
    print(f"Extracting {len(rows)} multi-condition rows (EN {n_en_views}x, HI {n_hi_views}x, amr12.2k={use_amr}) across {n_workers} workers...")
    t0 = time.perf_counter()
    chunk_size = (len(items) + n_workers * 4 - 1) // (n_workers * 4)
    chunks = [(i, items[i * chunk_size : (i + 1) * chunk_size]) for i in range((len(items) + chunk_size - 1) // chunk_size)]

    eg_parts: dict[int, np.ndarray] = {}
    mel_parts: dict[int, np.ndarray] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(use_amr,)) as pool:
        for c_idx, egs, mels in pool.map(_extract_chunk, chunks):
            eg_parts[c_idx] = egs
            mel_parts[c_idx] = mels
            done += len(egs)
            if done % 2500 < chunk_size or done == len(rows):
                print(f"  extracted {done}/{len(rows)} rows ({time.perf_counter() - t0:.1f}s)")

    X_raw = np.concatenate([eg_parts[i] for i in range(len(chunks))], axis=0).astype(np.float32)
    M_all = np.concatenate([mel_parts[i] for i in range(len(chunks))], axis=0).astype(np.float16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X_raw=X_raw,
        M_all=M_all,
        manifest_indices=manifest_indices,
        schema_v=np.array(5, dtype=np.int32),
    )
    print(f"Saved v5 feature cache to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return rows, X_raw, M_all, manifest_indices


def _update_ema(ema_state: dict[str, torch.Tensor], model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach())


class _WavLMTeacherNet(nn.Module):
    """Offline-only GPU teacher: pooled WavLM L2..L6 [B, 5, 1536] + eGeMAPS 93-d -> A/V + 5 states + Binary Distress."""

    def __init__(self, egemaps_dim: int = 93, bottleneck_dim: int = 160, n_classes: int = 5) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(5))
        self.wav_proj = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Linear(1536, 320),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.eg_norm = nn.LayerNorm(egemaps_dim)
        self.fusion = nn.Sequential(
            nn.Linear(320 + egemaps_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(bottleneck_dim, 2)
        self.cls_head = nn.Linear(bottleneck_dim, n_classes)
        self.distress_head = nn.Linear(bottleneck_dim, 1)

    def forward_with_bottleneck(
        self, egemaps_93: torch.Tensor, wav_l2_l6_ms: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lw = torch.softmax(self.layer_weights, dim=0).view(1, -1, 1)
        pooled = (lw * wav_l2_l6_ms).sum(dim=1)
        wf = self.wav_proj(pooled)
        z = self.fusion(torch.cat([wf, self.eg_norm(egemaps_93)], dim=-1))
        return torch.tanh(self.av_head(z)), self.cls_head(z), self.distress_head(z), z


def extract_or_load_wavlm_cache(
    manifest_csv: Path,
    wavlm_cache_path: Path,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray | None:
    """Extract or load pooled WavLM L2..L6 [N_base, 5, 1536] FP16 embeddings on GPU."""
    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    n_base = len(base_rows)
    if wavlm_cache_path.exists():
        d = np.load(wavlm_cache_path)
        if "wavlm_l2_l6_ms" in d and len(d["wavlm_l2_l6_ms"]) == n_base and int(d.get("schema_v", 0)) == 5:
            print(f"Loaded cached v5 WavLM teacher features ({n_base} rows) from {wavlm_cache_path}", flush=True)
            return d["wavlm_l2_l6_ms"]

    try:
        from train.wavlm_backbone import WavLMTruncatedL6

        wavlm = WavLMTruncatedL6("microsoft/wavlm-base", num_layers=6).to(device).eval()
    except Exception as exc:
        print(f"Skipping WavLM teacher extraction ({exc}); continuing without KD.", flush=True)
        return None

    print(f"Extracting WavLM L2..L6 teacher embeddings for {n_base} base clips on {device}...", flush=True)
    t0 = time.perf_counter()
    feats = np.zeros((n_base, 5, 1536), dtype=np.float16)
    for start in range(0, n_base, batch_size):
        batch_rows = base_rows[start : start + batch_size]
        wavs_16k = np.zeros((len(batch_rows), 40_000), dtype=np.float32)
        for j, r in enumerate(batch_rows):
            x8 = apply_telephony_bandpass_8k(sanitize_headroom_8k(_load_wav_8k(r["wav_path"], apply_peak_norm=False)))
            _, w16 = select_active_2_5s_window(x8)
            wavs_16k[j] = w16
        w_t = torch.from_numpy(wavs_16k).to(device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            hs = wavlm(w_t)  # [B, 5, T, 768]
            pooled = torch.cat([hs.mean(dim=2), hs.std(dim=2, unbiased=False)], dim=-1)  # [B, 5, 1536]
        feats[start : start + batch_size] = pooled.to(torch.float16).cpu().numpy()
        if (start + batch_size) % (batch_size * 25) < batch_size or (start + batch_size) >= n_base:
            print(f"  WavLM extracted {min(start + batch_size, n_base)}/{n_base} ({time.perf_counter() - t0:.1f}s)", flush=True)

    wavlm_cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(wavlm_cache_path, wavlm_l2_l6_ms=feats, schema_v=np.array(5, dtype=np.int32))
    del wavlm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Saved v5 WavLM teacher cache to {wavlm_cache_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return feats


def train_wavlm_teacher(
    wav_all: np.ndarray,
    manifest_csv: Path,
    X_93: np.ndarray,
    manifest_indices: np.ndarray,
    cls_w: torch.Tensor,
    val_score_fn,
    hi_uar_fn,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train offline GPU WavLM L2..L6 + eGeMAPS teacher aligned to base manifest indices."""
    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    n_base = len(base_rows)
    base_eg = np.zeros((n_base, 93), dtype=np.float32)
    # Use view-0 normalized eGeMAPS for each base utterance
    seen_b = np.zeros(n_base, dtype=bool)
    for g_i, b_i in enumerate(manifest_indices):
        if not seen_b[b_i]:
            base_eg[b_i] = X_93[g_i]
            seen_b[b_i] = True

    b_splits = np.array([r["split"] for r in base_rows])
    b_corpora = np.array([r["corpus"] for r in base_rows])
    b_genders = np.array([str(r.get("gender", "unknown")).lower() for r in base_rows])
    b_ages = np.array([str(r.get("age_band", "unknown")) for r in base_rows])
    b_cls = np.array([int(r["state_idx"]) for r in base_rows], dtype=np.int64)
    b_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in base_rows], dtype=np.float32)
    b_modes = np.array([SUPERVISION_MODE_TO_ID.get(r.get("supervision_mode", "fine_5class"), 0) for r in base_rows], dtype=np.int64)
    b_bin = np.array([float(r.get("binary_distress_target", 1.0 if int(r["state_idx"]) == 4 else 0.0)) for r in base_rows], dtype=np.float32)
    b_sents = np.array([max(int(r["sentence_id"]), 0) for r in base_rows], dtype=np.int64)
    b_fixed = np.array([int(r["is_fixed_sentence"]) for r in base_rows])
    b_m_crema = ((b_corpora == "CREMA-D") & (b_fixed == 1)).astype(np.float32)
    b_m_hi = ((b_corpora == "IITKGP-SEHSC") & (b_fixed == 1)).astype(np.float32)

    tr_b = b_splits == "train"
    va_b = b_splits == "val"
    te_en_b = (b_splits == "test") & (b_corpora != "IITKGP-SEHSC")
    te_hi_b = (b_splits == "test") & (b_corpora == "IITKGP-SEHSC")

    sw_b = np.ones(int(tr_b.sum()), dtype=np.float32)
    sg_list = [f"{g}_{a}" for g, a in zip(b_genders[tr_b], b_ages[tr_b])]
    uniq_sg, sg_cnts = np.unique(sg_list, return_counts=True)
    sg_map = dict(zip(uniq_sg, sg_cnts))
    mean_sg = float(np.mean(sg_cnts))
    for i_s, sg in enumerate(sg_list):
        sw_b[i_s] = float(np.clip(np.sqrt(mean_sg / max(sg_map[sg], 1)), 0.75, 1.75))
    sw_b[b_corpora[tr_b] == "IITKGP-SEHSC"] *= 1.20

    torch.manual_seed(77)
    teacher = _WavLMTeacherNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    t_adv_en = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    t_adv_hi = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=15).to(device)
    opt = torch.optim.AdamW(
        list(teacher.parameters()) + list(t_adv_en.parameters()) + list(t_adv_hi.parameters()),
        lr=1.2e-3,
        weight_decay=2.0e-2,
    )
    epochs = 45
    sched = cosine_warmup_scheduler(opt, epochs=epochs, warmup_epochs=4, min_lr_ratio=0.02)
    ema = ModelEMA(teacher, decay=0.992)

    X_tr = torch.from_numpy(base_eg[tr_b]).to(device)
    W_tr = torch.from_numpy(wav_all[tr_b]).to(device)
    y_av_tr = torch.from_numpy(b_av[tr_b]).to(device)
    y_cls_tr = torch.from_numpy(b_cls[tr_b]).to(device)
    y_m_tr = torch.from_numpy(b_modes[tr_b]).to(device)
    y_bin_tr = torch.from_numpy(b_bin[tr_b]).to(device)
    y_s_tr = torch.from_numpy(b_sents[tr_b]).to(device)
    m_c_tr = torch.from_numpy(b_m_crema[tr_b]).to(device)
    m_h_tr = torch.from_numpy(b_m_hi[tr_b]).to(device)
    sw_t = torch.from_numpy(sw_b).to(device)

    X_va = torch.from_numpy(base_eg[va_b]).to(device)
    W_va = torch.from_numpy(wav_all[va_b]).to(device)
    va_en_rel = b_corpora[va_b] != "IITKGP-SEHSC"
    va_hi_rel = b_corpora[va_b] == "IITKGP-SEHSC"
    va_bin_valid = (b_bin[va_b] == 0.0) | (b_bin[va_b] >= 0.65)
    va_bin_gt = (b_bin[va_b][va_bin_valid] >= 0.5).astype(np.int64)

    best_s, best_st = -999.0, None
    print(f"Training offline WavLM-L2..L6 Teacher on {int(tr_b.sum())} clips ({device}, {epochs} epochs)...", flush=True)
    for ep in range(epochs):
        teacher.train(); t_adv_en.train(); t_adv_hi.train()
        lam = 0.0 if ep < 4 else ganin_lambda((ep - 4) / max(epochs - 5, 1), max_lam=0.45)
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(perm), 256):
            idx = perm[i : i + 256]
            if len(idx) < 4:
                continue
            eb = augment_egemaps_93(X_tr[idx], noise_std=0.035, drop_prob=0.04)
            wb = W_tr[idx].float()
            av_p, cls_log, bin_log, z = teacher.forward_with_bottleneck(eb, wb)
            en_m = m_h_tr[idx] == 0.0
            l_av = ccc_loss(av_p[en_m], y_av_tr[idx][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr[idx])
            l_cls = coarse_aware_ce_loss(
                cls_log, y_cls_tr[idx], y_m_tr[idx], class_weights=cls_w, sample_weights=sw_t[idx], focal_gamma=1.0
            )
            l_bin = binary_distress_loss(bin_log, y_bin_tr[idx], sample_weights=sw_t[idx], pos_weight=2.0)
            ce_en = F.cross_entropy(t_adv_en(z, lam), y_s_tr[idx].clamp(max=11), reduction="none")
            l_adv_en = (ce_en * m_c_tr[idx]).sum() / m_c_tr[idx].sum().clamp(min=1.0)
            ce_hi = F.cross_entropy(t_adv_hi(z, lam), y_s_tr[idx].clamp(max=14), reduction="none")
            l_adv_hi = (ce_hi * m_h_tr[idx]).sum() / m_h_tr[idx].sum().clamp(min=1.0)
            loss = 1.05 * l_av + 1.15 * l_cls + 1.20 * l_bin + 0.25 * (l_adv_en + l_adv_hi)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            ema.update(teacher)
        sched.step()

        cur_st = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        teacher.load_state_dict(ema.shadow); teacher.eval()
        with torch.no_grad():
            av_v, log_v, bin_v, _ = teacher.forward_with_bottleneck(X_va, W_va.float())
            av_v_np = av_v.cpu().numpy()
            log_v_np = log_v.cpu().numpy()
            bin_v_np = bin_v.cpu().numpy().reshape(-1)
            pred_en = log_v_np[va_en_rel].argmax(-1)
            vu_en, _ = unweighted_average_recall(b_cls[va_b][va_en_rel], pred_en, 5)
            vc_en = 0.5 * (
                concordance_correlation_coefficient(b_av[va_b][va_en_rel, 0], av_v_np[va_en_rel, 0])
                + concordance_correlation_coefficient(b_av[va_b][va_en_rel, 1], av_v_np[va_en_rel, 1])
            )
            p_bin_v = 1.0 / (1.0 + np.exp(-np.clip(bin_v_np[va_bin_valid], -20.0, 20.0)))
            pr_auc = float(average_precision_score(va_bin_gt, p_bin_v)) if len(np.unique(va_bin_gt)) > 1 else 0.0
            hi_uar = hi_uar_fn(log_v_np[va_hi_rel], b_cls[va_b][va_hi_rel]) if np.any(va_hi_rel) else 0.0
            sc = vu_en + 0.55 * vc_en + 0.7 * pr_auc + 0.30 * hi_uar
            if sc > best_s:
                best_s = sc
                best_st = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        teacher.load_state_dict(cur_st)

    teacher.load_state_dict(best_st); teacher.eval()
    all_av = torch.zeros((n_base, 2), dtype=torch.float32)
    all_cls = torch.zeros((n_base, 5), dtype=torch.float32)
    all_bin = torch.zeros((n_base,), dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, n_base, 256):
            eb = torch.from_numpy(base_eg[i : i + 256]).to(device)
            wb = torch.from_numpy(wav_all[i : i + 256]).to(device).float()
            av_o, log_o, bin_o, _ = teacher.forward_with_bottleneck(eb, wb)
            all_av[i : i + 256] = av_o.cpu()
            all_cls[i : i + 256] = log_o.cpu()
            all_bin[i : i + 256] = bin_o.reshape(-1).cpu()

    te_cls_np = all_cls[te_en_b].numpy()
    te_av_np = all_av[te_en_b].numpy()
    te_uar, te_per = unweighted_average_recall(b_cls[te_en_b], te_cls_np.argmax(-1), 5)
    te_ca = concordance_correlation_coefficient(b_av[te_en_b, 0], te_av_np[:, 0])
    te_cv = concordance_correlation_coefficient(b_av[te_en_b, 1], te_av_np[:, 1])
    te_hi_u4 = hi_uar_fn(all_cls[te_hi_b].numpy(), b_cls[te_hi_b]) if np.any(te_hi_b) else 0.0
    print(
        f"WavLM Teacher test: en_uar={te_uar:.4f}, a_ccc={te_ca:.4f}, v_ccc={te_cv:.4f}, hi_uar4={te_hi_u4:.4f}, "
        f"per_cls={ {k: round(v, 3) for k, v in te_per.items()} }",
        flush=True,
    )
    return all_cls.to(device), all_av.to(device), all_bin.to(device)


def _apply_mixup_batch(
    x_b: torch.Tensor,
    mel_b: torch.Tensor | None,
    y_av_b: torch.Tensor,
    y_bin_b: torch.Tensor,
    mode_b: torch.Tensor,
    rng: np.random.Generator,
    prob: float = 0.30,
    alpha: float = 0.20,
):
    """Conservative within-batch mixup on fine-labeled pairs for A/V & binary distress regularization."""
    if rng.random() > prob or len(x_b) < 4:
        return x_b, mel_b, y_av_b, y_bin_b, False
    # Only mix if majority of batch is fine-labeled
    fine_frac = float((mode_b == 0).float().mean().item())
    if fine_frac < 0.7:
        return x_b, mel_b, y_av_b, y_bin_b, False
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(len(x_b), device=x_b.device)
    x_m = lam * x_b + (1.0 - lam) * x_b[perm]
    mel_m = (lam * mel_b + (1.0 - lam) * mel_b[perm]) if mel_b is not None else None
    y_av_m = lam * y_av_b + (1.0 - lam) * y_av_b[perm]
    y_bin_m = lam * y_bin_b + (1.0 - lam) * y_bin_b[perm]
    return x_m, mel_m, y_av_m, y_bin_m, True


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows, X_raw, M_all_f16, manifest_indices = extract_or_load_cache(manifest, cache_file, n_workers=6)

    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    genders = np.array([str(r.get("gender", "unknown")).lower() for r in rows])
    ages = np.array([str(r.get("age_band", "unknown")) for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_sent = np.array([max(int(r["sentence_id"]), 0) for r in rows], dtype=np.int64)
    is_fixed = np.array([int(r["is_fixed_sentence"]) for r in rows])
    sup_modes = np.array([SUPERVISION_MODE_TO_ID.get(r.get("supervision_mode", "fine_5class"), 0) for r in rows], dtype=np.int64)
    y_bin_dis = np.array([float(r.get("binary_distress_target", 1.0 if int(r["state_idx"]) == 4 else 0.0)) for r in rows], dtype=np.float32)

    m_crema = ((corpora == "CREMA-D") & (is_fixed == 1)).astype(np.float32)
    m_iitkgp = ((corpora == "IITKGP-SEHSC") & (is_fixed == 1)).astype(np.float32)

    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"
    en_tr = tr & (corpora != "IITKGP-SEHSC")
    en_va = va & (corpora != "IITKGP-SEHSC")
    en_te = te & (corpora != "IITKGP-SEHSC")
    hi_te = te & (corpora == "IITKGP-SEHSC")

    # Speaker-equalized codec-matched population priors strictly from train split
    tr_spks = spks[tr]
    uniq_tr_spks, spk_counts = np.unique(tr_spks, return_counts=True)
    spk_cnt_map = dict(zip(uniq_tr_spks, spk_counts))
    prior_w = np.array([1.0 / spk_cnt_map[s] for s in tr_spks], dtype=np.float64)
    prior_w /= prior_w.sum()
    mu_pop = np.sum(X_raw[tr] * prior_w[:, None], axis=0).astype(np.float32)
    var_pop = np.sum(((X_raw[tr] - mu_pop[None, :]) ** 2) * prior_w[:, None], axis=0)
    sig_pop = np.maximum(np.sqrt(var_pop), 1e-4).astype(np.float32)
    priors = NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)

    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_93[tr] = transform_speaker_corpus(X_raw[tr], spks[tr], priors, simulate_call_resets=True)

    # --- Baseline #1 (fit on EN fine train rows, eval on EN fine test rows) ---
    ridge_a = Ridge(alpha=20.0).fit(X_93[en_tr], y_av[en_tr, 0])
    ridge_v = Ridge(alpha=20.0).fit(X_93[en_tr], y_av[en_tr, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_93[en_tr], y_cls[en_tr])
    b_a = np.clip(ridge_a.predict(X_93[en_te]), -1.0, 1.0)
    b_v = np.clip(ridge_v.predict(X_93[en_te]), -1.0, 1.0)
    b_uar, _ = unweighted_average_recall(y_cls[en_te], logreg.predict(X_93[en_te]), 5)
    b_ccc_a = concordance_correlation_coefficient(y_av[en_te, 0], b_a)
    b_ccc_v = concordance_correlation_coefficient(y_av[en_te, 1], b_v)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = np.bincount(y_cls[en_tr], minlength=5).astype(np.float32)
    w_np = np.clip((counts.sum() / np.maximum(counts, 1.0)) ** 0.62, 0.50, 2.75)
    w_np = w_np / float(np.mean(w_np))
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    # Group-DRO / worst-subgroup balancing across (gender, age_band) + mild HI transfer boost
    sw_tr_np = np.ones(int(tr.sum()), dtype=np.float32)
    tr_g = genders[tr]
    tr_age = ages[tr]
    tr_c = corpora[tr]
    subgroups = [f"{g}_{a}" for g, a in zip(tr_g, tr_age)]
    uniq_sg, sg_cnts = np.unique(subgroups, return_counts=True)
    sg_map = dict(zip(uniq_sg, sg_cnts))
    mean_sg = float(np.mean(sg_cnts))
    for idx_s, sg in enumerate(subgroups):
        sw_tr_np[idx_s] = float(np.clip(np.sqrt(mean_sg / max(sg_map[sg], 1)), 0.75, 1.75))
    sw_tr_np[tr_c == "IITKGP-SEHSC"] *= 1.20

    X_tr_t = torch.from_numpy(X_93[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_mode_tr_t = torch.from_numpy(sup_modes[tr]).to(device)
    y_bin_tr_t = torch.from_numpy(y_bin_dis[tr]).to(device)
    y_sent_tr_t = torch.from_numpy(y_sent[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    m_iitkgp_tr_t = torch.from_numpy(m_iitkgp[tr]).to(device)
    sw_tr_t = torch.from_numpy(sw_tr_np).to(device)
    m_idx_tr_t = torch.from_numpy(manifest_indices[tr]).long().to(device)
    X_va_t = torch.from_numpy(X_93[va]).to(device)

    va_en_rel = corpora[va] != "IITKGP-SEHSC"
    va_hi_rel = corpora[va] == "IITKGP-SEHSC"
    va_m_dis = va_en_rel & (y_cls[va] == 4) & (genders[va] == "male")
    va_f_dis = va_en_rel & (y_cls[va] == 4) & (genders[va] == "female")
    va_a18_dis = va_en_rel & (y_cls[va] == 4) & (ages[va] == "18-30")
    va_a31_dis = va_en_rel & (y_cls[va] == 4) & (ages[va] == "31-50")
    va_bin_valid = (y_bin_dis[va] == 0.0) | (y_bin_dis[va] >= 0.65)
    va_bin_gt = (y_bin_dis[va][va_bin_valid] >= 0.5).astype(np.int64)

    def _hi_4class_uar(cls_logits_np: np.ndarray, y_gt: np.ndarray) -> float:
        ex = np.exp(cls_logits_np - cls_logits_np.max(axis=-1, keepdims=True))
        p = ex / np.sum(ex, axis=-1, keepdims=True)
        # Leak-free 4-bucket probabilities: 0=calm, 1=angry, 2=fear_stress, 3=sad_distress
        p4 = np.stack([p[:, 0], p[:, 2], p[:, 1], p[:, 3] + p[:, 4]], axis=-1)
        pred4 = p4.argmax(-1)
        gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
        gt4 = np.array([gt_map.get(int(c), 0) for c in y_gt], dtype=np.int64)
        uar4, _ = unweighted_average_recall(gt4, pred4, 4)
        return uar4

    def _val_composite_score(av_v_np: np.ndarray, cls_log_np: np.ndarray, bin_log_np: np.ndarray) -> float:
        pred_en = cls_log_np[va_en_rel].argmax(-1)
        vu_en, _ = unweighted_average_recall(y_cls[va][va_en_rel], pred_en, 5)
        vc_en = 0.5 * (
            concordance_correlation_coefficient(y_av[va][va_en_rel, 0], av_v_np[va_en_rel, 0])
            + concordance_correlation_coefficient(y_av[va][va_en_rel, 1], av_v_np[va_en_rel, 1])
        )
        p_bin_v = 1.0 / (1.0 + np.exp(-np.clip(bin_log_np[va_bin_valid], -20.0, 20.0)))
        pr_auc = float(average_precision_score(va_bin_gt, p_bin_v)) if len(np.unique(va_bin_gt)) > 1 else 0.0

        pred_all = cls_log_np.argmax(-1)
        grp_recs = []
        for mask in (va_m_dis, va_f_dis, va_a18_dis, va_a31_dis):
            if np.any(mask):
                grp_recs.append(float(np.mean(pred_all[mask] == 4)))
        worst_grp = min(grp_recs) if grp_recs else 0.0

        hi_uar = _hi_4class_uar(cls_log_np[va_hi_rel], y_cls[va][va_hi_rel]) if np.any(va_hi_rel) else 0.0
        return vu_en + 0.55 * vc_en + 0.7 * pr_auc + 0.35 * worst_grp + 0.30 * hi_uar

    wav_teacher_feats = extract_or_load_wavlm_cache(
        manifest, root / "data" / "processed" / "wavlm_teacher_cache_v5.npz", device=device
    )
    teacher_out = (
        train_wavlm_teacher(
            wav_teacher_feats,
            manifest,
            X_93,
            manifest_indices,
            cls_w,
            _val_composite_score,
            _hi_4class_uar,
            device,
        )
        if wav_teacher_feats is not None
        else None
    )

    # --- Train Tier-0 v3 (WavLM KD + Focal Coarse Loss + Delayed Per-Corpus GRL) ---
    t0_epochs = 60
    print(f"Training Tier-0 v3 on {int(tr.sum())} rows ({device}, {t0_epochs} epochs)...", flush=True)
    torch.manual_seed(42)
    t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
    t0_adv_en = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
    t0_adv_hi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
    opt_t0 = torch.optim.AdamW(
        list(t0_model.parameters()) + list(t0_adv_en.parameters()) + list(t0_adv_hi.parameters()),
        lr=1.2e-3,
        weight_decay=1.5e-2,
    )
    sched_t0 = cosine_warmup_scheduler(opt_t0, epochs=t0_epochs, warmup_epochs=5, min_lr_ratio=0.02)
    t0_ema = ModelEMA(t0_model, decay=0.995)

    best_s, best_st = -999.0, None
    t0_bs = 256 if device.type == "cuda" else 128
    for ep in range(t0_epochs):
        t0_model.train(); t0_adv_en.train(); t0_adv_hi.train()
        lam = 0.0 if ep < 5 else ganin_lambda((ep - 5) / max(t0_epochs - 6, 1), max_lam=0.45)
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), t0_bs):
            idx = perm[i : i + t0_bs]
            if len(idx) < 4:
                continue
            x_b = augment_egemaps_93(X_tr_t[idx], noise_std=0.035, drop_prob=0.04)
            av_p, cls_log, bin_log, z = t0_model.forward_with_bottleneck(x_b)
            en_m = m_iitkgp_tr_t[idx] == 0.0
            l_av = ccc_loss(av_p[en_m], y_av_tr_t[idx][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr_t[idx])
            l_cls = coarse_aware_ce_loss(
                cls_log, y_cls_tr_t[idx], y_mode_tr_t[idx], class_weights=cls_w, sample_weights=sw_tr_t[idx], focal_gamma=1.0
            )
            l_bin = binary_distress_loss(bin_log, y_bin_tr_t[idx], sample_weights=sw_tr_t[idx], pos_weight=2.0)
            ce_en = F.cross_entropy(t0_adv_en(z, lam), y_sent_tr_t[idx].clamp(max=11), reduction="none")
            l_adv_en = (ce_en * m_crema_tr_t[idx]).sum() / m_crema_tr_t[idx].sum().clamp(min=1.0)
            ce_hi = F.cross_entropy(t0_adv_hi(z, lam), y_sent_tr_t[idx].clamp(max=14), reduction="none")
            l_adv_hi = (ce_hi * m_iitkgp_tr_t[idx]).sum() / m_iitkgp_tr_t[idx].sum().clamp(min=1.0)
            loss = 1.0 * l_av + 1.15 * l_cls + 1.2 * l_bin + 0.25 * (l_adv_en + l_adv_hi)
            if teacher_out is not None:
                t_cls_all, t_av_all, t_bin_all = teacher_out
                b_idx = m_idx_tr_t[idx]
                kd_t = 2.0
                l_kd_cls = F.kl_div(
                    F.log_softmax(cls_log / kd_t, dim=-1),
                    F.softmax(t_cls_all[b_idx] / kd_t, dim=-1),
                    reduction="batchmean",
                ) * (kd_t * kd_t)
                l_kd_av = F.smooth_l1_loss(av_p, t_av_all[b_idx])
                l_kd_bin = F.binary_cross_entropy_with_logits(
                    bin_log.reshape(-1), torch.sigmoid(t_bin_all[b_idx]).reshape(-1)
                )
                loss = loss + 0.55 * l_kd_cls + 0.35 * l_kd_av + 0.20 * l_kd_bin
            opt_t0.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(t0_model.parameters(), 1.0)
            opt_t0.step()
            t0_ema.update(t0_model)
        sched_t0.step()

        cur_st = copy.deepcopy(t0_model.state_dict())
        t0_model.load_state_dict(t0_ema.shadow)
        t0_model.eval()
        with torch.no_grad():
            av_v, log_v, bin_v, _ = t0_model.forward_with_bottleneck(X_va_t)
            sc = _val_composite_score(av_v.cpu().numpy(), log_v.cpu().numpy(), bin_v.cpu().numpy().reshape(-1))
            if sc > best_s:
                best_s = sc
                best_st = {k: v.detach().cpu().clone() for k, v in t0_ema.shadow.items()}
        t0_model.load_state_dict(cur_st)

    t0_model.load_state_dict(best_st)
    t0_model.eval().cpu()
    with torch.no_grad():
        _, v_log, v_bin, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_93[va]))
    t0_cal = calibrate_multitask_heads(
        t0_model,
        v_log,
        torch.from_numpy(y_cls[va]),
        torch.from_numpy(va_en_rel),
        v_bin,
        torch.from_numpy(y_bin_dis[va]),
    )
    t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

    with torch.no_grad():
        av_te, p_te, pb_te = t0_model(torch.from_numpy(X_93[en_te]))
    t0_cls = p_te.numpy().argmax(-1)
    t0_uar, t0_per = unweighted_average_recall(y_cls[en_te], t0_cls, 5)
    t0_ca = concordance_correlation_coefficient(y_av[en_te, 0], av_te[:, 0].numpy())
    t0_cv = concordance_correlation_coefficient(y_av[en_te, 1], av_te[:, 1].numpy())
    t0_pb_np = pb_te.numpy().reshape(-1)
    t0_gt_bin = (y_cls[en_te] == 4).astype(np.int64)
    t0_pr_auc = float(average_precision_score(t0_gt_bin, t0_pb_np))
    t0_auroc = float(roc_auc_score(t0_gt_bin, t0_pb_np))
    _, t0_lo, t0_hi = speaker_bootstrap_ci(y_cls[en_te], t0_cls, spks[en_te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    # IITKGP-SEHSC leak-free 4-class + binary distress test metrics
    with torch.no_grad():
        _, hi_log_te, hi_bin_te, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_93[hi_te]))
    t0_hi_uar4 = _hi_4class_uar(hi_log_te.numpy(), y_cls[hi_te])
    hi_valid_b = (y_bin_dis[hi_te] == 0.0) | (y_bin_dis[hi_te] >= 0.65)
    hi_gt_b = (y_bin_dis[hi_te][hi_valid_b] >= 0.5).astype(np.int64)
    hi_p_b = torch.sigmoid(hi_bin_te[hi_valid_b] / t0_model.distress_temp + t0_model.distress_bias).numpy().reshape(-1)
    t0_hi_auroc = float(roc_auc_score(hi_gt_b, hi_p_b))
    t0_hi_prauc = float(average_precision_score(hi_gt_b, hi_p_b))

    t0_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(en_te.sum() + hi_te.sum()),
        "n_test_en": int(en_te.sum()), "n_test_hi": int(hi_te.sum()),
        "temperature": t0_cal["temperature"], "calibration": t0_cal, "onnx_path": t0_onnx.relative_to(root).as_posix(),
        "baseline_egemaps_ridge": {"arousal_ccc": round(b_ccc_a, 4), "valence_ccc": round(b_ccc_v, 4), "uar_5class": round(b_uar, 4)},
        "tier0_egemaps_mlp_grl": {
            "arousal_ccc": round(t0_ca, 4), "valence_ccc": round(t0_cv, 4), "uar_5class": round(t0_uar, 4),
            "uar_speaker_ci95": [round(t0_lo, 4), round(t0_hi, 4)],
            "binary_distress_pr_auc": round(t0_pr_auc, 4),
            "binary_distress_auroc": round(t0_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in t0_per.items()},
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(t0_hi_uar4, 4),
            "binary_distress_auroc": round(t0_hi_auroc, 4),
            "binary_distress_pr_auc": round(t0_hi_prauc, 4),
        },
    }
    (eval_dir / "tier0_results.json").write_text(json.dumps(t0_res, indent=2), encoding="utf-8")
    print("TIER-0 v3:", json.dumps(t0_res, indent=2), flush=True)

    # --- Train Dual-Branch v3 (v3.2 3-ch SE-ResNet+BiGRU + Platt Head + GPU WavLM Teacher KD) ---
    db_epochs = 40 if device.type == "cuda" else 35
    print(f"Training Dual-Branch v3 on {int(tr.sum())} rows ({device}, {db_epochs} epochs)...", flush=True)
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3, bottleneck_dim=160, n_classes=5).to(device)
    db_adv_en = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    db_adv_hi = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=15).to(device)
    opt_db = torch.optim.AdamW(
        list(db_model.parameters()) + list(db_adv_en.parameters()) + list(db_adv_hi.parameters()),
        lr=1.2e-3,
        weight_decay=2.0e-2,
    )
    sched_db = cosine_warmup_scheduler(opt_db, epochs=db_epochs, warmup_epochs=4, min_lr_ratio=0.02)
    db_ema = ModelEMA(db_model, decay=0.995)

    M_tr_np = M_all_f16[tr]
    M_va_np = M_all_f16[va]
    M_te_en_np = M_all_f16[en_te]
    M_te_hi_np = M_all_f16[hi_te]
    M_tr_gpu: torch.Tensor | None = None
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info()
        need_bytes = M_tr_np.nbytes + 1_200_000_000
        if free_bytes > need_bytes:
            M_tr_gpu = torch.from_numpy(M_tr_np).to(device)
            print(f"  Preloaded Dual-Branch mel cache in VRAM ({M_tr_np.nbytes / 1e9:.2f} GB)", flush=True)
    mix_rng = np.random.default_rng(2026)
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler_db = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_ds, best_dst = -999.0, None
    t_db0 = time.perf_counter()
    for ep in range(db_epochs):
        db_model.train(); db_adv_en.train(); db_adv_hi.train()
        lam = 0.0 if ep < 4 else ganin_lambda((ep - 4) / max(db_epochs - 5, 1), max_lam=0.45)
        perm = np.random.default_rng(42 + ep).permutation(len(M_tr_np))
        for i in range(0, len(M_tr_np), 64):
            idx_np = perm[i : i + 64]
            if len(idx_np) < 4:
                continue
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_raw = M_tr_gpu[idx_t].float() if M_tr_gpu is not None else torch.from_numpy(M_tr_np[idx_np].astype(np.float32)).to(device)
            mel_b = spec_augment_logmel(mel_raw)
            x_b = augment_egemaps_93(X_tr_t[idx_t], noise_std=0.03, drop_prob=0.04)

            x_m, mel_m, av_m, bin_m, mixed = _apply_mixup_batch(
                x_b, mel_b, y_av_tr_t[idx_t], y_bin_tr_t[idx_t], y_mode_tr_t[idx_t], mix_rng, prob=0.25
            )
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                av_p, cls_log, bin_log, z = db_model.forward_with_bottleneck(x_m, mel_m)
                en_m = m_iitkgp_tr_t[idx_t] == 0.0
                l_av = ccc_loss(av_p.float()[en_m], av_m[en_m]) if (not mixed and int(en_m.sum().item()) >= 4) else ccc_loss(av_p.float(), av_m)
                l_bin = binary_distress_loss(bin_log.float(), bin_m, sample_weights=sw_tr_t[idx_t], pos_weight=2.0)

                if mixed:
                    _, cls_log_u, _, z_u = db_model.forward_with_bottleneck(x_b, mel_b)
                    cls_eff = cls_log_u.float()
                    z_grl = z_u.float()
                else:
                    cls_eff = cls_log.float()
                    z_grl = z.float()

                l_cls = coarse_aware_ce_loss(
                    cls_eff, y_cls_tr_t[idx_t], y_mode_tr_t[idx_t], class_weights=cls_w, sample_weights=sw_tr_t[idx_t], focal_gamma=1.0
                )
                ce_en = F.cross_entropy(db_adv_en(z_grl, lam), y_sent_tr_t[idx_t].clamp(max=11), reduction="none")
                l_adv_en = (ce_en * m_crema_tr_t[idx_t]).sum() / m_crema_tr_t[idx_t].sum().clamp(min=1.0)
                ce_hi = F.cross_entropy(db_adv_hi(z_grl, lam), y_sent_tr_t[idx_t].clamp(max=14), reduction="none")
                l_adv_hi = (ce_hi * m_iitkgp_tr_t[idx_t]).sum() / m_iitkgp_tr_t[idx_t].sum().clamp(min=1.0)
                loss = 1.05 * l_av + 1.15 * l_cls + 1.2 * l_bin + 0.25 * (l_adv_en + l_adv_hi)
                if teacher_out is not None:
                    t_cls_all, t_av_all, t_bin_all = teacher_out
                    b_idx = m_idx_tr_t[idx_t]
                    kd_t = 2.0
                    l_kd_cls = F.kl_div(
                        F.log_softmax(cls_eff / kd_t, dim=-1),
                        F.softmax(t_cls_all[b_idx] / kd_t, dim=-1),
                        reduction="batchmean",
                    ) * (kd_t * kd_t)
                    loss = loss + 0.55 * l_kd_cls
                    if not mixed:
                        l_kd_av = F.smooth_l1_loss(av_p.float(), t_av_all[b_idx])
                        l_kd_bin = F.binary_cross_entropy_with_logits(
                            bin_log.float().reshape(-1), torch.sigmoid(t_bin_all[b_idx]).reshape(-1)
                        )
                        loss = loss + 0.35 * l_kd_av + 0.20 * l_kd_bin

            opt_db.zero_grad()
            if scaler_db.is_enabled():
                scaler_db.scale(loss).backward()
                scaler_db.unscale_(opt_db)
                torch.nn.utils.clip_grad_norm_(db_model.parameters(), 1.0)
                scaler_db.step(opt_db)
                scaler_db.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(db_model.parameters(), 1.0)
                opt_db.step()
            db_ema.update(db_model)
        sched_db.step()

        cur_st = copy.deepcopy(db_model.state_dict())
        db_model.load_state_dict(db_ema.shadow)
        db_model.eval()
        va_av_l, va_log_l, va_bin_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(M_va_np), 128):
                mb = torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)).to(device)
                av_v, log_v, bin_v, _ = db_model.forward_with_bottleneck(X_va_t[i : i + 128], mb)
                va_av_l.append(av_v.cpu()); va_log_l.append(log_v.cpu()); va_bin_l.append(bin_v.cpu())
        sc_db = _val_composite_score(
            torch.cat(va_av_l, dim=0).numpy(),
            torch.cat(va_log_l, dim=0).numpy(),
            torch.cat(va_bin_l, dim=0).numpy().reshape(-1),
        )
        if sc_db > best_ds:
            best_ds = sc_db
            best_dst = {k: v.detach().cpu().clone() for k, v in db_ema.shadow.items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  [Dual-Branch v3] epoch {ep + 1}/{db_epochs} val_score={sc_db:.4f} best={best_ds:.4f} ({time.perf_counter() - t_db0:.1f}s)", flush=True)
        db_model.load_state_dict(cur_st)

    db_model.load_state_dict(best_dst)
    db_model.eval().cpu()

    va_log_cpu, va_bin_cpu = [], []
    with torch.no_grad():
        for i in range(0, len(M_va_np), 128):
            _, lv, bv, _ = db_model.forward_with_bottleneck(
                torch.from_numpy(X_93[va][i : i + 128]),
                torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)),
            )
            va_log_cpu.append(lv); va_bin_cpu.append(bv)
    db_cal = calibrate_multitask_heads(
        db_model,
        torch.cat(va_log_cpu, dim=0),
        torch.from_numpy(y_cls[va]),
        torch.from_numpy(va_en_rel),
        torch.cat(va_bin_cpu, dim=0),
        torch.from_numpy(y_bin_dis[va]),
    )
    assert db_cal["post_bin_distress_brier"] <= db_cal["pre_bin_distress_brier"] + 1e-4, (
        f"Calibration regression: {db_cal['post_bin_distress_brier']} > {db_cal['pre_bin_distress_brier']}"
    )
    db_onnx = export_dual_branch_onnx(db_model, models_dir / "dual_branch_fp32.onnx")

    te_av_l, te_p_l, te_pb_l = [], [], []
    with torch.no_grad():
        for i in range(0, len(M_te_en_np), 128):
            a_o, p_o, pb_o = db_model(
                torch.from_numpy(X_93[en_te][i : i + 128]),
                torch.from_numpy(M_te_en_np[i : i + 128].astype(np.float32)),
            )
            te_av_l.append(a_o); te_p_l.append(p_o); te_pb_l.append(pb_o)
    db_av = torch.cat(te_av_l, dim=0).numpy()
    db_cls = torch.cat(te_p_l, dim=0).numpy().argmax(-1)
    db_pb = torch.cat(te_pb_l, dim=0).numpy().reshape(-1)
    db_uar, db_per = unweighted_average_recall(y_cls[en_te], db_cls, 5)
    db_ca = concordance_correlation_coefficient(y_av[en_te, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[en_te, 1], db_av[:, 1])
    db_gt_bin = (y_cls[en_te] == 4).astype(np.int64)
    db_pr_auc = float(average_precision_score(db_gt_bin, db_pb))
    db_auroc = float(roc_auc_score(db_gt_bin, db_pb))
    _, db_lo, db_hi = speaker_bootstrap_ci(y_cls[en_te], db_cls, spks[en_te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    # IITKGP-SEHSC leak-free 4-class + binary distress test metrics
    hi_log_l, hi_bin_l = [], []
    with torch.no_grad():
        for i in range(0, len(M_te_hi_np), 128):
            _, hl, hb, _ = db_model.forward_with_bottleneck(
                torch.from_numpy(X_93[hi_te][i : i + 128]),
                torch.from_numpy(M_te_hi_np[i : i + 128].astype(np.float32)),
            )
            hi_log_l.append(hl); hi_bin_l.append(hb)
    db_hi_uar4 = _hi_4class_uar(torch.cat(hi_log_l, dim=0).numpy(), y_cls[hi_te])
    hi_valid_b = (y_bin_dis[hi_te] == 0.0) | (y_bin_dis[hi_te] >= 0.65)
    hi_gt_b = (y_bin_dis[hi_te][hi_valid_b] >= 0.5).astype(np.int64)
    hi_p_b = torch.sigmoid(torch.cat(hi_bin_l, dim=0)[hi_valid_b] / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    db_hi_auroc = float(roc_auc_score(hi_gt_b, hi_p_b))
    db_hi_prauc = float(average_precision_score(hi_gt_b, hi_p_b))

    db_json_path = eval_dir / "dual_branch_results.json"
    old_lat = json.loads(db_json_path.read_text(encoding="utf-8")).get("latency_cpu_ms", {}) if db_json_path.exists() else {}
    db_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(en_te.sum() + hi_te.sum()),
        "n_test_en": int(en_te.sum()), "n_test_hi": int(hi_te.sum()),
        "temperature": db_cal["temperature"], "calibration": db_cal, "onnx_path": db_onnx.relative_to(root).as_posix(),
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4), "valence_ccc": round(db_cv, 4), "uar_5class": round(db_uar, 4),
            "uar_speaker_ci95": [round(db_lo, 4), round(db_hi, 4)],
            "binary_distress_pr_auc": round(db_pr_auc, 4),
            "binary_distress_auroc": round(db_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in db_per.items()},
            "distressed_recall_cls4": round(db_per.get(4, 0.0), 4),
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(db_hi_uar4, 4),
            "binary_distress_auroc": round(db_hi_auroc, 4),
            "binary_distress_pr_auc": round(db_hi_prauc, 4),
        },
        "latency_cpu_ms": old_lat,
    }
    (eval_dir / "dual_branch_results.json").write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("DUAL-BRANCH v3:", json.dumps(db_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
