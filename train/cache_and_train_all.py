"""Fast Multi-Core Multi-Condition Feature Cache + EQlizer v3.3 Training & GBDT ONNX Ensemble.

Structural v3.3 Upgrades:
- `schema_v=6`: peak-only headroom sanitization (no comp_exp=0.75 loudness squashing) + train-time
  loudness (±6 dB) and 1st-order spectral-tilt jitter for close-mic vs far-mic invariance.
- Dedicated 6-class raw Hindi auxiliary head (`HindiEmotionAuxHead`, train-time only) + within-speaker
  Hindi `sad > neutral` margin ranking loss on the shared bottleneck `z`, replacing overlapping
  `coarse_aware_ce_loss` so 5-class `resigned`/`stressed` never collapse into `distressed`.
- Mixup disabled on BN-containing `DualBranchAcousticNet` + clean `update_bn_stats()` pass after EMA
  loading to prevent BatchNorm2d running-stat corruption.
- Aligned cold-start + speaker-trajectory normaliser evaluation on val/test.
- Native <1 ms CPU `HistGradientBoostingClassifier` -> `ai.onnx.ml.TreeEnsembleRegressor` ONNX
  ensemble (`egemaps_gbdt_5cls.onnx` + `egemaps_gbdt_bin.onnx`) blended with Dual-Branch via
  strictly val-tuned weights (`models/ensemble_config.json`).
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
from sklearn.ensemble import HistGradientBoostingClassifier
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
from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
from train.run_tier0_pipeline import _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    HindiEmotionAuxHead,
    MaskedSentenceAdversary,
    Tier0EGemapsMLP,
    balanced_masked_ce_loss,
    binary_distress_loss,
    calibrate_multitask_heads,
    ccc_loss,
    export_dual_branch_onnx,
    export_tier0_onnx,
    fit_platt_1d,
    ganin_lambda,
    speaker_paired_margin_loss,
    spec_augment_logmel,
    update_bn_stats,
)

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None
_WORKER_AMR: bool = False

HI_RAW_EMO_TO_ID: dict[str, int] = {
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "disgust": 3,
    "fearful": 4,
    "sad": 5,
}


def _init_worker(use_amr: bool) -> None:
    global _WORKER_EXT, _WORKER_AMR
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    _WORKER_AMR = use_amr


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = sig.lfilter(b, a, white).astype(np.float32)
    sd = float(np.std(pink))
    return (pink / max(sd, 1e-6)).astype(np.float32)


def _apply_spectral_tilt(x: np.ndarray, alpha: float) -> np.ndarray:
    """Mild 1st-order pre/de-emphasis tilt simulating close-mic vs far-mic telephony response."""
    if abs(alpha) < 1e-3 or len(x) < 4:
        return x
    y = sig.lfilter([1.0, -alpha], [1.0], x).astype(np.float32)
    # Match RMS so tilt only perturbs spectral slope, not loudness
    r_in = float(np.sqrt(np.mean(x * x) + 1e-12))
    r_out = float(np.sqrt(np.mean(y * y) + 1e-12))
    return np.clip(y * (r_in / max(r_out, 1e-6)), -0.98, 0.98).astype(np.float32)


def _degrade_train_view_8k(
    x_8k: np.ndarray,
    view_idx: int,
    rng: np.random.Generator,
    use_amr: bool,
) -> tuple[np.ndarray, bool]:
    """Disjoint train-only telephony views with natural loudness & mic-tilt augmentation."""
    x = sanitize_headroom_8k(x_8k)
    # Mild spectral-tilt jitter simulating close smartphone mic vs far room mic
    tilt = float(rng.uniform(-0.22, 0.22))
    x = _apply_spectral_tilt(x, tilt)
    bp = apply_telephony_bandpass_8k(x)
    partial_crop = False

    if view_idx == 0:
        gain = float(10.0 ** (rng.uniform(-4.5, 4.5) / 20.0))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        cod = g711_ulaw_codec(scaled) if rng.random() < 0.50 else scaled
        snr_db = float(rng.uniform(26.0, 40.0))
        noise = rng.normal(0.0, 1.0, size=len(cod)).astype(np.float32)
    elif view_idx == 1:
        gain = float(10.0 ** (rng.uniform(-6.0, 5.0) / 20.0))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        if use_amr and rng.random() < 0.08:
            cod = apply_amrnb_codec_8k(scaled, bitrate="12.2k")
        else:
            cod = g711_ulaw_codec(scaled)
        snr_db = float(rng.uniform(12.0, 22.0))
        noise = _pink_noise(len(cod), rng) if rng.random() < 0.50 else rng.normal(0.0, 1.0, size=len(cod)).astype(np.float32)
    else:
        gain = float(10.0 ** (rng.uniform(-6.0, 5.0) / 20.0))
        cod = g711_ulaw_codec(np.clip(bp * gain, -0.98, 0.98))
        snr_db = float(rng.uniform(6.0, 13.0))
        noise = apply_telephony_bandpass_8k(_pink_noise(len(cod), rng))
        partial_crop = bool(rng.random() < 0.30)

    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    out = np.clip(cod + noise * (target_n_rms / max(n_rms, 1e-6)), -1.0, 1.0).astype(np.float32)
    return out, partial_crop


def _degrade_eval_view_8k(x_8k: np.ndarray, row_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Balanced 50% clean PSTN (28-36 dB) + 50% noisy (8-16 dB) G.711 A-law for val/test."""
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
                crop_n = int(rng.integers(int(1.3 * SR_8K), int(2.2 * SR_8K)))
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
        if len(d["X_raw"]) == len(rows) and int(d.get("schema_v", 0)) == 6:
            print(f"Loaded cached v6 features ({len(rows)} rows) from {cache_path}")
            return rows, d["X_raw"].astype(np.float32), d["M_all"].astype(np.float16), d["manifest_indices"].astype(np.int32)

    use_amr = has_amrnb_encoder()
    print(f"Extracting {len(rows)} multi-condition v6 rows (EN {n_en_views}x, HI {n_hi_views}x, amr12.2k={use_amr}) across {n_workers} workers...")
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
        schema_v=np.array(6, dtype=np.int32),
    )
    print(f"Saved v6 feature cache to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return rows, X_raw, M_all, manifest_indices


def _update_ema(ema_state: dict[str, torch.Tensor], model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach())


def _apply_eg_channel_dropout(x_b: torch.Tensor, p_mic: float = 0.15) -> torch.Tensor:
    """Randomly attenuate mic-sensitive channels (HNR=34, Loudness=10,89) to prevent corpus shortcuts."""
    out = x_b + 0.03 * torch.randn_like(x_b)
    if p_mic > 0.0:
        mask = (torch.rand(len(x_b), 3, device=x_b.device) > p_mic).float()
        out = out.clone()
        out[:, 10] = out[:, 10] * mask[:, 0]
        out[:, 34] = out[:, 34] * mask[:, 1]
        out[:, 89] = out[:, 89] * mask[:, 2]
    return out


def _fit_temperature_5cls(logits_np: np.ndarray, targets_np: np.ndarray, t_min: float = 1.0) -> float:
    """Fit scalar temperature T >= t_min on 5-class logits using L-BFGS."""
    l_t = torch.from_numpy(logits_np.astype(np.float32))
    y_t = torch.from_numpy(targets_np.astype(np.int64))
    raw_t = torch.nn.Parameter(torch.tensor([-1.5], dtype=torch.float32))
    opt = torch.optim.LBFGS([raw_t], lr=0.25, max_iter=60, line_search_fn="strong_wolfe")

    def _cl():
        opt.zero_grad()
        temp = t_min + (5.0 - t_min) * torch.sigmoid(raw_t)
        loss = torch.nn.functional.cross_entropy(l_t / temp, y_t) + 1e-3 * ((temp - 1.0) ** 2).squeeze()
        loss.backward()
        return loss

    opt.step(_cl)
    with torch.no_grad():
        return float((t_min + (5.0 - t_min) * torch.sigmoid(raw_t)).item())


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows, X_raw, M_all_f16, _ = extract_or_load_cache(manifest, cache_file, n_workers=6)

    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    genders = np.array([str(r.get("gender", "unknown")).lower() for r in rows])
    ages = np.array([str(r.get("age_band", "unknown")) for r in rows])
    raw_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_sent = np.array([max(int(r["sentence_id"]), 0) for r in rows], dtype=np.int64)
    is_fixed = np.array([int(r["is_fixed_sentence"]) for r in rows])

    # Unambiguous 0/1 binary distress targets (-1.0 masks ambiguous IITKGP fearful)
    y_bin_clean = np.zeros(len(rows), dtype=np.float32)
    for i in range(len(rows)):
        if corpora[i] == "IITKGP-SEHSC":
            if raw_emos[i] == "sad":
                y_bin_clean[i] = 1.0
            elif raw_emos[i] == "fearful":
                y_bin_clean[i] = -1.0
            else:
                y_bin_clean[i] = 0.0
        else:
            y_bin_clean[i] = 1.0 if y_cls[i] == 4 else 0.0

    # 6-class raw Hindi emotion target (for train-time HindiEmotionAuxHead)
    y_hi_raw = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in raw_emos], dtype=np.int64)
    uniq_spks = sorted(set(spks.tolist()))
    spk_to_int = {s: i for i, s in enumerate(uniq_spks)}
    spk_int = np.array([spk_to_int[s] for s in spks], dtype=np.int64)

    m_crema = ((corpora == "CREMA-D") & (is_fixed == 1)).astype(np.float32)
    m_iitkgp = ((corpora == "IITKGP-SEHSC") & (is_fixed == 1)).astype(np.float32)

    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"
    en_tr = tr & (corpora != "IITKGP-SEHSC")
    en_va = va & (corpora != "IITKGP-SEHSC")
    en_te = te & (corpora != "IITKGP-SEHSC")
    hi_tr = tr & (corpora == "IITKGP-SEHSC")
    hi_va = va & (corpora == "IITKGP-SEHSC")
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

    # Aligned Normaliser representations:
    # - X_cold: single-clip cold-start (t = 1 s)
    # - X_traj: causal speaker-trajectory (train uses random call resets; val/test deterministic trajectory)
    X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_traj = np.zeros_like(X_cold)
    X_traj[tr] = transform_speaker_corpus(X_raw[tr], spks[tr], priors, simulate_call_resets=True, seed=42)
    X_traj[va] = transform_speaker_corpus(X_raw[va], spks[va], priors, simulate_call_resets=False, seed=42)
    X_traj[te] = transform_speaker_corpus(X_raw[te], spks[te], priors, simulate_call_resets=False, seed=42)

    # --- Baseline #1 (fit on EN fine train rows, eval on EN fine test rows) ---
    ridge_a = Ridge(alpha=20.0).fit(X_traj[en_tr], y_av[en_tr, 0])
    ridge_v = Ridge(alpha=20.0).fit(X_traj[en_tr], y_av[en_tr, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_traj[en_tr], y_cls[en_tr])
    b_a = np.clip(ridge_a.predict(X_traj[en_te]), -1.0, 1.0)
    b_v = np.clip(ridge_v.predict(X_traj[en_te]), -1.0, 1.0)
    b_uar_traj, _ = unweighted_average_recall(y_cls[en_te], logreg.predict(X_traj[en_te]), 5)
    b_uar_cold, _ = unweighted_average_recall(y_cls[en_te], logreg.predict(X_cold[en_te]), 5)
    b_uar = max(b_uar_traj, b_uar_cold)
    b_ccc_a = concordance_correlation_coefficient(y_av[en_te, 0], b_a)
    b_ccc_v = concordance_correlation_coefficient(y_av[en_te, 1], b_v)
    print(f"Baseline #1 (LogReg EN test): traj UAR={b_uar_traj:.4f}, cold UAR={b_uar_cold:.4f}, A_CCC={b_ccc_a:.4f}, V_CCC={b_ccc_v:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Clean balanced class weights strictly from EN fine_5class (no resigned starvation!)
    counts = np.bincount(y_cls[en_tr], minlength=5).astype(np.float32)
    w_np = np.clip((counts.sum() / np.maximum(counts, 1.0)) ** 0.65, 0.50, 2.80)
    w_np = w_np / float(np.mean(w_np))
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    # Group-DRO balancing across (gender, age_band) + mild HI representation weight
    sw_tr_np = np.ones(int(tr.sum()), dtype=np.float32)
    tr_g, tr_age, tr_c, tr_emo = genders[tr], ages[tr], corpora[tr], raw_emos[tr]
    subgroups = [f"{g}_{a}" for g, a in zip(tr_g, tr_age)]
    uniq_sg, sg_cnts = np.unique(subgroups, return_counts=True)
    sg_map = dict(zip(uniq_sg, sg_cnts))
    mean_sg = float(np.mean(sg_cnts))
    for idx_s, sg in enumerate(subgroups):
        sw_tr_np[idx_s] = float(np.clip(np.sqrt(mean_sg / max(sg_map[sg], 1)), 0.75, 1.75))

    # 5-class head supervision mask: 100% EN fine_5class + lightweight 0.25x anchor ONLY on
    # unambiguous IITKGP neutral (calm) & angry/disgust (angry) — ZERO happy/sad/fear pollution!
    is_en_tr_local = tr_c != "IITKGP-SEHSC"
    is_hi_anchor_local = (tr_c == "IITKGP-SEHSC") & np.isin(tr_emo, ["neutral", "angry", "disgust"])
    cls5_mask_tr_np = (is_en_tr_local | is_hi_anchor_local).astype(np.float32)
    cls5_sw_tr_np = sw_tr_np * np.where(is_hi_anchor_local, 0.25, 1.0).astype(np.float32)
    hi_aux_mask_tr_np = (tr_c == "IITKGP-SEHSC").astype(np.float32)
    hi_sad_tr_np = ((tr_c == "IITKGP-SEHSC") & (tr_emo == "sad")).astype(np.float32)
    hi_neu_tr_np = ((tr_c == "IITKGP-SEHSC") & (tr_emo == "neutral")).astype(np.float32)

    X_tr_t = torch.from_numpy(X_traj[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_bin_tr_t = torch.from_numpy(y_bin_clean[tr]).to(device)
    y_hi_tr_t = torch.from_numpy(y_hi_raw[tr]).to(device)
    spk_tr_t = torch.from_numpy(spk_int[tr]).to(device)
    y_sent_tr_t = torch.from_numpy(y_sent[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    m_iitkgp_tr_t = torch.from_numpy(m_iitkgp[tr]).to(device)
    sw_tr_t = torch.from_numpy(sw_tr_np).to(device)
    cls5_m_tr_t = torch.from_numpy(cls5_mask_tr_np).to(device)
    cls5_sw_tr_t = torch.from_numpy(cls5_sw_tr_np).to(device)
    hi_aux_m_tr_t = torch.from_numpy(hi_aux_mask_tr_np).to(device)
    hi_sad_m_tr_t = torch.from_numpy(hi_sad_tr_np).to(device)
    hi_neu_m_tr_t = torch.from_numpy(hi_neu_tr_np).to(device)

    X_va_cold_t = torch.from_numpy(X_cold[va]).to(device)
    X_va_traj_t = torch.from_numpy(X_traj[va]).to(device)

    va_en_rel = corpora[va] != "IITKGP-SEHSC"
    va_hi_rel = corpora[va] == "IITKGP-SEHSC"
    va_hi_ns = va_hi_rel & np.isin(raw_emos[va], ["neutral", "sad"])
    va_hi_ns_y = (raw_emos[va][va_hi_ns] == "sad").astype(np.int64)
    va_bin_valid = y_bin_clean[va] >= 0.0
    va_bin_gt = (y_bin_clean[va][va_bin_valid] >= 0.5).astype(np.int64)
    va_m_dis = va_en_rel & (y_cls[va] == 4) & (genders[va] == "male")
    va_f_dis = va_en_rel & (y_cls[va] == 4) & (genders[va] == "female")

    def _hi_4class_uar(probs_np: np.ndarray, y_gt: np.ndarray) -> float:
        p4 = np.stack([probs_np[:, 0], probs_np[:, 2], probs_np[:, 1], probs_np[:, 3] + probs_np[:, 4]], axis=-1)
        pred4 = p4.argmax(-1)
        gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
        gt4 = np.array([gt_map.get(int(c), 0) for c in y_gt], dtype=np.int64)
        return unweighted_average_recall(gt4, pred4, 4)[0]

    def _eval_val_score(av_np: np.ndarray, cls_log_np: np.ndarray, bin_log_np: np.ndarray) -> float:
        ex = np.exp(cls_log_np - cls_log_np.max(axis=-1, keepdims=True))
        p_np = ex / np.sum(ex, axis=-1, keepdims=True)
        vu_en, per_en = unweighted_average_recall(y_cls[va][va_en_rel], p_np[va_en_rel].argmax(-1), 5)
        vc_en = 0.5 * (
            concordance_correlation_coefficient(y_av[va][va_en_rel, 0], av_np[va_en_rel, 0])
            + concordance_correlation_coefficient(y_av[va][va_en_rel, 1], av_np[va_en_rel, 1])
        )
        p_bin_v = 1.0 / (1.0 + np.exp(-np.clip(bin_log_np, -20.0, 20.0)))
        pr_auc = float(average_precision_score(va_bin_gt, p_bin_v[va_bin_valid])) if len(np.unique(va_bin_gt)) > 1 else 0.0
        ns_auc = float(roc_auc_score(va_hi_ns_y, p_bin_v[va_hi_ns])) if len(np.unique(va_hi_ns_y)) > 1 else 0.5
        # Penalize neutral->distressed false alarm rate on IITKGP val
        va_hi_neu = va_hi_rel & (raw_emos[va] == "neutral")
        neu_dis_rate = float(np.mean(p_np[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        # Reward non-collapsed resigned recall + worst gender distress recall
        res_rec = float(per_en.get(3, 0.0))
        grp_recs = [float(np.mean(p_bin_v[m] >= 0.35)) for m in (va_m_dis, va_f_dis) if np.any(m)]
        worst_grp = min(grp_recs) if grp_recs else 0.0
        return vu_en + 0.45 * vc_en + 0.65 * pr_auc + 0.45 * ns_auc + 0.25 * res_rec + 0.20 * worst_grp - 0.30 * neu_dis_rate

    # =========================================================================
    # 1. Train Tier-0 v3 (eGeMAPS 93-d Residual GLU MLP + 6-cls HI Aux + GRL)
    # =========================================================================
    print(f"Training Tier-0 v3 on {int(tr.sum())} rows ({device})...")
    torch.manual_seed(42)
    t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
    t0_hi_aux = HindiEmotionAuxHead(bottleneck_dim=128, n_classes=6).to(device)
    t0_adv_en = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
    t0_adv_hi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
    opt_t0 = torch.optim.AdamW(
        list(t0_model.parameters()) + list(t0_hi_aux.parameters()) + list(t0_adv_en.parameters()) + list(t0_adv_hi.parameters()),
        lr=1.2e-3,
        weight_decay=1.5e-2,
    )
    sched_t0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t0, T_max=50)
    t0_ema = {k: v.detach().clone() for k, v in t0_model.state_dict().items()}

    best_s, best_st = -999.0, None
    for ep in range(50):
        t0_model.train(); t0_hi_aux.train(); t0_adv_en.train(); t0_adv_hi.train()
        lam = ganin_lambda(ep / 49.0, max_lam=0.35)
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), 128):
            idx = perm[i : i + 128]
            if len(idx) < 4:
                continue
            x_b = _apply_eg_channel_dropout(X_tr_t[idx], p_mic=0.15)
            av_p, cls_log, bin_log, z = t0_model.forward_with_bottleneck(x_b)
            en_m = m_iitkgp_tr_t[idx] == 0.0
            l_av = ccc_loss(av_p[en_m], y_av_tr_t[idx][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr_t[idx])
            l_cls = balanced_masked_ce_loss(cls_log, y_cls_tr_t[idx], cls5_m_tr_t[idx], class_weights=cls_w, sample_weights=cls5_sw_tr_t[idx])
            l_hi = balanced_masked_ce_loss(t0_hi_aux(z), y_hi_tr_t[idx], hi_aux_m_tr_t[idx], label_smoothing=0.05)
            l_bin = binary_distress_loss(bin_log, y_bin_tr_t[idx], sample_weights=sw_tr_t[idx], pos_weight=2.2)
            l_rank = speaker_paired_margin_loss(bin_log, spk_tr_t[idx], hi_sad_m_tr_t[idx], hi_neu_m_tr_t[idx], margin=0.85)
            ce_en = torch.nn.functional.cross_entropy(t0_adv_en(z, lam), y_sent_tr_t[idx].clamp(max=11), reduction="none")
            l_adv_en = (ce_en * m_crema_tr_t[idx]).sum() / m_crema_tr_t[idx].sum().clamp(min=1.0)
            ce_hi = torch.nn.functional.cross_entropy(t0_adv_hi(z, lam), y_sent_tr_t[idx].clamp(max=14), reduction="none")
            l_adv_hi = (ce_hi * m_iitkgp_tr_t[idx]).sum() / m_iitkgp_tr_t[idx].sum().clamp(min=1.0)
            loss = l_av + 1.15 * l_cls + 0.55 * l_hi + 1.20 * l_bin + 0.50 * l_rank + 0.20 * (l_adv_en + l_adv_hi)
            opt_t0.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(t0_model.parameters(), 1.0)
            opt_t0.step()
            _update_ema(t0_ema, t0_model)
        sched_t0.step()

        cur_st = copy.deepcopy(t0_model.state_dict())
        t0_model.load_state_dict(t0_ema); t0_model.eval()
        with torch.no_grad():
            av_c, log_c, bin_c, _ = t0_model.forward_with_bottleneck(X_va_cold_t)
            av_t, log_t, bin_t, _ = t0_model.forward_with_bottleneck(X_va_traj_t)
        sc = 0.5 * (
            _eval_val_score(av_c.cpu().numpy(), log_c.cpu().numpy(), bin_c.cpu().numpy().reshape(-1))
            + _eval_val_score(av_t.cpu().numpy(), log_t.cpu().numpy(), bin_t.cpu().numpy().reshape(-1))
        )
        if sc > best_s:
            best_s = sc
            best_st = {k: v.detach().cpu().clone() for k, v in t0_ema.items()}
        t0_model.load_state_dict(cur_st)

    t0_model.load_state_dict(best_st)
    t0_model.eval().cpu()
    with torch.no_grad():
        _, lv0, bv0, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_traj[va]))
    t0_cal = calibrate_multitask_heads(
        t0_model, lv0, torch.from_numpy(y_cls[va]), torch.from_numpy(va_en_rel), bv0, torch.from_numpy(y_bin_clean[va])
    )
    t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

    with torch.no_grad():
        av_te0, p_te0, pb_te0 = t0_model(torch.from_numpy(X_traj[en_te]))
        _, p_te0_c, _ = t0_model(torch.from_numpy(X_cold[en_te]))
        _, hi_p_te0, hi_pb_te0 = t0_model(torch.from_numpy(X_cold[hi_te]))
    t0_cls = p_te0.numpy().argmax(-1)
    t0_uar, t0_per = unweighted_average_recall(y_cls[en_te], t0_cls, 5)
    t0_uar_cold, _ = unweighted_average_recall(y_cls[en_te], p_te0_c.numpy().argmax(-1), 5)
    t0_ca = concordance_correlation_coefficient(y_av[en_te, 0], av_te0[:, 0].numpy())
    t0_cv = concordance_correlation_coefficient(y_av[en_te, 1], av_te0[:, 1].numpy())
    t0_pb_np = pb_te0.numpy().reshape(-1)
    t0_gt_bin = (y_cls[en_te] == 4).astype(np.int64)
    t0_pr_auc = float(average_precision_score(t0_gt_bin, t0_pb_np))
    t0_auroc = float(roc_auc_score(t0_gt_bin, t0_pb_np))
    _, t0_lo, t0_hi = speaker_bootstrap_ci(y_cls[en_te], t0_cls, spks[en_te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    hi_valid_te = y_bin_clean[hi_te] >= 0.0
    hi_gt_te = (y_bin_clean[hi_te][hi_valid_te] >= 0.5).astype(np.int64)
    t0_hi_uar4 = _hi_4class_uar(hi_p_te0.numpy(), y_cls[hi_te])
    t0_hi_pb = hi_pb_te0.numpy().reshape(-1)
    t0_hi_auroc = float(roc_auc_score(hi_gt_te, t0_hi_pb[hi_valid_te]))
    t0_hi_prauc = float(average_precision_score(hi_gt_te, t0_hi_pb[hi_valid_te]))

    t0_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "n_test": int(en_te.sum() + hi_te.sum()), "n_test_en": int(en_te.sum()), "n_test_hi": int(hi_te.sum()),
        "temperature": t0_cal["temperature"], "calibration": t0_cal, "onnx_path": t0_onnx.relative_to(root).as_posix(),
        "baseline_egemaps_ridge": {"arousal_ccc": round(b_ccc_a, 4), "valence_ccc": round(b_ccc_v, 4), "uar_5class": round(b_uar, 4)},
        "tier0_egemaps_mlp_grl": {
            "arousal_ccc": round(t0_ca, 4), "valence_ccc": round(t0_cv, 4),
            "uar_5class": round(t0_uar, 4), "uar_5class_cold": round(t0_uar_cold, 4),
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
    print("TIER-0 v3:", json.dumps(t0_res["tier0_egemaps_mlp_grl"], indent=2))

    # =========================================================================
    # 2. Train Dual-Branch v3 (No BN-corrupting Mixup + 6-cls HI Aux + update_bn)
    # =========================================================================
    print(f"Training Dual-Branch v3 on {int(tr.sum())} rows ({device})...")
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(egemaps_dim=93, in_mel_channels=3, bottleneck_dim=160, n_classes=5).to(device)
    db_hi_aux = HindiEmotionAuxHead(bottleneck_dim=160, n_classes=6).to(device)
    db_adv_en = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    db_adv_hi = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=15).to(device)
    opt_db = torch.optim.AdamW(
        list(db_model.parameters()) + list(db_hi_aux.parameters()) + list(db_adv_en.parameters()) + list(db_adv_hi.parameters()),
        lr=1.1e-3,
        weight_decay=2.0e-2,
    )
    sched_db = torch.optim.lr_scheduler.CosineAnnealingLR(opt_db, T_max=36)
    scaler_db = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    db_ema = {k: v.detach().clone() for k, v in db_model.state_dict().items()}

    M_tr_np = M_all_f16[tr]
    M_va_np = M_all_f16[va]
    M_te_en_np = M_all_f16[en_te]
    M_te_hi_np = M_all_f16[hi_te]

    best_ds, best_dst = -999.0, None
    t_db0 = time.perf_counter()
    for ep in range(36):
        db_model.train(); db_hi_aux.train(); db_adv_en.train(); db_adv_hi.train()
        lam = ganin_lambda(ep / 35.0, max_lam=0.35)
        perm = np.random.default_rng(42 + ep).permutation(len(M_tr_np))
        for i in range(0, len(M_tr_np), 64):
            idx_np = perm[i : i + 64]
            if len(idx_np) < 4:
                continue
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_b = spec_augment_logmel(torch.from_numpy(M_tr_np[idx_np].astype(np.float32)).to(device))
            x_b = _apply_eg_channel_dropout(X_tr_t[idx_t], p_mic=0.15)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                av_p, cls_log, bin_log, z = db_model.forward_with_bottleneck(x_b, mel_b)
                en_m = m_iitkgp_tr_t[idx_t] == 0.0
                l_av = ccc_loss(av_p[en_m], y_av_tr_t[idx_t][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr_t[idx_t])
                l_cls = balanced_masked_ce_loss(cls_log, y_cls_tr_t[idx_t], cls5_m_tr_t[idx_t], class_weights=cls_w, sample_weights=cls5_sw_tr_t[idx_t])
                l_hi = balanced_masked_ce_loss(db_hi_aux(z), y_hi_tr_t[idx_t], hi_aux_m_tr_t[idx_t], label_smoothing=0.05)
                l_bin = binary_distress_loss(bin_log, y_bin_tr_t[idx_t], sample_weights=sw_tr_t[idx_t], pos_weight=2.2)
                l_rank = speaker_paired_margin_loss(bin_log, spk_tr_t[idx_t], hi_sad_m_tr_t[idx_t], hi_neu_m_tr_t[idx_t], margin=0.85)
                ce_en = torch.nn.functional.cross_entropy(db_adv_en(z, lam), y_sent_tr_t[idx_t].clamp(max=11), reduction="none")
                l_adv_en = (ce_en * m_crema_tr_t[idx_t]).sum() / m_crema_tr_t[idx_t].sum().clamp(min=1.0)
                ce_hi = torch.nn.functional.cross_entropy(db_adv_hi(z, lam), y_sent_tr_t[idx_t].clamp(max=14), reduction="none")
                l_adv_hi = (ce_hi * m_iitkgp_tr_t[idx_t]).sum() / m_iitkgp_tr_t[idx_t].sum().clamp(min=1.0)
                loss = l_av + 1.15 * l_cls + 0.55 * l_hi + 1.20 * l_bin + 0.50 * l_rank + 0.20 * (l_adv_en + l_adv_hi)

            opt_db.zero_grad()
            scaler_db.scale(loss).backward()
            scaler_db.unscale_(opt_db)
            torch.nn.utils.clip_grad_norm_(db_model.parameters(), 1.0)
            scaler_db.step(opt_db)
            scaler_db.update()
            _update_ema(db_ema, db_model)
        sched_db.step()

        cur_st = copy.deepcopy(db_model.state_dict())
        db_model.load_state_dict(db_ema)
        db_model.eval()
        va_av_c, va_log_c, va_bin_c = [], [], []
        va_av_t, va_log_t, va_bin_t = [], [], []
        with torch.no_grad():
            for i in range(0, len(M_va_np), 128):
                mb = torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)).to(device)
                av_c, lg_c, bn_c, _ = db_model.forward_with_bottleneck(X_va_cold_t[i : i + 128], mb)
                av_t, lg_t, bn_t, _ = db_model.forward_with_bottleneck(X_va_traj_t[i : i + 128], mb)
                va_av_c.append(av_c.cpu()); va_log_c.append(lg_c.cpu()); va_bin_c.append(bn_c.cpu())
                va_av_t.append(av_t.cpu()); va_log_t.append(lg_t.cpu()); va_bin_t.append(bn_t.cpu())
        sc_db = 0.5 * (
            _eval_val_score(torch.cat(va_av_c).numpy(), torch.cat(va_log_c).numpy(), torch.cat(va_bin_c).numpy().reshape(-1))
            + _eval_val_score(torch.cat(va_av_t).numpy(), torch.cat(va_log_t).numpy(), torch.cat(va_bin_t).numpy().reshape(-1))
        )
        if sc_db > best_ds:
            best_ds = sc_db
            best_dst = {k: v.detach().cpu().clone() for k, v in db_ema.items()}
        if (ep + 1) % 6 == 0 or ep == 0:
            print(f"  [Dual-Branch v3] epoch {ep + 1}/36 val_score={sc_db:.4f} best={best_ds:.4f} ({time.perf_counter() - t_db0:.1f}s)")
        db_model.load_state_dict(cur_st)

    db_model.load_state_dict(best_dst)
    # Recompute clean BatchNorm2d running stats on un-augmented training features for EMA weights
    print("Running clean update_bn_stats() on EMA Dual-Branch v3...")
    update_bn_stats(db_model, X_traj[tr], M_tr_np, device=device, batch_size=128)
    db_model.eval().cpu()

    def _run_db_cpu(X_np: np.ndarray, M_np: np.ndarray):
        av_l, lg_l, bn_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(X_np), 128):
                a_v, l_v, b_v, _ = db_model.forward_with_bottleneck(
                    torch.from_numpy(X_np[i : i + 128]),
                    torch.from_numpy(M_np[i : i + 128].astype(np.float32)),
                )
                av_l.append(a_v); lg_l.append(l_v); bn_l.append(b_v)
        return torch.cat(av_l, dim=0), torch.cat(lg_l, dim=0), torch.cat(bn_l, dim=0)

    _, va_log_cpu, va_bin_cpu = _run_db_cpu(X_traj[va], M_va_np)
    db_cal = calibrate_multitask_heads(
        db_model,
        va_log_cpu,
        torch.from_numpy(y_cls[va]),
        torch.from_numpy(va_en_rel),
        va_bin_cpu,
        torch.from_numpy(y_bin_clean[va]),
    )
    assert db_cal["post_bin_distress_brier"] <= db_cal["pre_bin_distress_brier"] + 1e-4, (
        f"Calibration regression: {db_cal['post_bin_distress_brier']} > {db_cal['pre_bin_distress_brier']}"
    )
    db_onnx = export_dual_branch_onnx(db_model, models_dir / "dual_branch_fp32.onnx")

    # =========================================================================
    # 3. Train & Export <1 ms Tabular GBDT ONNX Models (Mic-Gain-Invariant 5-cls + Val Blend)
    # =========================================================================
    print("Training <1 ms mic-gain-invariant HistGradientBoostingClassifier ONNX ensemble...")
    # Mask absolute mic-level loudness/slope/dBp columns so 5-class GBDT never mistakes close-mic
    # fluent Indian speech (+1.5 to +2.4 sigma louder than CREMA-D) for `angry`, while retaining
    # speaker-bounded loudness (idx 10) and relative loudness dynamic range (idx 11).
    abs_loud_cols = (12, 13, 14, 15, 16, 17, 18, 19, 87, 89)
    X_traj_m = X_traj.copy()
    X_cold_m = X_cold.copy()
    X_traj_m[:, abs_loud_cols] = 0.0
    X_cold_m[:, abs_loud_cols] = 0.0

    # Ablate Pure EN vs HI neutral/angry/disgust anchor strictly on VAL
    hi_anchor_global = tr & (corpora == "IITKGP-SEHSC") & np.isin(raw_emos, ["neutral", "angry", "disgust"])
    cand_gbdt5 = []
    for anchor_w in (0.0, 0.25, 0.35):
        if anchor_w > 0.0:
            m_tr = en_tr | hi_anchor_global
            sw_g = np.where(corpora[m_tr] == "IITKGP-SEHSC", anchor_w, 1.0).astype(np.float64)
            c_cnt = np.bincount(y_cls[en_tr], minlength=5).astype(np.float64)
            cw_map = (c_cnt.sum() / (5.0 * np.maximum(c_cnt, 1.0)))
            sw_g = sw_g * cw_map[y_cls[m_tr]]
        else:
            m_tr = en_tr
            c_cnt = np.bincount(y_cls[en_tr], minlength=5).astype(np.float64)
            sw_g = (c_cnt.sum() / (5.0 * np.maximum(c_cnt, 1.0)))[y_cls[m_tr]]

        clf5 = HistGradientBoostingClassifier(
            max_iter=240,
            max_depth=5,
            learning_rate=0.04,
            l2_regularization=3.0,
            min_samples_leaf=20,
            random_state=42,
        )
        clf5.fit(X_traj_m[m_tr], y_cls[m_tr], sample_weight=sw_g)
        p_va_c = clf5.predict_proba(X_cold_m[va])
        p_va_t = clf5.predict_proba(X_traj_m[va])
        uar_va = 0.5 * (
            unweighted_average_recall(y_cls[va][va_en_rel], p_va_c[va_en_rel].argmax(-1), 5)[0]
            + unweighted_average_recall(y_cls[va][va_en_rel], p_va_t[va_en_rel].argmax(-1), 5)[0]
        )
        va_hi_neu_m = va_hi_rel & (raw_emos[va] == "neutral")
        neu_calm_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
        neu_ang_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 2)) if np.any(va_hi_neu_m) else 0.0
        neu_dis_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
        val_obj = uar_va + 0.20 * neu_calm_va - 0.15 * neu_ang_va - 0.20 * neu_dis_va
        print(f"  [GBDT-5cls anchor_w={anchor_w}] val_EN_UAR={uar_va:.4f} | HI_val_neu->calm={neu_calm_va:.2%}, ang={neu_ang_va:.2%}, dis={neu_dis_va:.2%} | obj={val_obj:.4f}")
        cand_gbdt5.append((val_obj, anchor_w, clf5))

    cand_gbdt5.sort(key=lambda x: -x[0])
    best_anchor_w, hgb5 = cand_gbdt5[0][1], cand_gbdt5[0][2]
    hgb5_va_logits = hgb5.decision_function(X_traj_m[va][va_en_rel])
    hgb5_temp = _fit_temperature_5cls(hgb5_va_logits, y_cls[va][va_en_rel], t_min=0.45)
    gbdt5_onnx = export_hgb_5class_onnx(hgb5, models_dir / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=hgb5_temp)

    # Binary Distress GBDT: compare EN-only vs EN + 0.35x HI (prevents 4-speaker Hindi overfitting!)
    cand_gbdt_bin = []
    for hi_bw in (0.0, 0.35):
        if hi_bw > 0.0:
            bm = tr & (y_bin_clean >= 0.0)
            y_bt = (y_bin_clean[bm] >= 0.5).astype(np.int64)
            sw_b = np.where(corpora[bm] == "IITKGP-SEHSC", hi_bw, 1.0).astype(np.float64)
        else:
            bm = en_tr
            y_bt = (y_cls[bm] == 4).astype(np.int64)
            sw_b = np.ones(int(bm.sum()), dtype=np.float64)
        pos_w_b = float((y_bt == 0).sum()) / max(float((y_bt == 1).sum()), 1.0)
        sw_b = sw_b * np.where(y_bt == 1, min(pos_w_b, 4.0), 1.0)

        clf_b = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.04,
            l2_regularization=4.0,
            min_samples_leaf=25,
            random_state=42,
        )
        clf_b.fit(X_traj[bm], y_bt, sample_weight=sw_b)
        raw_va_b = clf_b.decision_function(X_traj[va])
        td_b, bd_b, _, _ = fit_platt_1d(raw_va_b[va_bin_valid], va_bin_gt)
        p_va_b = 1.0 / (1.0 + np.exp(-np.clip(raw_va_b / td_b + bd_b, -20.0, 20.0)))
        en_pr = float(average_precision_score((y_cls[va][va_en_rel] == 4).astype(int), p_va_b[va_en_rel]))
        ns_auc_b = float(roc_auc_score(va_hi_ns_y, p_va_b[va_hi_ns])) if len(np.unique(va_hi_ns_y)) > 1 else 0.5
        b_obj = en_pr + 0.55 * ns_auc_b
        print(f"  [GBDT-bin hi_w={hi_bw}] val_EN_PRAUC={en_pr:.4f} | HI_val_sad_vs_neu_AUROC={ns_auc_b:.4f} | obj={b_obj:.4f}")
        cand_gbdt_bin.append((b_obj, hi_bw, clf_b, td_b, bd_b))

    cand_gbdt_bin.sort(key=lambda x: -x[0])
    best_hi_bw, hgb_bin, td_gb, bd_gb = cand_gbdt_bin[0][1], cand_gbdt_bin[0][2], cand_gbdt_bin[0][3], cand_gbdt_bin[0][4]
    gbdt_bin_onnx = export_hgb_binary_onnx(hgb_bin, models_dir / "egemaps_gbdt_bin.onnx", n_features=93, temp=td_gb, bias=bd_gb)

    # Tune convex ensemble blend weights (w_gbdt_cls, w_gbdt_bin) strictly on VAL (cold + traj average)
    def _softmax_np(l: np.ndarray, t: float = 1.0) -> np.ndarray:
        z = l / max(t, 0.1)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    _, va_lg_c, va_bn_c = _run_db_cpu(X_cold[va], M_va_np)
    _, va_lg_t, va_bn_t = _run_db_cpu(X_traj[va], M_va_np)
    p_db_va_c = _softmax_np(va_lg_c.numpy(), float(db_model.temperature.item()))
    p_db_va_t = _softmax_np(va_lg_t.numpy(), float(db_model.temperature.item()))
    pb_db_va_c = torch.sigmoid(va_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    pb_db_va_t = torch.sigmoid(va_bn_t / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)

    p_gb_va_c = _softmax_np(hgb5.decision_function(X_cold_m[va]), hgb5_temp)
    p_gb_va_t = _softmax_np(hgb5.decision_function(X_traj_m[va]), hgb5_temp)
    pb_gb_va_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_cold[va]) / td_gb + bd_gb, -20.0, 20.0)))
    pb_gb_va_t = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_traj[va]) / td_gb + bd_gb, -20.0, 20.0)))

    def _poe_cls(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
        lp = (1.0 - w) * np.log(np.clip(a, 1e-6, 1.0)) + w * np.log(np.clip(b, 1e-6, 1.0))
        lp = lp - lp.max(axis=-1, keepdims=True)
        e = np.exp(lp)
        return e / np.sum(e, axis=-1, keepdims=True)

    def _poe_bin(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
        ac = np.clip(a, 1e-6, 1.0 - 1e-6)
        bc = np.clip(b, 1e-6, 1.0 - 1e-6)
        lb = (1.0 - w) * np.log(ac / (1.0 - ac)) + w * np.log(bc / (1.0 - bc))
        return 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))

    best_wc, best_wc_sc = 0.50, -999.0
    va_hi_neu_m = va_hi_rel & (raw_emos[va] == "neutral")
    for wc in (0.25, 0.40, 0.50, 0.55, 0.60, 0.65):
        pc = _poe_cls(p_db_va_c, p_gb_va_c, wc)
        pt = _poe_cls(p_db_va_t, p_gb_va_t, wc)
        u_en = 0.5 * (
            unweighted_average_recall(y_cls[va][va_en_rel], pc[va_en_rel].argmax(-1), 5)[0]
            + unweighted_average_recall(y_cls[va][va_en_rel], pt[va_en_rel].argmax(-1), 5)[0]
        )
        neu_calm = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
        neu_ang = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 2)) if np.any(va_hi_neu_m) else 0.0
        neu_dis = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
        sc = u_en + 0.18 * neu_calm - 0.15 * neu_ang - 0.20 * neu_dis
        if sc > best_wc_sc:
            best_wc_sc = sc
            best_wc = wc

    best_wb, best_wb_sc = 0.50, -999.0
    for wb in (0.0, 0.20, 0.35, 0.50, 0.65, 0.75):
        bc = _poe_bin(pb_db_va_c, pb_gb_va_c, wb)
        bt = _poe_bin(pb_db_va_t, pb_gb_va_t, wb)
        pr_v = 0.5 * (
            float(average_precision_score(va_bin_gt, bc[va_bin_valid]))
            + float(average_precision_score(va_bin_gt, bt[va_bin_valid]))
        )
        ns_v = 0.5 * (
            float(roc_auc_score(va_hi_ns_y, bc[va_hi_ns]))
            + float(roc_auc_score(va_hi_ns_y, bt[va_hi_ns]))
        )
        sc = pr_v + 0.45 * ns_v
        if sc > best_wb_sc:
            best_wb_sc = sc
            best_wb = wb

    ens_cfg = {
        "w_gbdt_cls": round(best_wc, 4),
        "w_gbdt_bin": round(best_wb, 4),
        "gbdt5_hi_anchor_weight": best_anchor_w,
        "gbdt5_temperature": round(hgb5_temp, 4),
        "gbdt_bin_hi_weight": best_hi_bw,
        "gbdt_bin_platt_temp": round(td_gb, 4),
        "gbdt_bin_platt_bias": round(bd_gb, 4),
        "gbdt5_onnx": gbdt5_onnx.relative_to(root).as_posix(),
        "gbdt_bin_onnx": gbdt_bin_onnx.relative_to(root).as_posix(),
        "blend_mode": "log_poe",
        "bin_blend_mode": "log_poe",
        "gbdt5_runtime_temp_scale": 1.0,
        "gbdt5_dropped_abs_loudness_cols": list(abs_loud_cols),
    }
    (models_dir / "ensemble_config.json").write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    print("Ensemble config (val-selected):", json.dumps(ens_cfg, indent=2))

    # =========================================================================
    # 4. Evaluate Standalone Dual-Branch v3 & Promoted Dual-Branch+GBDT Ensemble on TEST
    # =========================================================================
    te_av_t, te_lg_t, te_bn_t = _run_db_cpu(X_traj[en_te], M_te_en_np)
    _, te_lg_c, te_bn_c = _run_db_cpu(X_cold[en_te], M_te_en_np)
    _, hi_lg_c, hi_bn_c = _run_db_cpu(X_cold[hi_te], M_te_hi_np)

    p_db_te_t = _softmax_np(te_lg_t.numpy(), float(db_model.temperature.item()))
    p_db_te_c = _softmax_np(te_lg_c.numpy(), float(db_model.temperature.item()))
    pb_db_te_t = torch.sigmoid(te_bn_t / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)

    p_gb_te_t = _softmax_np(hgb5.decision_function(X_traj_m[en_te]), hgb5_temp)
    p_gb_te_c = _softmax_np(hgb5.decision_function(X_cold_m[en_te]), hgb5_temp)
    pb_gb_te_t = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_traj[en_te]) / td_gb + bd_gb, -20.0, 20.0)))

    p_ens_te_t = _poe_cls(p_db_te_t, p_gb_te_t, best_wc)
    p_ens_te_c = _poe_cls(p_db_te_c, p_gb_te_c, best_wc)
    pb_ens_te_t = _poe_bin(pb_db_te_t, pb_gb_te_t, best_wb)

    db_av = te_av_t.numpy()
    ens_cls_t = p_ens_te_t.argmax(-1)
    ens_cls_c = p_ens_te_c.argmax(-1)
    ens_uar_t, ens_per_t = unweighted_average_recall(y_cls[en_te], ens_cls_t, 5)
    ens_uar_c, _ = unweighted_average_recall(y_cls[en_te], ens_cls_c, 5)
    db_only_uar_t, db_only_per = unweighted_average_recall(y_cls[en_te], p_db_te_t.argmax(-1), 5)
    db_ca = concordance_correlation_coefficient(y_av[en_te, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[en_te, 1], db_av[:, 1])
    db_gt_bin = (y_cls[en_te] == 4).astype(np.int64)
    ens_pr_auc = float(average_precision_score(db_gt_bin, pb_ens_te_t))
    ens_auroc = float(roc_auc_score(db_gt_bin, pb_ens_te_t))
    _, ens_lo, ens_hi = speaker_bootstrap_ci(y_cls[en_te], ens_cls_t, spks[en_te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    # IITKGP-SEHSC test (using calibrated log-PoE ensemble probabilities!)
    p_db_hi_c = _softmax_np(hi_lg_c.numpy(), float(db_model.temperature.item()))
    pb_db_hi_c = torch.sigmoid(hi_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    p_gb_hi_c = _softmax_np(hgb5.decision_function(X_cold_m[hi_te]), hgb5_temp)
    pb_gb_hi_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_cold[hi_te]) / td_gb + bd_gb, -20.0, 20.0)))
    p_ens_hi_c = _poe_cls(p_db_hi_c, p_gb_hi_c, best_wc)
    pb_ens_hi_c = _poe_bin(pb_db_hi_c, pb_gb_hi_c, best_wb)

    ens_hi_uar4 = _hi_4class_uar(p_ens_hi_c, y_cls[hi_te])
    ens_hi_auroc = float(roc_auc_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    ens_hi_prauc = float(average_precision_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    hi_ns_te = np.isin(raw_emos[hi_te], ["neutral", "sad"])
    hi_ns_y_te = (raw_emos[hi_te][hi_ns_te] == "sad").astype(np.int64)
    ens_hi_ns_auroc = float(roc_auc_score(hi_ns_y_te, pb_ens_hi_c[hi_ns_te]))
    hi_neu_te = raw_emos[hi_te] == "neutral"
    ens_hi_neu_dis = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 4))
    ens_hi_neu_calm = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 0))
    ens_hi_neu_ang = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 2))

    db_json_path = eval_dir / "dual_branch_results.json"
    old_lat = json.loads(db_json_path.read_text(encoding="utf-8")).get("latency_cpu_ms", {}) if db_json_path.exists() else {}
    db_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "n_test": int(en_te.sum() + hi_te.sum()), "n_test_en": int(en_te.sum()), "n_test_hi": int(hi_te.sum()),
        "temperature": db_cal["temperature"], "calibration": db_cal,
        "onnx_path": db_onnx.relative_to(root).as_posix(),
        "ensemble_config": ens_cfg,
        "dual_branch_standalone_en_uar": round(db_only_uar_t, 4),
        "dual_branch_standalone_per_class": {str(k): round(v, 4) for k, v in db_only_per.items()},
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4), "valence_ccc": round(db_cv, 4),
            "uar_5class": round(ens_uar_t, 4), "uar_5class_cold": round(ens_uar_c, 4),
            "uar_speaker_ci95": [round(ens_lo, 4), round(ens_hi, 4)],
            "binary_distress_pr_auc": round(ens_pr_auc, 4),
            "binary_distress_auroc": round(ens_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in ens_per_t.items()},
            "distressed_recall_cls4": round(ens_per_t.get(4, 0.0), 4),
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(ens_hi_uar4, 4),
            "binary_distress_auroc": round(ens_hi_auroc, 4),
            "binary_distress_pr_auc": round(ens_hi_prauc, 4),
            "sad_vs_neutral_auroc": round(ens_hi_ns_auroc, 4),
            "neutral_to_distressed_rate": round(ens_hi_neu_dis, 4),
            "neutral_to_calm_rate": round(ens_hi_neu_calm, 4),
            "neutral_to_angry_rate": round(ens_hi_neu_ang, 4),
        },
        "latency_cpu_ms": old_lat,
    }
    (eval_dir / "dual_branch_results.json").write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("DUAL-BRANCH v3 + GBDT ENSEMBLE:", json.dumps(db_res, indent=2))


if __name__ == "__main__":
    main()
