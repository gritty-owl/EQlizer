"""Fast Multi-Core Multi-Condition Feature Cache + EQlizer v4.0 Training & Debiased GBDT Ensemble.

Structural v4.0 Upgrades (0 new downloads):
- `schema_v=7`: Native 8 kHz [Global-Norm Log-Mel, Causal PCEN, PCEN Delta] + disjoint
  multi-codec augmentation (G.711 u-law, 4-bit u-law, ffmpeg libgsm 13k & AMR-NB 12.2k,
  2% burst PLC, syllabic colored noise, pitch/formant VTLN warp +/-3 st, noise-padded
  streaming-edge partial crops) while keeping test codecs (G.711 A-law, AMR-NB 4.75k/7.4k,
  eval/degrade babble) 100% unseen.
- Pitch-relative & codec-robust 93-d eGeMAPS sanitization (`sanitize_egemaps_93_np` / ONNX linear)
  stripping raw global F0/formant shortcuts (88..92), jitter (30,31), and abs loudness (12..19, 87).
- Menon Logit-Adjusted Cross-Entropy (`tau_la=0.85`) + soft coarse Hindi supervision on sad/fear
  + conditional (gender x age x distress) weights + Equal-Opportunity logit-gap regularization.
- GroupNorm2d + 4-head concatenated attentive stats pooling in DualBranchAcousticNet (no BN drift).
- Strictly val-only ensemble calibration: post-hoc logit adjustment, 1D F0-conditioned binary
  calibration (zero demographic metadata at runtime), and single post-blend Platt scaling.
"""
from __future__ import annotations

import copy
import csv
import gc
import json
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.degrade import (
    apply_amrnb_codec_8k,
    apply_burst_packet_loss,
    find_ffmpeg_exe,
    has_amrnb_encoder,
)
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
from runtime.normaliser import (
    NormaliserPriors,
    PriorClampedNormaliser,
    sanitize_egemaps_93_np,
    transform_speaker_corpus,
)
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
    coarse_aware_ce_loss,
    equal_opportunity_logit_gap_loss,
    export_dual_branch_onnx,
    export_tier0_onnx,
    fit_platt_1d,
    ganin_lambda,
    logit_adjusted_ce_loss,
    speaker_paired_margin_loss,
    spec_augment_logmel,
)

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None
_WORKER_AMR: bool = False
_WORKER_FFMPEG: str | None = None

HI_RAW_EMO_TO_ID: dict[str, int] = {
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "disgust": 3,
    "fearful": 4,
    "sad": 5,
}

GENDER_TO_ID: dict[str, int] = {"female": 0, "male": 1}
AGE_TO_ID: dict[str, int] = {"18-30": 0, "31-50": 1, "50+": 2}


def _init_worker(use_amr: bool, ffmpeg_exe: str | None) -> None:
    global _WORKER_EXT, _WORKER_AMR, _WORKER_FFMPEG
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    _WORKER_AMR = use_amr
    _WORKER_FFMPEG = ffmpeg_exe


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = sig.lfilter(b, a, white).astype(np.float32)
    sd = float(np.std(pink))
    return (pink / max(sd, 1e-6)).astype(np.float32)


def _syllabic_colored_noise_8k(n: int, rng: np.random.Generator) -> np.ndarray:
    """Disjoint non-stationary band-limited pink noise with randomized 2.0-7.5 Hz syllabic modulation."""
    base = apply_telephony_bandpass_8k(_pink_noise(n, rng))
    t = np.arange(n, dtype=np.float32) / float(SR_8K)
    f1 = float(rng.uniform(2.0, 4.2))
    f2 = float(rng.uniform(4.8, 7.5))
    ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
    env = 0.55 + 0.30 * np.sin(2.0 * np.pi * f1 * t + ph1) + 0.15 * np.sin(2.0 * np.pi * f2 * t + ph2)
    out = (base * env).astype(np.float32)
    sd = float(np.std(out))
    return (out / max(sd, 1e-6)).astype(np.float32)


def _apply_spectral_tilt(x: np.ndarray, alpha: float) -> np.ndarray:
    """Mild 1st-order pre/de-emphasis tilt simulating close-mic vs far-mic telephony response."""
    if abs(alpha) < 1e-3 or len(x) < 4:
        return x
    y = sig.lfilter([1.0, -alpha], [1.0], x).astype(np.float32)
    r_in = float(np.sqrt(np.mean(x * x) + 1e-12))
    r_out = float(np.sqrt(np.mean(y * y) + 1e-12))
    return np.clip(y * (r_in / max(r_out, 1e-6)), -0.98, 0.98).astype(np.float32)


def _pitch_formant_warp_8k(x_8k: np.ndarray, semitones: float) -> np.ndarray:
    """Fast VTLN-style time/frequency warp (+/- 3 st) breaking baseline F0/formant gender shortcuts."""
    if abs(semitones) < 0.1 or len(x_8k) < 256:
        return x_8k
    ratio = float(2.0 ** (semitones / 12.0))
    n = len(x_8k)
    src = x_8k
    if ratio > 1.0:
        sos = sig.butter(4, min(0.92, 0.92 / ratio), btype="low", output="sos")
        src = sig.sosfilt(sos, src).astype(np.float32)
    idx_f = np.arange(0.0, n - 1, ratio, dtype=np.float64)
    if len(idx_f) < 64:
        return x_8k
    warped = np.interp(idx_f, np.arange(n, dtype=np.float64), src).astype(np.float32)
    if len(warped) >= n:
        return warped[:n]
    return np.pad(warped, (n - len(warped), 0)).astype(np.float32)


def _low_bitrate_mu4_codec_8k(pcm_8k: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Pure-NumPy 4-bit u-law + narrowband 320-3100 Hz filter simulating harsh low-bitrate quantization."""
    sos_nb = sig.butter(3, [320.0, 3100.0], btype="bandpass", fs=float(SR_8K), output="sos")
    x = np.clip(sig.sosfilt(sos_nb, np.asarray(pcm_8k, dtype=np.float32)), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quant = np.round((comp + 1.0) * 7.5) / 7.5 - 1.0
    out = np.sign(quant) * ((1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0))
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _apply_gsm_codec_8k(pcm_8k: np.ndarray, ffmpeg_exe: str | None) -> np.ndarray:
    """Encode & decode 8 kHz float32 audio through disjoint GSM-FR 13k codec via ffmpeg."""
    if not ffmpeg_exe:
        return _low_bitrate_mu4_codec_8k(pcm_8k)
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with tempfile.TemporaryDirectory() as td:
        in_wav = Path(td) / "in.wav"
        gsm_file = Path(td) / "out.gsm"
        out_wav = Path(td) / "out.wav"
        sf.write(in_wav, x, SR_8K, subtype="PCM_16")
        subprocess.run(
            [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_wav), "-ar", "8000", "-ac", "1", "-c:a", "libgsm", "-f", "gsm", str(gsm_file)],
            check=True,
        )
        subprocess.run(
            [ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error", "-f", "gsm", "-ar", "8000", "-ac", "1", "-i", str(gsm_file), str(out_wav)],
            check=True,
        )
        y, _ = sf.read(out_wav, dtype="float32", always_2d=False)
    if len(y) >= len(x):
        return y[: len(x)].astype(np.float32)
    return np.pad(y, (0, len(x) - len(y))).astype(np.float32)


def _degrade_train_view_8k(
    x_8k: np.ndarray,
    view_idx: int,
    rng: np.random.Generator,
    use_amr: bool,
    ffmpeg_exe: str | None,
    is_hi: bool = False,
) -> tuple[np.ndarray, bool, float]:
    """Disjoint train-only multi-codec views with VTLN warp, non-stationary noise & PLC."""
    x = sanitize_headroom_8k(x_8k)
    # For Hindi (2 views), let view 1 randomly draw medium or harsh conditions
    eff_view = view_idx if not (is_hi and view_idx == 1 and rng.random() < 0.50) else 2

    if eff_view >= 1 and rng.random() < 0.35:
        semi = float(rng.uniform(-3.0, 3.0))
        x = _pitch_formant_warp_8k(x, semi)

    tilt = float(rng.uniform(-0.24, 0.24))
    x = _apply_spectral_tilt(x, tilt)
    bp = apply_telephony_bandpass_8k(x)
    partial_crop = False

    if eff_view == 0:
        gain = float(10.0 ** (rng.uniform(-4.5, 4.5) / 20.0))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        cod = g711_ulaw_codec(scaled) if rng.random() < 0.50 else scaled
        snr_db = float(rng.uniform(24.0, 38.0))
        noise = rng.normal(0.0, 1.0, size=len(cod)).astype(np.float32)
    elif eff_view == 1:
        gain = float(10.0 ** (rng.uniform(-6.0, 5.0) / 20.0))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        r_cod = rng.random()
        if r_cod < 0.10 and ffmpeg_exe:
            if use_amr and rng.random() < 0.50:
                cod = apply_amrnb_codec_8k(scaled, bitrate="12.2k", ffmpeg_exe=ffmpeg_exe)
            else:
                cod = _apply_gsm_codec_8k(scaled, ffmpeg_exe=ffmpeg_exe)
        elif r_cod < 0.35:
            cod = _low_bitrate_mu4_codec_8k(scaled)
        else:
            cod = g711_ulaw_codec(scaled)
        if rng.random() < 0.25:
            cod = apply_burst_packet_loss(cod, loss_rate=0.02, rng=rng)
        snr_db = float(rng.uniform(10.0, 20.0))
        noise = _syllabic_colored_noise_8k(len(cod), rng) if rng.random() < 0.60 else _pink_noise(len(cod), rng)
        partial_crop = bool(rng.random() < 0.25)
    else:
        gain = float(10.0 ** (rng.uniform(-6.0, 5.0) / 20.0))
        scaled = np.clip(bp * gain, -0.98, 0.98)
        r_cod = rng.random()
        if r_cod < 0.10 and ffmpeg_exe:
            if use_amr and rng.random() < 0.50:
                cod = apply_amrnb_codec_8k(scaled, bitrate="12.2k", ffmpeg_exe=ffmpeg_exe)
            else:
                cod = _apply_gsm_codec_8k(scaled, ffmpeg_exe=ffmpeg_exe)
        elif r_cod < 0.50:
            cod = _low_bitrate_mu4_codec_8k(scaled)
        else:
            cod = g711_ulaw_codec(scaled)
        if rng.random() < 0.25:
            cod = apply_burst_packet_loss(cod, loss_rate=0.02, rng=rng)
        snr_db = float(rng.uniform(5.0, 13.0))
        noise = _syllabic_colored_noise_8k(len(cod), rng) if rng.random() < 0.70 else apply_telephony_bandpass_8k(_pink_noise(len(cod), rng))
        partial_crop = bool(rng.random() < 0.30)

    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise_scale = target_n_rms / max(n_rms, 1e-6)
    out = np.clip(cod + noise * noise_scale, -1.0, 1.0).astype(np.float32)
    return out, partial_crop, target_n_rms


def _degrade_eval_view_8k(x_8k: np.ndarray, row_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Balanced 50% clean PSTN (28-36 dB) + 50% noisy (8-16 dB) G.711 A-law for val/test."""
    bp = apply_telephony_bandpass_8k(sanitize_headroom_8k(x_8k))
    cod = g711_alaw_codec(bp)
    snr_db = float(rng.uniform(28.0, 36.0)) if (row_idx % 2 == 0) else float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    noise = rng.normal(0.0, sig_rms / (10.0 ** (snr_db / 20.0)), size=len(cod)).astype(np.float32)
    return np.clip(cod + noise, -1.0, 1.0).astype(np.float32)


def _extract_chunk(args: tuple[int, int, list[tuple[int, int, dict]]]) -> tuple[int, int, np.ndarray, np.ndarray]:
    start_idx, end_idx, sub_items = args
    assert _WORKER_EXT is not None
    rng = np.random.default_rng(2026 + start_idx * 17)
    egs = np.zeros((len(sub_items), 88), dtype=np.float32)
    mels = np.zeros((len(sub_items), 3, 64, 251), dtype=np.float16)
    for i, (orig_idx, view_idx, r) in enumerate(sub_items):
        x8 = _load_wav_8k(r["wav_path"], apply_peak_norm=False)
        if r["split"] == "train":
            is_hi = r["corpus"] == "IITKGP-SEHSC"
            x8_deg, partial_crop, target_n_rms = _degrade_train_view_8k(
                x8, view_idx, rng, _WORKER_AMR, _WORKER_FFMPEG, is_hi=is_hi
            )
            win_8k, _ = select_active_2_5s_window(x8_deg)
            if partial_crop:
                crop_n = int(rng.integers(int(1.2 * SR_8K), int(2.2 * SR_8K)))
                pad_n = WIN_SAMPLES_8K - crop_n
                bg_pad = rng.normal(0.0, max(target_n_rms, 1e-4), size=pad_n).astype(np.float32)
                if rng.random() < 0.50:
                    win_8k = np.concatenate([bg_pad, win_8k[-crop_n:]]).astype(np.float32)
                else:
                    win_8k = np.concatenate([win_8k[:crop_n], bg_pad]).astype(np.float32)
                win_8k = prepare_2_5s_window_8k(win_8k)
        else:
            x8_deg = _degrade_eval_view_8k(x8, orig_idx, rng)
            win_8k, _ = select_active_2_5s_window(x8_deg)
        egs[i] = np.nan_to_num(_WORKER_EXT.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0)
        mels[i] = extract_logmel_deltas_8k(win_8k).astype(np.float16)
    return start_idx, end_idx, egs, mels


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
        if len(d["X_raw"]) == len(rows) and int(d.get("schema_v", 0)) == 7:
            print(f"Loaded cached v7 features ({len(rows)} rows) from {cache_path}")
            return rows, d["X_raw"].astype(np.float32), d["M_all"].astype(np.float16), d["manifest_indices"].astype(np.int32)

    ffmpeg_exe = find_ffmpeg_exe()
    use_amr = has_amrnb_encoder(ffmpeg_exe)
    print(f"Extracting {len(rows)} multi-condition v7 rows (EN {n_en_views}x, HI {n_hi_views}x, amr12.2k={use_amr}, workers={n_workers})...")
    t0 = time.perf_counter()
    chunk_size = 128
    chunks = [
        (s, min(s + chunk_size, len(items)), items[s : s + chunk_size])
        for s in range(0, len(items), chunk_size)
    ]

    X_raw = np.zeros((len(rows), 88), dtype=np.float32)
    M_all = np.zeros((len(rows), 3, 64, 251), dtype=np.float16)
    done = 0
    max_in_flight = n_workers * 2
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(use_amr, ffmpeg_exe)) as pool:
        it_chunks = iter(chunks)
        pending = {}
        for ch in it_chunks:
            fut = pool.submit(_extract_chunk, ch)
            pending[fut] = True
            if len(pending) >= max_in_flight:
                break
        while pending:
            done_futs = []
            for fut in as_completed(list(pending.keys())):
                s_idx, e_idx, egs, mels = fut.result()
                X_raw[s_idx:e_idx] = egs
                M_all[s_idx:e_idx] = mels
                done += (e_idx - s_idx)
                done_futs.append(fut)
                if done % 2560 < chunk_size or done == len(rows):
                    print(f"  extracted {done}/{len(rows)} rows ({time.perf_counter() - t0:.1f}s)")
                break
            for df in done_futs:
                del pending[df]
            while len(pending) < max_in_flight:
                try:
                    ch = next(it_chunks)
                    pending[pool.submit(_extract_chunk, ch)] = True
                except StopIteration:
                    break

    gc.collect()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        X_raw=X_raw,
        M_all=M_all,
        manifest_indices=manifest_indices,
        schema_v=np.array(7, dtype=np.int32),
    )
    print(f"Saved v7 feature cache to {cache_path} in {time.perf_counter() - t0:.1f}s")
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


def _compute_conditional_demo_weights(
    genders: np.ndarray,
    ages: np.ndarray,
    y_bin: np.ndarray,
    corpora: np.ndarray,
    hi_weight: float = 0.45,
) -> np.ndarray:
    """Compute conditional (gender x y_bin) and (age_band x y_bin) balancing weights."""
    n = len(y_bin)
    y_b = (y_bin >= 0.5).astype(np.int64)
    g_keys = [f"{g}_{yb}" for g, yb in zip(genders, y_b)]
    a_keys = [f"{a}_{yb}" for a, yb in zip(ages, y_b)]

    def _inv_sqrt_w(keys: list[str], valid_mask: np.ndarray) -> np.ndarray:
        out = np.ones(n, dtype=np.float64)
        cnts: dict[str, int] = {}
        for idx in np.flatnonzero(valid_mask):
            cnts[keys[idx]] = cnts.get(keys[idx], 0) + 1
        if not cnts:
            return out
        mean_c = float(np.mean(list(cnts.values())))
        for idx in np.flatnonzero(valid_mask):
            out[idx] = np.clip(np.sqrt(mean_c / max(cnts[keys[idx]], 1)), 0.65, 2.20)
        return out

    en_valid = (corpora != "IITKGP-SEHSC") & (y_bin >= 0.0)
    wg = _inv_sqrt_w(g_keys, en_valid)
    wa = _inv_sqrt_w(a_keys, en_valid)
    w = np.sqrt(wg * wa)
    w = np.where(corpora == "IITKGP-SEHSC", hi_weight, w)
    return w.astype(np.float32)


def _blend_probs_5cls(a: np.ndarray, b: np.ndarray, w: float, mode: str) -> np.ndarray:
    if mode == "linear":
        p = (1.0 - w) * np.clip(a, 0.0, 1.0) + w * np.clip(b, 0.0, 1.0)
        return p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-9)
    lp = (1.0 - w) * np.log(np.clip(a, 1e-6, 1.0)) + w * np.log(np.clip(b, 1e-6, 1.0))
    lp = lp - lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_cls_adj(probs: np.ndarray, adj_bias: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(probs, 1e-9, 1.0)) + adj_bias[None, :]
    lp = lp - lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / np.sum(e, axis=-1, keepdims=True)


def _blend_raw_bin_logits(pa: np.ndarray, pb: np.ndarray, w: float) -> np.ndarray:
    ac = np.clip(pa, 1e-6, 1.0 - 1e-6)
    bc = np.clip(pb, 1e-6, 1.0 - 1e-6)
    return (1.0 - w) * np.log(ac / (1.0 - ac)) + w * np.log(bc / (1.0 - bc))


def _fit_f0_cal_slope_val(
    raw_log_odds_va: np.ndarray,
    z_f0_va: np.ndarray,
    y_bin_va: np.ndarray,
    valid_mask_va: np.ndarray,
) -> tuple[float, float]:
    """Within-class OLS regression of val logits on z_f0 (zero demographic labels at runtime)."""
    valid = valid_mask_va & (y_bin_va >= 0.0)
    yb = (y_bin_va[valid] >= 0.5).astype(np.int64)
    lo = raw_log_odds_va[valid].astype(np.float64)
    f0 = z_f0_va[valid].astype(np.float64)
    pos = yb == 1
    neg = yb == 0

    df0 = np.where(pos, f0 - float(np.mean(f0[pos])), f0 - float(np.mean(f0[neg])))
    dlo = np.where(pos, lo - float(np.mean(lo[pos])), lo - float(np.mean(lo[neg])))
    slope = float(np.clip(np.sum(df0 * dlo) / max(float(np.sum(df0 * df0)), 1e-4), -1.5, 1.5))
    mean_f0 = float(np.mean(f0))
    base_pr = float(average_precision_score(yb, 1.0 / (1.0 + np.exp(-np.clip(lo, -20.0, 20.0)))))

    for _ in range(10):
        adj = lo - slope * (f0 - mean_f0)
        pr = float(average_precision_score(yb, 1.0 / (1.0 + np.exp(-np.clip(adj, -20.0, 20.0)))))
        if pr >= base_pr - 0.005:
            intercept = slope * mean_f0
            return round(slope, 4), round(intercept, 4)
        slope *= 0.75

    return 0.0, 0.0


def main() -> None:
    torch.set_num_threads(12)
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows, X_raw, M_all_f16, _ = extract_or_load_cache(manifest, cache_file, n_workers=4)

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

    y_bin_clean = np.zeros(len(rows), dtype=np.float32)
    hi_coarse_mode = np.zeros(len(rows), dtype=np.int64)
    for i in range(len(rows)):
        if corpora[i] == "IITKGP-SEHSC":
            if raw_emos[i] == "sad":
                y_bin_clean[i] = 1.0
                hi_coarse_mode[i] = 1
            elif raw_emos[i] == "fearful":
                y_bin_clean[i] = -1.0
                hi_coarse_mode[i] = 2
            else:
                y_bin_clean[i] = 0.0
        else:
            y_bin_clean[i] = 1.0 if y_cls[i] == 4 else 0.0

    y_hi_raw = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in raw_emos], dtype=np.int64)
    uniq_spks = sorted(set(spks.tolist()))
    spk_to_int = {s: i for i, s in enumerate(uniq_spks)}
    spk_int = np.array([spk_to_int[s] for s in spks], dtype=np.int64)
    gender_ids = np.array([GENDER_TO_ID.get(g, -1) for g in genders], dtype=np.int64)
    age_ids = np.array([AGE_TO_ID.get(a, -1) for a in ages], dtype=np.int64)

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

    # Fix manifest-order leakage on val/test: X_cold is zero-leakage clip eval; X_traj uses randomized call resets!
    X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_traj = np.zeros_like(X_cold)
    X_traj[tr] = transform_speaker_corpus(X_raw[tr], spks[tr], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    X_traj[va] = transform_speaker_corpus(X_raw[va], spks[va], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)
    X_traj[te] = transform_speaker_corpus(X_raw[te], spks[te], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)

    X_cold_san = sanitize_egemaps_93_np(X_cold)
    X_traj_san = sanitize_egemaps_93_np(X_traj)

    # --- Baseline #1 (fit on EN fine train rows, eval on EN fine test rows) ---
    ridge_a = Ridge(alpha=20.0).fit(X_traj[en_tr], y_av[en_tr, 0])
    ridge_v = Ridge(alpha=20.0).fit(X_traj[en_tr], y_av[en_tr, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_traj[en_tr], y_cls[en_tr])
    b_a = np.clip(ridge_a.predict(X_cold[en_te]), -1.0, 1.0)
    b_v = np.clip(ridge_v.predict(X_cold[en_te]), -1.0, 1.0)
    b_uar_traj, _ = unweighted_average_recall(y_cls[en_te], logreg.predict(X_traj[en_te]), 5)
    b_uar_cold, _ = unweighted_average_recall(y_cls[en_te], logreg.predict(X_cold[en_te]), 5)
    b_uar = max(b_uar_traj, b_uar_cold)
    b_ccc_a = concordance_correlation_coefficient(y_av[en_te, 0], b_a)
    b_ccc_v = concordance_correlation_coefficient(y_av[en_te, 1], b_v)
    print(f"Baseline #1 (LogReg EN test): traj UAR={b_uar_traj:.4f}, cold UAR={b_uar_cold:.4f}, A_CCC={b_ccc_a:.4f}, V_CCC={b_ccc_v:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Exact EN 5-class priors for Menon Logit Adjustment
    counts = np.bincount(y_cls[en_tr], minlength=5).astype(np.float32)
    en_priors_np = np.maximum(counts, 1.0) / float(counts.sum())
    log_priors_np = np.log(en_priors_np).astype(np.float32)
    log_priors_t = torch.from_numpy(log_priors_np).to(device)

    # Demographic sample weights: general subgroup balance + conditional (gender x age x distress) balance
    tr_g, tr_age, tr_c, tr_emo = genders[tr], ages[tr], corpora[tr], raw_emos[tr]
    sw_tr_np = np.ones(int(tr.sum()), dtype=np.float32)
    subgroups = [f"{g}_{a}" for g, a in zip(tr_g, tr_age)]
    uniq_sg, sg_cnts = np.unique(subgroups, return_counts=True)
    sg_map = dict(zip(uniq_sg, sg_cnts))
    mean_sg = float(np.mean(sg_cnts))
    for idx_s, sg in enumerate(subgroups):
        sw_tr_np[idx_s] = float(np.clip(np.sqrt(mean_sg / max(sg_map[sg], 1)), 0.75, 1.75))

    sw_bin_np = _compute_conditional_demo_weights(tr_g, tr_age, y_bin_clean[tr], tr_c, hi_weight=0.45)

    is_en_tr_local = tr_c != "IITKGP-SEHSC"
    is_hi_neu_anchor = (tr_c == "IITKGP-SEHSC") & (tr_emo == "neutral")
    is_hi_ang_anchor = (tr_c == "IITKGP-SEHSC") & np.isin(tr_emo, ["angry", "disgust"])
    cls5_mask_tr_np = (is_en_tr_local | is_hi_neu_anchor | is_hi_ang_anchor).astype(np.float32)
    hi_anchor_w = np.where(is_hi_neu_anchor, 0.75, np.where(is_hi_ang_anchor, 0.45, 1.0)).astype(np.float32)
    cls5_sw_tr_np = sw_tr_np * hi_anchor_w
    hi_aux_mask_tr_np = (tr_c == "IITKGP-SEHSC").astype(np.float32)
    hi_sad_tr_np = ((tr_c == "IITKGP-SEHSC") & (tr_emo == "sad")).astype(np.float32)
    hi_neu_tr_np = ((tr_c == "IITKGP-SEHSC") & (tr_emo == "neutral")).astype(np.float32)
    hi_coarse_tr_np = hi_coarse_mode[tr]

    X_tr_t = torch.from_numpy(X_traj[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_bin_tr_t = torch.from_numpy(y_bin_clean[tr]).to(device)
    y_hi_tr_t = torch.from_numpy(y_hi_raw[tr]).to(device)
    spk_tr_t = torch.from_numpy(spk_int[tr]).to(device)
    gen_tr_t = torch.from_numpy(gender_ids[tr]).to(device)
    age_tr_t = torch.from_numpy(age_ids[tr]).to(device)
    y_sent_tr_t = torch.from_numpy(y_sent[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    m_iitkgp_tr_t = torch.from_numpy(m_iitkgp[tr]).to(device)
    sw_bin_tr_t = torch.from_numpy(sw_bin_np).to(device)
    cls5_m_tr_t = torch.from_numpy(cls5_mask_tr_np).to(device)
    cls5_sw_tr_t = torch.from_numpy(cls5_sw_tr_np).to(device)
    hi_aux_m_tr_t = torch.from_numpy(hi_aux_mask_tr_np).to(device)
    hi_sad_m_tr_t = torch.from_numpy(hi_sad_tr_np).to(device)
    hi_neu_m_tr_t = torch.from_numpy(hi_neu_tr_np).to(device)
    hi_coarse_tr_t = torch.from_numpy(hi_coarse_tr_np).to(device)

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
        va_hi_neu = va_hi_rel & (raw_emos[va] == "neutral")
        neu_dis_rate = float(np.mean(p_np[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        res_rec = float(per_en.get(3, 0.0))
        str_rec = float(per_en.get(1, 0.0))
        grp_recs = [float(np.mean(p_bin_v[m] >= 0.35)) for m in (va_m_dis, va_f_dis) if np.any(m)]
        worst_grp = min(grp_recs) if grp_recs else 0.0
        return vu_en + 0.40 * vc_en + 0.65 * pr_auc + 0.45 * ns_auc + 0.20 * res_rec + 0.15 * str_rec + 0.25 * worst_grp - 0.30 * neu_dis_rate

    def _compute_batch_loss(
        av_p: torch.Tensor,
        cls_log: torch.Tensor,
        bin_log: torch.Tensor,
        z: torch.Tensor,
        idx_t: torch.Tensor,
        hi_aux_mod: HindiEmotionAuxHead,
        adv_en_mod: MaskedSentenceAdversary,
        adv_hi_mod: MaskedSentenceAdversary,
        lam: float,
    ) -> torch.Tensor:
        en_m = m_iitkgp_tr_t[idx_t] == 0.0
        l_av = ccc_loss(av_p[en_m], y_av_tr_t[idx_t][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr_t[idx_t])
        l_cls = logit_adjusted_ce_loss(
            cls_log, y_cls_tr_t[idx_t], log_priors_t, cls5_m_tr_t[idx_t],
            tau_la=0.68, sample_weights=cls5_sw_tr_t[idx_t], label_smoothing=0.03,
        )
        l_hi = balanced_masked_ce_loss(hi_aux_mod(z), y_hi_tr_t[idx_t], hi_aux_m_tr_t[idx_t], label_smoothing=0.05)
        l_bin = binary_distress_loss(bin_log, y_bin_tr_t[idx_t], sample_weights=sw_bin_tr_t[idx_t], pos_weight=2.0)
        l_eo = (
            equal_opportunity_logit_gap_loss(bin_log, y_bin_tr_t[idx_t], gen_tr_t[idx_t])
            + equal_opportunity_logit_gap_loss(bin_log, y_bin_tr_t[idx_t], age_tr_t[idx_t])
        )
        l_rank = speaker_paired_margin_loss(bin_log, spk_tr_t[idx_t], hi_sad_m_tr_t[idx_t], hi_neu_m_tr_t[idx_t], margin=0.85)
        ce_en = torch.nn.functional.cross_entropy(adv_en_mod(z, lam), y_sent_tr_t[idx_t].clamp(max=11), reduction="none")
        l_adv_en = (ce_en * m_crema_tr_t[idx_t]).sum() / m_crema_tr_t[idx_t].sum().clamp(min=1.0)
        ce_hi = torch.nn.functional.cross_entropy(adv_hi_mod(z, lam), y_sent_tr_t[idx_t].clamp(max=14), reduction="none")
        l_adv_hi = (ce_hi * m_iitkgp_tr_t[idx_t]).sum() / m_iitkgp_tr_t[idx_t].sum().clamp(min=1.0)
        return l_av + 1.25 * l_cls + 0.45 * l_hi + 1.20 * l_bin + 0.35 * l_eo + 0.35 * l_rank + 0.15 * (l_adv_en + l_adv_hi)

    # =========================================================================
    # 1. Train Tier-0 v4 (Sanitized eGeMAPS 93-d GLU MLP + LogitAdj + EO + GRL)
    # =========================================================================
    print(f"Training Tier-0 v4 on {int(tr.sum())} rows ({device})...")
    torch.manual_seed(42)
    t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5, sanitize_features=True).to(device)
    t0_hi_aux = HindiEmotionAuxHead(bottleneck_dim=128, n_classes=6).to(device)
    t0_adv_en = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
    t0_adv_hi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
    opt_t0 = torch.optim.AdamW(
        list(t0_model.parameters()) + list(t0_hi_aux.parameters()) + list(t0_adv_en.parameters()) + list(t0_adv_hi.parameters()),
        lr=1.2e-3,
        weight_decay=1.5e-2,
    )
    sched_t0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t0, T_max=40)
    t0_ema = {k: v.detach().clone() for k, v in t0_model.state_dict().items()}

    best_s, best_st = -999.0, None
    for ep in range(40):
        t0_model.train(); t0_hi_aux.train(); t0_adv_en.train(); t0_adv_hi.train()
        lam = ganin_lambda(ep / 39.0, max_lam=0.20)
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), 128):
            idx = perm[i : i + 128]
            if len(idx) < 4:
                continue
            x_b = _apply_eg_channel_dropout(X_tr_t[idx], p_mic=0.15)
            av_p, cls_log, bin_log, z = t0_model.forward_with_bottleneck(x_b)
            loss = _compute_batch_loss(av_p, cls_log, bin_log, z, idx, t0_hi_aux, t0_adv_en, t0_adv_hi, lam)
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
        _, lv0, bv0, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_cold[va]))
    t0_cal = calibrate_multitask_heads(
        t0_model, lv0, torch.from_numpy(y_cls[va]), torch.from_numpy(va_en_rel), bv0, torch.from_numpy(y_bin_clean[va])
    )
    t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

    with torch.no_grad():
        av_te0, p_te0, pb_te0 = t0_model(torch.from_numpy(X_cold[en_te]))
        _, p_te0_t, _ = t0_model(torch.from_numpy(X_traj[en_te]))
        _, hi_p_te0, hi_pb_te0 = t0_model(torch.from_numpy(X_cold[hi_te]))
    t0_cls = p_te0.numpy().argmax(-1)
    t0_uar, t0_per = unweighted_average_recall(y_cls[en_te], t0_cls, 5)
    t0_uar_traj, _ = unweighted_average_recall(y_cls[en_te], p_te0_t.numpy().argmax(-1), 5)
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
            "uar_5class": round(t0_uar, 4), "uar_5class_traj": round(t0_uar_traj, 4),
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
    print("TIER-0 v4:", json.dumps(t0_res["tier0_egemaps_mlp_grl"], indent=2))

    # =========================================================================
    # 2. Train Dual-Branch v4 (PCEN + GroupNorm + 4-head Concat + LogitAdj + EO)
    # =========================================================================
    print(f"Training Dual-Branch v4 on {int(tr.sum())} rows ({device})...")
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(
        egemaps_dim=93, in_mel_channels=3, bottleneck_dim=160, n_classes=5, sanitize_features=True
    ).to(device)
    db_hi_aux = HindiEmotionAuxHead(bottleneck_dim=160, n_classes=6).to(device)
    db_adv_en = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    db_adv_hi = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=15).to(device)
    opt_db = torch.optim.AdamW(
        list(db_model.parameters()) + list(db_hi_aux.parameters()) + list(db_adv_en.parameters()) + list(db_adv_hi.parameters()),
        lr=1.1e-3,
        weight_decay=2.0e-2,
    )
    n_ep_db = 18
    sched_db = torch.optim.lr_scheduler.CosineAnnealingLR(opt_db, T_max=max(n_ep_db - 2, 1))
    scaler_db = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    db_ema = {k: v.detach().clone() for k, v in db_model.state_dict().items()}

    tr_idx_global = np.flatnonzero(tr)
    va_idx_global = np.flatnonzero(va)
    en_te_idx_global = np.flatnonzero(en_te)
    hi_te_idx_global = np.flatnonzero(hi_te)

    best_ds, best_dst = -999.0, None
    no_imp = 0
    t_db0 = time.perf_counter()
    for ep in range(n_ep_db):
        if ep < 2:
            for pg in opt_db.param_groups:
                pg["lr"] = 1.1e-3 * float(ep + 1) / 2.0
        db_model.train(); db_hi_aux.train(); db_adv_en.train(); db_adv_hi.train()
        lam = ganin_lambda(ep / max(n_ep_db - 1, 1), max_lam=0.20)
        perm = np.random.default_rng(42 + ep).permutation(len(tr_idx_global))
        for i in range(0, len(tr_idx_global), 96):
            idx_np = perm[i : i + 96]
            if len(idx_np) < 4:
                continue
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_b = spec_augment_logmel(torch.from_numpy(M_all_f16[tr_idx_global[idx_np]].astype(np.float32)).to(device))
            x_b = _apply_eg_channel_dropout(X_tr_t[idx_t], p_mic=0.15)

            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                av_p, cls_log, bin_log, z = db_model.forward_with_bottleneck(x_b, mel_b)
                loss = _compute_batch_loss(av_p, cls_log, bin_log, z, idx_t, db_hi_aux, db_adv_en, db_adv_hi, lam)

            opt_db.zero_grad()
            scaler_db.scale(loss).backward()
            scaler_db.unscale_(opt_db)
            torch.nn.utils.clip_grad_norm_(db_model.parameters(), 1.0)
            scaler_db.step(opt_db)
            scaler_db.update()
            _update_ema(db_ema, db_model)
        if ep >= 2:
            sched_db.step()

        cur_st = copy.deepcopy(db_model.state_dict())
        db_model.load_state_dict(db_ema)
        db_model.eval()
        va_av_c, va_log_c, va_bin_c = [], [], []
        va_av_t, va_log_t, va_bin_t = [], [], []
        with torch.no_grad():
            for i in range(0, len(va_idx_global), 128):
                mb = torch.from_numpy(M_all_f16[va_idx_global[i : i + 128]].astype(np.float32)).to(device)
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
            no_imp = 0
        else:
            no_imp += 1
        if (ep + 1) % 3 == 0 or ep == 0:
            print(f"  [Dual-Branch v4.1] epoch {ep + 1}/{n_ep_db} val_score={sc_db:.4f} best={best_ds:.4f} ({time.perf_counter() - t_db0:.1f}s)")
        db_model.load_state_dict(cur_st)
        if no_imp >= 6 and ep >= 7:
            print(f"  [Dual-Branch v4.1] early stopping at epoch {ep + 1} (best={best_ds:.4f})")
            break

    db_model.load_state_dict(best_dst)
    db_model.eval().cpu()

    def _run_db_cpu(X_np: np.ndarray, global_idx: np.ndarray):
        av_l, lg_l, bn_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(X_np), 128):
                a_v, l_v, b_v, _ = db_model.forward_with_bottleneck(
                    torch.from_numpy(X_np[i : i + 128]),
                    torch.from_numpy(M_all_f16[global_idx[i : i + 128]].astype(np.float32)),
                )
                av_l.append(a_v); lg_l.append(l_v); bn_l.append(b_v)
        return torch.cat(av_l, dim=0), torch.cat(lg_l, dim=0), torch.cat(bn_l, dim=0)

    _, va_log_cpu, va_bin_cpu = _run_db_cpu(X_cold[va], va_idx_global)
    db_cal = calibrate_multitask_heads(
        db_model,
        va_log_cpu,
        torch.from_numpy(y_cls[va]),
        torch.from_numpy(va_en_rel),
        va_bin_cpu,
        torch.from_numpy(y_bin_clean[va]),
    )
    db_onnx = export_dual_branch_onnx(db_model, models_dir / "dual_branch_fp32.onnx")

    # =========================================================================
    # 3. Train & Export <1 ms Sanitized, Demographic-Weighted GBDT ONNX Models
    # =========================================================================
    print("Training <1 ms pitch-relative & codec-sanitized HistGBDT ONNX ensemble...")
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

        # Include demographic balancing + both cold-start and trajectory views
        demo_w_m = _compute_conditional_demo_weights(
            genders[m_tr], ages[m_tr], y_bin_clean[m_tr], corpora[m_tr], hi_weight=1.0
        ).astype(np.float64)
        sw_g_full = sw_g * demo_w_m
        X_g5_tr = np.concatenate([X_traj_san[m_tr], X_cold_san[m_tr]], axis=0)
        y_g5_tr = np.concatenate([y_cls[m_tr], y_cls[m_tr]], axis=0)
        sw_g_tr = np.concatenate([sw_g_full, sw_g_full], axis=0)

        clf5 = HistGradientBoostingClassifier(
            max_iter=260,
            max_depth=5,
            max_features=0.5,
            learning_rate=0.04,
            l2_regularization=5.0,
            min_samples_leaf=35,
            random_state=42,
        )
        clf5.fit(X_g5_tr, y_g5_tr, sample_weight=sw_g_tr)
        p_va_c = clf5.predict_proba(X_cold_san[va])
        p_va_t = clf5.predict_proba(X_traj_san[va])
        u_c, per_c = unweighted_average_recall(y_cls[va][va_en_rel], p_va_c[va_en_rel].argmax(-1), 5)
        u_t, per_t = unweighted_average_recall(y_cls[va][va_en_rel], p_va_t[va_en_rel].argmax(-1), 5)
        uar_va = 0.5 * (u_c + u_t)
        res_va = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
        va_hi_neu_m = va_hi_rel & (raw_emos[va] == "neutral")
        neu_calm_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
        neu_ang_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 2)) if np.any(va_hi_neu_m) else 0.0
        neu_dis_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
        val_obj = uar_va + 0.15 * res_va + 0.20 * neu_calm_va - 0.15 * neu_ang_va - 0.20 * neu_dis_va
        print(f"  [GBDT-5cls anchor_w={anchor_w}] val_EN_UAR={uar_va:.4f} (res={res_va:.2%}) | HI_neu->calm={neu_calm_va:.2%}, ang={neu_ang_va:.2%}, dis={neu_dis_va:.2%} | obj={val_obj:.4f}")
        cand_gbdt5.append((val_obj, anchor_w, clf5))

    cand_gbdt5.sort(key=lambda x: -x[0])
    best_anchor_w, hgb5 = cand_gbdt5[0][1], cand_gbdt5[0][2]
    hgb5_va_logits = hgb5.decision_function(X_cold_san[va][va_en_rel])
    hgb5_temp = _fit_temperature_5cls(hgb5_va_logits, y_cls[va][va_en_rel], t_min=0.45)
    gbdt5_onnx = export_hgb_5class_onnx(hgb5, models_dir / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=hgb5_temp)

    # Binary Distress GBDT: strip raw anatomical F0/F1-F3 (0, 40, 46, 52) + conditional demographic weights!
    X_cold_bin_san = X_cold_san.copy()
    X_traj_bin_san = X_traj_san.copy()
    X_cold_bin_san[:, (0, 40, 46, 52)] = 0.0
    X_traj_bin_san[:, (0, 40, 46, 52)] = 0.0

    va_a31_dis = va_en_rel & (y_cls[va] == 4) & (ages[va] == "31-50")
    va_a18_dis = va_en_rel & (y_cls[va] == 4) & (ages[va] == "18-30")
    cand_gbdt_bin = []
    for hi_bw in (0.0, 0.25, 0.45):
        if hi_bw > 0.0:
            bm = tr & (y_bin_clean >= 0.0)
            y_bt = (y_bin_clean[bm] >= 0.5).astype(np.int64)
        else:
            bm = en_tr
            y_bt = (y_cls[bm] == 4).astype(np.int64)
        pos_w_b = float((y_bt == 0).sum()) / max(float((y_bt == 1).sum()), 1.0)
        sw_demo_b = _compute_conditional_demo_weights(
            genders[bm], ages[bm], y_bin_clean[bm], corpora[bm], hi_weight=max(hi_bw, 0.01)
        ).astype(np.float64)
        sw_b = sw_demo_b * np.where(y_bt == 1, min(pos_w_b, 3.5), 1.0)
        X_gb_tr = np.concatenate([X_traj_bin_san[bm], X_cold_bin_san[bm]], axis=0)
        y_gb_tr = np.concatenate([y_bt, y_bt], axis=0)
        sw_gb_tr = np.concatenate([sw_b, sw_b], axis=0)

        clf_b = HistGradientBoostingClassifier(
            max_iter=220,
            max_depth=4,
            max_features=0.5,
            learning_rate=0.04,
            l2_regularization=5.0,
            min_samples_leaf=35,
            random_state=42,
        )
        clf_b.fit(X_gb_tr, y_gb_tr, sample_weight=sw_gb_tr)
        raw_va_b = clf_b.decision_function(X_cold_bin_san[va])
        td_b, bd_b, _, _ = fit_platt_1d(raw_va_b[va_bin_valid], va_bin_gt)
        p_va_b = 1.0 / (1.0 + np.exp(-np.clip(raw_va_b / td_b + bd_b, -20.0, 20.0)))
        en_pr = float(average_precision_score((y_cls[va][va_en_rel] == 4).astype(int), p_va_b[va_en_rel]))
        ns_auc_b = float(roc_auc_score(va_hi_ns_y, p_va_b[va_hi_ns])) if len(np.unique(va_hi_ns_y)) > 1 else 0.5
        thr_med = float(np.median(p_va_b[va_en_rel & (y_cls[va] == 4)]))
        m_r = float(np.mean(p_va_b[va_m_dis] >= thr_med)) if np.any(va_m_dis) else 0.0
        f_r = float(np.mean(p_va_b[va_f_dis] >= thr_med)) if np.any(va_f_dis) else 0.0
        a31_r = float(np.mean(p_va_b[va_a31_dis] >= thr_med)) if np.any(va_a31_dis) else 0.0
        a18_r = float(np.mean(p_va_b[va_a18_dis] >= thr_med)) if np.any(va_a18_dis) else 0.0
        g_gap = abs(m_r - f_r)
        a_gap = abs(a31_r - a18_r)
        b_obj = en_pr + 0.40 * ns_auc_b - 0.15 * g_gap - 0.10 * a_gap
        print(f"  [GBDT-bin hi_w={hi_bw}] val_EN_PRAUC={en_pr:.4f} | HI_ns_AUC={ns_auc_b:.4f} | g_gap={g_gap:.3f} | a_gap={a_gap:.3f} | obj={b_obj:.4f}")
        cand_gbdt_bin.append((b_obj, hi_bw, clf_b, td_b, bd_b))

    cand_gbdt_bin.sort(key=lambda x: -x[0])
    best_hi_bw, hgb_bin, td_gb, bd_gb = cand_gbdt_bin[0][1], cand_gbdt_bin[0][2], cand_gbdt_bin[0][3], cand_gbdt_bin[0][4]
    gbdt_bin_onnx = export_hgb_binary_onnx(hgb_bin, models_dir / "egemaps_gbdt_bin.onnx", n_features=93, temp=td_gb, bias=bd_gb)

    # =========================================================================
    # 4. Strictly Val-Only Ensemble Blend, Post-Hoc Logit Adj & F0 Calibration
    # =========================================================================
    def _softmax_np(l: np.ndarray, t: float = 1.0) -> np.ndarray:
        z = l / max(t, 0.1)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    _, va_lg_c, va_bn_c = _run_db_cpu(X_cold[va], va_idx_global)
    _, va_lg_t, va_bn_t = _run_db_cpu(X_traj[va], va_idx_global)
    p_db_va_c = _softmax_np(va_lg_c.numpy(), float(db_model.temperature.item()))
    p_db_va_t = _softmax_np(va_lg_t.numpy(), float(db_model.temperature.item()))
    pb_db_va_c = torch.sigmoid(va_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    pb_db_va_t = torch.sigmoid(va_bn_t / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)

    p_gb_va_c = _softmax_np(hgb5.decision_function(X_cold_san[va]), hgb5_temp)
    p_gb_va_t = _softmax_np(hgb5.decision_function(X_traj_san[va]), hgb5_temp)
    pb_gb_va_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_cold_bin_san[va]) / td_gb + bd_gb, -20.0, 20.0)))
    pb_gb_va_t = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_traj_bin_san[va]) / td_gb + bd_gb, -20.0, 20.0)))

    log_priors_centered = log_priors_np - float(np.mean(log_priors_np))
    best_cls_cfg = ("linear", 0.35, 0.0, -999.0)
    va_hi_neu_m = va_hi_rel & (raw_emos[va] == "neutral")
    for bmode in ("linear", "log_poe"):
        for wc in (0.0, 0.20, 0.35, 0.45, 0.55, 0.65):
            pc_raw = _blend_probs_5cls(p_db_va_c, p_gb_va_c, wc, bmode)
            pt_raw = _blend_probs_5cls(p_db_va_t, p_gb_va_t, wc, bmode)
            for tau_post in (-0.25, 0.0, 0.25, 0.50):
                adj_vec = -tau_post * log_priors_centered
                pc = _apply_cls_adj(pc_raw, adj_vec)
                pt = _apply_cls_adj(pt_raw, adj_vec)
                uc, per_c = unweighted_average_recall(y_cls[va][va_en_rel], pc[va_en_rel].argmax(-1), 5)
                ut, per_t = unweighted_average_recall(y_cls[va][va_en_rel], pt[va_en_rel].argmax(-1), 5)
                u_en = 0.5 * (uc + ut)
                res_rec = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
                str_rec = 0.5 * (per_c.get(1, 0.0) + per_t.get(1, 0.0))
                neu_calm = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
                neu_ang = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 2)) if np.any(va_hi_neu_m) else 0.0
                neu_dis = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
                sc = u_en + 0.20 * res_rec + 0.15 * str_rec + 0.15 * neu_calm - 0.20 * neu_ang - 0.20 * neu_dis
                if sc > best_cls_cfg[3]:
                    best_cls_cfg = (bmode, wc, tau_post, sc)

    best_blend_mode, best_wc, best_tau_post, _ = best_cls_cfg
    cls_adj_bias = (-best_tau_post * log_priors_centered).astype(np.float64)

    # Binary distress blend + within-class OLS F0 debiasing + single post-blend Platt calibration on val
    best_wb, best_wb_sc = 0.25, -999.0
    for wb in (0.0, 0.15, 0.25, 0.40, 0.55):
        lo_c = _blend_raw_bin_logits(pb_db_va_c, pb_gb_va_c, wb)
        lo_t = _blend_raw_bin_logits(pb_db_va_t, pb_gb_va_t, wb)
        bc = 1.0 / (1.0 + np.exp(-np.clip(lo_c, -20.0, 20.0)))
        bt = 1.0 / (1.0 + np.exp(-np.clip(lo_t, -20.0, 20.0)))
        pr_v = 0.5 * (
            float(average_precision_score(va_bin_gt, bc[va_bin_valid]))
            + float(average_precision_score(va_bin_gt, bt[va_bin_valid]))
        )
        ns_v = 0.5 * (
            float(roc_auc_score(va_hi_ns_y, bc[va_hi_ns]))
            + float(roc_auc_score(va_hi_ns_y, bt[va_hi_ns]))
        )
        thr_med = float(np.median(bc[va_en_rel & (y_cls[va] == 4)]))
        m_r = float(np.mean(bc[va_m_dis] >= thr_med)) if np.any(va_m_dis) else 0.0
        f_r = float(np.mean(bc[va_f_dis] >= thr_med)) if np.any(va_f_dis) else 0.0
        a31_r = float(np.mean(bc[va_a31_dis] >= thr_med)) if np.any(va_a31_dis) else 0.0
        a18_r = float(np.mean(bc[va_a18_dis] >= thr_med)) if np.any(va_a18_dis) else 0.0
        g_gap_b = abs(m_r - f_r)
        a_gap_b = abs(a31_r - a18_r)
        sc = pr_v + 0.45 * ns_v - 0.20 * g_gap_b - 0.15 * a_gap_b
        if sc > best_wb_sc:
            best_wb_sc = sc
            best_wb = wb

    lo_va_c = _blend_raw_bin_logits(pb_db_va_c, pb_gb_va_c, best_wb)
    lo_va_t = _blend_raw_bin_logits(pb_db_va_t, pb_gb_va_t, best_wb)
    f0_slope, f0_intercept = _fit_f0_cal_slope_val(
        lo_va_c, X_cold[va, 88], y_bin_clean[va], va_bin_valid
    )
    lo_va_deb_c = lo_va_c - f0_slope * X_cold[va, 88] + f0_intercept
    lo_va_deb_t = lo_va_t - f0_slope * X_traj[va, 88] + f0_intercept
    lo_va_both = np.concatenate([lo_va_deb_c[va_bin_valid], lo_va_deb_t[va_bin_valid]], axis=0)
    gt_va_both = np.concatenate([va_bin_gt, va_bin_gt], axis=0)
    bin_post_temp, bin_post_bias, pre_brier_post, post_brier_post = fit_platt_1d(lo_va_both, gt_va_both)

    ens_cfg = {
        "model_version": "eqlizer-v4.1",
        "dsp_schema": "pcen_v2_8k",
        "w_gbdt_cls": round(best_wc, 4),
        "w_gbdt_bin": round(best_wb, 4),
        "gbdt5_hi_anchor_weight": best_anchor_w,
        "gbdt5_temperature": round(hgb5_temp, 4),
        "gbdt_bin_hi_weight": best_hi_bw,
        "gbdt_bin_platt_temp": round(td_gb, 4),
        "gbdt_bin_platt_bias": round(bd_gb, 4),
        "gbdt5_onnx": gbdt5_onnx.relative_to(root).as_posix(),
        "gbdt_bin_onnx": gbdt_bin_onnx.relative_to(root).as_posix(),
        "blend_mode": best_blend_mode,
        "bin_blend_mode": "log_poe",
        "gbdt5_runtime_temp_scale": 1.0,
        "feature_sanitizer": "v2_pitch_rel_codec_mask",
        "cls_logit_adj_bias": [round(float(x), 4) for x in cls_adj_bias.tolist()],
        "tau_post_logit_adj": round(best_tau_post, 4),
        "f0_cal_slope": f0_slope,
        "f0_cal_intercept": f0_intercept,
        "bin_post_temp": round(bin_post_temp, 4),
        "bin_post_bias": round(bin_post_bias, 4),
    }
    (models_dir / "ensemble_config.json").write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    print("Ensemble config (val-selected):", json.dumps(ens_cfg, indent=2))
    print(f"Post-blend F0-debiased Platt Brier: {pre_brier_post:.4f} -> {post_brier_post:.4f}")

    # =========================================================================
    # 5. Evaluate Standalone Dual-Branch v4 & Promoted Ensemble on TEST
    # =========================================================================
    te_av_c, te_lg_c, te_bn_c = _run_db_cpu(X_cold[en_te], en_te_idx_global)
    _, te_lg_t, te_bn_t = _run_db_cpu(X_traj[en_te], en_te_idx_global)
    _, hi_lg_c, hi_bn_c = _run_db_cpu(X_cold[hi_te], hi_te_idx_global)

    p_db_te_c = _softmax_np(te_lg_c.numpy(), float(db_model.temperature.item()))
    p_db_te_t = _softmax_np(te_lg_t.numpy(), float(db_model.temperature.item()))
    pb_db_te_c = torch.sigmoid(te_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    pb_db_te_t = torch.sigmoid(te_bn_t / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)

    p_gb_te_c = _softmax_np(hgb5.decision_function(X_cold_san[en_te]), hgb5_temp)
    p_gb_te_t = _softmax_np(hgb5.decision_function(X_traj_san[en_te]), hgb5_temp)
    pb_gb_te_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_cold_bin_san[en_te]) / td_gb + bd_gb, -20.0, 20.0)))
    pb_gb_te_t = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_traj_bin_san[en_te]) / td_gb + bd_gb, -20.0, 20.0)))

    p_ens_te_c = _apply_cls_adj(_blend_probs_5cls(p_db_te_c, p_gb_te_c, best_wc, best_blend_mode), cls_adj_bias)
    p_ens_te_t = _apply_cls_adj(_blend_probs_5cls(p_db_te_t, p_gb_te_t, best_wc, best_blend_mode), cls_adj_bias)

    lo_te_c = _blend_raw_bin_logits(pb_db_te_c, pb_gb_te_c, best_wb) - f0_slope * X_cold[en_te, 88] + f0_intercept
    pb_ens_te_c = 1.0 / (1.0 + np.exp(-np.clip(lo_te_c / bin_post_temp + bin_post_bias, -20.0, 20.0)))

    db_av = te_av_c.numpy()
    ens_cls_c = p_ens_te_c.argmax(-1)
    ens_cls_t = p_ens_te_t.argmax(-1)
    ens_uar_c, ens_per_c = unweighted_average_recall(y_cls[en_te], ens_cls_c, 5)
    ens_uar_t, _ = unweighted_average_recall(y_cls[en_te], ens_cls_t, 5)
    db_only_uar_c, db_only_per = unweighted_average_recall(y_cls[en_te], p_db_te_c.argmax(-1), 5)
    db_ca = concordance_correlation_coefficient(y_av[en_te, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[en_te, 1], db_av[:, 1])
    db_gt_bin = (y_cls[en_te] == 4).astype(np.int64)
    ens_pr_auc = float(average_precision_score(db_gt_bin, pb_ens_te_c))
    ens_auroc = float(roc_auc_score(db_gt_bin, pb_ens_te_c))
    _, ens_lo, ens_hi = speaker_bootstrap_ci(y_cls[en_te], ens_cls_c, spks[en_te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    # Standalone GBDT test metrics for diagnostic comparison
    gb5_uar_c, gb5_per_c = unweighted_average_recall(y_cls[en_te], p_gb_te_c.argmax(-1), 5)

    # IITKGP-SEHSC test
    p_db_hi_c = _softmax_np(hi_lg_c.numpy(), float(db_model.temperature.item()))
    pb_db_hi_c = torch.sigmoid(hi_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    p_gb_hi_c = _softmax_np(hgb5.decision_function(X_cold_san[hi_te]), hgb5_temp)
    pb_gb_hi_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(X_cold_bin_san[hi_te]) / td_gb + bd_gb, -20.0, 20.0)))
    p_ens_hi_c = _apply_cls_adj(_blend_probs_5cls(p_db_hi_c, p_gb_hi_c, best_wc, best_blend_mode), cls_adj_bias)
    lo_hi_c = _blend_raw_bin_logits(pb_db_hi_c, pb_gb_hi_c, best_wb) - f0_slope * X_cold[hi_te, 88] + f0_intercept
    pb_ens_hi_c = 1.0 / (1.0 + np.exp(-np.clip(lo_hi_c / bin_post_temp + bin_post_bias, -20.0, 20.0)))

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
        "baseline_logreg_en_uar_cold": round(b_uar_cold, 4),
        "baseline_logreg_en_uar_traj": round(b_uar_traj, 4),
        "gbdt_standalone_en_uar": round(gb5_uar_c, 4),
        "gbdt_standalone_per_class": {str(k): round(v, 4) for k, v in gb5_per_c.items()},
        "dual_branch_standalone_en_uar": round(db_only_uar_c, 4),
        "dual_branch_standalone_per_class": {str(k): round(v, 4) for k, v in db_only_per.items()},
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4), "valence_ccc": round(db_cv, 4),
            "uar_5class": round(ens_uar_c, 4), "uar_5class_traj": round(ens_uar_t, 4),
            "uar_speaker_ci95": [round(ens_lo, 4), round(ens_hi, 4)],
            "binary_distress_pr_auc": round(ens_pr_auc, 4),
            "binary_distress_auroc": round(ens_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in ens_per_c.items()},
            "distressed_recall_cls4": round(ens_per_c.get(4, 0.0), 4),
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
    print("DUAL-BRANCH v4 + GBDT ENSEMBLE:", json.dumps(db_res, indent=2))


if __name__ == "__main__":
    main()
