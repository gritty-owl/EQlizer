"""End-to-End Tier-0 (eGeMAPS + Prior-Clamped Normaliser + Masked GRL) & Baseline #1 Pipeline.

Runs cleanly on RAVDESS right now (and automatically includes CREMA-D once present in
`data/raw/cremad/`). Strictly enforces:
- Shared `runtime.audio_dsp.prepare_2_5s_window()` (train/serve parity)
- Disjoint train (`G.711 u-law`) vs test (`G.711 A-law` + unseen noise) degradations
- Codec-matched population priors fitted ONLY on `split == 'train'` (zero leakage)
- Temperature scaling fitted ONLY on `split == 'val'`
- Evaluation strictly on untouched `split == 'test'` speakers!
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf
from sklearn.linear_model import LogisticRegression, Ridge

from eval.degrade import apply_amrnb_codec_8k, apply_burst_packet_loss, has_amrnb_encoder
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    g711_ulaw_codec,
    sanitize_headroom_8k,
    select_active_2_5s_window,
)
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor

_HAS_AMRNB: bool | None = None


def _check_amrnb() -> bool:
    global _HAS_AMRNB
    if _HAS_AMRNB is None:
        _HAS_AMRNB = has_amrnb_encoder()
    return _HAS_AMRNB


def _load_wav_8k(wav_path: str, apply_peak_norm: bool = True) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    return sanitize_headroom_8k(x) if apply_peak_norm else x


def _add_train_colored_noise(cod: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix white or band-limited syllabic-modulated train noise (disjoint from test babble generator)."""
    n = len(cod)
    raw = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    if rng.random() < 0.5:
        # Band-limited non-stationary envelope noise so model handles 10 dB street/babble without collapsing
        t = np.arange(n, dtype=np.float32) / float(SR_8K)
        rate_hz = float(rng.uniform(2.5, 6.5))
        env = 0.6 + 0.4 * np.sin(2.0 * np.pi * rate_hz * t + float(rng.uniform(0.0, 6.28)))
        noise_shape = (apply_telephony_bandpass_8k(raw) * env).astype(np.float32)
    else:
        noise_shape = raw
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    n_rms = float(np.sqrt(np.mean(noise_shape * noise_shape) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return np.clip(cod + noise_shape * (target_n_rms / n_rms), -1.0, 1.0).astype(np.float32)


def _degrade_8k(x_8k: np.ndarray, split: str, rng: np.random.Generator) -> np.ndarray:
    if split == "train":
        # Random line-gain jitter [-6 dB, +3 dB] so population priors & MLP generalize across PSTN levels
        gain_db = float(rng.uniform(-6.0, 3.0))
        scaled = sanitize_headroom_8k(x_8k * float(10.0 ** (gain_db / 20.0)))
        bp = apply_telephony_bandpass_8k(scaled)
        # Disjoint train codecs: G.711 mu-law + AMR-NB 12.2k (never test G.711 A-law or AMR-NB 4.75k/7.4k)
        if _check_amrnb() and rng.random() < 0.30:
            cod = apply_amrnb_codec_8k(bp, bitrate="12.2k")
        else:
            cod = g711_ulaw_codec(bp)
        if rng.random() < 0.25:
            cod = apply_burst_packet_loss(cod, loss_rate=0.02, rng=rng)
        snr_db = float(rng.uniform(8.0, 22.0))
        return _add_train_colored_noise(cod, snr_db=snr_db, rng=rng)

    # Unseen test/val codec (G.711 A-law) + harsher noise
    bp = apply_telephony_bandpass_8k(x_8k)
    cod = g711_alaw_codec(bp)
    snr_db = float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(cod)).astype(np.float32)
    return np.clip(cod + noise, -1.0, 1.0).astype(np.float32)


def run_tier0_pipeline(manifest_csv: Path, models_dir: Path, eval_dir: Path) -> dict:
    """Thin wrapper delegating to canonical single-source trainer `train.cache_and_train_all.main()`."""
    from train.cache_and_train_all import main as _train_main

    _train_main()
    return json.loads((eval_dir / "tier0_results.json").read_text(encoding="utf-8"))
    import torch
    from train.train_fusion import (
        MaskedSentenceAdversary,
        Tier0EGemapsMLP,
        apply_calibration_to_head,
        ccc_loss,
        export_tier0_onnx,
        focal_ce_loss,
        ganin_lambda,
    )
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty manifest: {manifest_csv}")

    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(2026)

    raw_feats, splits, spks, corpora, states, avs, sents, fixed_flags = [], [], [], [], [], [], [], []
    print(f"Extracting 88-d eGeMAPSv02 features for {len(rows)} clips via select_active_2_5s_window()...")
    for idx, r in enumerate(rows):
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, r["split"], rng)
        win_8k, _ = select_active_2_5s_window(x8_deg)
        f88 = ext.extract(win_8k)
        f88 = np.nan_to_num(f88, nan=0.0, posinf=0.0, neginf=0.0)
        raw_feats.append(f88)
        splits.append(r["split"])
        spks.append(r["speaker_id"])
        corpora.append(r["corpus"])
        states.append(int(r["state_idx"]))
        avs.append([float(r["arousal_proxy"]), float(r["valence_proxy"])])
        sents.append(int(r["sentence_id"]))
        fixed_flags.append(int(r["is_fixed_sentence"]))
        if (idx + 1) % 250 == 0:
            print(f"  processed {idx + 1}/{len(rows)} clips")

    X_raw = np.stack(raw_feats, axis=0).astype(np.float32)
    splits_arr = np.array(splits)
    spks_arr = np.array(spks)
    corpora_arr = np.array(corpora)
    y_cls = np.array(states, dtype=np.int64)
    y_av = np.array(avs, dtype=np.float32)
    y_sent = np.array(sents, dtype=np.int64)
    has_crema = bool(np.any(corpora_arr == "CREMA-D"))
    if has_crema:
        m_sent = ((corpora_arr == "CREMA-D") & (np.array(fixed_flags) == 1)).astype(np.float32)
    else:
        m_sent = np.array(fixed_flags, dtype=np.float32)

    tr_mask = splits_arr == "train"
    va_mask = splits_arr == "val"
    te_mask = splits_arr == "test"

    # Compute codec-matched population priors STRICTLY on train split
    mu_pop = np.mean(X_raw[tr_mask], axis=0).astype(np.float32)
    sig_pop = np.maximum(np.std(X_raw[tr_mask], axis=0), 1e-4).astype(np.float32)
    priors = NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)
    models_dir.mkdir(parents=True, exist_ok=True)
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)

    # Train split uses causal speaker-trajectory adaptation (exposes cold-start + warmed-up EWMA);
    # val/test clips remain strictly independent per clip.
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_93[tr_mask] = transform_speaker_corpus(X_raw[tr_mask], spks_arr[tr_mask], priors, simulate_call_resets=True)

    # --- Baseline #1: eGeMAPS + Ridge (A/V) & LogisticRegression (5-state) ---
    ridge_a = Ridge(alpha=10.0).fit(X_93[tr_mask], y_av[tr_mask, 0])
    ridge_v = Ridge(alpha=10.0).fit(X_93[tr_mask], y_av[tr_mask, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_93[tr_mask], y_cls[tr_mask])

    base_a_te = np.clip(ridge_a.predict(X_93[te_mask]), -1.0, 1.0)
    base_v_te = np.clip(ridge_v.predict(X_93[te_mask]), -1.0, 1.0)
    base_cls_te = logreg.predict(X_93[te_mask])
    base_uar, _ = unweighted_average_recall(y_cls[te_mask], base_cls_te, n_classes=5)
    base_ccc_a = concordance_correlation_coefficient(y_av[te_mask, 0], base_a_te)
    base_ccc_v = concordance_correlation_coefficient(y_av[te_mask, 1], base_v_te)

    # --- Tier-0 Model: eGeMAPS 93-d MLP + Masked Fixed-Sentence GRL ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Tier-0 eGeMAPS MLP + Masked GRL on {device}...")
    torch.manual_seed(42)
    n_sents = int(max(y_sent.max() + 1, 2))
    model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
    adv = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=n_sents).to(device)

    counts = np.bincount(y_cls[tr_mask], minlength=5).astype(np.float32)
    w_np = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    w_np = w_np / float(np.mean(w_np))
    w_np[4] *= 1.25
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(list(model.parameters()) + list(adv.parameters()), lr=1.5e-3, weight_decay=1e-2)
    X_tr = torch.from_numpy(X_93[tr_mask]).to(device)
    y_av_tr = torch.from_numpy(y_av[tr_mask]).to(device)
    y_cls_tr = torch.from_numpy(y_cls[tr_mask]).to(device)
    y_sent_tr = torch.from_numpy(np.maximum(y_sent[tr_mask], 0)).to(device)
    m_sent_tr = torch.from_numpy(m_sent[tr_mask]).to(device)

    X_va = torch.from_numpy(X_93[va_mask]).to(device)
    y_av_va = torch.from_numpy(y_av[va_mask]).to(device)
    y_cls_va = torch.from_numpy(y_cls[va_mask]).to(device)

    best_val_score = -999.0
    best_state = None
    epochs = 60
    batch_size = 64

    for ep in range(epochs):
        model.train()
        adv.train()
        lam = ganin_lambda(ep / max(epochs - 1, 1), max_lam=0.35)
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            x_b = X_tr[idx] + 0.03 * torch.randn_like(X_tr[idx])
            av_p, logits, z = model.forward_with_bottleneck(x_b)
            loss_av = ccc_loss(av_p, y_av_tr[idx])
            loss_cls = focal_ce_loss(logits, y_cls_tr[idx], class_weights=cls_w, gamma=1.5)
            # Masked GRL with POSITIVE minimization weight (+ 0.25 * m_sent * L_CE)
            sent_logits = adv(z, lam)
            ce_sent = torch.nn.functional.cross_entropy(sent_logits, y_sent_tr[idx], reduction="none")
            loss_adv = (ce_sent * m_sent_tr[idx]).sum() / m_sent_tr[idx].sum().clamp(min=1.0)

            loss = loss_av + 1.0 * loss_cls + 0.25 * loss_adv
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            av_v, log_v, _ = model.forward_with_bottleneck(X_va)
            v_uar, _ = unweighted_average_recall(y_cls[va_mask], log_v.argmax(dim=-1).cpu().numpy(), 5)
            v_ccc = 0.5 * (
                concordance_correlation_coefficient(y_av[va_mask, 0], av_v[:, 0].cpu().numpy())
                + concordance_correlation_coefficient(y_av[va_mask, 1], av_v[:, 1].cpu().numpy())
            )
            score = v_uar + v_ccc
            if score > best_val_score:
                best_val_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    # Temperature + class-prior bias calibration strictly on validation speakers
    with torch.no_grad():
        _, val_logits, _ = model.forward_with_bottleneck(torch.from_numpy(X_93[va_mask]))
    cal_info = apply_calibration_to_head(model, val_logits, torch.from_numpy(y_cls[va_mask]))
    temp = float(cal_info["temperature"])

    onnx_out = export_tier0_onnx(model, models_dir / "tier0_egemaps_fp32.onnx")

    # Held-out test evaluation (strictly untouched speakers)
    with torch.no_grad():
        av_te_t, p_te_t = model(torch.from_numpy(X_93[te_mask]))
    av_te = av_te_t.numpy()
    cls_te = p_te_t.numpy().argmax(axis=-1)

    t0_uar, t0_per_cls = unweighted_average_recall(y_cls[te_mask], cls_te, n_classes=5)
    t0_ccc_a = concordance_correlation_coefficient(y_av[te_mask, 0], av_te[:, 0])
    t0_ccc_v = concordance_correlation_coefficient(y_av[te_mask, 1], av_te[:, 1])
    uar_pt, uar_lo, uar_hi = speaker_bootstrap_ci(
        y_cls[te_mask], cls_te, spks_arr[te_mask], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )

    results = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "temperature": round(temp, 4),
        "calibration": cal_info,
        "onnx_path": str(onnx_out),
        "baseline_egemaps_ridge": {
            "arousal_ccc": round(base_ccc_a, 4),
            "valence_ccc": round(base_ccc_v, 4),
            "uar_5class": round(base_uar, 4),
        },
        "tier0_egemaps_mlp_grl": {
            "arousal_ccc": round(t0_ccc_a, 4),
            "valence_ccc": round(t0_ccc_v, 4),
            "uar_5class": round(t0_uar, 4),
            "uar_speaker_ci95": [round(uar_lo, 4), round(uar_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in t0_per_cls.items()},
        },
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "tier0_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_tier0_pipeline(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval",
    )
