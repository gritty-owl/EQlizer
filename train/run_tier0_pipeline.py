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
import torch
from sklearn.linear_model import LogisticRegression, Ridge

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
    prepare_2_5s_window,
)
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.train_fusion import (
    MaskedSentenceAdversary,
    Tier0EGemapsMLP,
    ccc_loss,
    export_tier0_onnx,
    fit_temperature_scaling,
    focal_ce_loss,
    ganin_lambda,
)


def _load_wav_8k(wav_path: str) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x))) if len(x) > 0 else 1.0
    if peak > 1e-6:
        x = (x / peak) * 0.85
    return x


def _degrade_8k(x_8k: np.ndarray, split: str, rng: np.random.Generator) -> np.ndarray:
    bp = apply_telephony_bandpass_8k(x_8k)
    if split == "train":
        cod = g711_ulaw_codec(bp)
        snr_db = float(rng.uniform(12.0, 22.0))
    else:
        # Unseen test codec (G.711 A-law) + harsher noise
        cod = g711_alaw_codec(bp)
        snr_db = float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=len(cod)).astype(np.float32)
    return np.clip(cod + noise, -1.0, 1.0)


def run_tier0_pipeline(manifest_csv: Path, models_dir: Path, eval_dir: Path) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty manifest: {manifest_csv}")

    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(2026)

    raw_feats, splits, spks, states, avs, sents, fixed_flags = [], [], [], [], [], [], []
    print(f"Extracting 88-d eGeMAPSv02 features for {len(rows)} clips via shared prepare_2_5s_window()...")
    for idx, r in enumerate(rows):
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, r["split"], rng)
        win_8k, _ = prepare_2_5s_window(x8_deg)
        f88 = ext.extract(win_8k)
        f88 = np.nan_to_num(f88, nan=0.0, posinf=0.0, neginf=0.0)
        raw_feats.append(f88)
        splits.append(r["split"])
        spks.append(r["speaker_id"])
        states.append(int(r["state_idx"]))
        avs.append([float(r["arousal_proxy"]), float(r["valence_proxy"])])
        sents.append(int(r["sentence_id"]))
        fixed_flags.append(int(r["is_fixed_sentence"]))
        if (idx + 1) % 250 == 0:
            print(f"  processed {idx + 1}/{len(rows)} clips")

    X_raw = np.stack(raw_feats, axis=0).astype(np.float32)
    splits_arr = np.array(splits)
    spks_arr = np.array(spks)
    y_cls = np.array(states, dtype=np.int64)
    y_av = np.array(avs, dtype=np.float32)
    y_sent = np.array(sents, dtype=np.int64)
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

    # Transform clips independently (single-clip prior-clamped normaliser)
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)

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
    cls_w = torch.tensor(counts.sum() / np.maximum(counts * 5.0, 1.0), dtype=torch.float32, device=device)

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
            av_p, logits, z = model.forward_with_bottleneck(X_tr[idx])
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

    # Temperature calibration strictly on validation speakers
    with torch.no_grad():
        _, val_logits, _ = model.forward_with_bottleneck(torch.from_numpy(X_93[va_mask]))
    temp = fit_temperature_scaling(val_logits, torch.from_numpy(y_cls[va_mask]))
    model.temperature.fill_(temp)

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
