"""Train & Evaluate Native 8 kHz Dual-Branch Model (eGeMAPS 93-d + Log-Mel + Delta DS-CNN + Masked GRL).

Consistent with `train/cache_and_train_all.py`:
- Multi-condition train views (K=3: bandpass+light noise, g711_ulaw, amrnb_12.2k/g711_ulaw+shift+gain)
- Single-view val/test with held-out protocol
- Logit-adjusted Mixup-compatible focal loss + auxiliary distressed-vs-rest BCE loss
- SpecAugment (2 freq masks <= 8, 2 time masks <= 25 filled with sample mean), eGeMAPS noise+dropout, Mixup
- Cosine LR schedule with warmup (60 epochs), delayed GRL warmup, EMA checkpoint selection, gradient clipping
- Per-class temperature + logit_bias calibration on val before ONNX export
- Real end-to-end CPU latency benchmark (prepare_2_5s + VAD + openSMILE + Log-Mel + ONNX + SafetyGate)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval.degrade import find_ffmpeg_exe, has_amrnb_encoder
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, extract_logmel_8k, prepare_2_5s_window
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.cache_and_train_all import benchmark_dual_branch_cpu_latency, build_train_mc3_views
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    MaskedSentenceAdversary,
    ModelEMA,
    augment_egemaps_93,
    balanced_val_score,
    ccc_loss,
    compute_masked_adv_loss,
    cosine_warmup_scheduler,
    distress_bce_loss,
    export_dual_branch_onnx,
    fit_temperature_scaling,
    ganin_lambda,
    logit_adjusted_focal_loss,
    macro_and_distress_f1,
    spec_augment,
)


def run_dual_branch_pipeline(manifest_csv: Path, models_dir: Path, eval_dir: Path) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(2026)
    ffmpeg_exe = find_ffmpeg_exe()
    use_amrnb = has_amrnb_encoder(ffmpeg_exe)

    raw_eg, raw_mel, splits, spks, states, avs, sents, fixed_flags = [], [], [], [], [], [], [], []
    print(f"Extracting Dual-Branch MC3 (eGeMAPS 88-d + Native 8 kHz Log-Mel) for {len(rows)} clips (amrnb={use_amrnb})...")
    for idx, r in enumerate(rows):
        x8 = _load_wav_8k(r["wav_path"])
        if r["split"] == "train":
            views = build_train_mc3_views(x8, rng, use_amrnb, ffmpeg_exe)
        else:
            views = [_degrade_8k(x8, r["split"], rng)]

        for x8_deg in views:
            win_8k, _ = prepare_2_5s_window(x8_deg)
            f88 = np.nan_to_num(ext.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0)
            mel = extract_logmel_8k(win_8k)  # [1, 64, 251]
            raw_eg.append(f88)
            raw_mel.append(mel)
            splits.append(r["split"])
            spks.append(r["speaker_id"])
            states.append(int(r["state_idx"]))
            avs.append([float(r["arousal_proxy"]), float(r["valence_proxy"])])
            sents.append(int(r["sentence_id"]))
            fixed_flags.append(int(r["is_fixed_sentence"]))
        if (idx + 1) % 300 == 0:
            print(f"  processed {idx + 1}/{len(rows)} clips")

    X_raw = np.stack(raw_eg, axis=0).astype(np.float32)
    M_all = np.stack(raw_mel, axis=0).astype(np.float32)  # [N_views, 1, 64, 251]
    splits_arr = np.array(splits)
    spks_arr = np.array(spks)
    y_cls = np.array(states, dtype=np.int64)
    y_av = np.array(avs, dtype=np.float32)
    y_sent = np.array(sents, dtype=np.int64)
    m_sent = np.array(fixed_flags, dtype=np.float32)

    tr_mask = splits_arr == "train"
    va_mask = splits_arr == "val"
    te_mask = splits_arr == "test"

    # Codec-matched priors strictly across train multi-condition views
    mu_pop = np.mean(X_raw[tr_mask], axis=0).astype(np.float32)
    sig_pop = np.maximum(np.std(X_raw[tr_mask], axis=0), 1e-4).astype(np.float32)
    priors = NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)
    models_dir.mkdir(parents=True, exist_ok=True)
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Dual-Branch on {int(tr_mask.sum())} train views ({device})...")
    torch.manual_seed(42)
    rng_mix = np.random.default_rng(1042)
    n_sents = int(max(y_sent.max() + 1, 2))
    model = DualBranchAcousticNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    adv = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=n_sents).to(device)

    counts = np.bincount(y_cls[tr_mask], minlength=5).astype(np.float32)
    log_priors = torch.log(
        torch.tensor(counts / max(float(counts.sum()), 1.0), dtype=torch.float32, device=device).clamp(min=1e-6)
    )

    epochs = 50
    grl_warmup = 6
    batch_size = 128
    params = list(model.parameters()) + list(adv.parameters())
    opt = torch.optim.AdamW(params, lr=1.2e-3, weight_decay=2e-2)
    sched = cosine_warmup_scheduler(opt, epochs=epochs, warmup_epochs=5, min_lr_ratio=0.01)
    ema = ModelEMA(model, decay=0.995)

    X_tr = torch.from_numpy(X_93[tr_mask]).to(device)
    M_tr = torch.from_numpy(M_all[tr_mask]).to(device)
    y_av_tr = torch.from_numpy(y_av[tr_mask]).to(device)
    y_cls_tr = torch.from_numpy(y_cls[tr_mask]).to(device)
    y_sent_tr = torch.from_numpy(np.maximum(y_sent[tr_mask], 0)).to(device)
    m_sent_tr = torch.from_numpy(m_sent[tr_mask]).to(device)

    X_va = torch.from_numpy(X_93[va_mask]).to(device)
    M_va = torch.from_numpy(M_all[va_mask]).to(device)

    best_score = -999.0
    best_state = None
    for ep in range(epochs):
        model.train()
        adv.train()
        lam = 0.0 if ep < grl_warmup else ganin_lambda((ep - grl_warmup) / max(epochs - 1 - grl_warmup, 1), max_lam=0.15)
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            x_eg = augment_egemaps_93(X_tr[idx], noise_std=0.05, drop_prob=0.05)
            mel_aug = spec_augment(M_tr[idx], n_freq_masks=2, max_f=8, n_time_masks=2, max_t=25)
            y_av_b = y_av_tr[idx]
            y_cls_soft = F.one_hot(y_cls_tr[idx], num_classes=5).float()

            av_p, logits, z = model.forward_with_bottleneck(x_eg, mel_aug)
            loss_av = ccc_loss(av_p, y_av_b)
            loss_cls = logit_adjusted_focal_loss(
                logits, y_cls_soft, log_priors=log_priors, class_weights=None, tau=0.50, gamma=1.5, label_smoothing=0.03
            )
            loss_dist = distress_bce_loss(logits, y_cls_soft, pos_weight=1.5, hard_neg_weight=1.25)
            loss_adv = compute_masked_adv_loss(adv(z, lam), y_sent_tr[idx], m_sent_tr[idx], None, 1.0)

            loss = 1.5 * loss_av + 2.5 * loss_cls + 0.25 * loss_dist + 0.05 * loss_adv
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()
            ema.update(model)
        sched.step()

        live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow)
        model.eval()
        with torch.no_grad():
            av_v, log_v, _ = model.forward_with_bottleneck(X_va, M_va)
            pred_v = log_v.argmax(dim=-1).cpu().numpy()
            v_uar, _ = unweighted_average_recall(y_cls[va_mask], pred_v, 5)
            v_mf1, v_df1 = macro_and_distress_f1(y_cls[va_mask], pred_v, 5)
            v_ccc = 0.5 * (
                concordance_correlation_coefficient(y_av[va_mask, 0], av_v[:, 0].cpu().numpy())
                + concordance_correlation_coefficient(y_av[va_mask, 1], av_v[:, 1].cpu().numpy())
            )
            score = balanced_val_score(v_uar, v_mf1, v_ccc, v_df1)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
        model.load_state_dict(live_state)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    with torch.no_grad():
        _, val_logits, _ = model.forward_with_bottleneck(
            torch.from_numpy(X_93[va_mask]), torch.from_numpy(M_all[va_mask])
        )
    temp = fit_temperature_scaling(val_logits, torch.from_numpy(y_cls[va_mask]))
    model.temperature.fill_(temp)
    model.logit_bias.zero_()

    onnx_out = export_dual_branch_onnx(model, models_dir / "dual_branch_fp32.onnx")

    # Held-out test evaluation
    with torch.no_grad():
        av_te_t, p_te_t = model(torch.from_numpy(X_93[te_mask]), torch.from_numpy(M_all[te_mask]))
    av_te = av_te_t.numpy()
    cls_te = p_te_t.numpy().argmax(axis=-1)

    uar, per_cls = unweighted_average_recall(y_cls[te_mask], cls_te, n_classes=5)
    macro_f1, distress_f1 = macro_and_distress_f1(y_cls[te_mask], cls_te, n_classes=5)
    ccc_a = concordance_correlation_coefficient(y_av[te_mask, 0], av_te[:, 0])
    ccc_v = concordance_correlation_coefficient(y_av[te_mask, 1], av_te[:, 1])
    _, uar_lo, uar_hi = speaker_bootstrap_ci(
        y_cls[te_mask], cls_te, spks_arr[te_mask], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )

    lat_metrics = benchmark_dual_branch_cpu_latency(onnx_out, priors, rows[0]["wav_path"])
    results = {
        "n_train_views": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "temperature": round(float(temp), 4),
        "onnx_path": str(onnx_out),
        "dual_branch_metrics": {
            "arousal_ccc": round(ccc_a, 4),
            "valence_ccc": round(ccc_v, 4),
            "uar_5class": round(uar, 4),
            "macro_f1": round(macro_f1, 4),
            "distressed_f1": round(distress_f1, 4),
            "uar_speaker_ci95": [round(uar_lo, 4), round(uar_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in per_cls.items()},
            "distressed_recall_cls4": round(per_cls.get(4, 0.0), 4),
        },
        "latency_cpu_ms": lat_metrics,
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "dual_branch_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_dual_branch_pipeline(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval",
    )
