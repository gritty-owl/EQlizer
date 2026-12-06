"""Train & Evaluate Native 8 kHz Dual-Branch Model (eGeMAPS 93-d + Log-Mel DS-CNN + Masked GRL).

Includes:
- Up-weighted distress class focal weight (1.8x on Class 4 per constraints.md §5)
- Disjoint train (G.711 u-law) vs unseen test (G.711 A-law + harsher noise)
- SpecAugment (light time/frequency masking during training only)
- Real end-to-end CPU latency benchmark (prepare_2_5s + VAD + openSMILE + Log-Mel + ONNX + SafetyGate)
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, SobbingSafeVADTracker, extract_logmel_8k, prepare_2_5s_window
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, WindowObservation
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    MaskedSentenceAdversary,
    ccc_loss,
    export_dual_branch_onnx,
    fit_temperature_scaling,
    focal_ce_loss,
    ganin_lambda,
)


def _spec_augment(mel: torch.Tensor) -> torch.Tensor:
    """Light training-only SpecAugment on [B, 1, 64, 251] Log-Mel tensors."""
    out = mel.clone()
    B, _, F, T = out.shape
    for b in range(B):
        f_w = int(torch.randint(0, 9, (1,)).item())
        f0 = int(torch.randint(0, max(F - f_w, 1), (1,)).item())
        if f_w > 0:
            out[b, :, f0 : f0 + f_w, :] = 0.0
        t_w = int(torch.randint(0, 24, (1,)).item())
        t0 = int(torch.randint(0, max(T - t_w, 1), (1,)).item())
        if t_w > 0:
            out[b, :, :, t0 : t0 + t_w] = 0.0
    return out


def run_dual_branch_pipeline(manifest_csv: Path, models_dir: Path, eval_dir: Path) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(2026)

    raw_eg, raw_mel, splits, spks, states, avs, sents, fixed_flags = [], [], [], [], [], [], [], []
    print(f"Extracting Dual-Branch (eGeMAPS 88-d + Native 8 kHz Log-Mel) for {len(rows)} clips...")
    for idx, r in enumerate(rows):
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, r["split"], rng)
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
    M_all = np.stack(raw_mel, axis=0).astype(np.float32)  # [N, 1, 64, 251]
    splits_arr = np.array(splits)
    spks_arr = np.array(spks)
    y_cls = np.array(states, dtype=np.int64)
    y_av = np.array(avs, dtype=np.float32)
    y_sent = np.array(sents, dtype=np.int64)
    m_sent = np.array(fixed_flags, dtype=np.float32)

    tr_mask = splits_arr == "train"
    va_mask = splits_arr == "val"
    te_mask = splits_arr == "test"

    # Codec-matched priors strictly from train split
    mu_pop = np.mean(X_raw[tr_mask], axis=0).astype(np.float32)
    sig_pop = np.maximum(np.std(X_raw[tr_mask], axis=0), 1e-4).astype(np.float32)
    priors = NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)
    models_dir.mkdir(parents=True, exist_ok=True)
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Dual-Branch (eGeMAPS + Log-Mel DS-CNN + Masked GRL) on {device}...")
    torch.manual_seed(42)
    n_sents = int(max(y_sent.max() + 1, 2))
    model = DualBranchAcousticNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    adv = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=n_sents).to(device)

    # Class-balanced focal weights with 1.8x boost on Class 4 (distressed) per constraints.md §5
    counts = np.bincount(y_cls[tr_mask], minlength=5).astype(np.float32)
    w_np = counts.sum() / np.maximum(counts * 5.0, 1.0)
    w_np[4] *= 1.80
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(list(model.parameters()) + list(adv.parameters()), lr=1.2e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)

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
    epochs = 50
    batch_size = 32

    for ep in range(epochs):
        model.train()
        adv.train()
        lam = ganin_lambda(ep / max(epochs - 1, 1), max_lam=0.35)
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            mel_aug = _spec_augment(M_tr[idx])
            av_p, logits, z = model.forward_with_bottleneck(X_tr[idx], mel_aug)
            loss_av = ccc_loss(av_p, y_av_tr[idx])
            loss_cls = focal_ce_loss(logits, y_cls_tr[idx], class_weights=cls_w, gamma=1.5)
            sent_logits = adv(z, lam)
            ce_sent = torch.nn.functional.cross_entropy(sent_logits, y_sent_tr[idx], reduction="none")
            loss_adv = (ce_sent * m_sent_tr[idx]).sum() / m_sent_tr[idx].sum().clamp(min=1.0)
            loss = loss_av + 1.15 * loss_cls + 0.25 * loss_adv
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            av_v, log_v, _ = model.forward_with_bottleneck(X_va, M_va)
            v_uar, v_per = unweighted_average_recall(y_cls[va_mask], log_v.argmax(dim=-1).cpu().numpy(), 5)
            v_ccc = 0.5 * (
                concordance_correlation_coefficient(y_av[va_mask, 0], av_v[:, 0].cpu().numpy())
                + concordance_correlation_coefficient(y_av[va_mask, 1], av_v[:, 1].cpu().numpy())
            )
            # Weight distress recall explicitly in validation model selection
            score = v_uar + v_ccc + 0.35 * v_per.get(4, 0.0)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    with torch.no_grad():
        _, val_logits, _ = model.forward_with_bottleneck(torch.from_numpy(X_93[va_mask]), torch.from_numpy(M_all[va_mask]))
    temp = fit_temperature_scaling(val_logits, torch.from_numpy(y_cls[va_mask]))
    model.temperature.fill_(temp)

    onnx_out = export_dual_branch_onnx(model, models_dir / "dual_branch_fp32.onnx")

    # Held-out test evaluation
    with torch.no_grad():
        av_te_t, p_te_t = model(torch.from_numpy(X_93[te_mask]), torch.from_numpy(M_all[te_mask]))
    av_te = av_te_t.numpy()
    p_te = p_te_t.numpy()
    cls_te = p_te.argmax(axis=-1)

    uar, per_cls = unweighted_average_recall(y_cls[te_mask], cls_te, n_classes=5)
    ccc_a = concordance_correlation_coefficient(y_av[te_mask, 0], av_te[:, 0])
    ccc_v = concordance_correlation_coefficient(y_av[te_mask, 1], av_te[:, 1])
    _, uar_lo, uar_hi = speaker_bootstrap_ci(
        y_cls[te_mask], cls_te, spks_arr[te_mask], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )

    # Real End-to-End CPU Latency Benchmark (prepare_2_5s + VAD + openSMILE + Log-Mel + ONNX + SafetyGate)
    pred_ox = OnnxDualBranchPredictor(onnx_out, n_threads=2)
    vad = SobbingSafeVADTracker(sr=SR_8K)
    norm = PriorClampedNormaliser(priors)
    gate = SafetyGate()
    ctx = GateContext(call_id="BENCH-E2E", borrower_token="SPK_BENCH")
    sample_wav = _load_wav_8k(rows[0]["wav_path"])
    for _ in range(5):
        w8, w16 = prepare_2_5s_window(sample_wav)
        f = ext.extract(w8)
        pred_ox.predict(w8, w16, norm.transform(f))

    e2e_lats = []
    onnx_only_lats = []
    for _ in range(50):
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

    results = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "temperature": round(temp, 4),
        "onnx_path": str(onnx_out),
        "dual_branch_metrics": {
            "arousal_ccc": round(ccc_a, 4),
            "valence_ccc": round(ccc_v, 4),
            "uar_5class": round(uar, 4),
            "uar_speaker_ci95": [round(uar_lo, 4), round(uar_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in per_cls.items()},
            "distressed_recall_cls4": round(per_cls.get(4, 0.0), 4),
        },
        "latency_cpu_ms": {
            "onnx_plus_logmel_p50": round(float(np.percentile(onnx_only_lats, 50)), 2),
            "onnx_plus_logmel_p95": round(float(np.percentile(onnx_only_lats, 95)), 2),
            "full_end_to_end_p50": round(float(np.percentile(e2e_lats, 50)), 2),
            "full_end_to_end_p95": round(float(np.percentile(e2e_lats, 95)), 2),
        },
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
