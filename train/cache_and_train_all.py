"""Fast Multi-Core Feature Cache + Full CREMA-D + RAVDESS Training (Tier-0, Dual-Branch & Baseline #1).

Extracts all 7,843 clips (88-d openSMILE eGeMAPSv02 + Native 8 kHz Log-Mel [1, 64, 251])
across 6 CPU workers via shared `runtime.audio_dsp.prepare_2_5s_window()`, caches to
`data/processed/features_cache_8k.npz` (gitignored), then trains on RTX 3050 CUDA:
  1. Baseline #1: eGeMAPS + Ridge (A/V) & LogisticRegression (5-state)
  2. Tier-0: eGeMAPS 93-d Prior-Clamped MLP + CREMA-D-only 12-sentence Masked GRL
  3. Dual-Branch: eGeMAPS 93-d + Native 8 kHz Log-Mel DS-CNN + CREMA-D-only Masked GRL
"""
from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, extract_logmel_8k, prepare_2_5s_window
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k
from train.train_fusion import (
    DualBranchAcousticNet,
    MaskedSentenceAdversary,
    Tier0EGemapsMLP,
    ccc_loss,
    export_dual_branch_onnx,
    export_tier0_onnx,
    fit_temperature_scaling,
    focal_ce_loss,
    ganin_lambda,
)

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None


def _init_worker() -> None:
    global _WORKER_EXT
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)


def _extract_chunk(args: tuple[int, list[dict]]) -> tuple[int, np.ndarray, np.ndarray]:
    chunk_idx, sub_rows = args
    assert _WORKER_EXT is not None
    rng = np.random.default_rng(2026 + chunk_idx * 97)
    egs = np.zeros((len(sub_rows), 88), dtype=np.float32)
    mels = np.zeros((len(sub_rows), 1, 64, 251), dtype=np.float16)
    for i, r in enumerate(sub_rows):
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, r["split"], rng)
        win_8k, _ = prepare_2_5s_window(x8_deg)
        egs[i] = np.nan_to_num(_WORKER_EXT.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0)
        mels[i] = extract_logmel_8k(win_8k).astype(np.float16)
    return chunk_idx, egs, mels


def extract_or_load_cache(manifest_csv: Path, cache_path: Path, n_workers: int = 6):
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if cache_path.exists():
        d = np.load(cache_path)
        if len(d["X_raw"]) == len(rows):
            print(f"Loaded cached features ({len(rows)} clips) from {cache_path}")
            return rows, d["X_raw"].astype(np.float32), d["M_all"].astype(np.float16)

    print(f"Extracting {len(rows)} clips in parallel across {n_workers} workers...")
    t0 = time.perf_counter()
    chunk_size = (len(rows) + n_workers * 4 - 1) // (n_workers * 4)
    chunks = [(i, rows[i * chunk_size : (i + 1) * chunk_size]) for i in range((len(rows) + chunk_size - 1) // chunk_size)]

    eg_parts: dict[int, np.ndarray] = {}
    mel_parts: dict[int, np.ndarray] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        for c_idx, egs, mels in pool.map(_extract_chunk, chunks):
            eg_parts[c_idx] = egs
            mel_parts[c_idx] = mels
            done += len(egs)
            if done % 1500 < chunk_size or done == len(rows):
                print(f"  extracted {done}/{len(rows)} clips ({time.perf_counter() - t0:.1f}s)")

    X_raw = np.concatenate([eg_parts[i] for i in range(len(chunks))], axis=0).astype(np.float32)
    M_all = np.concatenate([mel_parts[i] for i in range(len(chunks))], axis=0).astype(np.float16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X_raw=X_raw, M_all=M_all)
    print(f"Saved feature cache to {cache_path} in {time.perf_counter() - t0:.1f}s")
    return rows, X_raw, M_all


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    rows, X_raw, M_all_f16 = extract_or_load_cache(manifest, cache_file, n_workers=6)

    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_sent = np.array([max(int(r["sentence_id"]), 0) for r in rows], dtype=np.int64)
    # Per-corpus masked GRL: strictly CREMA-D 12 sentences (eliminates corpus discriminator bug!)
    m_crema = ((corpora == "CREMA-D") & (np.array([int(r["is_fixed_sentence"]) for r in rows]) == 1)).astype(np.float32)

    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"

    # Codec-matched population priors strictly from train split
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
    counts = np.bincount(y_cls[tr], minlength=5).astype(np.float32)
    # Square-root dampened inverse-frequency weights (prevents 23:1 calm vs resigned collapse)
    w_np = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    w_np = w_np / float(np.mean(w_np))
    w_np[4] *= 1.25  # Moderate distress boost (constraints.md §5)
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    X_tr_t = torch.from_numpy(X_93[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_sent_tr_t = torch.from_numpy(y_sent[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    X_va_t = torch.from_numpy(X_93[va]).to(device)

    # --- Train Tier-0 (eGeMAPS 93-d MLP + CREMA-D 12-sentence Masked GRL) ---
    print(f"Training Tier-0 on {int(tr.sum())} clips ({device})...")
    torch.manual_seed(42)
    t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
    t0_adv = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
    opt = torch.optim.AdamW(list(t0_model.parameters()) + list(t0_adv.parameters()), lr=1.2e-3, weight_decay=1e-2)

    best_s, best_st = -999.0, None
    for ep in range(45):
        t0_model.train(); t0_adv.train()
        lam = ganin_lambda(ep / 44.0, max_lam=0.40)
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), 128):
            idx = perm[i : i + 128]
            av_p, logits, z = t0_model.forward_with_bottleneck(X_tr_t[idx])
            l_av = ccc_loss(av_p, y_av_tr_t[idx])
            l_cls = focal_ce_loss(logits, y_cls_tr_t[idx], class_weights=cls_w, gamma=1.5)
            ce_s = torch.nn.functional.cross_entropy(t0_adv(z, lam), y_sent_tr_t[idx], reduction="none")
            l_adv = (ce_s * m_crema_tr_t[idx]).sum() / m_crema_tr_t[idx].sum().clamp(min=1.0)
            loss = l_av + 1.0 * l_cls + 0.25 * l_adv
            opt.zero_grad(); loss.backward(); opt.step()
        t0_model.eval()
        with torch.no_grad():
            av_v, log_v, _ = t0_model.forward_with_bottleneck(X_va_t)
            vu, vp = unweighted_average_recall(y_cls[va], log_v.argmax(-1).cpu().numpy(), 5)
            vc = 0.5 * (
                concordance_correlation_coefficient(y_av[va, 0], av_v[:, 0].cpu().numpy())
                + concordance_correlation_coefficient(y_av[va, 1], av_v[:, 1].cpu().numpy())
            )
            if vu + vc + 0.2 * vp.get(4, 0.0) > best_s:
                best_s = vu + vc + 0.2 * vp.get(4, 0.0)
                best_st = {k: v.detach().cpu().clone() for k, v in t0_model.state_dict().items()}
    t0_model.load_state_dict(best_st)
    t0_model.eval().cpu()
    with torch.no_grad():
        _, v_log, _ = t0_model.forward_with_bottleneck(torch.from_numpy(X_93[va]))
    t0_temp = fit_temperature_scaling(v_log, torch.from_numpy(y_cls[va]))
    t0_model.temperature.fill_(t0_temp)
    t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

    with torch.no_grad():
        av_te, p_te = t0_model(torch.from_numpy(X_93[te]))
    t0_cls = p_te.numpy().argmax(-1)
    t0_uar, t0_per = unweighted_average_recall(y_cls[te], t0_cls, 5)
    t0_ca = concordance_correlation_coefficient(y_av[te, 0], av_te[:, 0].numpy())
    t0_cv = concordance_correlation_coefficient(y_av[te, 1], av_te[:, 1].numpy())
    _, t0_lo, t0_hi = speaker_bootstrap_ci(y_cls[te], t0_cls, spks[te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    t0_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "temperature": round(t0_temp, 4), "onnx_path": str(t0_onnx),
        "baseline_egemaps_ridge": {"arousal_ccc": round(b_ccc_a, 4), "valence_ccc": round(b_ccc_v, 4), "uar_5class": round(b_uar, 4)},
        "tier0_egemaps_mlp_grl": {
            "arousal_ccc": round(t0_ca, 4), "valence_ccc": round(t0_cv, 4), "uar_5class": round(t0_uar, 4),
            "uar_speaker_ci95": [round(t0_lo, 4), round(t0_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in t0_per.items()},
        },
    }
    (eval_dir / "tier0_results.json").write_text(json.dumps(t0_res, indent=2), encoding="utf-8")
    print("TIER-0 FULL CREMA-D + RAVDESS:", json.dumps(t0_res, indent=2))

    # --- Train Dual-Branch (eGeMAPS 93-d + Native 8 kHz Log-Mel DS-CNN + Masked GRL) ---
    print(f"Training Dual-Branch on {int(tr.sum())} clips ({device})...")
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(egemaps_dim=93, bottleneck_dim=160, n_classes=5).to(device)
    db_adv = MaskedSentenceAdversary(bottleneck_dim=160, n_sentences=12).to(device)
    opt_db = torch.optim.AdamW(list(db_model.parameters()) + list(db_adv.parameters()), lr=1.0e-3, weight_decay=1.5e-2)
    sched_db = torch.optim.lr_scheduler.CosineAnnealingLR(opt_db, T_max=30)

    M_tr_np = M_all_f16[tr]
    M_va_np = M_all_f16[va]
    M_te_np = M_all_f16[te]

    best_ds, best_dst = -999.0, None
    for ep in range(30):
        db_model.train(); db_adv.train()
        lam = ganin_lambda(ep / 29.0, max_lam=0.40)
        perm = np.random.default_rng(42 + ep).permutation(len(M_tr_np))
        for i in range(0, len(M_tr_np), 64):
            idx_np = perm[i : i + 64]
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_b = torch.from_numpy(M_tr_np[idx_np].astype(np.float32)).to(device)
            av_p, logits, z = db_model.forward_with_bottleneck(X_tr_t[idx_t], mel_b)
            l_av = ccc_loss(av_p, y_av_tr_t[idx_t])
            l_cls = focal_ce_loss(logits, y_cls_tr_t[idx_t], class_weights=cls_w, gamma=1.5)
            ce_s = torch.nn.functional.cross_entropy(db_adv(z, lam), y_sent_tr_t[idx_t], reduction="none")
            l_adv = (ce_s * m_crema_tr_t[idx_t]).sum() / m_crema_tr_t[idx_t].sum().clamp(min=1.0)
            loss = l_av + 1.0 * l_cls + 0.25 * l_adv
            opt_db.zero_grad(); loss.backward(); opt_db.step()
        sched_db.step()

        db_model.eval()
        va_av_l, va_log_l = [], []
        with torch.no_grad():
            for i in range(0, len(M_va_np), 128):
                mb = torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)).to(device)
                av_v, log_v, _ = db_model.forward_with_bottleneck(X_va_t[i : i + 128], mb)
                va_av_l.append(av_v.cpu()); va_log_l.append(log_v.cpu())
        va_av_all = torch.cat(va_av_l, dim=0)
        va_log_all = torch.cat(va_log_l, dim=0)
        vu, vp = unweighted_average_recall(y_cls[va], va_log_all.argmax(-1).numpy(), 5)
        vc = 0.5 * (
            concordance_correlation_coefficient(y_av[va, 0], va_av_all[:, 0].numpy())
            + concordance_correlation_coefficient(y_av[va, 1], va_av_all[:, 1].numpy())
        )
        if vu + vc + 0.2 * vp.get(4, 0.0) > best_ds:
            best_ds = vu + vc + 0.2 * vp.get(4, 0.0)
            best_dst = {k: v.detach().cpu().clone() for k, v in db_model.state_dict().items()}

    db_model.load_state_dict(best_dst)
    db_model.eval().cpu()

    va_log_cpu = []
    with torch.no_grad():
        for i in range(0, len(M_va_np), 128):
            _, lv, _ = db_model.forward_with_bottleneck(torch.from_numpy(X_93[va][i : i + 128]), torch.from_numpy(M_va_np[i : i + 128].astype(np.float32)))
            va_log_cpu.append(lv)
    db_temp = fit_temperature_scaling(torch.cat(va_log_cpu, dim=0), torch.from_numpy(y_cls[va]))
    db_model.temperature.fill_(db_temp)
    db_onnx = export_dual_branch_onnx(db_model, models_dir / "dual_branch_fp32.onnx")

    te_av_l, te_p_l = [], []
    with torch.no_grad():
        for i in range(0, len(M_te_np), 128):
            a_o, p_o = db_model(torch.from_numpy(X_93[te][i : i + 128]), torch.from_numpy(M_te_np[i : i + 128].astype(np.float32)))
            te_av_l.append(a_o); te_p_l.append(p_o)
    db_av = torch.cat(te_av_l, dim=0).numpy()
    db_cls = torch.cat(te_p_l, dim=0).numpy().argmax(-1)
    db_uar, db_per = unweighted_average_recall(y_cls[te], db_cls, 5)
    db_ca = concordance_correlation_coefficient(y_av[te, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[te, 1], db_av[:, 1])
    _, db_lo, db_hi = speaker_bootstrap_ci(y_cls[te], db_cls, spks[te], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)

    old_lat = json.loads((eval_dir / "dual_branch_results.json").read_text(encoding="utf-8")).get("latency_cpu_ms", {})
    db_res = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "temperature": round(db_temp, 4), "onnx_path": str(db_onnx),
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4), "valence_ccc": round(db_cv, 4), "uar_5class": round(db_uar, 4),
            "uar_speaker_ci95": [round(db_lo, 4), round(db_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in db_per.items()},
            "distressed_recall_cls4": round(db_per.get(4, 0.0), 4),
        },
        "latency_cpu_ms": old_lat,
    }
    (eval_dir / "dual_branch_results.json").write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("DUAL-BRANCH FULL CREMA-D + RAVDESS:", json.dumps(db_res, indent=2))


if __name__ == "__main__":
    main()
