"""Stage 1 Val-Only Runtime Calibration, Paired Speaker Bootstrap & Issue-1 Entropy Floor.

Performs ZERO retraining and strictly respects split boundaries:
- Part A: Paired speaker-level bootstrap (2,000 draws) on EN test (n=1,217, 18 speakers) for
  diagnostic comparison of LogReg, GBDT, Dual-Branch NN, Linear Blend, and Log-PoE.
- Part B: Val-only runtime ensemble sweep (split == 'val', n=1,580) over blend_mode,
  bin_blend_mode, w_gbdt_cls, w_gbdt_bin, and GBDT temperature scaling (0.7664 vs 1.0).
- Part C (Issue 1): Val-only multi-condition streaming window table through StreamingSession
  to derive entropy_abstain_floor from the 10th-percentile lower tail of true-distress windows,
  evaluate the 2-point floor x {0.88, 0.90} grid on val calls, and check Probe O once.
- Part D: Val-constrained tau sweep (FAR <= 12%, inside 16.51% break-even FAR) + single
  held-out test evaluation reporting Wilson CIs, precision, and separated ROI at 1.5% prevalence.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.call_sim import crossfade_concat, degrade_pstn_mix_8k, is_unambiguous_distress_row
from eval.degrade import (
    add_modulated_babble_noise,
    apply_amrnb_codec_8k,
    degrade_g711_alaw_50_50,
    has_amrnb_encoder,
)
from eval.metrics import compute_bfsi_roi_economics, unweighted_average_recall, wilson_binomial_ci_95
from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    extract_logmel_deltas_8k,
    g711_alaw_codec,
    sanitize_headroom_8k,
    select_active_2_5s_window,
)
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, _normalized_entropy
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def _ece_5class(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == targets).astype(np.float64)
    ece = 0.0
    bounds = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bounds[i], bounds[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def _poe_cls(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    lp = (1.0 - w) * np.log(np.clip(a, 1e-6, 1.0)) + w * np.log(np.clip(b, 1e-6, 1.0))
    lp = lp - lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / np.sum(e, axis=-1, keepdims=True)


def _lin_cls(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    p = (1.0 - w) * np.clip(a, 0.0, 1.0) + w * np.clip(b, 0.0, 1.0)
    return p / np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-9)


def _poe_bin(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    ac = np.clip(a, 1e-6, 1.0 - 1e-6)
    bc = np.clip(b, 1e-6, 1.0 - 1e-6)
    lb = (1.0 - w) * np.log(ac / (1.0 - ac)) + w * np.log(bc / (1.0 - bc))
    return 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))


def _lin_bin(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    return np.clip((1.0 - w) * a + w * b, 0.0, 1.0)


def _rescale_probs_temp(probs: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return probs
    lp = np.log(np.clip(probs, 1e-9, 1.0)) * scale
    lp = lp - lp.max(axis=-1, keepdims=True)
    e = np.exp(lp)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-9)


def _run_nn_gbdt_arrays(
    models_dir: Path,
    X_feat: np.ndarray,
    M_mel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run raw ONNX sub-models on feature arrays (without blending) for fast sweep/bootstrap."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    db_sess = ort.InferenceSession(str(models_dir / "dual_branch_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    g_opts = ort.SessionOptions()
    g_opts.intra_op_num_threads = 1
    g_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    g5_sess = ort.InferenceSession(str(models_dir / "egemaps_gbdt_5cls.onnx"), sess_options=g_opts, providers=["CPUExecutionProvider"])
    gb_sess = ort.InferenceSession(str(models_dir / "egemaps_gbdt_bin.onnx"), sess_options=g_opts, providers=["CPUExecutionProvider"])

    n = len(X_feat)
    p_nn = np.zeros((n, 5), dtype=np.float64)
    pb_nn = np.zeros(n, dtype=np.float64)
    p_g5 = np.zeros((n, 5), dtype=np.float64)
    pb_gb = np.zeros(n, dtype=np.float64)

    for i in range(n):
        eg = X_feat[i : i + 1].astype(np.float32)
        mel = M_mel[i : i + 1].astype(np.float32)
        outs = db_sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        p_nn[i] = outs[1][0]
        pb_nn[i] = float(outs[2][0, 0])
        p_g5[i] = g5_sess.run(None, {"egemaps_93": eg})[0][0]
        pb_gb[i] = float(gb_sess.run(None, {"egemaps_93": eg})[0][0, 0])
    return p_nn, pb_nn, p_g5, pb_gb


def run_part_a_paired_bootstrap(
    root: Path,
    rows: list[dict],
    X_raw: np.ndarray,
    M_all: np.ndarray,
    priors: NormaliserPriors,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Part A: Paired speaker-level bootstrap on EN held-out test (18 unseen speakers)."""
    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)

    en_tr = (splits == "train") & (corpora != "IITKGP-SEHSC")
    en_te = (splits == "test") & (corpora != "IITKGP-SEHSC")

    X_tr_traj = transform_speaker_corpus(X_raw[en_tr], spks[en_tr], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    X_te_traj = transform_speaker_corpus(X_raw[en_te], spks[en_te], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)
    X_te_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw[en_te]], axis=0)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr_traj, y_cls[en_tr])
    lr_pred_traj = logreg.predict(X_te_traj)
    lr_pred_cold = logreg.predict(X_te_cold)

    p_nn, pb_nn, p_g5, pb_gb = _run_nn_gbdt_arrays(root / "models", X_te_traj, M_all[en_te])
    ens_cfg = json.loads((root / "models" / "ensemble_config.json").read_text(encoding="utf-8"))
    wc = float(ens_cfg.get("w_gbdt_cls", 0.55))
    wb = float(ens_cfg.get("w_gbdt_bin", 0.65))

    p_poe = _poe_cls(p_nn, p_g5, wc)
    p_lin = _lin_cls(p_nn, p_g5, wc)
    pb_poe = _poe_bin(pb_nn, pb_gb, wb)
    pb_lin = _lin_bin(pb_nn, pb_gb, wb)

    yt = y_cls[en_te]
    yt_bin = (yt == 4).astype(np.int64)
    te_spks = spks[en_te]
    uniq_spk = np.unique(te_spks)
    spk_idx = {s: np.flatnonzero(te_spks == s) for s in uniq_spk}

    preds = {
        "logreg_traj": lr_pred_traj,
        "gbdt_standalone": p_g5.argmax(-1),
        "dual_branch_nn": p_nn.argmax(-1),
        "linear_blend": p_lin.argmax(-1),
        "log_poe_blend": p_poe.argmax(-1),
    }
    bin_scores = {
        "dual_branch_nn_bin": pb_nn,
        "gbdt_bin": pb_gb,
        "log_poe_bin": pb_poe,
        "linear_bin": pb_lin,
    }

    rng = np.random.default_rng(seed)
    uar_boots: dict[str, list[float]] = {k: [] for k in preds}
    pr_boots: dict[str, list[float]] = {k: [] for k in bin_scores}

    for _ in range(n_boot):
        sampled = rng.choice(uniq_spk, size=len(uniq_spk), replace=True)
        idx = np.concatenate([spk_idx[s] for s in sampled])
        yt_b = yt[idx]
        yb_b = yt_bin[idx]
        for k, pr in preds.items():
            uar_boots[k].append(unweighted_average_recall(yt_b, pr[idx], 5)[0])
        if len(np.unique(yb_b)) > 1:
            for k, sc in bin_scores.items():
                pr_boots[k].append(float(average_precision_score(yb_b, sc[idx])))

    def _ci(vals: list[float]) -> list[float]:
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def _paired(a: list[float], b: list[float]) -> dict:
        d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
        p_two = min(1.0, 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0))))
        return {
            "point_diff": round(float(np.mean(d)), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "two_sided_p": round(p_two, 4),
            "significant_at_0_05": bool(float(np.percentile(d, 2.5)) > 0.0 or float(np.percentile(d, 97.5)) < 0.0),
        }

    models_summary = {}
    for k, pr in preds.items():
        pt, per = unweighted_average_recall(yt, pr, 5)
        models_summary[k] = {
            "point_uar": round(pt, 4),
            "ci95": _ci(uar_boots[k]),
            "resigned_recall": round(float(per.get(3, 0.0)), 4),
            "distressed_recall": round(float(per.get(4, 0.0)), 4),
        }
    models_summary["logreg_cold_point_uar"] = round(unweighted_average_recall(yt, lr_pred_cold, 5)[0], 4)

    bin_summary = {}
    for k, sc in bin_scores.items():
        bin_summary[k] = {
            "point_pr_auc": round(float(average_precision_score(yt_bin, sc)), 4),
            "point_auroc": round(float(roc_auc_score(yt_bin, sc)), 4),
            "pr_auc_ci95": _ci(pr_boots[k]),
        }

    paired_uar = {
        "gbdt_vs_logreg": _paired(uar_boots["gbdt_standalone"], uar_boots["logreg_traj"]),
        "log_poe_vs_logreg": _paired(uar_boots["log_poe_blend"], uar_boots["logreg_traj"]),
        "linear_vs_logreg": _paired(uar_boots["linear_blend"], uar_boots["logreg_traj"]),
        "linear_vs_log_poe": _paired(uar_boots["linear_blend"], uar_boots["log_poe_blend"]),
        "gbdt_vs_dual_branch_nn": _paired(uar_boots["gbdt_standalone"], uar_boots["dual_branch_nn"]),
    }
    paired_bin_pr = {
        "nn_vs_gbdt_bin": _paired(pr_boots["dual_branch_nn_bin"], pr_boots["gbdt_bin"]),
        "log_poe_bin_vs_nn": _paired(pr_boots["log_poe_bin"], pr_boots["dual_branch_nn_bin"]),
        "linear_bin_vs_nn": _paired(pr_boots["linear_bin"], pr_boots["dual_branch_nn_bin"]),
    }
    return {
        "n_clips_en_test": int(en_te.sum()),
        "n_speakers_en_test": int(len(uniq_spk)),
        "n_boot": n_boot,
        "models_5class_uar": models_summary,
        "models_binary_distress": bin_summary,
        "paired_delta_uar": paired_uar,
        "paired_delta_binary_pr_auc": paired_bin_pr,
    }


def run_part_b_val_ensemble_sweep(
    root: Path,
    rows: list[dict],
    X_raw: np.ndarray,
    M_all: np.ndarray,
    priors: NormaliserPriors,
) -> dict:
    """Part B: Strictly val-only runtime sweep over blend_mode, w_gbdt_cls, w_gbdt_bin, T_gbdt."""
    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    genders = np.array([str(r.get("gender", "unknown")).lower() for r in rows])
    raw_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)

    va = splits == "val"
    va_en = corpora[va] != "IITKGP-SEHSC"
    va_hi = corpora[va] == "IITKGP-SEHSC"
    va_hi_neu = va_hi & (raw_emos[va] == "neutral")
    va_hi_ns = va_hi & np.isin(raw_emos[va], ["neutral", "sad"])
    va_hi_ns_y = (raw_emos[va][va_hi_ns] == "sad").astype(np.int64)

    y_bin_va = np.zeros(int(va.sum()), dtype=np.float32)
    for i, r in enumerate(r for r, keep in zip(rows, va) if keep):
        if r["corpus"] == "IITKGP-SEHSC":
            emo = str(r.get("raw_emotion", "")).lower()
            y_bin_va[i] = 1.0 if emo == "sad" else (-1.0 if emo == "fearful" else 0.0)
        else:
            y_bin_va[i] = 1.0 if int(r["state_idx"]) == 4 else 0.0
    va_bin_valid = y_bin_va >= 0.0
    va_bin_gt = (y_bin_va[va_bin_valid] >= 0.5).astype(np.int64)
    va_en_bin_gt = (y_cls[va][va_en] == 4).astype(np.int64)
    va_m_dis = va_en & (y_cls[va] == 4) & (genders[va] == "male")
    va_f_dis = va_en & (y_cls[va] == 4) & (genders[va] == "female")

    X_va_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw[va]], axis=0)
    X_va_traj = transform_speaker_corpus(X_raw[va], spks[va], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)

    p_nn_c, pb_nn_c, p_g5_c, pb_gb_c = _run_nn_gbdt_arrays(root / "models", X_va_cold, M_all[va])
    p_nn_t, pb_nn_t, p_g5_t, pb_gb_t = _run_nn_gbdt_arrays(root / "models", X_va_traj, M_all[va])

    base_t = float(json.loads((root / "models" / "ensemble_config.json").read_text(encoding="utf-8")).get("gbdt5_temperature", 0.7664))
    y_en_va = y_cls[va][va_en]

    cls_candidates = []
    for blend_mode in ("log_poe", "linear"):
        for t_target in (base_t, 1.0):
            t_scale = base_t / t_target
            g5_c = _rescale_probs_temp(p_g5_c, t_scale)
            g5_t = _rescale_probs_temp(p_g5_t, t_scale)
            fn = _lin_cls if blend_mode == "linear" else _poe_cls
            for wc in (0.40, 0.50, 0.55, 0.65, 0.75):
                pc = fn(p_nn_c, g5_c, wc)
                pt = fn(p_nn_t, g5_t, wc)
                uc, per_c = unweighted_average_recall(y_en_va, pc[va_en].argmax(-1), 5)
                ut, per_t = unweighted_average_recall(y_en_va, pt[va_en].argmax(-1), 5)
                uar_avg = 0.5 * (uc + ut)
                res_rec = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
                ece_avg = 0.5 * (_ece_5class(pc[va_en], y_en_va) + _ece_5class(pt[va_en], y_en_va))
                neu_calm = 0.5 * (float(np.mean(pc[va_hi_neu].argmax(-1) == 0)) + float(np.mean(pt[va_hi_neu].argmax(-1) == 0)))
                neu_ang = 0.5 * (float(np.mean(pc[va_hi_neu].argmax(-1) == 2)) + float(np.mean(pt[va_hi_neu].argmax(-1) == 2)))
                neu_dis = 0.5 * (float(np.mean(pc[va_hi_neu].argmax(-1) == 4)) + float(np.mean(pt[va_hi_neu].argmax(-1) == 4)))
                obj = uar_avg + 0.15 * res_rec + 0.15 * neu_calm - 0.15 * neu_ang - 0.20 * neu_dis - 0.25 * max(ece_avg - 0.08, 0.0)
                cls_candidates.append(
                    {
                        "blend_mode": blend_mode,
                        "t_gbdt_target": round(t_target, 4),
                        "gbdt5_runtime_temp_scale": round(t_scale, 4),
                        "w_gbdt_cls": wc,
                        "val_en_uar_avg": round(uar_avg, 4),
                        "val_en_uar_cold": round(uc, 4),
                        "val_en_uar_traj": round(ut, 4),
                        "val_resigned_rec": round(res_rec, 4),
                        "val_en_ece": round(ece_avg, 4),
                        "val_hi_neu_to_calm": round(neu_calm, 4),
                        "val_hi_neu_to_angry": round(neu_ang, 4),
                        "val_hi_neu_to_distressed": round(neu_dis, 4),
                        "objective": round(obj, 4),
                    }
                )
    cls_candidates.sort(key=lambda r: -r["objective"])
    best_cls = cls_candidates[0]

    bin_candidates = []
    for bin_mode in ("log_poe", "linear"):
        fn_b = _lin_bin if bin_mode == "linear" else _poe_bin
        for wb in (0.0, 0.20, 0.35, 0.50, 0.65):
            bc = fn_b(pb_nn_c, pb_gb_c, wb)
            bt = fn_b(pb_nn_t, pb_gb_t, wb)
            en_pr = 0.5 * (float(average_precision_score(va_en_bin_gt, bc[va_en])) + float(average_precision_score(va_en_bin_gt, bt[va_en])))
            en_auc = 0.5 * (float(roc_auc_score(va_en_bin_gt, bc[va_en])) + float(roc_auc_score(va_en_bin_gt, bt[va_en])))
            all_pr = 0.5 * (float(average_precision_score(va_bin_gt, bc[va_bin_valid])) + float(average_precision_score(va_bin_gt, bt[va_bin_valid])))
            hi_ns_auc = 0.5 * (float(roc_auc_score(va_hi_ns_y, bc[va_hi_ns])) + float(roc_auc_score(va_hi_ns_y, bt[va_hi_ns])))
            m_rec = float(np.mean(bt[va_m_dis] >= 0.25)) if np.any(va_m_dis) else 0.0
            f_rec = float(np.mean(bt[va_f_dis] >= 0.25)) if np.any(va_f_dis) else 0.0
            gap = abs(m_rec - f_rec)
            obj_b = en_pr + 0.35 * hi_ns_auc - 0.10 * gap
            bin_candidates.append(
                {
                    "bin_blend_mode": bin_mode,
                    "w_gbdt_bin": wb,
                    "val_en_pr_auc": round(en_pr, 4),
                    "val_en_auroc": round(en_auc, 4),
                    "val_all_pr_auc": round(all_pr, 4),
                    "val_hi_sad_vs_neu_auroc": round(hi_ns_auc, 4),
                    "val_en_male_rec_at_025": round(m_rec, 4),
                    "val_en_female_rec_at_025": round(f_rec, 4),
                    "val_en_gender_gap_at_025": round(gap, 4),
                    "objective": round(obj_b, 4),
                }
            )
    bin_candidates.sort(key=lambda r: -r["objective"])
    best_bin = bin_candidates[0]

    return {
        "n_val": int(va.sum()),
        "n_val_en": int(va_en.sum()),
        "n_val_hi": int(va_hi.sum()),
        "cls_objective": "en_uar_avg + 0.15*resigned_rec + 0.15*hi_neu_calm - 0.15*hi_neu_ang - 0.20*hi_neu_dis - 0.25*max(ece-0.08,0)",
        "bin_objective": "en_pr_auc + 0.35*hi_sad_vs_neu_auroc - 0.10*abs(m_rec_025 - f_rec_025)",
        "selected_cls": best_cls,
        "selected_bin": best_bin,
        "top5_cls": cls_candidates[:5],
        "top5_bin": bin_candidates[:5],
        "all_cls_count": len(cls_candidates),
        "all_bin_count": len(bin_candidates),
    }


def run_v52_paired_bootstrap(
    root: Path,
    rows: list[dict],
    X_raw: np.ndarray,
    M_all: np.ndarray,
    priors: NormaliserPriors,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Reproducible 2,000-draw paired speaker-cluster bootstrap for promoted ensemble on EN test (18 unseen speakers)."""
    import onnxruntime as ort

    models_dir = root / "models"
    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)

    en_tr = (splits == "train") & (corpora != "IITKGP-SEHSC")
    en_te = (splits == "test") & (corpora != "IITKGP-SEHSC")
    en_te_idx = np.flatnonzero(en_te)

    X_tr_traj = transform_speaker_corpus(X_raw[en_tr], spks[en_tr], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    X_te_traj = transform_speaker_corpus(X_raw[en_te], spks[en_te], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)
    X_te_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw[en_te]], axis=0)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_tr_traj, y_cls[en_tr])
    lr_cold_pred = logreg.predict(X_te_cold)
    lr_traj_pred = logreg.predict(X_te_traj)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s_base = ort.InferenceSession(str(models_dir / "dual_branch_fp32.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    aux_path = models_dir / "dual_branch_stage_c_fp32.onnx"
    s_aux = ort.InferenceSession(str(aux_path), sess_options=so, providers=["CPUExecutionProvider"]) if aux_path.exists() else None
    v52_pred = OnnxDualBranchPredictor(models_dir / "dual_branch_fp32.onnx", n_threads=4)

    n = len(en_te_idx)
    p_base = np.zeros((n, 5), dtype=np.float64)
    pb_base = np.zeros(n, dtype=np.float64)
    p_aux = np.zeros((n, 5), dtype=np.float64)
    pb_aux = np.zeros(n, dtype=np.float64)
    p_v52 = np.zeros((n, 5), dtype=np.float64)
    pb_v52 = np.zeros(n, dtype=np.float64)

    use_ssl_v = bool(getattr(v52_pred, "has_ssl_specialist", False))
    ext_v = OpenSmileEGemapsExtractor(SR_8K) if use_ssl_v else None
    rng_ssl_v = np.random.default_rng(3026)
    aligned_wav = False
    for k, gi in enumerate(en_te_idx):
        if use_ssl_v and ext_v is not None and Path(rows[gi]["wav_path"]).exists():
            aligned_wav = True
            w8_v, w16_v = degrade_g711_alaw_50_50(
                _load_wav_8k(rows[gi]["wav_path"], apply_peak_norm=False),
                is_clean=(k % 2 == 0),
                rng=rng_ssl_v,
            )
            f88_v = np.nan_to_num(ext_v.extract(w8_v), nan=0.0)
            n93_v = PriorClampedNormaliser(priors).transform(f88_v, is_voiced=True)
            mel_v = extract_logmel_deltas_8k(w8_v)[None, :, :, :]
            eg = n93_v.reshape(1, 93).astype(np.float32)
            mel = mel_v.astype(np.float32)
            _, _, p5_v, pb_v = v52_pred.predict_from_features(n93_v, mel_v[0], win_16k=w16_v)
        else:
            eg = X_te_cold[k : k + 1].astype(np.float32)
            mel = M_all[gi : gi + 1].astype(np.float32)
            w16_v = None
            if use_ssl_v:
                _, w16_v = degrade_g711_alaw_50_50(
                    _load_wav_8k(rows[gi]["wav_path"], apply_peak_norm=False),
                    is_clean=(k % 2 == 0),
                    rng=rng_ssl_v,
                )
            _, _, p5_v, pb_v = v52_pred.predict_from_features(X_te_cold[k], M_all[gi], win_16k=w16_v)

        o_b = s_base.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        p_base[k] = o_b[1][0]
        pb_base[k] = float(o_b[2].reshape(-1)[0])
        if s_aux is not None:
            o_a = s_aux.run(None, {"egemaps_93": eg, "logmel_8k": mel})
            p_aux[k] = o_a[1][0]
            pb_aux[k] = float(o_a[2].reshape(-1)[0])
        p_v52[k] = p5_v
        pb_v52[k] = float(pb_v)

    yt = y_cls[en_te]
    yt_bin = (yt == 4).astype(np.int64)
    te_spks = spks[en_te]
    uniq_spk = np.unique(te_spks)
    spk_idx = {s: np.flatnonzero(te_spks == s) for s in uniq_spk}

    preds = {
        "logreg_cold": lr_cold_pred,
        "logreg_traj": lr_traj_pred,
        "base_db_v41": p_base.argmax(-1),
        "v52_ensemble": p_v52.argmax(-1),
    }
    bin_scores = {
        "base_db_v41_bin": pb_base,
        "v52_ensemble_bin": pb_v52,
    }
    if s_aux is not None:
        preds["stage_c_db"] = p_aux.argmax(-1)
        bin_scores["stage_c_db_bin"] = pb_aux

    rng = np.random.default_rng(seed)
    uar_boots: dict[str, list[float]] = {k: [] for k in preds}
    pr_boots: dict[str, list[float]] = {k: [] for k in bin_scores}

    for _ in range(n_boot):
        sampled = rng.choice(uniq_spk, size=len(uniq_spk), replace=True)
        idx = np.concatenate([spk_idx[s] for s in sampled])
        yt_b = yt[idx]
        yb_b = yt_bin[idx]
        for k, pr in preds.items():
            uar_boots[k].append(unweighted_average_recall(yt_b, pr[idx], 5)[0])
        if len(np.unique(yb_b)) > 1:
            for k, sc in bin_scores.items():
                pr_boots[k].append(float(average_precision_score(yb_b, sc[idx])))

    def _ci(vals: list[float]) -> list[float]:
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def _paired(a: list[float], b: list[float]) -> dict:
        d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
        p_two = min(1.0, 2.0 * min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0))))
        return {
            "point_diff": round(float(np.mean(d)), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "two_sided_p": round(p_two, 4),
            "significant_at_0_05": bool(float(np.percentile(d, 2.5)) > 0.0 or float(np.percentile(d, 97.5)) < 0.0),
        }

    models_summary = {}
    for k, pr in preds.items():
        pt, per = unweighted_average_recall(yt, pr, 5)
        models_summary[k] = {
            "point_uar": round(pt, 4),
            "ci95": _ci(uar_boots[k]),
            "resigned_recall": round(float(per.get(3, 0.0)), 4),
            "distressed_recall": round(float(per.get(4, 0.0)), 4),
        }

    bin_summary = {
        k: {
            "point_pr_auc": round(float(average_precision_score(yt_bin, sc)), 4),
            "point_auroc": round(float(roc_auc_score(yt_bin, sc)), 4),
            "pr_auc_ci95": _ci(pr_boots[k]),
        }
        for k, sc in bin_scores.items()
    }

    paired_uar = {
        "v52_vs_logreg": _paired(uar_boots["v52_ensemble"], uar_boots["logreg_cold"]),
        "v52_vs_logreg_traj": _paired(uar_boots["v52_ensemble"], uar_boots["logreg_traj"]),
        "v52_vs_base_db": _paired(uar_boots["v52_ensemble"], uar_boots["base_db_v41"]),
        "base_db_vs_logreg": _paired(uar_boots["base_db_v41"], uar_boots["logreg_cold"]),
    }
    if s_aux is not None:
        paired_uar["v52_vs_stage_c_db"] = _paired(uar_boots["v52_ensemble"], uar_boots["stage_c_db"])

    v52_pred.close()
    return {
        "n_clips_en_test": int(en_te.sum()),
        "n_speakers_en_test": int(len(uniq_spk)),
        "n_boot": n_boot,
        "eval_normaliser_mode": "per_clip_cold_start_zero_cross_clip_leakage",
        "branch_noise_alignment": "shared_waveform_aligned" if aligned_wav else "cached_features_no_ssl",
        "models_5class_uar": models_summary,
        "models_binary_distress": bin_summary,
        "paired_delta_uar": paired_uar,
    }


def _build_val_call_specs(manifest_csv: Path, n_calls_per_class: int = 34, clips_per_call: int = 6, seed: int = 101) -> list[dict]:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        flag = is_unambiguous_distress_row(r)
        if flag is None:
            continue
        by_spk[r["speaker_id"]]["distress" if flag else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    rng = np.random.default_rng(seed)
    specs = []
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]
            clip_entries = []
            for k in range(clips_per_call):
                use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                clip_entries.append((row["wav_path"], use_d))
            specs.append(
                {
                    "call_id": f"VAL-{call_type}-{c_idx:02d}",
                    "speaker_id": spk,
                    "call_type": call_type,
                    "c_idx": c_idx,
                    "clips": clip_entries,
                }
            )
    return specs


def _stream_val_condition_worker(args: tuple[str, list[dict], str]) -> tuple[str, list[dict]]:
    """Worker streaming all val calls for one acoustic condition through real StreamingSession."""
    cond, call_specs, temp_model_dir = args
    mdir = Path(temp_model_dir)
    priors_d = np.load(mdir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxDualBranchPredictor(mdir / "dual_branch_fp32.onnx", n_threads=1, use_ensemble=True)
    ext = OpenSmileEGemapsExtractor(SR_8K)
    rng = np.random.default_rng(2026 + abs(hash(cond)) % 10_000)
    use_amr = has_amrnb_encoder()

    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)
    # Disable entropy abstention during raw window collection so we record raw norm_ent & p_distress
    cfg_raw = GateConfig(tau_distress=0.55, tau_hi=0.85, max_norm_entropy=1.01)

    call_records = []
    for spec in call_specs:
        bp_clips = []
        onset_sec: float | None = None
        cur_samples = 0
        for k, (wpath, is_d) in enumerate(spec["clips"]):
            x = apply_telephony_bandpass_8k(sanitize_headroom_8k(_load_wav_8k(wpath, apply_peak_norm=False)))
            if k == 0:
                onset_samples = 0
                cur_samples = len(x)
            else:
                overlap = min(fade_n, cur_samples // 2, len(x) // 2)
                onset_samples = cur_samples - overlap
                cur_samples = cur_samples + len(x) - overlap
            if is_d and onset_sec is None:
                onset_sec = onset_samples / float(SR_8K)
            bp_clips.append(x)

        call_pcm = crossfade_concat(bp_clips, fade_ms=fade_ms, sr=SR_8K)
        if cond == "clean_8k":
            deg_pcm = call_pcm
        elif cond == "g711_alaw_clean":
            cod = g711_alaw_codec(call_pcm)
            snr = float(rng.uniform(28.0, 36.0))
            s_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
            deg_pcm = np.clip(cod + rng.normal(0.0, s_rms / (10.0 ** (snr / 20.0)), size=len(cod)).astype(np.float32), -1.0, 1.0)
        elif cond == "g711_alaw_noisy":
            cod = g711_alaw_codec(call_pcm)
            snr = float(rng.uniform(8.0, 16.0))
            s_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
            deg_pcm = np.clip(cod + rng.normal(0.0, s_rms / (10.0 ** (snr / 20.0)), size=len(cod)).astype(np.float32), -1.0, 1.0)
        elif cond == "amrnb_12.2k_pink15db":
            cod = apply_amrnb_codec_8k(call_pcm, bitrate="12.2k") if use_amr else g711_alaw_codec(call_pcm)
            deg_pcm = add_modulated_babble_noise(cod, snr_db=15.0, rng=rng)
        elif cond == "amrnb_7.4k_pink12db":
            cod = apply_amrnb_codec_8k(call_pcm, bitrate="7.4k") if use_amr else g711_alaw_codec(call_pcm)
            deg_pcm = add_modulated_babble_noise(cod, snr_db=12.0, rng=rng)
        elif cond == "amrnb_4.75k_babble10db":
            cod = apply_amrnb_codec_8k(call_pcm, bitrate="4.75k") if use_amr else g711_alaw_codec(call_pcm)
            deg_pcm = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)
        else:
            raise ValueError(f"Unknown condition {cond}")

        store = DPDPAuditStore(":memory:")
        ctx = GateContext(call_id=spec["call_id"], borrower_token=spec["speaker_id"])
        win_rows = []
        with StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=pred,
            egemaps_extractor=ext,
            normaliser_priors=priors,
            gate_cfg=cfg_raw,
            apply_dsp=False,
            skip_inference_after_terminal_latch=False,
        ) as sess:
            for s in range(len(deg_pcm) // SR_8K):
                out = sess.step_1s(deg_pcm[s * SR_8K : (s + 1) * SR_8K])
                obs = out.observation
                p_dis = float(obs.distress_prob) if obs.distress_prob is not None else float(obs.probs[4])
                win_rows.append(
                    {
                        "t_sec": float(obs.t_sec),
                        "voiced_ratio": float(obs.voiced_ratio),
                        "snr_db": float(obs.snr_db),
                        "arousal": float(obs.arousal),
                        "valence": float(obs.valence),
                        "probs": obs.probs,
                        "norm_ent": float(_normalized_entropy(obs.probs)),
                        "p_distress": p_dis,
                        "is_distress_win": bool(spec["call_type"] == "distress" and onset_sec is not None and obs.t_sec > onset_sec),
                    }
                )
        store.close()
        call_records.append(
            {
                "call_id": spec["call_id"],
                "call_type": spec["call_type"],
                "onset_sec": onset_sec,
                "windows": win_rows,
            }
        )
    return cond, call_records


def _eval_abstention_on_calls(
    call_records: list[dict],
    entropy_floor: float,
    max_norm_entropy: float,
    min_snr_db: float = 5.0,
    max_abstain_streak: int = 8,
    tau_distress: float = 0.35,
    tau_hi: float = 0.70,
    k_hits: int = 3,
    n_window: int = 5,
) -> dict:
    calm_calls = [c for c in call_records if c["call_type"] == "non_distress"]
    dis_calls = [c for c in call_records if c["call_type"] == "distress"]

    def _sim_call(c: dict) -> tuple[bool, bool]:
        abstain_streak = 0
        hist: deque[float] = deque(maxlen=n_window)
        hi_streak = 0
        latched_unc = False
        latched_dis = False
        for w in c["windows"]:
            if w["voiced_ratio"] < 0.15:
                continue
            p_d = w["p_distress"]
            if p_d >= tau_distress:
                abstain_streak = 0
                hist.append(p_d)
                hi_streak = hi_streak + 1 if p_d >= tau_hi else 0
                if sum(1 for p in hist if p >= tau_distress) >= k_hits or hi_streak >= 2:
                    latched_dis = True
                    break
            else:
                abstain_ent = w["norm_ent"] > max_norm_entropy and p_d >= entropy_floor
                if w["snr_db"] < min_snr_db or abstain_ent:
                    hi_streak = 0
                    abstain_streak += 1
                    if abstain_streak >= max_abstain_streak:
                        latched_unc = True
                        break
                else:
                    abstain_streak = 0
                    hist.append(p_d)
                    hi_streak = 0
        return latched_unc, latched_dis

    calm_unc = sum(1 for c in calm_calls if _sim_call(c)[0])
    dis_res = [_sim_call(c) for c in dis_calls]
    dis_unc = sum(1 for u, _ in dis_res if u)
    dis_rec = sum(1 for _, d in dis_res if d)
    n_c = len(calm_calls)
    n_d = len(dis_calls)
    return {
        "n_calm": n_c,
        "calm_unc_latches": calm_unc,
        "calm_unc_rate": round(calm_unc / max(n_c, 1), 4),
        "calm_unc_ci95": list(wilson_binomial_ci_95(calm_unc, n_c)),
        "n_distress": n_d,
        "distress_unc_suppressed": dis_unc,
        "distress_recall": round(dis_rec / max(n_d, 1), 4),
    }


def run_part_c_entropy_floor(
    root: Path,
    temp_model_dir: Path,
) -> dict:
    """Part C (Issue 1): Val-only streaming window table & true-distress lower-tail floor."""
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    call_specs = _build_val_call_specs(manifest, n_calls_per_class=34, clips_per_call=6, seed=101)
    conditions = (
        "clean_8k",
        "g711_alaw_clean",
        "g711_alaw_noisy",
        "amrnb_12.2k_pink15db",
        "amrnb_7.4k_pink12db",
        "amrnb_4.75k_babble10db",
    )
    tasks = [(c, call_specs, str(temp_model_dir)) for c in conditions]
    cond_calls: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=min(6, len(conditions))) as pool:
        for cond, recs in pool.map(_stream_val_condition_worker, tasks):
            cond_calls[cond] = recs

    per_cond_stats: dict[str, dict] = {}
    disjoint_p10s = []
    all_p10s = []
    for cond in conditions:
        recs = cond_calls[cond]
        dis_p = [
            w["p_distress"]
            for c in recs
            for w in c["windows"]
            if w["is_distress_win"] and w["voiced_ratio"] >= 0.15
        ]
        calm_ent = [
            w["norm_ent"]
            for c in recs
            if c["call_type"] == "non_distress"
            for w in c["windows"]
            if w["voiced_ratio"] >= 0.15
        ]
        p10 = float(np.percentile(dis_p, 10))
        p25 = float(np.percentile(dis_p, 25))
        p50 = float(np.percentile(dis_p, 50))
        per_cond_stats[cond] = {
            "n_distress_voiced_windows": len(dis_p),
            "distress_p10": round(p10, 4),
            "distress_p25": round(p25, 4),
            "distress_p50": round(p50, 4),
            "calm_norm_ent_p50": round(float(np.percentile(calm_ent, 50)), 4),
            "calm_norm_ent_p90": round(float(np.percentile(calm_ent, 90)), 4),
        }
        all_p10s.append(p10)
        if cond != "amrnb_4.75k_babble10db":
            disjoint_p10s.append(p10)

    min_all_p10 = min(all_p10s)
    min_disjoint_p10 = min(disjoint_p10s)
    cal_floor = math.floor(min_all_p10 * 100.0) / 100.0
    disjoint_floor = math.floor(min_disjoint_p10 * 100.0) / 100.0

    # Tiny 2-point grid evaluation: floor in {0.0, cal_floor} x max_norm_entropy in {0.88, 0.90}
    grid_eval = []
    floors_to_test = [0.0, cal_floor] if cal_floor > 0.0 else [0.0]
    for fl in floors_to_test:
        for max_ent in (0.88, 0.90):
            by_cond = {
                cond: _eval_abstention_on_calls(cond_calls[cond], entropy_floor=fl, max_norm_entropy=max_ent)
                for cond in conditions
            }
            avg_calm_unc = float(np.mean([v["calm_unc_rate"] for v in by_cond.values()]))
            avg_dis_sup = float(np.mean([v["distress_unc_suppressed"] for v in by_cond.values()]))
            grid_eval.append(
                {
                    "entropy_abstain_floor": fl,
                    "max_norm_entropy": max_ent,
                    "mean_calm_unc_rate": round(avg_calm_unc, 4),
                    "mean_distress_unc_suppressed": round(avg_dis_sup, 4),
                    "by_condition": by_cond,
                }
            )

    # Probe O single check on demo/wavs/calm_ptp_amrnb_babble.wav
    import soundfile as sf

    probe_wav = root / "demo" / "wavs" / "calm_ptp_amrnb_babble.wav"
    priors_d = np.load(temp_model_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxDualBranchPredictor(temp_model_dir / "dual_branch_fp32.onnx", n_threads=2, use_ensemble=True)
    ext = OpenSmileEGemapsExtractor(SR_8K)
    pcm, _ = sf.read(probe_wav, dtype="float32")

    probe_o_checks = {}
    for label, fl_check in [("baseline_floor_0.00_ent_0.88", (0.0, 0.88)), ("calibrated_floor_ent_0.88", (cal_floor, 0.88)), ("calibrated_floor_ent_0.90", (cal_floor, 0.90))]:
        fl_v, ent_v = fl_check
        recs_p = _eval_probe_o_wav(pcm, pred, ext, priors, entropy_floor=fl_v, max_norm_entropy=ent_v)
        probe_o_checks[label] = recs_p

    return {
        "n_val_calls_per_class": 34,
        "per_condition_window_stats": per_cond_stats,
        "min_p10_all_6_conditions": round(min_all_p10, 4),
        "min_p10_disjoint_5_conditions": round(min_disjoint_p10, 4),
        "calibrated_entropy_abstain_floor": cal_floor,
        "disjoint_only_entropy_abstain_floor": disjoint_floor,
        "floor_too_low_keep_latch_honestly": bool(cal_floor <= 0.03),
        "grid_evaluation": grid_eval,
        "probe_o_calm_ptp_amrnb_babble": probe_o_checks,
    }


def _eval_probe_o_wav(
    pcm: np.ndarray,
    pred: OnnxDualBranchPredictor,
    ext: OpenSmileEGemapsExtractor,
    priors: NormaliserPriors,
    entropy_floor: float,
    max_norm_entropy: float,
) -> dict:
    st = DPDPAuditStore(":memory:")
    abstain_streak = 0
    latched_t = None
    p_vals = []
    ents = []
    with StreamingSession(
        ctx=GateContext("PROBE-O", "SPK-O"),
        audit_store=st,
        predictor=pred,
        egemaps_extractor=ext,
        normaliser_priors=priors,
        gate_cfg=GateConfig(tau_distress=0.25, tau_hi=0.55, k_hits=5, n_window=7, max_norm_entropy=1.01),
        apply_dsp=False,
        skip_inference_after_terminal_latch=False,
    ) as sess:
        for s in range(len(pcm) // SR_8K):
            o = sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation
            p_d = float(o.distress_prob) if o.distress_prob is not None else float(o.probs[4])
            ent = _normalized_entropy(o.probs)
            p_vals.append(round(p_d, 4))
            ents.append(round(ent, 4))
            if o.voiced_ratio >= 0.15:
                abstain_ent = ent > max_norm_entropy and p_d >= entropy_floor
                if o.snr_db < 5.0 or abstain_ent:
                    abstain_streak += 1
                    if abstain_streak >= 8 and latched_t is None:
                        latched_t = float(o.t_sec)
                else:
                    abstain_streak = 0
    st.close()
    return {
        "entropy_floor": entropy_floor,
        "max_norm_entropy": max_norm_entropy,
        "latched_uncertainty_at_sec": latched_t,
        "p_distress_min_max": [min(p_vals), max(p_vals)],
        "norm_ent_min_max": [min(ents), max(ents)],
    }


def _collect_call_traces_with_dir(
    manifest_csv: Path,
    model_dir: Path,
    split: str,
    n_calls_per_class: int,
    clips_per_call: int,
    seed: int,
) -> list[tuple[str, float | None, list[WindowObservation]]]:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        flag = is_unambiguous_distress_row(r)
        if flag is None:
            continue
        by_spk[r["speaker_id"]]["distress" if flag else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    priors_d = np.load(model_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxDualBranchPredictor(model_dir / "dual_branch_fp32.onnx", n_threads=2, use_ensemble=True)
    ext = OpenSmileEGemapsExtractor(SR_8K)
    rng = np.random.default_rng(seed)
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)

    traces = []
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]
            is_clean = (c_idx % 2 == 0)
            clips = []
            onset_sec: float | None = None
            cur_samples = 0
            for k in range(clips_per_call):
                use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                wav = degrade_pstn_mix_8k(_load_wav_8k(row["wav_path"], apply_peak_norm=False), is_clean=is_clean, rng=rng)
                if k == 0:
                    onset_samples = 0
                    cur_samples = len(wav)
                else:
                    overlap = min(fade_n, cur_samples // 2, len(wav) // 2)
                    onset_samples = cur_samples - overlap
                    cur_samples = cur_samples + len(wav) - overlap
                if use_d and onset_sec is None:
                    onset_sec = onset_samples / float(SR_8K)
                clips.append(wav)
            pcm = crossfade_concat(clips, fade_ms=fade_ms, sr=SR_8K)
            store = DPDPAuditStore(":memory:")
            ctx = GateContext(call_id=f"{split.upper()}-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
            with StreamingSession(
                ctx=ctx,
                audit_store=store,
                predictor=pred,
                egemaps_extractor=ext,
                normaliser_priors=priors,
                apply_dsp=False,
                skip_inference_after_terminal_latch=False,
            ) as sess:
                obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
            store.close()
            traces.append((call_type, onset_sec, obs_seq))
    return traces


def _sim_obs_seq(
    obs_seq: list[WindowObservation],
    tau: float,
    tau_hi: float,
    k_hits: int,
    n_window: int,
    q_min: float,
    entropy_floor: float,
    max_norm_entropy: float,
) -> tuple[bool, bool, float | None]:
    """Simulate SafetyGate + Issue-1 entropy_floor on precomputed WindowObservation stream."""
    abstain_streak = 0
    hist: deque[float] = deque(maxlen=n_window)
    hi_streak = 0
    quad_streak = 0
    for o in obs_seq:
        if o.voiced_ratio < 0.15:
            continue
        p_d = float(o.distress_prob) if o.distress_prob is not None else float(o.probs[4])
        is_quad = (p_d >= q_min) and ((o.valence <= -0.65 and o.arousal >= 0.40) or (o.valence <= -0.75))
        if p_d >= tau or is_quad:
            abstain_streak = 0
            hist.append(p_d)
            hi_streak = hi_streak + 1 if p_d >= tau_hi else 0
            quad_streak = quad_streak + 1 if is_quad else 0
            if sum(1 for p in hist if p >= tau) >= k_hits or hi_streak >= 2 or quad_streak >= 2:
                return True, False, float(o.t_sec)
        else:
            norm_ent = _normalized_entropy(o.probs)
            abstain_ent = norm_ent > max_norm_entropy and (o.distress_prob is None or p_d >= entropy_floor)
            if o.snr_db < 5.0 or abstain_ent:
                hi_streak = 0
                quad_streak = 0
                abstain_streak += 1
                if abstain_streak >= 8:
                    return False, True, float(o.t_sec)
            else:
                abstain_streak = 0
                hist.append(p_d)
                hi_streak = 0
                quad_streak = 0
    return False, False, None


def run_part_d_constrained_tau_sweep(
    root: Path,
    temp_model_dir: Path,
    entropy_floor: float,
    max_norm_entropy: float,
    max_far_cap: float = 0.12,
) -> dict:
    """Part D: Val-constrained operating point (FAR <= 12%, inside 16.51% break-even) + 1x test check."""
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    n_val_per_cls = 34
    val_traces = _collect_call_traces_with_dir(manifest, temp_model_dir, split="val", n_calls_per_class=n_val_per_cls, clips_per_call=8, seed=101)

    tau_grid = (0.15, 0.20, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40, 0.45, 0.50, 0.55)
    cands = []
    for tau in tau_grid:
        for tau_hi in (0.55, 0.70, 0.85):
            for k, n in ((3, 5), (4, 6), (5, 7)):
                q_min = max(tau, 0.25)
                tp, fp, prem_fp = 0, 0, 0
                for ctype, onset_sec, seq in val_traces:
                    is_dis, is_oth, t_lat = _sim_obs_seq(seq, tau, tau_hi, k, n, q_min, entropy_floor, max_norm_entropy)
                    if ctype == "distress":
                        if is_dis and t_lat is not None:
                            if onset_sec is not None and t_lat <= onset_sec:
                                prem_fp += 1
                            else:
                                tp += 1
                    else:
                        if is_dis or is_oth:
                            fp += 1
                rec = tp / float(n_val_per_cls)
                far_full = fp / float(n_val_per_cls)
                far_comb = (fp + prem_fp) / float(2 * n_val_per_cls)
                roi_full = compute_bfsi_roi_economics(recall=rec, call_far=far_full, false_freeze_slippage_cost_inr=0.0)
                cands.append(
                    {
                        "tau": tau,
                        "tau_hi": tau_hi,
                        "k": k,
                        "n": n,
                        "quad_min_p_distress": round(q_min, 4),
                        "val_recall": round(rec, 4),
                        "val_full_call_far": round(far_full, 4),
                        "val_premature_fp_rate": round(prem_fp / float(n_val_per_cls), 4),
                        "val_combined_exposure_far": round(far_comb, 4),
                        "val_precision_full_far_pct": roi_full["alert_precision_pct"],
                        "val_phase2_3_copilot_net_inr": roi_full["phase2_3_distress_routing_net_value_inr"],
                    }
                )

    feasible = [r for r in cands if r["val_full_call_far"] <= max_far_cap + 1e-9 and r["val_combined_exposure_far"] <= max_far_cap + 1e-9]
    if feasible:
        feasible.sort(key=lambda r: (-r["val_recall"], -r["val_phase2_3_copilot_net_inr"], r["val_full_call_far"], -r["tau"]))
        sel = feasible[0]
        top5 = feasible[:5]
        mode = f"max_recall_subject_to_far_le_{max_far_cap:.2f}"
    else:
        cands.sort(key=lambda r: (r["val_full_call_far"], -r["val_recall"]))
        sel = cands[0]
        top5 = cands[:5]
        mode = "fallback_min_full_far"

    # Single held-out test check (n=30 distress + n=30 non-distress)
    n_te = 30
    te_traces = _collect_call_traces_with_dir(manifest, temp_model_dir, split="test", n_calls_per_class=n_te, clips_per_call=8, seed=2026)
    tp_t, fp_t, prem_t, non_dis_locks = 0, 0, 0, 0
    ttls = []
    for ctype, onset_sec, seq in te_traces:
        is_dis, is_oth, t_lat = _sim_obs_seq(
            seq, sel["tau"], sel["tau_hi"], sel["k"], sel["n"], sel["quad_min_p_distress"], entropy_floor, max_norm_entropy
        )
        if is_oth:
            non_dis_locks += 1
            if ctype == "non_distress":
                fp_t += 1
        elif ctype == "distress" and is_dis and t_lat is not None:
            if onset_sec is not None and t_lat <= onset_sec:
                prem_t += 1
            else:
                tp_t += 1
                if onset_sec is not None:
                    ttls.append(t_lat - onset_sec)
        elif ctype == "non_distress" and is_dis:
            fp_t += 1

    rec_t = tp_t / float(n_te)
    far_full_t = fp_t / float(n_te)
    prem_rate_t = prem_t / float(n_te)
    far_comb_t = (fp_t + prem_t) / float(2 * n_te)

    roi_full_0 = compute_bfsi_roi_economics(recall=rec_t, call_far=far_full_t, false_freeze_slippage_cost_inr=0.0)
    roi_full_250 = compute_bfsi_roi_economics(recall=rec_t, call_far=far_full_t, false_freeze_slippage_cost_inr=250.0)
    roi_comb_0 = compute_bfsi_roi_economics(recall=rec_t, call_far=far_comb_t, false_freeze_slippage_cost_inr=0.0)
    roi_comb_250 = compute_bfsi_roi_economics(recall=rec_t, call_far=far_comb_t, false_freeze_slippage_cost_inr=250.0)

    # Exact cost-model break-even FAR at 1.5% prevalence (r_prevent=10%, ombudsman=20,000, review=48)
    tp_10k = 10_000.0 * 0.015 * rec_t
    net_gain_per_tp = 0.10 * 20_000.0 - 48.0
    breakeven_fp_10k = (tp_10k * net_gain_per_tp) / 48.0
    breakeven_far_pct = 100.0 * breakeven_fp_10k / (10_000.0 * 0.985)

    return {
        "selection_objective": mode,
        "entropy_abstain_floor": entropy_floor,
        "max_norm_entropy": max_norm_entropy,
        "val_top5": top5,
        "selected_val_operating_point": sel,
        "held_out_test_result": {
            "n_distress_calls": n_te,
            "n_non_distress_calls": n_te,
            "call_level_distress_recall": round(rec_t, 4),
            "call_level_distress_recall_ci95": list(wilson_binomial_ci_95(tp_t, n_te)),
            "call_level_false_handoff_rate_full": round(far_full_t, 4),
            "call_level_false_handoff_rate_full_ci95": list(wilson_binomial_ci_95(fp_t, n_te)),
            "premature_pre_onset_latch_rate": round(prem_rate_t, 4),
            "premature_pre_onset_latch_rate_ci95": list(wilson_binomial_ci_95(prem_t, n_te)),
            "combined_non_distress_exposure_far": round(far_comb_t, 4),
            "combined_non_distress_exposure_far_ci95": list(wilson_binomial_ci_95(fp_t + prem_t, 2 * n_te)),
            "non_distress_reason_locks": non_dis_locks,
            "median_time_to_latch_sec": round(float(np.median(ttls)), 2) if ttls else None,
            "prevalence_assumption": 0.015,
            "break_even_far_at_zero_slippage_pct": round(breakeven_far_pct, 2),
            "roi_at_full_call_far_10k": {
                "precision_pct": roi_full_0["alert_precision_pct"],
                "true_catches": roi_full_0["true_catches"],
                "false_handoffs": roi_full_0["false_handoffs"],
                "phase1_batch_qa_standalone_inr": roi_full_0["phase1_batch_qa_savings_inr"],
                "phase2_3_copilot_zero_slippage_inr": roi_full_0["phase2_3_distress_routing_net_value_inr"],
                "phase2_3_autofreeze_250_slippage_inr": roi_full_250["phase2_3_distress_routing_net_value_inr"],
            },
            "roi_at_exposure_far_10k": {
                "precision_pct": roi_comb_0["alert_precision_pct"],
                "true_catches": roi_comb_0["true_catches"],
                "false_handoffs": roi_comb_0["false_handoffs"],
                "phase2_3_copilot_zero_slippage_inr": roi_comb_0["phase2_3_distress_routing_net_value_inr"],
                "phase2_3_autofreeze_250_slippage_inr": roi_comb_250["phase2_3_distress_routing_net_value_inr"],
            },
        },
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Stage 1 Calibration & v5.2 Paired Speaker Bootstrap")
    ap.add_argument(
        "--v52-bootstrap-only",
        action="store_true",
        help="Reproduce v52_paired_speaker_bootstrap_en_test and update eval/stage1_calibration_results.json.",
    )
    args, _ = ap.parse_known_args()

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"

    with manifest.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    cd = np.load(cache_file)
    X_raw = cd["X_raw"].astype(np.float32)
    M_all = cd["M_all"].astype(np.float32)
    rows = [base_rows[int(i)] for i in cd["manifest_indices"]]

    priors_d = np.load(root / "models" / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])

    out_path = root / "eval" / "stage1_calibration_results.json"
    if args.v52_bootstrap_only:
        v52_boot = run_v52_paired_bootstrap(root, rows, X_raw, M_all, priors, n_boot=2000, seed=42)
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        existing["v52_paired_speaker_bootstrap_en_test"] = v52_boot
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"Updated v52_paired_speaker_bootstrap_en_test in {out_path} ({time.perf_counter() - t0:.1f}s)")
        return

    print("[Stage 1A] Running 2,000-draw paired speaker bootstrap on EN test (18 speakers)...")
    part_a = run_part_a_paired_bootstrap(root, rows, X_raw, M_all, priors, n_boot=2000, seed=42)
    v52_boot = (
        run_v52_paired_bootstrap(root, rows, X_raw, M_all, priors, n_boot=2000, seed=42)
        if (root / "models" / "dual_branch_stage_c_fp32.onnx").exists()
        else None
    )

    print("[Stage 1B] Running val-only runtime ensemble sweep (1,580 val clips)...")
    part_b = run_part_b_val_ensemble_sweep(root, rows, X_raw, M_all, priors)

    # Build temporary model dir with val_selected_ensemble config so Parts C & D run against it cleanly
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for fname in (
            "dual_branch_fp32.onnx",
            "dual_branch_stage_c_fp32.onnx",
            "egemaps_gbdt_5cls.onnx",
            "egemaps_gbdt_bin.onnx",
            "priors_egemaps_8k.npz",
        ):
            src_f = root / "models" / fname
            if src_f.exists():
                shutil.copy2(src_f, tdir / fname)
        orig_cfg = json.loads((root / "models" / "ensemble_config.json").read_text(encoding="utf-8"))
        sel_cfg = dict(orig_cfg)
        sel_cfg["blend_mode"] = part_b["selected_cls"]["blend_mode"]
        sel_cfg["w_gbdt_cls"] = part_b["selected_cls"]["w_gbdt_cls"]
        sel_cfg["gbdt5_runtime_temp_scale"] = part_b["selected_cls"]["gbdt5_runtime_temp_scale"]
        sel_cfg["bin_blend_mode"] = part_b["selected_bin"]["bin_blend_mode"]
        sel_cfg["w_gbdt_bin"] = part_b["selected_bin"]["w_gbdt_bin"]
        (tdir / "ensemble_config.json").write_text(json.dumps(sel_cfg, indent=2), encoding="utf-8")

        print("[Stage 1C] Building val multi-condition streaming window table & entropy_abstain_floor...")
        part_c = run_part_c_entropy_floor(root, tdir)

        cal_floor = float(part_c["calibrated_entropy_abstain_floor"])
        # Keep the val-derived conservative floor honestly and pick max_norm_entropy from the 2-point val grid
        cand_grid = [g for g in part_c["grid_evaluation"] if g["entropy_abstain_floor"] == cal_floor]
        cand_grid.sort(key=lambda g: (g["mean_distress_unc_suppressed"], g["mean_calm_unc_rate"], g["max_norm_entropy"]))
        chosen_floor = cal_floor
        chosen_max_ent = float(cand_grid[0]["max_norm_entropy"])

        print(f"[Stage 1D] Running val-constrained tau sweep (FAR <= 12%, floor={chosen_floor}, max_ent={chosen_max_ent})...")
        part_d = run_part_d_constrained_tau_sweep(root, tdir, entropy_floor=chosen_floor, max_norm_entropy=chosen_max_ent, max_far_cap=0.12)

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part_a_paired_speaker_bootstrap_en_test": part_a,
        "part_b_val_only_ensemble_sweep": part_b,
        "part_c_val_entropy_abstain_floor": part_c,
        "selected_entropy_guard": {
            "entropy_abstain_floor": chosen_floor,
            "max_norm_entropy": chosen_max_ent,
        },
        "part_d_val_constrained_tau_and_test": part_d,
    }
    if v52_boot is not None:
        out["v52_paired_speaker_bootstrap_en_test"] = v52_boot
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_sec']:.1f}s")
    print(json.dumps(
        {
            "paired_delta_uar": part_a["paired_delta_uar"],
            "val_selected_cls": part_b["selected_cls"],
            "val_selected_bin": part_b["selected_bin"],
            "entropy_floor_summary": {
                "min_p10_all_6": part_c["min_p10_all_6_conditions"],
                "min_p10_disjoint_5": part_c["min_p10_disjoint_5_conditions"],
                "cal_floor": part_c["calibrated_entropy_abstain_floor"],
                "chosen_guard": out["selected_entropy_guard"],
                "probe_o": part_c["probe_o_calm_ptp_amrnb_babble"],
            },
            "part_d_selected_val": part_d["selected_val_operating_point"],
            "part_d_test_result": part_d["held_out_test_result"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
