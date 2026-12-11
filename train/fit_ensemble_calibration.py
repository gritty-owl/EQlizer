"""Strictly Validation-Only Ensemble Calibration Fitter (EQlizer v3.3).

Fits and saves `models/ensemble_calibration.json` using ONLY:
  - `train` split of `data/processed/manifest_frozen.csv` (for `prior_train`)
  - `val` split of `data/processed/features_cache_8k.npz` (zero peeking at `test`)

Calibrates:
  - `w_av`: Dual-Branch vs Tier-0 blend weight maximizing val (Arousal + Valence) CCC
  - `w_cls`: Dual-Branch vs Tier-0 blend weight for 5-class probabilities
  - `temp_ens`: scalar temperature T_ens minimizing val NLL (verifies val ECE improves)
  - `prior_train`: 5-class empirical prior from fine-labeled train split
  - `prior_alpha`: unified prior-logit adjustment exponent tuned on val EN UAR
                   subject to val HI 4-class UAR drop <= 0.02
  - `w_dis`: Dual-Branch vs Tier-0 binary distress blend weight maximizing val PR-AUC
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score

from eval.metrics import concordance_correlation_coefficient, unweighted_average_recall
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser


def _ece_5class(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y_true).astype(np.float64)
    ece = 0.0
    bounds = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bounds[i], bounds[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _hi_4class_uar(probs: np.ndarray, y_true: np.ndarray) -> float:
    p4 = np.stack([probs[:, 0], probs[:, 2], probs[:, 1], probs[:, 3] + probs[:, 4]], axis=-1)
    pred4 = p4.argmax(axis=-1)
    gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
    gt4 = np.array([gt_map.get(int(c), 0) for c in y_true], dtype=np.int64)
    return float(unweighted_average_recall(gt4, pred4, 4)[0])


def fit_and_save_ensemble_calibration(root: Path) -> Path:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    out_json = models_dir / "ensemble_calibration.json"

    with manifest.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))

    # 1. Empirical 5-class prior strictly from fine-labeled EN train rows
    en_tr_labels = [
        int(r["state_idx"])
        for r in base_rows
        if r["split"] == "train" and r["corpus"] != "IITKGP-SEHSC"
    ]
    counts = np.bincount(np.array(en_tr_labels, dtype=np.int64), minlength=5).astype(np.float64)
    prior_train = (counts / counts.sum()).tolist()
    log_prior = np.log(np.clip(np.array(prior_train, dtype=np.float64), 1e-7, 1.0))

    # 2. Load strictly val split from features_cache_8k.npz (never touches test)
    cd = np.load(cache_file)
    m_idx = cd["manifest_indices"]
    va_indices = [c_i for c_i, orig_i in enumerate(m_idx) if base_rows[int(orig_i)]["split"] == "val"]
    va_rows = [base_rows[int(m_idx[c_i])] for c_i in va_indices]
    X_raw_va = cd["X_raw"][va_indices].astype(np.float32)
    M_va = cd["M_all"][va_indices].astype(np.float32)

    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    X_va = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_va], axis=0)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    db_sess = ort.InferenceSession(str(models_dir / "dual_branch_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    t0_sess = ort.InferenceSession(str(models_dir / "tier0_egemaps_fp32.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    av_db, p_db, d_db = [], [], []
    av_t0, p_t0, d_t0 = [], [], []
    for i in range(len(X_va)):
        a1, p1, b1 = db_sess.run(None, {"egemaps_93": X_va[i : i + 1], "logmel_8k": M_va[i : i + 1]})
        a0, p0, b0 = t0_sess.run(None, {"egemaps_93": X_va[i : i + 1]})
        av_db.append(a1[0]); p_db.append(p1[0]); d_db.append(float(b1[0, 0]))
        av_t0.append(a0[0]); p_t0.append(p0[0]); d_t0.append(float(b0[0, 0]))

    av_db_a = np.asarray(av_db, dtype=np.float64)
    p_db_a = np.asarray(p_db, dtype=np.float64)
    d_db_a = np.asarray(d_db, dtype=np.float64)
    av_t0_a = np.asarray(av_t0, dtype=np.float64)
    p_t0_a = np.asarray(p_t0, dtype=np.float64)
    d_t0_a = np.asarray(d_t0, dtype=np.float64)

    va_corpora = np.array([r["corpus"] for r in va_rows])
    va_en = va_corpora != "IITKGP-SEHSC"
    va_hi = va_corpora == "IITKGP-SEHSC"
    va_y_cls = np.array([int(r["state_idx"]) for r in va_rows], dtype=np.int64)
    va_y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in va_rows], dtype=np.float64)
    va_y_bin = np.array(
        [float(r.get("binary_distress_target", 1.0 if int(r["state_idx"]) == 4 else 0.0)) for r in va_rows],
        dtype=np.float64,
    )

    # 3. Tune w_av on val EN (Arousal + Valence) CCC
    best_av_score, best_w_av = -1e9, 0.5
    for w in np.round(np.linspace(0.50, 1.00, 11), 2):
        av_b = w * av_db_a[va_en] + (1.0 - w) * av_t0_a[va_en]
        ca = concordance_correlation_coefficient(va_y_av[va_en, 0], av_b[:, 0])
        cv = concordance_correlation_coefficient(va_y_av[va_en, 1], av_b[:, 1])
        if 0.5 * (ca + cv) > best_av_score:
            best_av_score, best_w_av = 0.5 * (ca + cv), float(w)

    # 4. Tune w_cls on val NLL + joint UAR, then fit scalar temp_ens on val NLL
    best_cls_nll, best_w_cls = 1e9, 0.70
    for w in np.round(np.linspace(0.50, 1.00, 11), 2):
        pb = np.clip(w * p_db_a[va_en] + (1.0 - w) * p_t0_a[va_en], 1e-7, 1.0)
        nll = float(-np.mean(np.log(pb[np.arange(int(va_en.sum())), va_y_cls[va_en]])))
        if nll < best_cls_nll:
            best_cls_nll, best_w_cls = nll, float(w)

    p_blend_en = np.clip(best_w_cls * p_db_a[va_en] + (1.0 - best_w_cls) * p_t0_a[va_en], 1e-7, 1.0)
    pre_val_ece = _ece_5class(p_blend_en, va_y_cls[va_en])
    log_p_en = np.log(p_blend_en)

    def _nll_obj(temp: float) -> float:
        p_t = _softmax(log_p_en / temp)
        return float(-np.mean(np.log(np.clip(p_t[np.arange(len(p_t)), va_y_cls[va_en]], 1e-7, 1.0))))

    opt_t = minimize_scalar(_nll_obj, bounds=(0.25, 4.0), method="bounded")
    temp_ens = float(opt_t.x)
    p_cal_en = _softmax(log_p_en / temp_ens)
    post_val_ece = _ece_5class(p_cal_en, va_y_cls[va_en])
    if post_val_ece > pre_val_ece:
        temp_ens = 1.0
        post_val_ece = pre_val_ece

    # 5. Tune unified prior_alpha on val EN UAR subject to val HI 4-class UAR drop <= 0.02
    p_blend_all = np.clip(best_w_cls * p_db_a + (1.0 - best_w_cls) * p_t0_a, 1e-7, 1.0)
    p_cal_all = _softmax(np.log(p_blend_all) / temp_ens)
    base_hi_uar4 = _hi_4class_uar(p_cal_all[va_hi], va_y_cls[va_hi]) if np.any(va_hi) else 0.0

    best_alpha, best_en_uar = 0.0, -1.0
    for a in np.round(np.linspace(0.0, 1.0, 21), 2):
        adj_logits = np.log(np.clip(p_cal_all, 1e-7, 1.0)) - a * log_prior[None, :]
        p_adj = _softmax(adj_logits)
        en_u = float(unweighted_average_recall(va_y_cls[va_en], p_adj[va_en].argmax(axis=-1), 5)[0])
        hi_u4 = _hi_4class_uar(p_adj[va_hi], va_y_cls[va_hi]) if np.any(va_hi) else base_hi_uar4
        if (base_hi_uar4 - hi_u4) <= 0.02 and en_u > best_en_uar:
            best_en_uar, best_alpha = en_u, float(a)

    # 6. Tune w_dis maximizing val binary distress PR-AUC
    va_bv = (va_y_bin == 0.0) | (va_y_bin >= 0.65)
    va_bt = (va_y_bin[va_bv] >= 0.5).astype(np.int64)
    best_pr_auc, best_w_dis = -1.0, 0.5
    for wd in np.round(np.linspace(0.0, 1.0, 21), 2):
        bd = wd * d_db_a[va_bv] + (1.0 - wd) * d_t0_a[va_bv]
        pr = float(average_precision_score(va_bt, bd))
        if pr > best_pr_auc:
            best_pr_auc, best_w_dis = pr, float(wd)

    payload = {
        "schema_version": "eqlizer-v3.3-val-ensemble",
        "w_av": round(best_w_av, 4),
        "w_cls": round(best_w_cls, 4),
        "temp_ens": round(temp_ens, 4),
        "prior_train": [round(float(x), 6) for x in prior_train],
        "prior_alpha": round(best_alpha, 4),
        "w_dis": round(best_w_dis, 4),
        "val_diagnostics": {
            "n_val": int(len(va_rows)),
            "val_av_mean_ccc": round(best_av_score, 4),
            "val_pre_ece_5class": round(pre_val_ece, 4),
            "val_post_ece_5class": round(post_val_ece, 4),
            "val_en_uar_prior_adj": round(best_en_uar, 4),
            "val_hi_uar4_base": round(base_hi_uar4, 4),
            "val_bin_distress_pr_auc": round(best_pr_auc, 4),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json}:")
    print(json.dumps(payload, indent=2))
    return out_json


if __name__ == "__main__":
    fit_and_save_ensemble_calibration(Path(__file__).resolve().parents[1])
