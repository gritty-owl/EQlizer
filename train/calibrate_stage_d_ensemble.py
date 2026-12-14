"""Stage D v6.0 Val-Only Ensemble Calibration, Platt Scaling & Test Evaluation.

Calibrates the v6.0 runtime ensemble strictly on `split == 'val'`:
- Main specialist: `models/dual_branch_fp32.onnx` (v6.0 `SpecConformerDualBranchNet`, `pcen_v2_8k`)
- Aux diversity specialist: `models/dual_branch_stage_c_fp32.onnx` (v5.1 CNN-BiGRU, optional `w_aux >= 0`)
- Sibling HistGBDT 5-class & Binary ONNX heads (`w_gbdt_cls` constrained so `HI neutral -> distressed <= 5%`)
- Post-blend binary Platt calibration `(bin_post_temp, bin_post_bias)` & Stage-1 entropy calibration.

Evaluates `split == 'test'` ONCE via `OnnxDualBranchPredictor` and writes `eval/dual_branch_results.json`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import (
    NormaliserPriors,
    PriorClampedNormaliser,
    sanitize_egemaps_93_np,
    transform_speaker_corpus,
)
from train.train_fusion import fit_platt_1d
from train.train_stage_c import _calibrate_stage1_entropy_val, _hi_4class_uar


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    models = root / "models"
    eval_dir = root / "eval"

    with (proc / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        base_manifest = list(csv.DictReader(f))
    cd = np.load(proc / "features_cache_8k.npz", allow_pickle=False)
    X_raw = cd["X_raw"].astype(np.float32)
    m_idx = cd["manifest_indices"].astype(np.int32)
    del cd
    M_mmap = np.load(proc / "stage_c_base_M.npy", mmap_mode="r")
    rows = [base_manifest[int(i)] for i in m_idx]

    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    genders = np.array([r["gender"] for r in rows])
    ages = np.array([r["age_band"] for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_bin = np.array([
        (1.0 if emos[i] == "sad" else (-1.0 if emos[i] == "fearful" else 0.0))
        if corpora[i] == "IITKGP-SEHSC"
        else (1.0 if y_cls[i] == 4 else 0.0)
        for i in range(len(rows))
    ], dtype=np.float32)

    tr_b = splits == "train"
    va_b = splits == "val"
    te_b = splits == "test"
    en_tr_b = tr_b & (corpora != "IITKGP-SEHSC")
    en_te_b = te_b & (corpora != "IITKGP-SEHSC")
    hi_te_b = te_b & (corpora == "IITKGP-SEHSC")
    va_idx = np.flatnonzero(va_b)
    en_te_idx = np.flatnonzero(en_te_b)
    hi_te_idx = np.flatnonzero(hi_te_b)

    priors_d = np.load(models / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])

    X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_traj = np.zeros_like(X_cold)
    X_traj[tr_b] = transform_speaker_corpus(X_raw[tr_b], spks[tr_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    X_traj[va_b] = transform_speaker_corpus(X_raw[va_b], spks[va_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)
    X_traj[te_b] = transform_speaker_corpus(X_raw[te_b], spks[te_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)
    X_cold_san = sanitize_egemaps_93_np(X_cold)
    X_traj_san = sanitize_egemaps_93_np(X_traj)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_traj[en_tr_b], y_cls[en_tr_b])
    b_uar_traj, _ = unweighted_average_recall(y_cls[en_te_b], logreg.predict(X_traj[en_te_b]), 5)
    b_uar_cold, _ = unweighted_average_recall(y_cls[en_te_b], logreg.predict(X_cold[en_te_b]), 5)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s_main = ort.InferenceSession(str(models / "dual_branch_fp32.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s_aux = ort.InferenceSession(str(models / "dual_branch_stage_c_fp32.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s_gb5 = ort.InferenceSession(str(models / "egemaps_gbdt_5cls.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s_gbb = ort.InferenceSession(str(models / "egemaps_gbdt_bin.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    def _run_nn_va(sess: ort.InferenceSession, X_arr: np.ndarray):
        n = len(va_idx)
        av = np.zeros((n, 2), dtype=np.float64)
        p5 = np.zeros((n, 5), dtype=np.float64)
        pb = np.zeros(n, dtype=np.float64)
        for k, gi in enumerate(va_idx):
            a, p, b = sess.run(None, {"egemaps_93": X_arr[k : k + 1], "logmel_8k": np.asarray(M_mmap[gi : gi + 1], dtype=np.float32)})
            av[k] = a[0]
            p5[k] = p[0]
            pb[k] = float(b.reshape(-1)[0])
        return av, p5, pb

    _, p5_main_c, pb_main_c = _run_nn_va(s_main, X_cold[va_b])
    _, p5_main_t, pb_main_t = _run_nn_va(s_main, X_traj[va_b])
    _, p5_aux_c, pb_aux_c = _run_nn_va(s_aux, X_cold[va_b])
    _, p5_aux_t, pb_aux_t = _run_nn_va(s_aux, X_traj[va_b])

    p5_gb_c = s_gb5.run(None, {"egemaps_93": X_cold_san[va_b]})[0].astype(np.float64)
    p5_gb_t = s_gb5.run(None, {"egemaps_93": X_traj_san[va_b]})[0].astype(np.float64)
    pb_gb_c = s_gbb.run(None, {"egemaps_93": X_cold_san[va_b]})[0].reshape(-1).astype(np.float64)
    pb_gb_t = s_gbb.run(None, {"egemaps_93": X_traj_san[va_b]})[0].reshape(-1).astype(np.float64)

    va_en_rel = corpora[va_b] != "IITKGP-SEHSC"
    va_hi_rel = corpora[va_b] == "IITKGP-SEHSC"
    va_hi_neu = va_hi_rel & (emos[va_b] == "neutral")
    va_hi_ns = va_hi_rel & np.isin(emos[va_b], ["neutral", "sad"])
    va_hi_ns_y = (emos[va_b][va_hi_ns] == "sad").astype(np.int64)
    va_bin_valid = y_bin[va_b] >= 0.0
    va_bin_gt = (y_bin[va_b][va_bin_valid] >= 0.5).astype(np.int64)
    va_m_dis = va_en_rel & (y_cls[va_b] == 4) & (genders[va_b] == "male")
    va_f_dis = va_en_rel & (y_cls[va_b] == 4) & (genders[va_b] == "female")
    va_a31_dis = va_en_rel & (y_cls[va_b] == 4) & (ages[va_b] == "31-50")
    va_a18_dis = va_en_rel & (y_cls[va_b] == 4) & (ages[va_b] == "18-30")

    # 1. Val-only 5-class weight search with HI neutral guard (<= 5% distressed)
    best_cls = (0.0, 0.0, -999.0)
    for wa_c in (0.0, 0.15, 0.25, 0.35):
        p_nn_c = (1.0 - wa_c) * p5_main_c + wa_c * p5_aux_c
        p_nn_t = (1.0 - wa_c) * p5_main_t + wa_c * p5_aux_t
        p_nn_c /= np.maximum(p_nn_c.sum(axis=-1, keepdims=True), 1e-9)
        p_nn_t /= np.maximum(p_nn_t.sum(axis=-1, keepdims=True), 1e-9)
        for wg_c in (0.0, 0.10, 0.15, 0.20):
            pc = (1.0 - wg_c) * p_nn_c + wg_c * p5_gb_c
            pt = (1.0 - wg_c) * p_nn_t + wg_c * p5_gb_t
            pc /= np.maximum(pc.sum(axis=-1, keepdims=True), 1e-9)
            pt /= np.maximum(pt.sum(axis=-1, keepdims=True), 1e-9)
            uc, per_c = unweighted_average_recall(y_cls[va_b][va_en_rel], pc[va_en_rel].argmax(-1), 5)
            ut, per_t = unweighted_average_recall(y_cls[va_b][va_en_rel], pt[va_en_rel].argmax(-1), 5)
            u_en = 0.5 * (uc + ut)
            u_hi4 = 0.5 * (_hi_4class_uar(pc[va_hi_rel], y_cls[va_b][va_hi_rel]) + _hi_4class_uar(pt[va_hi_rel], y_cls[va_b][va_hi_rel]))
            res_rec = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
            neu_calm = float(np.mean(pc[va_hi_neu].argmax(-1) == 0)) if np.any(va_hi_neu) else 0.0
            neu_dis = float(np.mean(pc[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
            sc = u_en + 0.35 * u_hi4 + 0.15 * res_rec + 0.20 * neu_calm - 2.0 * max(neu_dis - 0.05, 0.0)
            print(f"  [VAL 5cls wa={wa_c:.2f} wg={wg_c:.2f}] u_en={u_en:.4f} u_hi4={u_hi4:.4f} neuC={neu_calm:.2f} neuD={neu_dis:.2f} -> sc={sc:.4f}")
            if sc > best_cls[2]:
                best_cls = (wa_c, wg_c, sc)

    w_aux_cls, w_gbdt_cls, _ = best_cls

    # 2. Val-only binary distress search optimizing EN PR-AUC + Rec@5%FPR + HI AUROC
    best_bin = (0.0, 0.0, -999.0)
    l_main_c, l_main_t = _logit(pb_main_c), _logit(pb_main_t)
    l_aux_c, l_aux_t = _logit(pb_aux_c), _logit(pb_aux_t)
    l_gb_c, l_gb_t = _logit(pb_gb_c), _logit(pb_gb_t)
    for wa_b in (0.0, 0.15, 0.25, 0.35):
        l_nn_c = (1.0 - wa_b) * l_main_c + wa_b * l_aux_c
        l_nn_t = (1.0 - wa_b) * l_main_t + wa_b * l_aux_t
        for wg_b in (0.0, 0.05, 0.10, 0.15):
            lo_c = (1.0 - wg_b) * l_nn_c + wg_b * l_gb_c
            lo_t = (1.0 - wg_b) * l_nn_t + wg_b * l_gb_t
            bc, bt = _sigmoid(lo_c), _sigmoid(lo_t)
            en_pr = 0.5 * (
                float(average_precision_score((y_cls[va_b][va_en_rel] == 4).astype(int), bc[va_en_rel]))
                + float(average_precision_score((y_cls[va_b][va_en_rel] == 4).astype(int), bt[va_en_rel]))
            )
            fpr_c, tpr_c, _ = roc_curve(va_bin_gt, bc[va_bin_valid])
            fpr_t, tpr_t, _ = roc_curve(va_bin_gt, bt[va_bin_valid])
            rec5 = 0.5 * (float(tpr_c[np.where(fpr_c <= 0.05)[0][-1]]) + float(tpr_t[np.where(fpr_t <= 0.05)[0][-1]]))
            hi_auc = 0.5 * (
                float(roc_auc_score(va_bin_gt[va_hi_rel[va_bin_valid]], bc[va_bin_valid][va_hi_rel[va_bin_valid]]))
                + float(roc_auc_score(va_bin_gt[va_hi_rel[va_bin_valid]], bt[va_bin_valid][va_hi_rel[va_bin_valid]]))
            )
            hi_ns_auc = 0.5 * (
                float(roc_auc_score(va_hi_ns_y, bc[va_hi_ns]))
                + float(roc_auc_score(va_hi_ns_y, bt[va_hi_ns]))
            )
            thr_med = float(np.median(bc[va_en_rel & (y_cls[va_b] == 4)]))
            g_gap = abs(float(np.mean(bc[va_m_dis] >= thr_med)) - float(np.mean(bc[va_f_dis] >= thr_med)))
            a_gap = abs(float(np.mean(bc[va_a31_dis] >= thr_med)) - float(np.mean(bc[va_a18_dis] >= thr_med)))
            sc = en_pr + 0.80 * rec5 + 0.50 * hi_auc + 0.40 * hi_ns_auc - 0.15 * g_gap - 0.10 * a_gap
            print(f"  [VAL bin  wa={wa_b:.2f} wg={wg_b:.2f}] en_pr={en_pr:.4f} rec5={rec5:.4f} hi_auc={hi_auc:.4f} -> sc={sc:.4f}")
            if sc > best_bin[2]:
                best_bin = (wa_b, wg_b, sc)

    w_aux_bin, w_gbdt_bin, _ = best_bin
    use_aux = (w_aux_cls > 0.0) or (w_aux_bin > 0.0)
    w_aux_av = 0.20 if use_aux else 0.0

    # 3. Post-blend binary Platt calibration on val
    lo_va_c = (1.0 - w_gbdt_bin) * ((1.0 - w_aux_bin) * l_main_c + w_aux_bin * l_aux_c) + w_gbdt_bin * l_gb_c
    lo_va_t = (1.0 - w_gbdt_bin) * ((1.0 - w_aux_bin) * l_main_t + w_aux_bin * l_aux_t) + w_gbdt_bin * l_gb_t
    lo_both = np.concatenate([lo_va_c[va_bin_valid], lo_va_t[va_bin_valid]], axis=0)
    gt_both = np.concatenate([va_bin_gt, va_bin_gt], axis=0)
    bin_post_temp, bin_post_bias, pre_br, post_br = fit_platt_1d(lo_both, gt_both)

    cfg_path = models / "ensemble_config.json"
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    ens_cfg = {
        "model_version": "eqlizer-v6.0",
        "dsp_schema": "pcen_v2_8k",
        "aux_dual_branch_onnx": "models/dual_branch_stage_c_fp32.onnx" if use_aux else "",
        "w_aux_db_av": round(w_aux_av, 4),
        "w_aux_db_cls": round(w_aux_cls, 4),
        "w_aux_db_bin": round(w_aux_bin, 4),
        "w_gbdt_cls": round(w_gbdt_cls, 4),
        "w_gbdt_bin": round(w_gbdt_bin, 4),
        "gbdt5_hi_anchor_weight": old_cfg.get("gbdt5_hi_anchor_weight", 0.35),
        "gbdt5_ext_weight": old_cfg.get("gbdt5_ext_weight", 0.0),
        "gbdt5_temperature": old_cfg.get("gbdt5_temperature", 0.9108),
        "gbdt_bin_hi_weight": old_cfg.get("gbdt_bin_hi_weight", 0.0),
        "gbdt_bin_ext_weight": old_cfg.get("gbdt_bin_ext_weight", 0.0),
        "gbdt_bin_platt_temp": old_cfg.get("gbdt_bin_platt_temp", 0.8405),
        "gbdt_bin_platt_bias": old_cfg.get("gbdt_bin_platt_bias", -1.8984),
        "gbdt5_onnx": "models/egemaps_gbdt_5cls.onnx",
        "gbdt_bin_onnx": "models/egemaps_gbdt_bin.onnx",
        "blend_mode": "linear",
        "bin_blend_mode": "log_poe",
        "gbdt5_runtime_temp_scale": 1.0,
        "feature_sanitizer": "v2_pitch_rel_codec_mask",
        "cls_logit_adj_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
        "tau_post_logit_adj": 0.0,
        "f0_cal_slope": 0.0,
        "f0_cal_intercept": 0.0,
        "bin_post_temp": round(bin_post_temp, 4),
        "bin_post_bias": round(bin_post_bias, 4),
        "stage1_calibrated_max_norm_entropy": 0.97,
        "stage1_calibrated_entropy_abstain_floor": 0.05,
        "ema_alpha_distress": 0.65,
    }
    if "gate_operating_point" in old_cfg:
        ens_cfg["gate_operating_point"] = old_cfg["gate_operating_point"]
    cfg_path.write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")

    cal_max_ent, cal_floor = _calibrate_stage1_entropy_val(root, n_calls_per_class=24)
    ens_cfg["stage1_calibrated_max_norm_entropy"] = cal_max_ent
    ens_cfg["stage1_calibrated_entropy_abstain_floor"] = cal_floor
    cfg_path.write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    print(f"v6.0 Val Platt Brier {pre_br:.4f} -> {post_br:.4f} | use_aux={use_aux}, w_gbdt_cls={w_gbdt_cls}, w_gbdt_bin={w_gbdt_bin}")

    # 4. Single held-out test pass via runtime OnnxDualBranchPredictor
    pred_runtime = OnnxDualBranchPredictor(models / "dual_branch_fp32.onnx", n_threads=4)

    def _eval_test_onnx(global_idx: np.ndarray, X_arr: np.ndarray):
        n_s = len(global_idx)
        av_o = np.zeros((n_s, 2), dtype=np.float32)
        p5_o = np.zeros((n_s, 5), dtype=np.float32)
        pb_o = np.zeros(n_s, dtype=np.float32)
        for k, gi in enumerate(global_idx):
            a, v, p5, pb = pred_runtime.predict_from_features(X_arr[k], np.asarray(M_mmap[gi], dtype=np.float32))
            av_o[k, 0] = a
            av_o[k, 1] = v
            p5_o[k] = p5
            pb_o[k] = pb
        return av_o, p5_o, pb_o

    db_av, p_ens_te_c, pb_ens_te_c = _eval_test_onnx(en_te_idx, X_cold[en_te_b])
    _, p_ens_te_t, _ = _eval_test_onnx(en_te_idx, X_traj[en_te_b])
    _, p_ens_hi_c, pb_ens_hi_c = _eval_test_onnx(hi_te_idx, X_cold[hi_te_b])

    ens_cls_c = p_ens_te_c.argmax(-1)
    ens_cls_t = p_ens_te_t.argmax(-1)
    ens_uar_c, ens_per_c = unweighted_average_recall(y_cls[en_te_b], ens_cls_c, 5)
    ens_uar_t, _ = unweighted_average_recall(y_cls[en_te_b], ens_cls_t, 5)
    db_ca = concordance_correlation_coefficient(y_av[en_te_b, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av[en_te_b, 1], db_av[:, 1])
    db_gt_bin = (y_cls[en_te_b] == 4).astype(np.int64)
    ens_pr_auc = float(average_precision_score(db_gt_bin, pb_ens_te_c))
    ens_auroc = float(roc_auc_score(db_gt_bin, pb_ens_te_c))
    _, ens_lo, ens_hi = speaker_bootstrap_ci(
        y_cls[en_te_b], ens_cls_c, spks[en_te_b], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )

    hi_valid_te = y_bin[hi_te_b] >= 0.0
    hi_gt_te = (y_bin[hi_te_b][hi_valid_te] >= 0.5).astype(np.int64)
    ens_hi_uar4 = _hi_4class_uar(p_ens_hi_c, y_cls[hi_te_b])
    ens_hi_auroc = float(roc_auc_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    ens_hi_prauc = float(average_precision_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    hi_ns_te = np.isin(emos[hi_te_b], ["neutral", "sad"])
    hi_ns_y_te = (emos[hi_te_b][hi_ns_te] == "sad").astype(np.int64)
    ens_hi_ns_auroc = float(roc_auc_score(hi_ns_y_te, pb_ens_hi_c[hi_ns_te]))
    hi_neu_te = emos[hi_te_b] == "neutral"
    ens_hi_neu_dis = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 4))
    ens_hi_neu_calm = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 0))
    ens_hi_neu_ang = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 2))

    db_json_path = eval_dir / "dual_branch_results.json"
    old_json = json.loads(db_json_path.read_text(encoding="utf-8")) if db_json_path.exists() else {}
    db_res = {
        "stage": "stage_d_v6.0_spec_conformer",
        "n_train": int((splits == "train").sum()),
        "n_val": int(va_b.sum()),
        "n_test": int(en_te_b.sum() + hi_te_b.sum()),
        "n_test_en": int(en_te_b.sum()),
        "n_test_hi": int(hi_te_b.sum()),
        "onnx_path": "models/dual_branch_fp32.onnx",
        "aux_onnx_path": "models/dual_branch_stage_c_fp32.onnx" if use_aux else "",
        "ensemble_config": ens_cfg,
        "baseline_logreg_en_uar_cold": round(b_uar_cold, 4),
        "baseline_logreg_en_uar_traj": round(b_uar_traj, 4),
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4),
            "valence_ccc": round(db_cv, 4),
            "uar_5class": round(ens_uar_c, 4),
            "uar_5class_traj": round(ens_uar_t, 4),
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
        "latency_cpu_ms": old_json.get("latency_cpu_ms", {}),
    }
    db_json_path.write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("\nFINAL v6.0 ENSEMBLE HELD-OUT TEST METRICS:")
    print(json.dumps({"dual_branch_metrics": db_res["dual_branch_metrics"], "iitkgp_hi_test": db_res["iitkgp_hi_test"]}, indent=2))


if __name__ == "__main__":
    main()
