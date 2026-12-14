"""Stage D v6.0 Hybrid Val-Only Ensemble Calibration & Single Held-Out Test Evaluation.

Calibrates the v6.0 Hybrid runtime ensemble strictly on `split == 'val'`:
- Base specialist: `models/dual_branch_fp32.onnx` (v4.1 CNN-BiGRU, `pcen_v2_8k`, eGeMAPS + Log-Mel)
- SSL specialist: `models/ssl_pstn_6l_fp32.onnx` (contiguous 6-layer PSTN Wav2Vec2, trailing 2.0 s @ 16 kHz)
- Optional `<1 ms` HistGBDT ONNX (`egemaps_gbdt_5cls.onnx`, `egemaps_gbdt_bin.onnx`)
- Post-blend binary Platt calibration `(bin_post_temp, bin_post_bias)` & Stage-1 entropy guard calibration.

Evaluates `split == 'test'` ONCE via `OnnxDualBranchPredictor` (`predict_from_features(..., win_16k=...)`)
and writes `eval/dual_branch_results.json`.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from eval.degrade import degrade_g711_alaw_50_50
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, extract_logmel_deltas_8k
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import (
    NormaliserPriors,
    PriorClampedNormaliser,
    sanitize_egemaps_93_np,
    transform_speaker_corpus,
)
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _load_wav_8k
from train.train_fusion import fit_platt_1d
from train.train_stage_c import _calibrate_stage1_entropy_val, _hi_4class_uar


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _build_aligned_degraded_views(
    rows_subset: list[dict],
    seed: int,
    ext: OpenSmileEGemapsExtractor,
    win_samples_16k: int = 32_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 50/50 G.711 A-law degraded views with aligned (X_raw_88, M_logmel_3ch, wav_16k_2s)."""
    rng = np.random.default_rng(seed)
    n = len(rows_subset)
    x_raw = np.zeros((n, 88), dtype=np.float32)
    m_all = np.zeros((n, 3, 64, 251), dtype=np.float32)
    w16_out = np.zeros((n, win_samples_16k), dtype=np.float32)
    for i, r in enumerate(rows_subset):
        w8, w16 = degrade_g711_alaw_50_50(
            _load_wav_8k(r["wav_path"], apply_peak_norm=False),
            is_clean=(i % 2 == 0),
            rng=rng,
        )
        x_raw[i] = np.nan_to_num(ext.extract(w8), nan=0.0)
        m_all[i] = extract_logmel_deltas_8k(w8)
        w16_out[i] = w16[-win_samples_16k:]
    return x_raw, m_all, w16_out


def main() -> None:
    t0 = time.perf_counter()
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

    # Reconstruct aligned degraded views (eGeMAPS + Log-Mel + 2.0 s 16 kHz PSTN waveforms) strictly per split
    print("Preparing aligned 8k/16k PSTN degraded views for val (1,580) & test (1,937)...")
    ext = OpenSmileEGemapsExtractor(SR_8K)
    X_raw_va, M_va, w16_va = _build_aligned_degraded_views([rows[i] for i in va_idx], seed=2026, ext=ext)
    X_raw_en_te, M_en_te, w16_en_te = _build_aligned_degraded_views([rows[i] for i in en_te_idx], seed=3026, ext=ext)
    X_raw_hi_te, M_hi_te, w16_hi_te = _build_aligned_degraded_views([rows[i] for i in hi_te_idx], seed=4026, ext=ext)

    X_va_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_va], axis=0)
    X_va_traj = transform_speaker_corpus(X_raw_va, spks[va_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)
    X_en_te_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_en_te], axis=0)
    X_en_te_traj = transform_speaker_corpus(X_raw_en_te, spks[en_te_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)
    X_hi_te_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_hi_te], axis=0)
    X_va_cold_san = sanitize_egemaps_93_np(X_va_cold)
    X_va_traj_san = sanitize_egemaps_93_np(X_va_traj)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_traj[en_tr_b], y_cls[en_tr_b])
    b_uar_traj, _ = unweighted_average_recall(y_cls[en_te_b], logreg.predict(X_en_te_traj), 5)
    b_uar_cold, _ = unweighted_average_recall(y_cls[en_te_b], logreg.predict(X_en_te_cold), 5)

    so1 = ort.SessionOptions(); so1.intra_op_num_threads = 2
    s_db = ort.InferenceSession(str(models / "dual_branch_fp32.onnx"), sess_options=so1, providers=["CPUExecutionProvider"])
    s_gb5 = ort.InferenceSession(str(models / "egemaps_gbdt_5cls.onnx"), sess_options=so1, providers=["CPUExecutionProvider"])
    s_gbb = ort.InferenceSession(str(models / "egemaps_gbdt_bin.onnx"), sess_options=so1, providers=["CPUExecutionProvider"])

    ssl_6l_v7 = models / "ssl_pstn_6l_v7_fp32.onnx"
    ssl_12l = models / "ssl_pstn_12l_fp32.onnx"
    ssl_6l = models / "ssl_pstn_6l_fp32.onnx"
    if ssl_6l_v7.exists():
        ssl_onnx_path = ssl_6l_v7
        ssl_tag = "6L-v7"
        ver_str = "eqlizer-v7.0"
        ssl_rel_str = "models/ssl_pstn_6l_v7_fp32.onnx"
        stage_name = "stage_d_v7.0_ssl6l_hybrid"
    elif ssl_12l.exists():
        ssl_onnx_path = ssl_12l
        ssl_tag = "12L"
        ver_str = "eqlizer-v7.0"
        ssl_rel_str = "models/ssl_pstn_12l_fp32.onnx"
        stage_name = "stage_d_v7.0_ssl12l_hybrid"
    else:
        ssl_onnx_path = ssl_6l
        ssl_tag = "6L"
        ver_str = "eqlizer-v6.0"
        ssl_rel_str = "models/ssl_pstn_6l_fp32.onnx"
        stage_name = "stage_d_v6.0_ssl6l_hybrid"
    so_ssl = ort.SessionOptions(); so_ssl.intra_op_num_threads = 4; so_ssl.inter_op_num_threads = 1
    so_ssl.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s_ssl = ort.InferenceSession(str(ssl_onnx_path), sess_options=so_ssl, providers=["CPUExecutionProvider"])

    def _run_db_va(X_arr: np.ndarray):
        n = len(va_idx)
        p5 = np.zeros((n, 5), dtype=np.float64)
        pb = np.zeros(n, dtype=np.float64)
        for k in range(n):
            _, p, b = s_db.run(None, {"egemaps_93": X_arr[k : k + 1], "logmel_8k": M_va[k : k + 1]})
            p5[k] = p[0]
            pb[k] = float(b.reshape(-1)[0])
        return p5, pb

    print(f"Running val inference for Dual-Branch, GBDT, and {ssl_tag}-SSL ONNX (CPU ORT 4T)...")
    p5_db_c, pb_db_c = _run_db_va(X_va_cold)
    p5_db_t, pb_db_t = _run_db_va(X_va_traj)
    p5_gb_c = s_gb5.run(None, {"egemaps_93": X_va_cold_san})[0].astype(np.float64)
    p5_gb_t = s_gb5.run(None, {"egemaps_93": X_va_traj_san})[0].astype(np.float64)
    pb_gb_c = s_gbb.run(None, {"egemaps_93": X_va_cold_san})[0].reshape(-1).astype(np.float64)
    pb_gb_t = s_gbb.run(None, {"egemaps_93": X_va_traj_san})[0].reshape(-1).astype(np.float64)

    n_va = len(va_idx)
    p5_ssl = np.zeros((n_va, 5), dtype=np.float64)
    pb_ssl = np.zeros(n_va, dtype=np.float64)
    for k in range(n_va):
        _, p, b = s_ssl.run(None, {"wav_16k": w16_va[k : k + 1]})
        p5_ssl[k] = p[0]
        pb_ssl[k] = float(b.reshape(-1)[0])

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

    # 1. Val-only 5-class weight & cls_logit_adj_bias search: base=(1-wg)*db + wg*gb, final=(1-ws)*base + ws*ssl
    def _apply_logit_adj(p: np.ndarray, bias: np.ndarray) -> np.ndarray:
        lp = np.log(np.clip(p, 1e-9, 1.0)) + bias[None, :]
        lp = lp - lp.max(axis=-1, keepdims=True)
        ep = np.exp(lp)
        return ep / np.maximum(ep.sum(axis=-1, keepdims=True), 1e-9)

    best_cls = (0.0, 0.85, np.zeros(5, dtype=np.float64), -999.0)
    for wg_c in (0.0, 0.12, 0.25, 0.35):
        p_b_c = (1.0 - wg_c) * p5_db_c + wg_c * p5_gb_c
        p_b_t = (1.0 - wg_c) * p5_db_t + wg_c * p5_gb_t
        p_b_c /= np.maximum(p_b_c.sum(axis=-1, keepdims=True), 1e-9)
        p_b_t /= np.maximum(p_b_t.sum(axis=-1, keepdims=True), 1e-9)
        for ws_c in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
            pc = (1.0 - ws_c) * p_b_c + ws_c * p5_ssl
            pt = (1.0 - ws_c) * p_b_t + ws_c * p5_ssl
            pc /= np.maximum(pc.sum(axis=-1, keepdims=True), 1e-9)
            pt /= np.maximum(pt.sum(axis=-1, keepdims=True), 1e-9)
            best_sub = (np.zeros(5, dtype=np.float64), -999.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for b0 in (0.0, 0.25, 0.45):
                for b1 in (0.0, 0.35, 0.65, 0.90):
                    for b3 in (0.0, 0.40, 0.75, 1.00):
                        for b4 in (-0.60, -0.45, -0.30, -0.15, 0.0):
                            bias = np.array([b0, b1, 0.0, b3, b4], dtype=np.float64)
                            pc_a = _apply_logit_adj(pc, bias)
                            pt_a = _apply_logit_adj(pt, bias)
                            uc, per_c = unweighted_average_recall(y_cls[va_b][va_en_rel], pc_a[va_en_rel].argmax(-1), 5)
                            ut, per_t = unweighted_average_recall(y_cls[va_b][va_en_rel], pt_a[va_en_rel].argmax(-1), 5)
                            u_en = 0.5 * (uc + ut)
                            min_en_rec = 0.5 * (min(per_c.values()) + min(per_t.values()))
                            en_cls4_rec = 0.5 * (per_c.get(4, 0.0) + per_t.get(4, 0.0))
                            u_hi4 = 0.5 * (
                                _hi_4class_uar(pc_a[va_hi_rel], y_cls[va_b][va_hi_rel])
                                + _hi_4class_uar(pt_a[va_hi_rel], y_cls[va_b][va_hi_rel])
                            )
                            neu_calm = float(np.mean(pc_a[va_hi_neu].argmax(-1) == 0)) if np.any(va_hi_neu) else 0.0
                            neu_dis = float(np.mean(pc_a[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
                            neu_p4 = pc_a[va_hi_neu, 4]
                            neu_p4_max = float(np.max(neu_p4)) if len(neu_p4) else 0.0
                            neu_p4_q90 = float(np.quantile(neu_p4, 0.90)) if len(neu_p4) else 0.0
                            sc = (
                                u_en
                                + 0.35 * u_hi4
                                + 0.35 * min_en_rec
                                - 0.80 * max(0.45 - min_en_rec, 0.0)
                                + 0.25 * neu_calm
                                - 2.5 * max(neu_dis - 0.02, 0.0)
                                - 0.80 * max(neu_p4_max - 0.18, 0.0)
                                - 1.50 * max(neu_p4_q90 - 0.08, 0.0)
                                - 0.010 * float(np.sum(bias * bias))
                            )
                            if sc > best_sub[1]:
                                best_sub = (bias, sc, u_en, u_hi4, min_en_rec, neu_calm, neu_dis, neu_p4_max, neu_p4_q90)
            b_opt, sc, u_en, u_hi4, min_rec, neu_calm, neu_dis, p4_max, p4_q90 = best_sub
            print(
                f"  [VAL 5cls wg={wg_c:.2f} ws={ws_c:.2f} adj={np.round(b_opt, 2).tolist()}] "
                f"u_en={u_en:.4f} u_hi4={u_hi4:.4f} min={min_rec:.3f} "
                f"neuC={neu_calm:.2f} neuD={neu_dis:.2f} p4max={p4_max:.3f} p4q90={p4_q90:.3f} -> sc={sc:.4f}"
            )
            if sc > best_cls[3]:
                best_cls = (wg_c, ws_c, b_opt, sc)

    w_gbdt_cls, w_ssl_cls, best_bias, best_cls_sc = best_cls
    print(f"Selected VAL 5cls: wg={w_gbdt_cls:.2f}, ws={w_ssl_cls:.2f}, cls_logit_adj_bias={np.round(best_bias, 4).tolist()}, sc={best_cls_sc:.4f}")

    # 2. Val-only binary distress search: log-odds blend matching runtime predict_from_features()
    l_db_c, l_db_t = _logit(pb_db_c), _logit(pb_db_t)
    l_gb_c, l_gb_t = _logit(pb_gb_c), _logit(pb_gb_t)
    l_ssl = _logit(pb_ssl)

    best_bin = (0.0, 0.75, -999.0)
    for wg_b in (0.0, 0.05, 0.10, 0.15):
        l_b_c = (1.0 - wg_b) * l_db_c + wg_b * l_gb_c
        l_b_t = (1.0 - wg_b) * l_db_t + wg_b * l_gb_t
        for ws_b in (0.55, 0.65, 0.70, 0.75):
            lo_c = (1.0 - ws_b) * l_b_c + ws_b * l_ssl
            lo_t = (1.0 - ws_b) * l_b_t + ws_b * l_ssl
            bc, bt = _sigmoid(lo_c), _sigmoid(lo_t)
            en_pr = 0.5 * (
                float(average_precision_score((y_cls[va_b][va_en_rel] == 4).astype(int), bc[va_en_rel]))
                + float(average_precision_score((y_cls[va_b][va_en_rel] == 4).astype(int), bt[va_en_rel]))
            )
            en_auc = 0.5 * (
                float(roc_auc_score((y_cls[va_b][va_en_rel] == 4).astype(int), bc[va_en_rel]))
                + float(roc_auc_score((y_cls[va_b][va_en_rel] == 4).astype(int), bt[va_en_rel]))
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
            sc = 1.20 * en_pr + 0.60 * en_auc + 0.65 * rec5 + 0.45 * hi_auc + 0.35 * hi_ns_auc - 0.15 * g_gap - 0.10 * a_gap
            print(f"  [VAL bin  wg={wg_b:.2f} ws={ws_b:.2f}] en_pr={en_pr:.4f} en_auc={en_auc:.4f} rec5={rec5:.4f} hi_auc={hi_auc:.4f} hi_ns={hi_ns_auc:.4f} -> sc={sc:.4f}")
            if sc > best_bin[2]:
                best_bin = (wg_b, ws_b, sc)

    w_gbdt_bin, w_ssl_bin, _ = best_bin

    # 3. Post-blend binary Platt calibration on val
    lo_va_c = (1.0 - w_ssl_bin) * ((1.0 - w_gbdt_bin) * l_db_c + w_gbdt_bin * l_gb_c) + w_ssl_bin * l_ssl
    lo_va_t = (1.0 - w_ssl_bin) * ((1.0 - w_gbdt_bin) * l_db_t + w_gbdt_bin * l_gb_t) + w_ssl_bin * l_ssl
    lo_both = np.concatenate([lo_va_c[va_bin_valid], lo_va_t[va_bin_valid]], axis=0)
    gt_both = np.concatenate([va_bin_gt, va_bin_gt], axis=0)
    bin_post_temp, bin_post_bias, pre_br, post_br = fit_platt_1d(lo_both, gt_both)
    cal_lo_c = lo_va_c / bin_post_temp + bin_post_bias
    nd_va_m = va_bin_valid & (y_bin[va_b] == 0.0)
    cb_mu_pop = float(np.median(cal_lo_c[nd_va_m])) if np.any(nd_va_m) else -3.5

    cfg_path = models / "ensemble_config.json"
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    ens_cfg = {
        "model_version": ver_str,
        "dsp_schema": "pcen_v2_8k",
        "aux_dual_branch_onnx": "",
        "w_aux_db_av": 0.0,
        "w_aux_db_cls": 0.0,
        "w_aux_db_bin": 0.0,
        "ssl_specialist_onnx": ssl_rel_str,
        "ssl_window_samples": 32000,
        "ssl_intra_op_threads": 4,
        "w_ssl_av": 0.75,
        "w_ssl_cls": round(w_ssl_cls, 4),
        "w_ssl_bin": round(w_ssl_bin, 4),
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
        "cls_logit_adj_bias": [round(float(x), 4) for x in best_bias],
        "tau_post_logit_adj": 0.0,
        "f0_cal_slope": 0.0,
        "f0_cal_intercept": 0.0,
        "bin_post_temp": round(bin_post_temp, 4),
        "bin_post_bias": round(bin_post_bias, 4),
        "stage1_calibrated_max_norm_entropy": 0.97,
        "stage1_calibrated_entropy_abstain_floor": 0.05,
        "ema_alpha_distress": 0.65,
        "causal_baseline_rho": 0.0,
        "causal_baseline_mu_pop": round(cb_mu_pop, 4),
        "causal_baseline_gate_p": 0.25,
        "causal_baseline_clip": 0.8,
    }
    if "gate_operating_point" in old_cfg:
        ens_cfg["gate_operating_point"] = old_cfg["gate_operating_point"]
    cfg_path.write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")

    cal_max_ent, cal_floor = _calibrate_stage1_entropy_val(root, n_calls_per_class=24)
    ens_cfg["stage1_calibrated_max_norm_entropy"] = cal_max_ent
    ens_cfg["stage1_calibrated_entropy_abstain_floor"] = cal_floor
    cfg_path.write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    print(f"{ver_str} Hybrid Val Platt Brier {pre_br:.4f} -> {post_br:.4f} | w_ssl_cls={w_ssl_cls}, w_gbdt_cls={w_gbdt_cls}, w_ssl_bin={w_ssl_bin}, w_gbdt_bin={w_gbdt_bin}, mu_pop={cb_mu_pop:.3f}")

    # 4. Single held-out test pass via runtime OnnxDualBranchPredictor (predict_from_features(..., win_16k=...))
    pred_runtime = OnnxDualBranchPredictor(models / "dual_branch_fp32.onnx", n_threads=2)

    def _eval_test_onnx(X_arr: np.ndarray, M_arr: np.ndarray, w16_arr: np.ndarray):
        n_s = len(X_arr)
        av_o = np.zeros((n_s, 2), dtype=np.float32)
        p5_o = np.zeros((n_s, 5), dtype=np.float32)
        pb_o = np.zeros(n_s, dtype=np.float32)
        for k in range(n_s):
            a, v, p5, pb = pred_runtime.predict_from_features(
                X_arr[k], M_arr[k], win_16k=w16_arr[k]
            )
            av_o[k, 0] = a
            av_o[k, 1] = v
            p5_o[k] = p5
            pb_o[k] = pb
        return av_o, p5_o, pb_o

    print("Running single held-out TEST evaluation via OnnxDualBranchPredictor...")
    db_av, p_ens_te_c, pb_ens_te_c = _eval_test_onnx(X_en_te_cold, M_en_te, w16_en_te)
    _, p_ens_te_t, _ = _eval_test_onnx(X_en_te_traj, M_en_te, w16_en_te)
    _, p_ens_hi_c, pb_ens_hi_c = _eval_test_onnx(X_hi_te_cold, M_hi_te, w16_hi_te)
    pred_runtime.close()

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
        "stage": stage_name,
        "branch_noise_alignment": "shared_waveform_aligned",
        "n_train": int((splits == "train").sum()),
        "n_val": int(va_b.sum()),
        "n_test": int(en_te_b.sum() + hi_te_b.sum()),
        "n_test_en": int(en_te_b.sum()),
        "n_test_hi": int(hi_te_b.sum()),
        "onnx_path": "models/dual_branch_fp32.onnx",
        "ssl_onnx_path": ssl_rel_str,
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
    print(f"\nFINAL {ver_str} HYBRID HELD-OUT TEST METRICS ({time.perf_counter() - t0:.1f}s):")
    print(json.dumps({"dual_branch_metrics": db_res["dual_branch_metrics"], "iitkgp_hi_test": db_res["iitkgp_hi_test"]}, indent=2))


if __name__ == "__main__":
    main()
