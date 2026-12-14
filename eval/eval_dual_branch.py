"""Frozen Held-Out Dual-Branch + 6L-SSL Hybrid Benchmark Evaluator for `make reproduce`.

Reproduces `eval/dual_branch_results.json` purely from the frozen ONNX ensemble in
`models/` (`models/ensemble_config.json`, `models/dual_branch_fp32.onnx`, optional SSL
and HistGBDT ONNX heads) on `data/processed/manifest_frozen.csv`, without running any
training or calibration search.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.degrade import degrade_g711_alaw_50_50
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, extract_logmel_deltas_8k
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _load_wav_8k


def _hi_4class_uar(probs_np: np.ndarray, y_gt: np.ndarray) -> float:
    p4 = np.stack(
        [probs_np[:, 0], probs_np[:, 2], probs_np[:, 1], probs_np[:, 3] + probs_np[:, 4]],
        axis=-1,
    )
    pred4 = p4.argmax(-1)
    gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
    gt4 = np.array([gt_map.get(int(c), 0) for c in y_gt], dtype=np.int64)
    return unweighted_average_recall(gt4, pred4, 4)[0]


def _build_aligned_degraded_views(
    rows_subset: list[dict],
    seed: int,
    ext: OpenSmileEGemapsExtractor,
    win_samples_16k: int = 32_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic 50/50 G.711 A-law degraded views matching calibration test protocol."""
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


def evaluate_dual_branch_results(root: Path, n_threads: int = 2) -> dict:
    """Evaluate frozen ONNX runtime stack on held-out EN & HI test splits and write `dual_branch_results.json`."""
    t0 = time.perf_counter()
    proc = root / "data" / "processed"
    models = root / "models"
    eval_dir = root / "eval"
    manifest_p = proc / "manifest_frozen.csv"
    db_json_path = eval_dir / "dual_branch_results.json"
    old_json = json.loads(db_json_path.read_text(encoding="utf-8")) if db_json_path.exists() else {}

    with manifest_p.open("r", encoding="utf-8") as f:
        base_manifest = list(csv.DictReader(f))

    en_te_rows = [r for r in base_manifest if r["split"] == "test" and r["corpus"] != "IITKGP-SEHSC"]
    hi_te_rows = [r for r in base_manifest if r["split"] == "test" and r["corpus"] == "IITKGP-SEHSC"]

    cache_p = proc / "features_cache_8k.npz"
    priors_d = np.load(models / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])

    ens_cfg_p = models / "ensemble_config.json"
    ens_cfg = json.loads(ens_cfg_p.read_text(encoding="utf-8")) if ens_cfg_p.exists() else {}
    win_samples_16k = int(ens_cfg.get("ssl_window_samples", 32_000))
    ssl_rel_str = str(ens_cfg.get("ssl_specialist_onnx") or "")

    ext = OpenSmileEGemapsExtractor(SR_8K)
    X_raw_en_te, M_en_te, w16_en_te = _build_aligned_degraded_views(
        en_te_rows, seed=3026, ext=ext, win_samples_16k=win_samples_16k
    )
    X_raw_hi_te, M_hi_te, w16_hi_te = _build_aligned_degraded_views(
        hi_te_rows, seed=4026, ext=ext, win_samples_16k=win_samples_16k
    )

    spks_en_te = np.array([r["speaker_id"] for r in en_te_rows])
    y_cls_en_te = np.array([int(r["state_idx"]) for r in en_te_rows], dtype=np.int64)
    y_av_en_te = np.array(
        [[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in en_te_rows],
        dtype=np.float32,
    )

    emos_hi_te = np.array([str(r.get("raw_emotion", "")).lower() for r in hi_te_rows])
    y_cls_hi_te = np.array([int(r["state_idx"]) for r in hi_te_rows], dtype=np.int64)
    y_bin_hi_te = np.array(
        [1.0 if em == "sad" else (-1.0 if em == "fearful" else 0.0) for em in emos_hi_te],
        dtype=np.float32,
    )

    X_en_te_cold = np.stack(
        [PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_en_te],
        axis=0,
    )
    X_en_te_traj = transform_speaker_corpus(
        X_raw_en_te, spks_en_te, priors, simulate_call_resets=True, reset_prob=0.25, seed=456
    )
    X_hi_te_cold = np.stack(
        [PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_hi_te],
        axis=0,
    )

    n_train = sum(1 for r in base_manifest if r["split"] == "train")
    n_val = sum(1 for r in base_manifest if r["split"] == "val")
    b_uar_cold = float(old_json.get("baseline_logreg_en_uar_cold", 0.0))
    b_uar_traj = float(old_json.get("baseline_logreg_en_uar_traj", 0.0))

    if cache_p.exists():
        cd = np.load(cache_p, allow_pickle=False)
        if "manifest_indices" in cd and int(cd.get("schema_v", 0)) >= 4:
            X_cache_raw = cd["X_raw"].astype(np.float32)
            m_idx = cd["manifest_indices"].astype(np.int32)
            del cd
            c_rows = [base_manifest[int(i)] for i in m_idx]
            c_splits = np.array([r["split"] for r in c_rows])
            c_corps = np.array([r["corpus"] for r in c_rows])
            c_spks = np.array([r["speaker_id"] for r in c_rows])
            c_y_cls = np.array([int(r["state_idx"]) for r in c_rows], dtype=np.int64)
            tr_b = c_splits == "train"
            va_b = c_splits == "val"
            en_tr_b = tr_b & (c_corps != "IITKGP-SEHSC")
            n_train = int(tr_b.sum())
            n_val = int(va_b.sum())
            X_tr_traj = transform_speaker_corpus(
                X_cache_raw[tr_b],
                c_spks[tr_b],
                priors,
                simulate_call_resets=True,
                reset_prob=0.25,
                seed=42,
            )
            X_all_traj_en = X_tr_traj[c_corps[tr_b] != "IITKGP-SEHSC"]
            logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
                X_all_traj_en, c_y_cls[en_tr_b]
            )
            b_uar_traj, _ = unweighted_average_recall(y_cls_en_te, logreg.predict(X_en_te_traj), 5)
            b_uar_cold, _ = unweighted_average_recall(y_cls_en_te, logreg.predict(X_en_te_cold), 5)
        else:
            del cd

    pred_runtime = OnnxDualBranchPredictor(models / "dual_branch_fp32.onnx", n_threads=n_threads)
    try:
        use_win16 = bool(pred_runtime.has_ssl_specialist)

        def _eval_onnx(
            X_arr: np.ndarray,
            M_arr: np.ndarray,
            w16_arr: np.ndarray,
            ssl_cache: list | None = None,
        ):
            n_s = len(X_arr)
            av_o = np.zeros((n_s, 2), dtype=np.float32)
            p5_o = np.zeros((n_s, 5), dtype=np.float32)
            pb_o = np.zeros(n_s, dtype=np.float32)
            ssl_out_list = [] if (use_win16 and ssl_cache is None) else ssl_cache
            for k in range(n_s):
                ssl_k = None
                if use_win16:
                    if ssl_cache is not None:
                        ssl_k = ssl_cache[k]
                    else:
                        ssl_k = pred_runtime.run_ssl_only(w16_arr[k])
                        ssl_out_list.append(ssl_k)
                a, v, p5, pb = pred_runtime.predict_from_features(
                    X_arr[k],
                    M_arr[k],
                    precomputed_ssl=ssl_k,
                )
                av_o[k, 0] = a
                av_o[k, 1] = v
                p5_o[k] = p5
                pb_o[k] = pb
            return av_o, p5_o, pb_o, ssl_out_list

        db_av, p_ens_te_c, pb_ens_te_c, ssl_en_cache = _eval_onnx(X_en_te_cold, M_en_te, w16_en_te)
        _, p_ens_te_t, _, _ = _eval_onnx(X_en_te_traj, M_en_te, w16_en_te, ssl_cache=ssl_en_cache)
        _, p_ens_hi_c, pb_ens_hi_c, _ = _eval_onnx(X_hi_te_cold, M_hi_te, w16_hi_te)
    finally:
        pred_runtime.close()

    ens_cls_c = p_ens_te_c.argmax(-1)
    ens_cls_t = p_ens_te_t.argmax(-1)
    ens_uar_c, ens_per_c = unweighted_average_recall(y_cls_en_te, ens_cls_c, 5)
    ens_uar_t, _ = unweighted_average_recall(y_cls_en_te, ens_cls_t, 5)
    db_ca = concordance_correlation_coefficient(y_av_en_te[:, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(y_av_en_te[:, 1], db_av[:, 1])
    db_gt_bin = (y_cls_en_te == 4).astype(np.int64)
    ens_pr_auc = float(average_precision_score(db_gt_bin, pb_ens_te_c))
    ens_auroc = float(roc_auc_score(db_gt_bin, pb_ens_te_c))
    _, ens_lo, ens_hi = speaker_bootstrap_ci(
        y_cls_en_te,
        ens_cls_c,
        spks_en_te,
        lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0],
        n_boot=500,
    )

    hi_valid_te = y_bin_hi_te >= 0.0
    hi_gt_te = (y_bin_hi_te[hi_valid_te] >= 0.5).astype(np.int64)
    ens_hi_uar4 = _hi_4class_uar(p_ens_hi_c, y_cls_hi_te)
    ens_hi_auroc = float(roc_auc_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    ens_hi_prauc = float(average_precision_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    hi_ns_te = np.isin(emos_hi_te, ["neutral", "sad"])
    hi_ns_y_te = (emos_hi_te[hi_ns_te] == "sad").astype(np.int64)
    ens_hi_ns_auroc = float(roc_auc_score(hi_ns_y_te, pb_ens_hi_c[hi_ns_te]))
    hi_neu_te = emos_hi_te == "neutral"
    ens_hi_neu_dis = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 4))
    ens_hi_neu_calm = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 0))
    ens_hi_neu_ang = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 2))

    lat_p = eval_dir / "latency_report.json"
    if lat_p.exists():
        lat_d = json.loads(lat_p.read_text(encoding="utf-8"))
        latency_block = {
            "full_end_to_end_p50": lat_d["p50_ms"],
            "full_end_to_end_p95": lat_d["p95_ms"],
            "full_end_to_end_max": lat_d["max_ms"],
            "est_concurrent_calls_64core": lat_d["est_concurrent_calls_64core_at_70pct_util"],
        }
    else:
        latency_block = old_json.get("latency_cpu_ms", {})

    ver_str = str(ens_cfg.get("model_version") or "eqlizer-v7.0")
    if "v7" in Path(ssl_rel_str).name or ver_str == "eqlizer-v7.0":
        stage_name = "stage_d_v7.0_ssl6l_hybrid"
    elif ssl_rel_str:
        stage_name = f"stage_d_{ver_str.replace('eqlizer-', '')}_ssl_hybrid"
    else:
        stage_name = str(old_json.get("stage") or f"{ver_str}_dual_branch")

    db_res = {
        "stage": stage_name,
        "branch_noise_alignment": "shared_waveform_aligned",
        "n_train": n_train,
        "n_val": n_val,
        "n_test": int(len(en_te_rows) + len(hi_te_rows)),
        "n_test_en": int(len(en_te_rows)),
        "n_test_hi": int(len(hi_te_rows)),
        "onnx_path": "models/dual_branch_fp32.onnx",
        "ssl_onnx_path": ssl_rel_str or None,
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
        "latency_cpu_ms": latency_block,
    }
    db_json_path.parent.mkdir(parents=True, exist_ok=True)
    db_json_path.write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print(f"Regenerated {db_json_path} in {time.perf_counter() - t0:.1f}s")
    return db_res


if __name__ == "__main__":
    evaluate_dual_branch_results(Path(__file__).resolve().parents[1])
