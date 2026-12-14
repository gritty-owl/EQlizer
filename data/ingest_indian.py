"""Consented Indian Evaluation Set Ingestion, Alpha, 2-Speaker Affine Calibration & Export.

Reads `local_audio/` metadata + 3-rater blind annotations, computes:
- Krippendorff's alpha (interval for Arousal/Valence, nominal for 5-state & binary distress)
- Pass-1 raw backup audit & Pass-2 decoy test-retest consistency (when Pass-1 archives exist)
- 2-parameter affine A/V calibration fitted strictly on 2 validation speakers (SPK_01..02)
- Held-out Indian metrics (CCC, UAR, per-class recall, binary distress AUROC/PR-AUC/Recall@tau)
- Exports de-identified `data/processed/indian_human_rater_outputs.csv` (ZERO raw audio or wav_path!)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.annotate_cli import _load_existing_rows, _pass1_backup_path, _pass2_recheck_path, is_flagged_row
from eval.metrics import (
    concordance_correlation_coefficient,
    krippendorff_alpha,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    SobbingSafeVADTracker,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    select_active_2_5s_window,
)
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import STATE_NAMES
from train.run_tier0_pipeline import _load_wav_8k

STATE_TO_IDX = {s: i for i, s in enumerate(STATE_NAMES)}


def _fit_affine_1d(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    if len(y_true) < 2 or np.std(y_pred) < 1e-6:
        return 1.0, 0.0
    a, b = np.polyfit(y_pred, y_true, 1)
    return float(a), float(b)


def _build_indian_adapter_features(rows_list: list[dict]) -> np.ndarray:
    """Build 7-d domain-adaptation features [log(p0..p4), pred_arousal_raw, pred_valence_raw]."""
    probs = np.array(
        [[float(r[f"p_{st}"]) for st in STATE_NAMES] for r in rows_list],
        dtype=np.float64,
    )
    log_p = np.log(np.clip(probs, 1e-6, 1.0))
    av = np.array(
        [[float(r["pred_arousal_raw"]), float(r["pred_valence_raw"])] for r in rows_list],
        dtype=np.float64,
    )
    return np.hstack([log_p, av])


def _fit_indian_5class_calibrator(
    val_rows: list[dict],
    c_reg: float = 0.3,
) -> LogisticRegression | None:
    """Fit leak-free 7-feature post-hoc 5-class logistic adapter strictly on val_cal speakers."""
    if len(val_rows) < 4:
        return None
    y_val = np.array([int(r["human_state_idx"]) for r in val_rows], dtype=np.int64)
    if len(np.unique(y_val)) < 2:
        return None
    x_val = _build_indian_adapter_features(val_rows)
    return LogisticRegression(C=c_reg, class_weight="balanced", max_iter=1000).fit(x_val, y_val)


def _compute_ovr_auroc_bundle(
    rows_sub: list[dict],
    yt_cls: np.ndarray,
) -> tuple[dict[str, float | None], float | None]:
    """Compute threshold-free raw 5-class one-vs-rest AUROCs and stressed-vs-calm arousal AUROC."""
    ovr_auroc: dict[str, float | None] = {}
    for c, st_name in enumerate(STATE_NAMES):
        y_c = (yt_cls == c).astype(np.int64)
        p_c = np.array([float(r[f"p_{st_name}"]) for r in rows_sub], dtype=np.float64)
        ovr_auroc[st_name] = round(float(roc_auc_score(y_c, p_c)), 4) if len(np.unique(y_c)) > 1 else None

    m_sc = np.isin(yt_cls, [0, 1])
    if np.any(yt_cls == 0) and np.any(yt_cls == 1):
        y_sc = (yt_cls[m_sc] == 1).astype(np.int64)
        a_sc = np.array(
            [float(r["pred_arousal_raw"]) for r, keep in zip(rows_sub, m_sc) if keep],
            dtype=np.float64,
        )
        sc_arousal_auroc: float | None = round(float(roc_auc_score(y_sc, a_sc)), 4)
    else:
        sc_arousal_auroc = None
    return ovr_auroc, sc_arousal_auroc


def _resolve_wav_path(raw_path: str, metadata_csv: Path) -> Path:
    wav_p = Path(raw_path)
    if wav_p.exists():
        return wav_p
    if not wav_p.is_absolute():
        for base in (metadata_csv.parent.parent, metadata_csv.parent):
            cand = base / wav_p
            if cand.exists():
                return cand
    return wav_p


def _build_rater_matrices(
    clips: list[str],
    by_clip: dict[str, list[dict]],
    min_raters: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_rater_ids = sorted(
        {str(r["rater_id"]).strip() for cname in clips for r in by_clip.get(cname, []) if r.get("rater_id")}
    )
    n_raters = max(len(unique_rater_ids), min_raters, 1)
    rater_id_to_idx = {rid: idx for idx, rid in enumerate(unique_rater_ids)}
    a_mat = np.full((n_raters, len(clips)), np.nan)
    v_mat = np.full((n_raters, len(clips)), np.nan)
    s_mat = np.full((n_raters, len(clips)), np.nan)
    for j, cname in enumerate(clips):
        for fallback_i, r in enumerate(by_clip.get(cname, [])):
            rid = str(r.get("rater_id", "")).strip()
            ri = rater_id_to_idx.get(rid, min(fallback_i, n_raters - 1))
            a_mat[ri, j] = float(r["arousal"])
            v_mat[ri, j] = float(r["valence"])
            s_mat[ri, j] = float(r["state_idx"])
    return a_mat, v_mat, s_mat


def _compute_alpha_bundle(a_mat: np.ndarray, v_mat: np.ndarray, s_mat: np.ndarray) -> dict[str, float]:
    b_mat = np.where(np.isfinite(s_mat), (s_mat == 4).astype(np.float64), np.nan)
    br_mat = np.where(np.isfinite(s_mat), np.isin(s_mat, [3, 4]).astype(np.float64), np.nan)
    return {
        "arousal": round(krippendorff_alpha(a_mat, level="interval"), 4),
        "valence": round(krippendorff_alpha(v_mat, level="interval"), 4),
        "state_5class": round(krippendorff_alpha(s_mat, level="nominal"), 4),
        "binary_distressed": round(krippendorff_alpha(b_mat, level="nominal"), 4),
        "binary_distressed_or_resigned": round(krippendorff_alpha(br_mat, level="nominal"), 4),
    }


def _summarize_subset_metrics(rows_sub: list[dict], deployed_tau: float) -> dict:
    if not rows_sub:
        return {
            "n_clips": 0,
            "arousal_ccc": 0.0,
            "valence_ccc": 0.0,
            "arousal_ccc_raw": 0.0,
            "valence_ccc_raw": 0.0,
            "uar_5class": 0.0,
            "uar_5class_no_ties": 0.0,
            "uar_speaker_ci95": [0.0, 0.0],
            "per_class_recall": {},
            "binary_distress_n_pos": 0,
            "binary_distress_auroc": None,
            "binary_distress_pr_auc": None,
            "binary_distress_recall_at_tau": None,
            "binary_distress_clip_far_at_tau": None,
            "deployed_tau": round(float(deployed_tau), 4),
        }

    yt_cls = np.array([r["human_state_idx"] for r in rows_sub], dtype=np.int64)
    yp_cls = np.array([r["pred_state_idx"] for r in rows_sub], dtype=np.int64)
    spks = np.array([r["speaker_token"] for r in rows_sub])
    uar, per_cls = unweighted_average_recall(yt_cls, yp_cls, n_classes=5)
    _, lo, hi = speaker_bootstrap_ci(
        yt_cls,
        yp_cls,
        spks,
        lambda a, b: unweighted_average_recall(a, b, n_classes=5)[0],
        n_boot=1000,
    )

    no_tie = [r for r in rows_sub if r["consensus_type"] != "tie_3way"]
    if no_tie:
        uar_no_tie, _ = unweighted_average_recall(
            np.array([r["human_state_idx"] for r in no_tie], dtype=np.int64),
            np.array([r["pred_state_idx"] for r in no_tie], dtype=np.int64),
            n_classes=5,
        )
    else:
        uar_no_tie = uar

    ha = np.array([r["human_arousal"] for r in rows_sub], dtype=np.float64)
    hv = np.array([r["human_valence"] for r in rows_sub], dtype=np.float64)
    ccc_a = concordance_correlation_coefficient(ha, np.array([r["pred_arousal_cal"] for r in rows_sub], dtype=np.float64))
    ccc_v = concordance_correlation_coefficient(hv, np.array([r["pred_valence_cal"] for r in rows_sub], dtype=np.float64))
    ccc_a_raw = concordance_correlation_coefficient(ha, np.array([r["pred_arousal_raw"] for r in rows_sub], dtype=np.float64))
    ccc_v_raw = concordance_correlation_coefficient(hv, np.array([r["pred_valence_raw"] for r in rows_sub], dtype=np.float64))

    yb = np.array([r["human_distress_majority"] for r in rows_sub], dtype=np.int64)
    pb = np.array([r["pred_distress_bin"] for r in rows_sub], dtype=np.float64)
    has_both = len(np.unique(yb)) > 1
    auroc = round(float(roc_auc_score(yb, pb)), 4) if has_both else None
    pr_auc = round(float(average_precision_score(yb, pb)), 4) if has_both else None
    rec_tau = round(float(np.mean(pb[yb == 1] >= deployed_tau)), 4) if np.any(yb == 1) else None
    far_tau = round(float(np.mean(pb[yb == 0] >= deployed_tau)), 4) if np.any(yb == 0) else None
    per_class_ovr_auroc, stressed_vs_calm_arousal_auroc = _compute_ovr_auroc_bundle(rows_sub, yt_cls)

    return {
        "n_clips": len(rows_sub),
        "arousal_ccc": round(ccc_a, 4),
        "valence_ccc": round(ccc_v, 4),
        "arousal_ccc_raw": round(ccc_a_raw, 4),
        "valence_ccc_raw": round(ccc_v_raw, 4),
        "uar_5class": round(uar, 4),
        "uar_5class_no_ties": round(uar_no_tie, 4),
        "uar_speaker_ci95": [round(lo, 4), round(hi, 4)],
        "per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in per_cls.items()},
        "per_class_ovr_auroc": per_class_ovr_auroc,
        "stressed_vs_calm_arousal_auroc": stressed_vs_calm_arousal_auroc,
        "binary_distress_n_pos": int(np.sum(yb == 1)),
        "binary_distress_auroc": auroc,
        "binary_distress_pr_auc": pr_auc,
        "binary_distress_recall_at_tau": rec_tau,
        "binary_distress_clip_far_at_tau": far_tau,
        "deployed_tau": round(float(deployed_tau), 4),
    }


def _compute_pass1_audit(clips: list[str], rater_csvs: list[Path]) -> dict | None:
    existing_raters = [p for p in rater_csvs if p.exists()]
    if not existing_raters:
        return None
    p1_paths = [_pass1_backup_path(p) for p in existing_raters]
    if not all(bp.exists() for bp in p1_paths):
        return None

    p1_by_clip: dict[str, list[dict]] = {}
    p1_maps: dict[str, dict[str, dict]] = {}
    p2_maps: dict[str, dict[str, dict]] = {}
    rc_maps: dict[str, dict[str, dict]] = {}

    for p, bp in zip(existing_raters, p1_paths):
        r1_rows = _load_existing_rows(bp)
        r2_rows = _load_existing_rows(p)
        rc_rows = _load_existing_rows(_pass2_recheck_path(p))
        for r in r1_rows:
            p1_by_clip.setdefault(r["clip_name"], []).append(r)
        rid = str((r2_rows[0]["rater_id"] if r2_rows else r1_rows[0]["rater_id"])).strip()
        p1_maps[rid] = {r["clip_name"]: r for r in r1_rows}
        p2_maps[rid] = {r["clip_name"]: r for r in r2_rows}
        rc_maps[rid] = {r["clip_name"]: r for r in rc_rows}

    a1_m, v1_m, s1_m = _build_rater_matrices(clips, p1_by_clip, min_raters=len(existing_raters))
    p1_alpha = _compute_alpha_bundle(a1_m, v1_m, s1_m)

    per_rater: dict[str, dict] = {}
    for rid in sorted(p1_maps.keys()):
        r1_d = p1_maps[rid]
        r2_d = p2_maps[rid]
        rc_d = rc_maps[rid]
        n_flagged_p1 = sum(1 for r in r1_d.values() if is_flagged_row(r) is not None)
        n_remaining_flags = sum(1 for r in r2_d.values() if is_flagged_row(r) is not None)
        decoy_names = [
            cname
            for cname in rc_d
            if cname in r1_d and is_flagged_row(r1_d[cname]) is None
        ]
        dec_info = {
            "n_decoys": len(decoy_names),
            "state_exact_rate": round(
                float(np.mean([r1_d[c]["state_idx"] == r2_d[c]["state_idx"] for c in decoy_names])), 4
            )
            if decoy_names
            else None,
            "arousal_mae": round(
                float(np.mean([abs(r1_d[c]["arousal"] - r2_d[c]["arousal"]) for c in decoy_names])), 4
            )
            if decoy_names
            else None,
            "valence_mae": round(
                float(np.mean([abs(r1_d[c]["valence"] - r2_d[c]["valence"]) for c in decoy_names])), 4
            )
            if decoy_names
            else None,
        }
        per_rater[rid] = {
            "n_flagged_pass1": n_flagged_p1,
            "n_pass2_rechecked": len(rc_d),
            "n_remaining_flags": n_remaining_flags,
            "calm_decoy_consistency": dec_info,
        }

    return {
        "pass1_krippendorff_alpha": p1_alpha,
        "per_rater_pass2_summary": per_rater,
    }


def ingest_and_evaluate_indian(
    metadata_csv: Path,
    rater_csvs: list[Path],
    models_dir: Path,
    out_csv: Path,
    out_json: Path,
    val_speakers: tuple[str, ...] = ("SPK_01", "SPK_02"),
    *,
    deployed_tau: float = 0.325,
    include_pass1_audit: bool = True,
) -> dict:
    with metadata_csv.open("r", encoding="utf-8") as f:
        meta = {r["clip_name"]: r for r in csv.DictReader(f)}

    by_clip: dict[str, list[dict]] = {}
    for p in rater_csvs:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_clip.setdefault(r["clip_name"], []).append(r)

    clips = sorted(set(meta.keys()) & set(by_clip.keys()))
    if not clips:
        raise RuntimeError("No overlapping clips between metadata CSV and rater CSVs.")

    a_mat, v_mat, s_mat = _build_rater_matrices(clips, by_clip, min_raters=len(rater_csvs))
    alpha_all = _compute_alpha_bundle(a_mat, v_mat, s_mat)

    by_language: dict[str, dict[str, float]] = {}
    for lang in sorted({meta[c]["language"] for c in clips if meta[c].get("language")}):
        idx = [j for j, c in enumerate(clips) if meta[c].get("language") == lang]
        if len(idx) >= 2:
            by_language[lang] = _compute_alpha_bundle(a_mat[:, idx], v_mat[:, idx], s_mat[:, idx])

    all_spks = sorted({meta[c]["speaker_token"] for c in clips})
    excl_spk07 = None
    if "SPK_07" in all_spks and len(all_spks) > 1:
        idx_no7 = [j for j, c in enumerate(clips) if meta[c]["speaker_token"] != "SPK_07"]
        b_no7 = _compute_alpha_bundle(a_mat[:, idx_no7], v_mat[:, idx_no7], s_mat[:, idx_no7])
        excl_spk07 = {"n_clips": len(idx_no7), **b_no7}

    per_speaker_alpha: dict[str, dict] = {}
    for spk in all_spks:
        idx_s = [j for j, c in enumerate(clips) if meta[c]["speaker_token"] == spk]
        ties_s = sum(
            1
            for j in idx_s
            if len(by_clip[clips[j]]) >= 3 and Counter(int(r["state_idx"]) for r in by_clip[clips[j]]).most_common(1)[0][1] == 1
        )
        b_s = _compute_alpha_bundle(a_mat[:, idx_s], v_mat[:, idx_s], s_mat[:, idx_s])
        per_speaker_alpha[spk] = {
            "n_clips": len(idx_s),
            "gender": meta[clips[idx_s[0]]].get("gender", ""),
            "alpha_arousal": b_s["arousal"],
            "alpha_valence": b_s["valence"],
            "alpha_state_5class": b_s["state_5class"],
            "alpha_binary_distressed": b_s["binary_distressed"],
            "n_ties": ties_s,
        }

    dual_path = models_dir / "dual_branch_fp32.onnx"
    if dual_path.exists() and (models_dir / "ensemble_config.json").exists():
        stack = load_runtime_stack(models_dir, n_threads=2)
        priors = stack.priors
        pred = stack.predictor
        ext = stack.egemaps_extractor
    else:
        priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = (
            OnnxDualBranchPredictor(dual_path, n_threads=2)
            if dual_path.exists()
            else OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
        )
        ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    rows_out: list[dict] = []
    n_3of3 = 0
    n_2of3 = 0
    n_tie = 0
    n_contra_total = 0
    n_contra_unam = 0

    for cname in clips:
        m = meta[cname]
        ratings = by_clip[cname]
        human_a = float(np.mean([float(r["arousal"]) for r in ratings]))
        human_v = float(np.mean([float(r["valence"]) for r in ratings]))
        votes = [int(r["state_idx"]) for r in ratings]
        vote_counts = Counter(votes).most_common()
        if len(votes) >= 3 and vote_counts[0][1] == len(votes):
            consensus_type = "unanimous_3of3"
            n_3of3 += 1
        elif len(votes) >= 3 and vote_counts[0][1] == 1:
            consensus_type = "tie_3way"
            n_tie += 1
        else:
            consensus_type = "majority_2of3"
            n_2of3 += 1
        maj_state = vote_counts[0][0]
        human_dis_maj = 1 if sum(v == 4 for v in votes) >= max(1, (len(votes) + 1) // 2) else 0

        if m.get("clip_type") == "contradiction":
            n_contra_total += 1
            if len(votes) >= 3 and len(set(votes)) == 1 and STATE_NAMES[votes[0]] == m.get("elicited_state"):
                n_contra_unam += 1

        wav_abs = _resolve_wav_path(m["wav_path"], metadata_csv)
        vad = SobbingSafeVADTracker(sr=SR_8K)
        x8 = _load_wav_8k(str(wav_abs), apply_peak_norm=True)
        # Match narrowband telephony bandpass + G.711 companding used to fit priors_egemaps_8k.npz
        x8_tel = g711_alaw_codec(apply_telephony_bandpass_8k(x8))
        w8, w16 = select_active_2_5s_window(x8_tel)
        vm = vad.analyze_window(w8)
        f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=(vm.voiced_ratio >= 0.15))
        pred_out = pred.predict(w8, w16, n93)
        pa, pv, probs = float(pred_out[0]), float(pred_out[1]), pred_out[2]
        bd1 = float(pred_out[3]) if len(pred_out) >= 4 else float(probs[4])

        rows_out.append(
            {
                "clip_id": cname,
                "speaker_token": m["speaker_token"],  # Opaque SPK_01..08
                "language": m["language"],            # EN or HI
                "gender": m["gender"],
                "clip_type": m.get("clip_type", ""),
                "split": "val_cal" if m["speaker_token"] in val_speakers else "held_out_test",
                "elicited_state": m["elicited_state"],
                "consensus_type": consensus_type,
                "human_arousal": round(human_a, 4),
                "human_valence": round(human_v, 4),
                "human_state_idx": maj_state,
                "human_distress_majority": human_dis_maj,
                "pred_arousal_raw": round(pa, 4),
                "pred_valence_raw": round(pv, 4),
                "pred_state_idx": int(np.argmax(probs)),
                "pred_distress_bin": round(bd1, 4),
                **{f"p_{STATE_NAMES[i]}": round(float(probs[i]), 4) for i in range(5)},
            }
        )

    # Fit 2-parameter affine A/V calibration and 7-feature 5-class adapter ONLY on val_cal speakers
    val_r = [r for r in rows_out if r["split"] == "val_cal"]
    te_r = [r for r in rows_out if r["split"] == "held_out_test"]
    aa, ab = _fit_affine_1d(np.array([r["human_arousal"] for r in val_r]), np.array([r["pred_arousal_raw"] for r in val_r]))
    va, vb = _fit_affine_1d(np.array([r["human_valence"] for r in val_r]), np.array([r["pred_valence_raw"] for r in val_r]))

    cal_c_reg = 0.3
    cal_clf = _fit_indian_5class_calibrator(val_r, c_reg=cal_c_reg)
    if cal_clf is not None and rows_out:
        pred_cal_all = cal_clf.predict(_build_indian_adapter_features(rows_out))
        for r, yp_c in zip(rows_out, pred_cal_all):
            r["pred_state_idx_cal"] = int(yp_c)
    else:
        for r in rows_out:
            r["pred_state_idx_cal"] = int(r["pred_state_idx"])

    for r in rows_out:
        r["pred_arousal_cal"] = round(float(np.clip(aa * r["pred_arousal_raw"] + ab, -1.0, 1.0)), 4)
        r["pred_valence_cal"] = round(float(np.clip(va * r["pred_valence_raw"] + vb, -1.0, 1.0)), 4)

    fieldnames = [
        "clip_id",
        "speaker_token",
        "language",
        "gender",
        "clip_type",
        "split",
        "elicited_state",
        "consensus_type",
        "human_arousal",
        "human_valence",
        "human_state_idx",
        "human_distress_majority",
        "pred_arousal_raw",
        "pred_valence_raw",
        "pred_arousal_cal",
        "pred_valence_cal",
        "pred_state_idx",
        "pred_state_idx_cal",
        "pred_distress_bin",
        *[f"p_{STATE_NAMES[i]}" for i in range(5)],
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    held_metrics = _summarize_subset_metrics(te_r, deployed_tau=deployed_tau)
    held_metrics["affine_calibration_params"] = {
        "val_speakers": list(val_speakers),
        "arousal_slope": round(aa, 4),
        "arousal_intercept": round(ab, 4),
        "valence_slope": round(va, 4),
        "valence_intercept": round(vb, 4),
    }
    if cal_clf is not None and te_r:
        yt_te_h = np.array([int(r["human_state_idx"]) for r in te_r], dtype=np.int64)
        yp_te_cal = np.array([int(r["pred_state_idx_cal"]) for r in te_r], dtype=np.int64)
        spks_te = np.array([r["speaker_token"] for r in te_r])
        uar_cal, per_cal = unweighted_average_recall(yt_te_h, yp_te_cal, n_classes=5)
        _, lo_cal, hi_cal = speaker_bootstrap_ci(
            yt_te_h,
            yp_te_cal,
            spks_te,
            lambda a, b: unweighted_average_recall(a, b, n_classes=5)[0],
            n_boot=1000,
        )
        no_tie_te = [r for r in te_r if r["consensus_type"] != "tie_3way"]
        if no_tie_te:
            uar_cal_no_tie, _ = unweighted_average_recall(
                np.array([int(r["human_state_idx"]) for r in no_tie_te], dtype=np.int64),
                np.array([int(r["pred_state_idx_cal"]) for r in no_tie_te], dtype=np.int64),
                n_classes=5,
            )
        else:
            uar_cal_no_tie = uar_cal

        dom_cal_block: dict = {
            "val_speakers": list(val_speakers),
            "fit_target": "human_state_idx",
            "c_reg": cal_c_reg,
            "n_val_clips": len(val_r),
            "n_test_clips": len(te_r),
            "uar_5class": round(uar_cal, 4),
            "uar_5class_no_ties": round(uar_cal_no_tie, 4),
            "uar_speaker_ci95": [round(lo_cal, 4), round(hi_cal, 4)],
            "per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in per_cal.items()},
        }
        el_te = [r for r in te_r if r["elicited_state"] in STATE_TO_IDX]
        if el_te:
            yt_te_el = np.array([STATE_TO_IDX[r["elicited_state"]] for r in el_te], dtype=np.int64)
            yp_te_el_cal = np.array([int(r["pred_state_idx_cal"]) for r in el_te], dtype=np.int64)
            el_uar_cal, el_per_cal = unweighted_average_recall(yt_te_el, yp_te_el_cal, n_classes=5)
            dom_cal_block["elicited_uar_5class"] = round(el_uar_cal, 4)
            dom_cal_block["elicited_per_class_recall"] = {
                STATE_NAMES[k]: round(v, 4) for k, v in el_per_cal.items()
            }
        held_metrics["domain_calibrated_5class_metrics"] = dom_cal_block

    all_metrics = _summarize_subset_metrics(rows_out, deployed_tau=deployed_tau)

    el_valid = [r for r in rows_out if r["elicited_state"] in STATE_TO_IDX]
    if el_valid:
        y_el = np.array([STATE_TO_IDX[r["elicited_state"]] for r in el_valid], dtype=np.int64)
        y_hm = np.array([r["human_state_idx"] for r in el_valid], dtype=np.int64)
        hum_vs_el_acc = round(float(np.mean(y_el == y_hm)), 4)
        hum_vs_el_uar_v, hum_vs_el_per_d = unweighted_average_recall(y_el, y_hm, n_classes=5)
        hum_vs_el_uar = round(hum_vs_el_uar_v, 4)
        hum_vs_el_per = {STATE_NAMES[k]: round(v, 4) for k, v in hum_vs_el_per_d.items()}
        el_ovr_auroc, el_sc_arousal_auroc = _compute_ovr_auroc_bundle(el_valid, y_el)
        all_metrics["elicited_per_class_ovr_auroc"] = el_ovr_auroc
        all_metrics["elicited_stressed_vs_calm_arousal_auroc"] = el_sc_arousal_auroc
    else:
        hum_vs_el_acc = None
        hum_vs_el_uar = None
        hum_vs_el_per = {}

    alpha_payload: dict = dict(alpha_all)
    if by_language:
        alpha_payload["by_language"] = by_language
    if excl_spk07 is not None:
        alpha_payload["excl_spk07"] = excl_spk07

    report: dict = {
        "n_total_clips": len(rows_out),
        "n_val_cal": len(val_r),
        "n_held_out_test": len(te_r),
        "krippendorff_alpha": alpha_payload,
        "consensus_summary": {
            "n_unanimous_3of3": n_3of3,
            "n_majority_2of3": n_2of3,
            "n_tie_3way": n_tie,
            "contradiction_clips_total": n_contra_total,
            "contradiction_clips_unanimous_match": n_contra_unam,
            "human_majority_vs_elicited_acc": hum_vs_el_acc,
            "human_majority_vs_elicited_uar": hum_vs_el_uar,
            "human_majority_vs_elicited_per_class": hum_vs_el_per,
        },
        "per_speaker_alpha": per_speaker_alpha,
        "all_clips_zero_shot_metrics": all_metrics,
        "held_out_indian_metrics": held_metrics,
    }

    if include_pass1_audit:
        p1_audit = _compute_pass1_audit(clips, rater_csvs)
        if p1_audit is not None:
            report["pass1_raw_audit"] = p1_audit
        elif out_json.exists():
            try:
                prev_rep = json.loads(out_json.read_text(encoding="utf-8"))
                if "pass1_raw_audit" in prev_rep:
                    report["pass1_raw_audit"] = prev_rep["pass1_raw_audit"]
            except Exception:
                pass

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _default_deployed_tau(root: Path, models_dir: Path | None = None) -> float:
    return float(
        load_runtime_gate_config(
            models_dir or (root / "models"),
            fallback_sweep_json=root / "eval" / "operating_point_sweep.json",
        ).tau_distress
    )


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Ingest 3-rater blind Indian annotations & evaluate vs model outputs.")
    ap.add_argument("--meta", type=Path, default=root_dir / "local_audio" / "meta.csv")
    ap.add_argument(
        "--raters",
        type=Path,
        nargs="+",
        default=[
            root_dir / "data" / "processed" / "annotations_rater_R1.csv",
            root_dir / "data" / "processed" / "annotations_rater_R2.csv",
            root_dir / "data" / "processed" / "annotations_rater_R3.csv",
        ],
    )
    ap.add_argument("--models-dir", type=Path, default=root_dir / "models")
    ap.add_argument("--out-csv", type=Path, default=root_dir / "data" / "processed" / "indian_human_rater_outputs.csv")
    ap.add_argument("--out-json", type=Path, default=root_dir / "eval" / "indian_human_rater_report.json")
    ap.add_argument("--tau", type=float, default=None, help="Deployed binary distress threshold (default: from operating_point_sweep.json).")
    args = ap.parse_args()

    tau_val = float(args.tau) if args.tau is not None else _default_deployed_tau(root_dir)
    rep = ingest_and_evaluate_indian(
        metadata_csv=args.meta,
        rater_csvs=args.raters,
        models_dir=args.models_dir,
        out_csv=args.out_csv,
        out_json=args.out_json,
        deployed_tau=tau_val,
    )
    print(json.dumps(rep, indent=2))
