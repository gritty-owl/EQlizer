"""Speaker-Level Bootstrap Demographic Fairness Evaluator (constraints.md §3.2 & §5 #6).

Evaluates promoted Dual-Branch v3 + GBDT Ensemble (with Tier-0 fallback) across:
- public_en_gender (unpooled EN 5-class), iitkgp_hindi_gender (unpooled HI 4-class),
  age_band (EN 5-class, excluding single-speaker <2-spk subgroups from delta_max), and corpus
- Evaluates binary distress recall at the DEPLOYED operating point tau from
  `eval/operating_point_sweep.json` alongside threshold-free PR-AUC and AUROC.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.degrade import degrade_g711_alaw_50_50
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, select_active_2_5s_window
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def _load_deployed_tau(root: Path, models_dir: Path | None = None) -> float:
    mdir = models_dir or (root / "models")
    return float(
        load_runtime_gate_config(
            mdir,
            fallback_sweep_json=root / "eval" / "operating_point_sweep.json",
        ).tau_distress
    )


def run_fairness_audit(manifest_csv: Path, models_dir: Path, out_json: Path) -> dict:
    root = manifest_csv.resolve().parents[2]
    deployed_tau = _load_deployed_tau(root, models_dir=models_dir)

    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))

    dual_path = models_dir / "dual_branch_fp32.onnx"
    use_db = dual_path.exists()
    if use_db and (models_dir / "ensemble_config.json").exists():
        stack = load_runtime_stack(models_dir, n_threads=2)
        priors = stack.priors
        pred = stack.predictor
    else:
        priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = (
            OnnxDualBranchPredictor(dual_path, n_threads=2)
            if use_db
            else OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
        )

    cache_file = manifest_csv.parent / "features_cache_8k.npz"
    cached_X = cached_M = None
    cache_aligned = False
    te_pairs: list[tuple[int, dict]] = []

    if cache_file.exists():
        cd = np.load(cache_file)
        if int(cd.get("schema_v", 0)) >= 4 and "manifest_indices" in cd:
            cached_X = cd["X_raw"].astype(np.float32)
            cached_M = cd["M_all"].astype(np.float32)
            m_idx = cd["manifest_indices"]
            for c_i, orig_i in enumerate(m_idx):
                r = base_rows[int(orig_i)]
                if r["split"] == "test":
                    te_pairs.append((c_i, r))
            cache_aligned = True

    if not cache_aligned:
        te_pairs = [(i, r) for i, r in enumerate(base_rows) if r["split"] == "test"]

    use_ssl = bool(use_db and getattr(pred, "has_ssl_specialist", False))
    ext = (
        stack.egemaps_extractor
        if (use_db and (models_dir / "ensemble_config.json").exists())
        else (None if cache_aligned and not use_ssl else OpenSmileEGemapsExtractor(sample_rate=SR_8K))
    )
    if ext is None and use_ssl:
        ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(999)
    rng_ssl = np.random.default_rng(3026)
    dummy_w8 = np.zeros(20_000, dtype=np.float32)
    dummy_w16 = np.zeros(40_000, dtype=np.float32)

    # Independent per-clip cold-start normalisation (eliminates cross-clip EWMA carryover across unrelated test clips)
    if cache_aligned:
        te_raw_X = np.stack([cached_X[c_i] for c_i, _ in te_pairs], axis=0)
        te_X_cold = np.stack(
            [PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in te_raw_X],
            axis=0,
        )
    else:
        te_X_cold = None

    y_cls, y_a, y_v, y_bin, p_cls, p_probs, p_a, p_v, p_dis = [], [], [], [], [], [], [], [], []
    spks, genders, ages, corpora = [], [], [], []
    aligned_ssl_eval = False

    for pos, (c_i, r) in enumerate(te_pairs):
        if use_ssl and ext is not None and Path(r["wav_path"]).exists():
            aligned_ssl_eval = True
            w8_s, w16_s = degrade_g711_alaw_50_50(
                _load_wav_8k(r["wav_path"], apply_peak_norm=False),
                is_clean=(pos % 2 == 0),
                rng=rng_ssl,
            )
            f88_s = np.nan_to_num(ext.extract(w8_s), nan=0.0)
            n93 = PriorClampedNormaliser(priors).transform(f88_s, is_voiced=True)
            out = pred.predict(w8_s, w16_s, n93)
            a, v, probs = out[0], out[1], out[2]
            d_prob = float(out[3]) if len(out) >= 4 else float(probs[4])
        elif cache_aligned and te_X_cold is not None:
            n93 = te_X_cold[pos]
            if use_db:
                out = pred.predict_from_features(n93, cached_M[c_i])
            else:
                out = pred.predict(dummy_w8, dummy_w16, n93)
            a, v, probs = out[0], out[1], out[2]
            d_prob = float(out[3]) if len(out) >= 4 else float(probs[4])
        else:
            w8, w16 = select_active_2_5s_window(_degrade_8k(_load_wav_8k(r["wav_path"]), "test", rng))
            f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
            n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=True)
            out = pred.predict(w8, w16, n93)
            a, v, probs = out[0], out[1], out[2]
            d_prob = float(out[3]) if len(out) >= 4 else float(probs[4])

        # Clean binary distress target (-1.0 masks ambiguous IITKGP fearful)
        if r["corpus"] == "IITKGP-SEHSC":
            emo = str(r.get("raw_emotion", "")).lower()
            b_tgt = 1.0 if emo == "sad" else (-1.0 if emo == "fearful" else 0.0)
        else:
            b_tgt = 1.0 if int(r["state_idx"]) == 4 else 0.0

        y_cls.append(int(r["state_idx"]))
        y_a.append(float(r["arousal_proxy"]))
        y_v.append(float(r["valence_proxy"]))
        y_bin.append(b_tgt)
        p_cls.append(int(np.argmax(probs)))
        p_probs.append(probs)
        p_a.append(a)
        p_v.append(v)
        p_dis.append(d_prob)
        spks.append(r["speaker_id"])
        genders.append(r["gender"])
        ages.append(r["age_band"])
        corpora.append(r["corpus"])

    y_cls_a = np.array(y_cls, dtype=np.int64)
    p_cls_a = np.array(p_cls, dtype=np.int64)
    p_probs_a = np.array(p_probs, dtype=np.float32)
    y_a_a, p_a_a = np.array(y_a), np.array(p_a)
    y_v_a, p_v_a = np.array(y_v), np.array(p_v)
    y_bin_a, p_dis_a = np.array(y_bin), np.array(p_dis)
    spks_a = np.array(spks)
    corpora_a = np.array(corpora)

    def _eval_slice(mask: np.ndarray) -> dict:
        n_spk = len(np.unique(spks_a[mask]))
        is_hi_only = bool(np.all(corpora_a[mask] == "IITKGP-SEHSC"))
        if is_hi_only:
            pr = p_probs_a[mask]
            p4 = np.stack([pr[:, 0], pr[:, 2], pr[:, 1], pr[:, 3] + pr[:, 4]], axis=-1).argmax(-1)
            gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
            gt4 = np.array([gt_map.get(int(c), 0) for c in y_cls_a[mask]], dtype=np.int64)
            uar_pt, uar_lo, uar_hi = speaker_bootstrap_ci(
                gt4, p4, spks_a[mask], lambda yt, yp: unweighted_average_recall(yt, yp, 4)[0], n_boot=300
            )
        else:
            uar_pt, uar_lo, uar_hi = speaker_bootstrap_ci(
                y_cls_a[mask], p_cls_a[mask], spks_a[mask],
                lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=300
            )
        ccc_a = concordance_correlation_coefficient(y_a_a[mask], p_a_a[mask])
        ccc_v = concordance_correlation_coefficient(y_v_a[mask], p_v_a[mask])

        # Binary distress recall at DEPLOYED tau + threshold-free PR-AUC & AUROC
        d_mask = mask & (y_bin_a >= 0.5)
        d_rec_tau = float(np.mean(p_dis_a[d_mask] >= deployed_tau)) if np.any(d_mask) else 0.0
        d_valid = mask & (y_bin_a >= 0.0)
        gt_bin = (y_bin_a[d_valid] >= 0.5).astype(np.int64)
        pr_auc = float(average_precision_score(gt_bin, p_dis_a[d_valid])) if len(np.unique(gt_bin)) > 1 else 0.0
        auroc = float(roc_auc_score(gt_bin, p_dis_a[d_valid])) if len(np.unique(gt_bin)) > 1 else 0.0

        ci_valid = bool(n_spk >= 2)
        return {
            "n_clips": int(mask.sum()),
            "n_speakers": int(n_spk),
            "ci_valid": ci_valid,
            "low_speaker_sample_warning": bool(n_spk < 3),
            "metric_type": "4class_leakfree" if is_hi_only else "5class",
            "uar": round(uar_pt, 4),
            "uar_ci95": [round(uar_lo, 4), round(uar_hi, 4)] if ci_valid else [None, None],
            "arousal_ccc": round(ccc_a, 4),
            "valence_ccc": round(ccc_v, 4),
            "deployed_tau": round(deployed_tau, 4),
            "distress_recall_at_deployed_tau": round(d_rec_tau, 4),
            "binary_distress_pr_auc": round(pr_auc, 4),
            "binary_distress_auroc": round(auroc, 4),
        }

    def _summarize_group(arr: np.ndarray, subset_mask: np.ndarray | None = None) -> dict:
        sub: dict[str, dict] = {}
        uars, dis_recs, pr_aucs = [], [], []
        base_m = np.ones(len(arr), dtype=bool) if subset_mask is None else subset_mask
        for val in sorted(np.unique(arr[base_m])):
            m = base_m & (arr == val)
            if m.sum() >= 5:
                sl = _eval_slice(m)
                sub[str(val)] = sl
                # Exclude single-speaker subgroups (n_speakers < 2) from delta_max to avoid N=1 distortion
                if sl["ci_valid"]:
                    uars.append(sl["uar"])
                    dis_recs.append(sl["distress_recall_at_deployed_tau"])
                    pr_aucs.append(sl["binary_distress_pr_auc"])
        delta_max = round(max(uars) - min(uars), 4) if len(uars) >= 2 else 0.0
        dis_delta_max = round(max(dis_recs) - min(dis_recs), 4) if len(dis_recs) >= 2 else 0.0
        pr_delta_max = round(max(pr_aucs) - min(pr_aucs), 4) if len(pr_aucs) >= 2 else 0.0
        return {
            "subgroups": sub,
            "uar_delta_max": delta_max,
            "distress_recall_delta_max": dis_delta_max,
            "binary_pr_auc_delta_max": pr_delta_max,
            "delta_note": "Excludes single-speaker subgroups (n_speakers < 2) from delta_max while reporting them in subgroups.",
        }

    genders_a = np.array(genders)
    ages_a = np.array(ages)
    en_mask = (corpora_a == "CREMA-D") | (corpora_a == "RAVDESS")
    hi_mask = corpora_a == "IITKGP-SEHSC"

    ssl_name = getattr(pred, "ssl_onnx_name", None) or "ssl_pstn_6l_fp32.onnx"
    aux_name = getattr(pred, "aux_db_onnx_name", None) or "dual_branch_stage_c_fp32.onnx"
    if use_db and getattr(pred, "has_ssl_specialist", False) and getattr(pred, "has_gbdt_ensemble", False):
        model_label = f"dual_branch_fp32.onnx + {ssl_name} + egemaps_gbdt_onnx_ensemble"
    elif use_db and getattr(pred, "has_ssl_specialist", False):
        model_label = f"dual_branch_fp32.onnx + {ssl_name}"
    elif use_db and getattr(pred, "has_aux_dual_branch", False) and getattr(pred, "has_gbdt_ensemble", False):
        model_label = f"dual_branch_fp32.onnx + {aux_name} + egemaps_gbdt_onnx_ensemble"
    elif use_db and getattr(pred, "has_gbdt_ensemble", False):
        model_label = "dual_branch_fp32.onnx + egemaps_gbdt_onnx_ensemble"
    else:
        model_label = "dual_branch_fp32.onnx" if use_db else "tier0_egemaps_fp32.onnx"

    # Report unpooled public EN gender as top-level `gender` (avoiding Simpson's paradox mixing 5-class EN + 4-class HI)
    en_gender_summary = _summarize_group(genders_a, subset_mask=en_mask if np.any(en_mask) else None)
    report: dict = {
        "model_used": model_label,
        "normaliser_mode": "per_clip_cold_start_zero_cross_clip_leakage",
        "branch_noise_alignment": "shared_waveform_aligned" if aligned_ssl_eval else "cached_features_no_ssl",
        "deployed_tau_distress": round(deployed_tau, 4),
        "gender": en_gender_summary,
        "age_band": _summarize_group(ages_a, subset_mask=en_mask if np.any(en_mask) else None),
        "corpus": _summarize_group(corpora_a),
    }
    if np.any(en_mask):
        report["public_en_gender"] = en_gender_summary
    if np.any(hi_mask):
        report["iitkgp_hindi_gender"] = _summarize_group(genders_a, subset_mask=hi_mask)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_fairness_audit(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "fairness_results.json",
    )
