"""Speaker-Level Bootstrap Demographic Fairness Evaluator (constraints.md §3.2 & §5 #6).

Evaluates promoted Dual-Branch v2 (with Tier-0 fallback) across:
- gender, age_band (explicitly disclosing 31-50), corpus, public_en_gender, iitkgp_hindi_gender
- 5-class UAR (public EN) / leak-free 4-class UAR (IITKGP-SEHSC)
- Arousal CCC, Valence CCC, and calibrated Binary Distress PR-AUC & Recall.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, select_active_2_5s_window
from runtime.model_onnx import OnnxEnsemblePredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def run_fairness_audit(manifest_csv: Path, models_dir: Path, out_json: Path) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))

    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxEnsemblePredictor.from_models_dir(models_dir, n_threads=2)
    is_ens = isinstance(pred, OnnxEnsemblePredictor)
    use_db = is_ens or (models_dir / "dual_branch_fp32.onnx").exists()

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

    ext = None if cache_aligned else OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(999)
    dummy_w8 = np.zeros(20_000, dtype=np.float32)
    dummy_w16 = np.zeros(40_000, dtype=np.float32)

    y_cls, y_a, y_v, y_bin, p_cls, p_probs, p_a, p_v, p_dis = [], [], [], [], [], [], [], [], []
    spks, genders, ages, corpora = [], [], [], []

    for c_i, r in te_pairs:
        if cache_aligned:
            f88 = cached_X[c_i]
            n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=True)
            if is_ens:
                mel = cached_M[c_i : c_i + 1] if pred.has_dual else None
                a, v, probs, d_prob = pred.predict_from_features(n93, mel)
            elif use_db:
                eg = n93.reshape(1, 93)
                mel = cached_M[c_i : c_i + 1]
                outs = pred.sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
                a, v = float(outs[0][0, 0]), float(outs[0][0, 1])
                probs = tuple(float(x) for x in outs[1][0])
                d_prob = float(outs[2][0, 0]) if len(outs) >= 3 else float(probs[4])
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

        y_cls.append(int(r["state_idx"]))
        y_a.append(float(r["arousal_proxy"]))
        y_v.append(float(r["valence_proxy"]))
        y_bin.append(float(r.get("binary_distress_target", 1.0 if int(r["state_idx"]) == 4 else 0.0)))
        adj_probs = pred.adjust_probs_for_discrete(probs) if hasattr(pred, "adjust_probs_for_discrete") else probs
        p_cls.append(int(np.argmax(adj_probs)))
        p_probs.append(adj_probs)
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

    def _compute_uar(mask: np.ndarray, yt: np.ndarray, yp: np.ndarray) -> float:
        # Use leak-free 4-class UAR when evaluating pure IITKGP-SEHSC slice
        if np.all(corpora_a[mask] == "IITKGP-SEHSC"):
            pr = p_probs_a[mask]
            p4 = np.stack([pr[:, 0], pr[:, 2], pr[:, 1], pr[:, 3] + pr[:, 4]], axis=-1).argmax(-1)
            gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
            gt4 = np.array([gt_map.get(int(c), 0) for c in yt], dtype=np.int64)
            return unweighted_average_recall(gt4, p4, 4)[0]
        return unweighted_average_recall(yt, yp, 5)[0]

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

        # Binary distress recall & PR-AUC on unambiguous 0 / >=0.65 targets
        d_mask = mask & (y_bin_a >= 0.65)
        d_rec = float(np.mean(p_dis_a[d_mask] >= 0.50)) if np.any(d_mask) else 0.0
        d_valid = mask & ((y_bin_a == 0.0) | (y_bin_a >= 0.65))
        gt_bin = (y_bin_a[d_valid] >= 0.5).astype(np.int64)
        pr_auc = float(average_precision_score(gt_bin, p_dis_a[d_valid])) if len(np.unique(gt_bin)) > 1 else 0.0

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
            "distress_recall_at_0_50": round(d_rec, 4),
            "binary_distress_pr_auc": round(pr_auc, 4),
        }

    def _summarize_group(arr: np.ndarray, subset_mask: np.ndarray | None = None) -> dict:
        sub: dict[str, dict] = {}
        uars, dis_recs = [], []
        base_m = np.ones(len(arr), dtype=bool) if subset_mask is None else subset_mask
        for val in sorted(np.unique(arr[base_m])):
            m = base_m & (arr == val)
            if m.sum() >= 5:
                sub[str(val)] = _eval_slice(m)
                uars.append(sub[str(val)]["uar"])
                dis_recs.append(sub[str(val)]["distress_recall_at_0_50"])
        delta_max = round(max(uars) - min(uars), 4) if len(uars) >= 2 else 0.0
        dis_delta_max = round(max(dis_recs) - min(dis_recs), 4) if len(dis_recs) >= 2 else 0.0
        return {
            "subgroups": sub,
            "uar_delta_max": delta_max,
            "distress_recall_delta_max": dis_delta_max,
        }

    genders_a = np.array(genders)
    ages_a = np.array(ages)
    en_mask = (corpora_a == "CREMA-D") | (corpora_a == "RAVDESS")
    hi_mask = corpora_a == "IITKGP-SEHSC"

    report: dict[str, dict] = {
        "model_used": "ensemble_v3.3 (dual_branch + tier0)" if is_ens else ("dual_branch_fp32.onnx" if use_db else "tier0_egemaps_fp32.onnx"),
        "gender": _summarize_group(genders_a),
        "age_band": _summarize_group(ages_a, subset_mask=en_mask if np.any(en_mask) else None),
        "corpus": _summarize_group(corpora_a),
    }
    if np.any(en_mask):
        report["public_en_gender"] = _summarize_group(genders_a, subset_mask=en_mask)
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
