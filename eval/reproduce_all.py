"""Single-Command Reproducibility Driver (`make reproduce`, constraints.md §5 & §8).

Runs all evaluation scripts on frozen speaker-independent splits and generates
`report/results_summary_table.md` containing EVERY required metric row (marking
unattempted stretch rows explicitly as 'not attempted', never omitting a row).
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

from eval.benchmark_e2e_cpu import run_300s_benchmark
from eval.call_sim import simulate_calls_and_eval
from eval.eval_indian_set import run_indian_eval
from eval.fairness import run_fairness_audit
from eval.invariance import run_invariance_suite
from eval.sweep_operating_point import run_operating_point_sweep


def generate_results_summary_table(root: Path) -> Path:
    eval_dir = root / "eval"
    t0 = json.loads((eval_dir / "tier0_results.json").read_text(encoding="utf-8"))
    db = json.loads((eval_dir / "dual_branch_results.json").read_text(encoding="utf-8"))
    ens_p = eval_dir / "ensemble_results.json"
    ens = json.loads(ens_p.read_text(encoding="utf-8")) if ens_p.exists() else None
    inv = json.loads((eval_dir / "invariance_results.json").read_text(encoding="utf-8"))
    cs = json.loads((eval_dir / "call_sim_results.json").read_text(encoding="utf-8"))
    fair = json.loads((eval_dir / "fairness_results.json").read_text(encoding="utf-8"))

    t0_m = t0["tier0_egemaps_mlp_grl"]
    b1_m = t0["baseline_egemaps_ridge"]
    lat_report_path = eval_dir / "latency_report.json"
    lat_rep = json.loads(lat_report_path.read_text(encoding="utf-8")) if lat_report_path.exists() else None
    lat = db.get("latency_cpu_ms", {})
    lat_p50 = lat_rep["p50_ms"] if lat_rep else lat.get("full_end_to_end_p50", 0.0)
    lat_p95 = lat_rep["p95_ms"] if lat_rep else lat.get("full_end_to_end_p95", 0.0)
    lat_chunks = lat_rep["n_continuous_1hz_chunks"] if lat_rep else 50
    cpu_model = (lat_rep.get("cpu_model") if lat_rep else None) or platform.processor().strip() or "CPU"
    gender_gap = fair["gender"]["uar_delta_max"]
    gender_dis_gap = fair["gender"].get("distress_recall_delta_max")
    en_gender = fair.get("public_en_gender")
    hi_gender = fair.get("iitkgp_hindi_gender")
    age_gap = fair["age_band"]["uar_delta_max"]
    n_test_spk = sum(int(v["n_speakers"]) for v in fair["gender"]["subgroups"].values())
    corpora_list = sorted(fair["corpus"]["subgroups"].keys())
    corpora_str = " + ".join(corpora_list) if corpora_list else "CREMA-D + RAVDESS"
    probe_info = inv["lexical_sentence_probe"]
    pre_grl_str = (
        f"pre-GRL `{probe_info['pre_grl_raw_egemaps93_accuracy']:.4f}` -> "
        if "pre_grl_raw_egemaps93_accuracy" in probe_info
        else ""
    )
    bn_info = inv.get("bottleneck_128d_grl_ablation") or {}
    bn_str = (
        f"; 128-d `z` ablation: No-GRL `{bn_info['no_grl_lambda0_probe_accuracy']:.4f}` -> "
        f"GRL `{bn_info['with_grl_probe_accuracy']:.4f}` (`{bn_info['bottleneck_excess_leakage_reduction_pct']:.1f}%` excess drop)"
        if bn_info
        else ""
    )
    gender_dis_str = f" (Distress Recall $\\Delta =$ `{gender_dis_gap:.4f}`)" if gender_dis_gap is not None else ""
    strat_gender_parts = []
    if en_gender is not None:
        strat_gender_parts.append(
            f"EN (`CREMA-D+RAVDESS`) Distress $\\Delta =$ `{en_gender['distress_recall_delta_max']:.4f}`"
        )
    if hi_gender is not None:
        hi_subs = hi_gender.get("subgroups", {})
        hi_m = int(hi_subs.get("male", {}).get("n_speakers", 0))
        hi_f = int(hi_subs.get("female", {}).get("n_speakers", 0))
        strat_gender_parts.append(
            f"Hindi (`IITKGP-SEHSC` {hi_m}M+{hi_f}F) UAR $\\Delta =$ `{hi_gender['uar_delta_max']:.4f}`, Distress $\\Delta =$ `{hi_gender['distress_recall_delta_max']:.4f}`"
        )
    strat_gender_str = ("; " + "; ".join(strat_gender_parts)) if strat_gender_parts else ""

    n_test_total = t0.get("n_test", int(t0.get("n_test_en", 0)) + int(t0.get("n_test_hi", 0)))
    if ens is not None:
        a_str = f"**Ensemble {ens['en_test']['arousal_ccc']:.4f}** (DB: `{db['dual_branch_metrics']['arousal_ccc']:.4f}`, T0: `{t0_m['arousal_ccc']:.4f}`)"
        v_str = f"**Ensemble {ens['en_test']['valence_ccc']:.4f}** (DB: `{db['dual_branch_metrics']['valence_ccc']:.4f}`, T0: `{t0_m['valence_ccc']:.4f}`)"
        u_str = f"**Ensemble {ens['en_test']['uar_5class_prior_adj']:.4f}** (CI `{ens['en_test']['uar_speaker_ci95']}`, ECE `{ens['en_test']['ece_5class']:.4f}`) / DB `{db['dual_branch_metrics']['uar_5class']:.4f}`"
    else:
        a_str = f"**{t0_m['arousal_ccc']:.4f}** (Dual-Branch: `{db['dual_branch_metrics']['arousal_ccc']:.4f}`)"
        v_str = f"**{t0_m['valence_ccc']:.4f}** (Dual-Branch: `{db['dual_branch_metrics']['valence_ccc']:.4f}`)"
        u_str = f"**Dual-Branch `{db['dual_branch_metrics']['uar_5class']:.4f}`** (CI `{db['dual_branch_metrics']['uar_speaker_ci95']}`) / Tier-0 `{t0_m['uar_5class']:.4f}`"

    md = f"""# EQlizer v3.3 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`{corpora_str}`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | {a_str} | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['arousal_ccc']:.4f}` |
| 1b | **Valence CCC** | {v_str} | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['valence_ccc']:.4f}` |
| 2 | **Discrete 5-Class UAR** | {u_str} | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `{b1_m['uar_5class']:.4f}` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **{inv['matched_text_ablation']['eqlizer_tier0_uar']:.4f}** (`+{inv['matched_text_ablation']['uar_gain_over_text']:.4f}` vs text); Reversed-speech Arousal $r=$ **`{inv['time_reversed_stability']['arousal_forward_vs_reversed_pearson_r']:.4f}`**; {inv['n_unique_sentences']}-way Lexical probe {pre_grl_str}`{probe_info['post_grl_probe_accuracy']:.4f}` vs `{probe_info['chance_accuracy']:.4f}` chance (`{probe_info['ratio_to_chance']}x`){bn_str} | Matched-text held-out clips (`n={inv['n_test_matched_clips']}`) | Text-only baseline: `{inv['matched_text_ablation']['text_only_baseline_uar']:.4f}` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **{cs['call_level_distress_recall']:.2%}** recall @ **{cs['call_level_false_handoff_rate']:.2%}** call-level FAR (median latch: `{cs['median_time_to_latch_sec']}s`, abstention: `{cs['uncertainty_abstention_rate']:.2%}`) | Crossfaded held-out calls (`n={cs['n_distress_calls'] + cs['n_non_distress_calls']}`, `tau={cs['tau_distress']}`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\\Delta_{{\\max}}$ UAR)** | Gender $\\Delta_{{\\max}} =$ **`{gender_gap:.4f}`**{gender_dis_str}{strat_gender_str}, Age (`18–30 / 31–50 / 50+`) $\\Delta_{{\\max}} =$ **`{age_gap:.4f}`** | `{corpora_str}` held-out speakers ({n_test_spk} speakers, speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = {lat_p50:.1f} ms`, `p95 = {lat_p95:.1f} ms`** | {lat_chunks} continuous 1 Hz 8 kHz chunks on `{cpu_model}` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
"""
    out_md = root / "report" / "results_summary_table.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


def eval_ensemble_test_metrics(root: Path) -> Path | None:
    """Evaluate already val-calibrated OnnxEnsemblePredictor on held-out test split (no peeking)."""
    import csv
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from eval.metrics import concordance_correlation_coefficient, speaker_bootstrap_ci, unweighted_average_recall
    from runtime.model_onnx import OnnxEnsemblePredictor
    from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
    from train.fit_ensemble_calibration import _ece_5class

    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    cache_file = root / "data" / "processed" / "features_cache_8k.npz"
    models_dir = root / "models"
    if not manifest.exists() or not cache_file.exists():
        return None

    with manifest.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    cd = np.load(cache_file)
    m_idx = cd["manifest_indices"]
    te_idx = [c_i for c_i, orig_i in enumerate(m_idx) if base_rows[int(orig_i)]["split"] == "test"]
    te_rows = [base_rows[int(m_idx[c_i])] for c_i in te_idx]
    X_raw_te = cd["X_raw"][te_idx].astype(np.float32)
    M_te = cd["M_all"][te_idx].astype(np.float32)

    pr_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=pr_d["mu_pop"], sigma_pop=pr_d["sigma_pop"])
    X_te = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw_te], axis=0)
    pred = OnnxEnsemblePredictor.from_models_dir(models_dir, n_threads=2)

    av_l, p_cal_l, p_adj_l, d_l = [], [], [], []
    for i in range(len(X_te)):
        mel = M_te[i : i + 1] if getattr(pred, "has_dual", False) else None
        a, v, probs_cal, d_val = pred.predict_from_features(X_te[i], mel) if hasattr(pred, "predict_from_features") else pred.predict(np.zeros(20000, np.float32), np.empty(0, np.float32), X_te[i])
        adj = pred.adjust_probs_for_discrete(probs_cal) if hasattr(pred, "adjust_probs_for_discrete") else probs_cal
        av_l.append((a, v)); p_cal_l.append(probs_cal); p_adj_l.append(adj); d_l.append(d_val)

    av_a = np.asarray(av_l, dtype=np.float64)
    p_cal_a = np.asarray(p_cal_l, dtype=np.float64)
    p_adj_a = np.asarray(p_adj_l, dtype=np.float64)
    d_a = np.asarray(d_l, dtype=np.float64)

    corpora = np.array([r["corpus"] for r in te_rows])
    spks = np.array([r["speaker_id"] for r in te_rows])
    y_cls = np.array([int(r["state_idx"]) for r in te_rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in te_rows], dtype=np.float64)
    y_bin = np.array([float(r.get("binary_distress_target", 1.0 if int(r["state_idx"]) == 4 else 0.0)) for r in te_rows], dtype=np.float64)

    en_m = corpora != "IITKGP-SEHSC"
    hi_m = corpora == "IITKGP-SEHSC"
    y_pred_en = p_adj_a[en_m].argmax(axis=-1)
    en_uar, en_per = unweighted_average_recall(y_cls[en_m], y_pred_en, 5)
    _, en_lo, en_hi = speaker_bootstrap_ci(y_cls[en_m], y_pred_en, spks[en_m], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500)
    en_ca = concordance_correlation_coefficient(y_av[en_m, 0], av_a[en_m, 0])
    en_cv = concordance_correlation_coefficient(y_av[en_m, 1], av_a[en_m, 1])
    en_ece = _ece_5class(p_cal_a[en_m], y_cls[en_m])
    gt_bin_en = (y_cls[en_m] == 4).astype(np.int64)
    en_auroc = float(roc_auc_score(gt_bin_en, d_a[en_m]))
    en_prauc = float(average_precision_score(gt_bin_en, d_a[en_m]))

    p4_hi = np.stack([p_adj_a[hi_m, 0], p_adj_a[hi_m, 2], p_adj_a[hi_m, 1], p_adj_a[hi_m, 3] + p_adj_a[hi_m, 4]], axis=-1).argmax(axis=-1)
    gt_map4 = {0: 0, 2: 1, 1: 2, 4: 3}
    gt4_hi = np.array([gt_map4.get(int(c), 0) for c in y_cls[hi_m]], dtype=np.int64)
    hi_uar4, hi_per4 = unweighted_average_recall(gt4_hi, p4_hi, 4)
    hi_vb = hi_m & ((y_bin == 0.0) | (y_bin >= 0.65))
    hi_gt_b = (y_bin[hi_vb] >= 0.5).astype(np.int64)
    hi_auroc = float(roc_auc_score(hi_gt_b, d_a[hi_vb]))
    hi_prauc = float(average_precision_score(hi_gt_b, d_a[hi_vb]))

    out_path = root / "eval" / "ensemble_results.json"
    res = {
        "n_test_en": int(en_m.sum()),
        "n_test_hi": int(hi_m.sum()),
        "en_test": {
            "arousal_ccc": round(en_ca, 4),
            "valence_ccc": round(en_cv, 4),
            "ece_5class": round(en_ece, 4),
            "uar_5class_prior_adj": round(en_uar, 4),
            "uar_speaker_ci95": [round(en_lo, 4), round(en_hi, 4)],
            "per_class_recall": {str(k): round(v, 4) for k, v in en_per.items()},
            "binary_distress_auroc": round(en_auroc, 4),
            "binary_distress_pr_auc": round(en_prauc, 4),
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(hi_uar4, 4),
            "per_class_recall_4class": {str(k): round(v, 4) for k, v in hi_per4.items()},
            "binary_distress_auroc": round(hi_auroc, 4),
            "binary_distress_pr_auc": round(hi_prauc, 4),
        },
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    manifest = root_dir / "data" / "processed" / "manifest_frozen.csv"
    models = root_dir / "models"
    if (root_dir / "data" / "processed" / "features_cache_8k.npz").exists():
        from train.fit_ensemble_calibration import fit_and_save_ensemble_calibration

        fit_and_save_ensemble_calibration(root_dir)
        eval_ensemble_test_metrics(root_dir)
    run_invariance_suite(manifest, models, root_dir / "eval" / "invariance_results.json")
    run_operating_point_sweep(root_dir)
    run_fairness_audit(manifest, models, root_dir / "eval" / "fairness_results.json")
    run_300s_benchmark(root_dir)
    run_indian_eval(root_dir)
    generate_results_summary_table(root_dir)
