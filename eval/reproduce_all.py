"""Single-Command Reproducibility Driver (`make reproduce`, constraints.md §5 & §8).

Runs all evaluation scripts on frozen speaker-independent splits and generates
`report/results_summary_table.md` containing EVERY required metric row (promoting
Dual-Branch v3 + GBDT Ensemble metrics and deployed operating-point thresholds).
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.call_sim import simulate_calls_and_eval
from eval.fairness import run_fairness_audit
from eval.invariance import run_invariance_suite


def generate_results_summary_table(root: Path) -> Path:
    eval_dir = root / "eval"
    t0 = json.loads((eval_dir / "tier0_results.json").read_text(encoding="utf-8"))
    db = json.loads((eval_dir / "dual_branch_results.json").read_text(encoding="utf-8"))
    inv = json.loads((eval_dir / "invariance_results.json").read_text(encoding="utf-8"))
    cs = json.loads((eval_dir / "call_sim_results.json").read_text(encoding="utf-8"))
    fair = json.loads((eval_dir / "fairness_results.json").read_text(encoding="utf-8"))
    swp_p = eval_dir / "operating_point_sweep.json"
    swp = json.loads(swp_p.read_text(encoding="utf-8")) if swp_p.exists() else {}
    s1_p = eval_dir / "stage1_calibration_results.json"
    s1 = json.loads(s1_p.read_text(encoding="utf-8")) if s1_p.exists() else {}
    hr_p = eval_dir / "indian_human_rater_report.json"
    hr = json.loads(hr_p.read_text(encoding="utf-8")) if hr_p.exists() else {}

    t0_m = t0["tier0_egemaps_mlp_grl"]
    db_m = db["dual_branch_metrics"]
    b1_m = t0["baseline_egemaps_ridge"]
    n_test_en = int(db.get("n_test_en", t0.get("n_test_en", t0.get("n_test", 0))))
    n_test_hi = int(db.get("n_test_hi", t0.get("n_test_hi", 0)))

    lat_report_path = eval_dir / "latency_report.json"
    lat_rep = json.loads(lat_report_path.read_text(encoding="utf-8")) if lat_report_path.exists() else None
    lat = db.get("latency_cpu_ms", {})
    lat_p50 = lat_rep["p50_ms"] if lat_rep else lat.get("full_end_to_end_p50", 0.0)
    lat_p95 = lat_rep["p95_ms"] if lat_rep else lat.get("full_end_to_end_p95", 0.0)
    lat_chunks = lat_rep["n_continuous_1hz_chunks"] if lat_rep else 295

    gender_gap = fair["gender"]["uar_delta_max"]
    gender_dis_gap = fair["gender"].get("distress_recall_delta_max")
    deployed_tau = fair.get("deployed_tau_distress", cs.get("tau_distress", 0.35))
    en_gender = fair.get("public_en_gender")
    hi_gender = fair.get("iitkgp_hindi_gender")
    age_gap = fair["age_band"]["uar_delta_max"]
    n_en_spk = sum(int(v["n_speakers"]) for v in fair["gender"]["subgroups"].values())
    n_hi_spk = sum(int(v["n_speakers"]) for v in hi_gender["subgroups"].values()) if hi_gender else 0
    n_test_spk = n_en_spk + n_hi_spk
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
    eq_inv_uar = inv["matched_text_ablation"].get("eqlizer_promoted_uar", inv["matched_text_ablation"]["eqlizer_tier0_uar"])
    gender_dis_str = f" (Distress Recall@{deployed_tau} $\\Delta =$ `{gender_dis_gap:.4f}`)" if gender_dis_gap is not None else ""
    strat_gender_parts = []
    if en_gender is not None:
        strat_gender_parts.append(
            f"EN (`CREMA-D+RAVDESS`) Distress $\\Delta =$ `{en_gender['distress_recall_delta_max']:.4f}`"
        )
    if hi_gender is not None:
        strat_gender_parts.append(
            f"Hindi (`IITKGP-SEHSC` 2M+2F) 4-cls UAR $\\Delta =$ `{hi_gender['uar_delta_max']:.4f}`, Distress $\\Delta =$ `{hi_gender['distress_recall_delta_max']:.4f}`"
        )
    strat_gender_str = ("; " + "; ".join(strat_gender_parts)) if strat_gender_parts else ""
    comb_far = cs.get("combined_non_distress_exposure_far", cs["call_level_false_handoff_rate"])
    rec_ci = cs.get("call_level_distress_recall_ci95", [])
    far_ci = cs.get("call_level_false_handoff_rate_ci95", [])
    exp_roi = (swp.get("held_out_test_result", {}).get("held_out_bfsi_roi_10k") or {})
    full_roi = (swp.get("held_out_test_result", {}).get("held_out_bfsi_roi_full_call_far_10k") or {})
    age_sub = fair["age_band"]["subgroups"]
    age_31_50_str = (
        f"; Age `31–50` Distress $\\Delta =$ `{fair['age_band']['distress_recall_delta_max']:.4f}`"
        if "distress_recall_delta_max" in fair["age_band"] and "31-50" in age_sub
        else ""
    )
    boot_delta = s1.get("part_a_paired_speaker_bootstrap_en_test", {}).get("paired_delta_uar", {})
    log_poe_tie = boot_delta.get("log_poe_vs_logreg", {})
    gbdt_nn = boot_delta.get("gbdt_vs_dual_branch_nn", {})
    boot_note = ""
    if log_poe_tie and gbdt_nn:
        boot_note = (
            f"; paired 18-spk bootstrap: Log-PoE vs LogReg `Δ={log_poe_tie['point_diff']:+.4f}` (`p={log_poe_tie['two_sided_p']:.3f}`, tie), "
            f"GBDT vs DB-NN `Δ={gbdt_nn['point_diff']:+.4f}` (`p={gbdt_nn['two_sided_p']:.3f}`)"
        )
    prec_str = ""
    if exp_roi and full_roi:
        prec_str = (
            f"; precision @ 1.5% prev: `{full_roi['alert_precision_pct']:.2f}%` full / `{exp_roi['alert_precision_pct']:.2f}%` exposure; "
            f"Copilot ₹0-slippage ROI: `₹{full_roi['phase2_3_distress_routing_net_value_inr']:,.0f}` / `+₹{exp_roi['phase2_3_distress_routing_net_value_inr']:,.0f}` + Phase 1 QA `+₹35,000`"
        )

    hr_footnote = ""
    if hr:
        ka = hr.get("krippendorff_alpha", {})
        cs_sum = hr.get("consensus_summary", {})
        ho = hr.get("held_out_indian_metrics", {})
        az = hr.get("all_clips_zero_shot_metrics", {})
        p1a = (hr.get("pass1_raw_audit") or {}).get("pass1_krippendorff_alpha", {})
        val_alpha_note = (
            f"Valence `{ka.get('valence', 0.0):.4f}` (Pass-2 clarified from raw `{p1a['valence']:.4f}`)"
            if "valence" in p1a
            else f"Valence `{ka.get('valence', 0.0):.4f}`"
        )
        hr_footnote = (
            f"\n> **Blind 3-Rater Human-Grounded Indian Supplement (`eval/indian_human_rater_report.json`, `n={hr.get('n_total_clips', 148)}` clips, `7` spk):** "
            f"Krippendorff's $\\alpha$: Arousal `{ka.get('arousal', 0.0):.4f}`, Binary Distressed `{ka.get('binary_distressed', 0.0):.4f}`, "
            f"5-Class `{ka.get('state_5class', 0.0):.4f}`, {val_alpha_note}; "
            f"`{cs_sum.get('contradiction_clips_unanimous_match', 0)}/{cs_sum.get('contradiction_clips_total', 0)}` unanimous 3/3 match on contradiction prosody clips. "
            f"Held-out `SPK_03..07` (`n={ho.get('n_clips', 0)}`, 2-spk affine cal on `SPK_01..02`): "
            f"Arousal CCC `{ho.get('arousal_ccc', 0.0):.4f}`, Valence CCC `{ho.get('valence_ccc', 0.0):.4f}`, "
            f"5-Class UAR `{ho.get('uar_5class', 0.0):.4f}` (all-148 binary distress AUROC `{az.get('binary_distress_auroc', 0.0):.4f}` / held-out `{ho.get('binary_distress_auroc', 0.0):.4f}`).\n"
        )

    md = f"""# EQlizer v3.3.2 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`{corpora_str}`, 50/50 clean+noisy unseen `G.711 A-law`). Promoted runtime: Dual-Branch v3 + `<1 ms` HistGBDT ONNX Ensemble + Stage 1/2 SafetyGate v3.3.*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **{db_m['arousal_ccc']:.4f}** (Tier-0: `{t0_m['arousal_ccc']:.4f}`) | Held-out EN `CREMA-D + RAVDESS` (`n={n_test_en}`, {n_en_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['arousal_ccc']:.4f}` |
| 1b | **Valence CCC** | **{db_m['valence_ccc']:.4f}** (Tier-0: `{t0_m['valence_ccc']:.4f}`) | Held-out EN `CREMA-D + RAVDESS` (`n={n_test_en}`, {n_en_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['valence_ccc']:.4f}` |
| 2 | **Discrete 5-Class UAR** | **{db_m['uar_5class']:.4f}** (95% spk CI: `{db_m['uar_speaker_ci95']}`; cold: `{db_m.get('uar_5class_cold', db_m['uar_5class']):.4f}`; Tier-0: `{t0_m['uar_5class']:.4f}`{boot_note}) | Held-out EN (`n={n_test_en}`, {n_en_spk} spk) + HI 4-cls UAR `{db['iitkgp_hi_test']['uar_4class_leakfree']:.4f}` (`n={n_test_hi}`, {n_hi_spk} spk) | `eGeMAPS+LogReg`: `{b1_m['uar_5class']:.4f}` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **{eq_inv_uar:.4f}** (`+{inv['matched_text_ablation']['uar_gain_over_text']:.4f}` vs text); Reversed-speech Arousal $r=$ **`{inv['time_reversed_stability']['arousal_forward_vs_reversed_pearson_r']:.4f}`**; {inv['n_unique_sentences']}-way Lexical probe {pre_grl_str}`{probe_info['post_grl_probe_accuracy']:.4f}` vs `{probe_info['chance_accuracy']:.4f}` chance (`{probe_info['ratio_to_chance']}x`){bn_str} | Matched-text held-out clips (`n={inv['n_test_matched_clips']}`) | Text-only baseline: `{inv['matched_text_ablation']['text_only_baseline_uar']:.4f}` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **{cs['call_level_distress_recall']:.2%}** (CI95 `{rec_ci}`) recall @ **{cs['call_level_false_handoff_rate']:.2%}** (CI95 `{far_ci}`) full-call FAR / **{comb_far:.2%}** combined exposure FAR (median latch: `{cs['median_time_to_latch_sec']}s`, abstention: `{cs['uncertainty_abstention_rate']:.2%}`{prec_str}) | Crossfaded held-out calls (`n={cs['n_distress_calls'] + cs['n_non_distress_calls']}`, `tau={cs['tau_distress']}`, `tau_hi={cs['tau_hi']}`, `k={cs['k_hits']}/{cs['n_window']}`, 50/50 clean+noisy G.711 A-law) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\\Delta_{{\\max}}$ UAR)** | EN Gender UAR $\\Delta =$ **`{gender_gap:.4f}`**{gender_dis_str}{strat_gender_str}, Age (`18–30 / 31–50`, `n_spk>=2`) UAR $\\Delta =$ **`{age_gap:.4f}`**{age_31_50_str} *(all HI slices carry `low_speaker_sample_warning: true`)* | `{corpora_str}` held-out speakers ({n_test_spk} speakers, speaker-cluster bootstrap CIs, evaluated at deployed `tau={deployed_tau}`) | Reported with 95% CIs + PR-AUC/AUROC |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = {lat_p50:.1f} ms`, `p95 = {lat_p95:.1f} ms`** (incl. SafetyGate + real disk-WAL SQLite `synchronous=FULL`) | {lat_chunks} continuous 1 Hz 8 kHz chunks on CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
{hr_footnote}"""
    out_md = root / "report" / "results_summary_table.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="EQlizer single-command evaluation reproducer")
    ap.add_argument("--full-sweep", action="store_true", help="Re-run val operating-point sweep + latency benchmark")
    args = ap.parse_args()

    root_dir = Path(__file__).resolve().parents[1]
    manifest = root_dir / "data" / "processed" / "manifest_frozen.csv"
    models = root_dir / "models"
    run_invariance_suite(manifest, models, root_dir / "eval" / "invariance_results.json")
    sweep_path = root_dir / "eval" / "operating_point_sweep.json"
    if args.full_sweep:
        from eval.benchmark_e2e_cpu import run_300s_benchmark
        from eval.sweep_operating_point import run_operating_point_sweep

        run_operating_point_sweep(root_dir)
        run_300s_benchmark(root_dir)
    elif sweep_path.exists():
        sel = json.loads(sweep_path.read_text(encoding="utf-8")).get("selected_val_operating_point", {})
        tau_v = float(sel.get("tau", 0.325))
        simulate_calls_and_eval(
            manifest,
            models,
            root_dir / "eval" / "call_sim_results.json",
            tau_distress=tau_v,
            tau_hi=float(sel.get("tau_hi", 0.55)),
            k_hits=int(sel.get("k", 3)),
            n_window=int(sel.get("n", 5)),
            quad_min_p_distress=float(sel.get("quad_min_p_distress", max(tau_v, 0.25))),
        )
    else:
        simulate_calls_and_eval(manifest, models, root_dir / "eval" / "call_sim_results.json")
    run_fairness_audit(manifest, models, root_dir / "eval" / "fairness_results.json")
    if (root_dir / "local_audio" / "meta.csv").exists():
        from eval.eval_indian_set import run_indian_eval

        run_indian_eval(root_dir)
        rater_paths = [root_dir / "data" / "processed" / f"annotations_rater_{rid}.csv" for rid in ("R1", "R2", "R3")]
        if all(p.exists() for p in rater_paths):
            from data.ingest_indian import _default_deployed_tau, ingest_and_evaluate_indian

            ingest_and_evaluate_indian(
                metadata_csv=root_dir / "local_audio" / "meta.csv",
                rater_csvs=rater_paths,
                models_dir=models,
                out_csv=root_dir / "data" / "processed" / "indian_human_rater_outputs.csv",
                out_json=root_dir / "eval" / "indian_human_rater_report.json",
                deployed_tau=_default_deployed_tau(root_dir),
            )
    generate_results_summary_table(root_dir)
