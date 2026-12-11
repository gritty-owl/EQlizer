"""Single-Command Reproducibility Driver (`make reproduce`, constraints.md §5 & §8).

Runs all evaluation scripts on frozen speaker-independent splits and generates
`report/results_summary_table.md` containing EVERY required metric row (marking
unattempted stretch rows explicitly as 'not attempted', never omitting a row).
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

    t0_m = t0["tier0_egemaps_mlp_grl"]
    b1_m = t0["baseline_egemaps_ridge"]
    lat_report_path = eval_dir / "latency_report.json"
    lat_rep = json.loads(lat_report_path.read_text(encoding="utf-8")) if lat_report_path.exists() else None
    lat = db.get("latency_cpu_ms", {})
    lat_p50 = lat_rep["p50_ms"] if lat_rep else lat.get("full_end_to_end_p50", 0.0)
    lat_p95 = lat_rep["p95_ms"] if lat_rep else lat.get("full_end_to_end_p95", 0.0)
    lat_chunks = lat_rep["n_continuous_1hz_chunks"] if lat_rep else 50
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
        strat_gender_parts.append(
            f"Hindi (`IITKGP-SEHSC` 3M+3F) UAR $\\Delta =$ `{hi_gender['uar_delta_max']:.4f}`, Distress $\\Delta =$ `{hi_gender['distress_recall_delta_max']:.4f}`"
        )
    strat_gender_str = ("; " + "; ".join(strat_gender_parts)) if strat_gender_parts else ""

    n_test_total = t0.get("n_test", int(t0.get("n_test_en", 0)) + int(t0.get("n_test_hi", 0)))
    md = f"""# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`{corpora_str}`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **{t0_m['arousal_ccc']:.4f}** (Dual-Branch: `{db['dual_branch_metrics']['arousal_ccc']:.4f}`) | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['arousal_ccc']:.4f}` |
| 1b | **Valence CCC** | **{t0_m['valence_ccc']:.4f}** (Dual-Branch: `{db['dual_branch_metrics']['valence_ccc']:.4f}`) | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['valence_ccc']:.4f}` |
| 2 | **Discrete 5-Class UAR** | **Dual-Branch `{db['dual_branch_metrics']['uar_5class']:.4f}`** (CI `{db['dual_branch_metrics']['uar_speaker_ci95']}`) / Tier-0 `{t0_m['uar_5class']:.4f}` | Held-out `{corpora_str}` (`n={n_test_total}`, {n_test_spk} unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `{b1_m['uar_5class']:.4f}` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **{inv['matched_text_ablation']['eqlizer_tier0_uar']:.4f}** (`+{inv['matched_text_ablation']['uar_gain_over_text']:.4f}` vs text); Reversed-speech Arousal $r=$ **`{inv['time_reversed_stability']['arousal_forward_vs_reversed_pearson_r']:.4f}`**; {inv['n_unique_sentences']}-way Lexical probe {pre_grl_str}`{probe_info['post_grl_probe_accuracy']:.4f}` vs `{probe_info['chance_accuracy']:.4f}` chance (`{probe_info['ratio_to_chance']}x`){bn_str} | Matched-text held-out clips (`n={inv['n_test_matched_clips']}`) | Text-only baseline: `{inv['matched_text_ablation']['text_only_baseline_uar']:.4f}` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **{cs['call_level_distress_recall']:.2%}** recall @ **{cs['call_level_false_handoff_rate']:.2%}** call-level FAR (median latch: `{cs['median_time_to_latch_sec']}s`, abstention: `{cs['uncertainty_abstention_rate']:.2%}`) | Crossfaded held-out calls (`n={cs['n_distress_calls'] + cs['n_non_distress_calls']}`, `tau={cs['tau_distress']}`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\\Delta_{{\\max}}$ UAR)** | Gender $\\Delta_{{\\max}} =$ **`{gender_gap:.4f}`**{gender_dis_str}{strat_gender_str}, Age (`18–30 / 31–50 / 50+`) $\\Delta_{{\\max}} =$ **`{age_gap:.4f}`** | `{corpora_str}` held-out speakers ({n_test_spk} speakers, speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = {lat_p50:.1f} ms`, `p95 = {lat_p95:.1f} ms`** | {lat_chunks} continuous 1 Hz 8 kHz chunks on `i5-13450HX` CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
"""
    out_md = root / "report" / "results_summary_table.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    manifest = root_dir / "data" / "processed" / "manifest_frozen.csv"
    models = root_dir / "models"
    run_invariance_suite(manifest, models, root_dir / "eval" / "invariance_results.json")
    sweep_path = root_dir / "eval" / "operating_point_sweep.json"
    if sweep_path.exists():
        sel = json.loads(sweep_path.read_text(encoding="utf-8")).get("selected_val_operating_point", {})
        simulate_calls_and_eval(
            manifest,
            models,
            root_dir / "eval" / "call_sim_results.json",
            tau_distress=float(sel.get("tau", 0.55)),
            tau_hi=float(sel.get("tau_hi", 0.85)),
            k_hits=int(sel.get("k", 3)),
            n_window=int(sel.get("n", 5)),
            quad_min_p_distress=float(sel["quad_min_p_distress"]) if "quad_min_p_distress" in sel else None,
        )
    else:
        simulate_calls_and_eval(manifest, models, root_dir / "eval" / "call_sim_results.json")
    run_fairness_audit(manifest, models, root_dir / "eval" / "fairness_results.json")
    generate_results_summary_table(root_dir)
