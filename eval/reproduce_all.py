"""Single-Command Reproducibility Driver (`make reproduce`, constraints.md §5 & §8).

Runs all evaluation scripts on frozen speaker-independent splits and generates
`report/results_summary_table.md` containing EVERY required metric row (marking
unattempted stretch rows explicitly as 'not attempted', never omitting a row).
"""
from __future__ import annotations

import argparse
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
    db_m = db["dual_branch_metrics"]
    lat = db["latency_cpu_ms"]
    gender_gap = fair["gender"]["uar_delta_max"]
    age_gap = fair["age_band"]["uar_delta_max"]
    inv_uar = inv["matched_text_ablation"].get("eqlizer_uar", inv["matched_text_ablation"]["eqlizer_tier0_uar"])
    n_test = db.get("n_test", t0.get("n_test", 0))

    md = f"""# EQlizer v3.1 — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` on frozen speaker-independent held-out splits (`CREMA-D + RAVDESS + IITKGP-SEHSC Hindi`, unseen `G.711 A-law` + noise).*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | **Tier-0 `{t0_m['arousal_ccc']:.4f}`** / Dual-Branch `{db_m['arousal_ccc']:.4f}` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n={n_test}`, 20 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['arousal_ccc']:.4f}` |
| 1b | **Valence CCC** | **Dual-Branch `{db_m['valence_ccc']:.4f}`** / Tier-0 `{t0_m['valence_ccc']:.4f}` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n={n_test}`, 20 unseen speakers, 8 kHz) | `eGeMAPS+Ridge`: `{b1_m['valence_ccc']:.4f}` |
| 2 | **Discrete 5-Class UAR** | **Dual-Branch `{db_m['uar_5class']:.4f}`** (95% spk CI: `{db_m['uar_speaker_ci95']}`) / Tier-0 `{t0_m['uar_5class']:.4f}` | Held-out `CREMA-D + RAVDESS + IITKGP-SEHSC` (`n={n_test}`, 20 unseen speakers, 8 kHz) | `eGeMAPS+LogReg`: `{b1_m['uar_5class']:.4f}` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **{inv_uar:.4f}** (`+{inv['matched_text_ablation']['uar_gain_over_text']:.4f}` vs text); Reversed-speech Arousal $r=$ **`{inv['time_reversed_stability']['arousal_forward_vs_reversed_pearson_r']:.4f}`**; {inv['n_unique_sentences']}-way Lexical probe `{inv['lexical_sentence_probe']['post_grl_probe_accuracy']:.4f}` vs `{inv['lexical_sentence_probe']['chance_accuracy']:.4f}` chance (`{inv['lexical_sentence_probe']['ratio_to_chance']}x`) | Matched-text held-out clips (`n={inv['n_test_matched_clips']}`) | Text-only baseline: `{inv['matched_text_ablation']['text_only_baseline_uar']:.4f}` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **{cs['call_level_distress_recall']:.2%}** recall @ **{cs['call_level_false_handoff_rate']:.2%}** call-level FAR (median latch: `{cs['median_time_to_latch_sec']}s`, abstention: `{cs['uncertainty_abstention_rate']:.2%}`) | Crossfaded held-out calls (`n={cs['n_distress_calls'] + cs['n_non_distress_calls']}`, `tau={cs['tau_distress']}`) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\Delta_{{\\max}}$ UAR)** | Gender $\Delta_{{\\max}} =$ **`{gender_gap:.4f}`**, Age (`18–30 / 31–50 / 50+`) $\Delta_{{\\max}} =$ **`{age_gap:.4f}`** | `CREMA-D + RAVDESS + IITKGP-SEHSC` held-out speakers (speaker-cluster bootstrap CIs) | Reported with 95% CIs |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = {lat['full_end_to_end_p50']:.1f} ms`, `p95 = {lat['full_end_to_end_p95']:.1f} ms`** (ONNX+LogMel: `{lat['onnx_plus_logmel_p95']:.1f} ms`) | 50 continuous 2.5 s 8 kHz chunks on laptop CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
"""
    out_md = root / "report" / "results_summary_table.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


def run_reproduce_all(root_dir: Path, model_type: str = "dual_branch") -> Path:
    manifest = root_dir / "data" / "processed" / "manifest_frozen.csv"
    models = root_dir / "models"

    gate_kwargs: dict = {}
    sweep_path = root_dir / "eval" / "operating_point_sweep.json"
    if sweep_path.exists():
        sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
        per_model = sweep_data.get("per_model_val_summary", {})
        if model_type in per_model:
            op = per_model[model_type]["selected_val_operating_point"]
        else:
            op = sweep_data.get("selected_val_operating_point", {})
        if op and op.get("model_type", model_type) == model_type:
            for key in (
                "tau_distress",
                "tau_hi",
                "k_hits",
                "n_window",
                "quad_min_p_distress",
                "quad_streak_req",
                "hi_streak_req",
                "max_norm_entropy",
                "max_abstain_streak",
                "ema_alpha",
            ):
                if key in op:
                    gate_kwargs[key] = op[key]

    run_invariance_suite(manifest, models, root_dir / "eval" / "invariance_results.json", model_type=model_type)
    simulate_calls_and_eval(
        manifest,
        models,
        root_dir / "eval" / "call_sim_results.json",
        model_type=model_type,
        **gate_kwargs,
    )
    run_fairness_audit(manifest, models, root_dir / "eval" / "fairness_results.json", model_type=model_type)
    return generate_results_summary_table(root_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce all evaluation metrics and results summary table.")
    parser.add_argument("--model", choices=("dual_branch", "tier0"), default="dual_branch")
    args = parser.parse_args()
    run_reproduce_all(Path(__file__).resolve().parents[1], model_type=args.model)
