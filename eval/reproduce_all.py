"""Single-Command Reproducibility Driver (`make reproduce`, constraints.md §5 & §8).

Runs all evaluation scripts on frozen speaker-independent splits and generates
`report/results_summary_table.md` containing EVERY required metric row (promoting
Dual-Branch v3 + GBDT Ensemble metrics and deployed operating-point thresholds).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.metrics import compute_bfsi_roi_economics
from runtime.loader import load_runtime_gate_config
from runtime.schemas import DEFAULT_MODEL_VERSION


def generate_results_summary_table(root: Path) -> Path:
    eval_dir = root / "eval"
    t0 = json.loads((eval_dir / "tier0_results.json").read_text(encoding="utf-8"))
    db = json.loads((eval_dir / "dual_branch_results.json").read_text(encoding="utf-8"))
    inv = json.loads((eval_dir / "invariance_results.json").read_text(encoding="utf-8"))
    cs = json.loads((eval_dir / "call_sim_results.json").read_text(encoding="utf-8"))
    fair = json.loads((eval_dir / "fairness_results.json").read_text(encoding="utf-8"))
    swp_p = eval_dir / "operating_point_sweep.json"
    swp = json.loads(swp_p.read_text(encoding="utf-8")) if swp_p.exists() else {}
    cs100_p = eval_dir / "call_sim_results_100.json"
    cs100 = json.loads(cs100_p.read_text(encoding="utf-8")) if cs100_p.exists() else {}
    cs_v2_p = eval_dir / "call_sim_v2_results.json"
    cs_v2 = json.loads(cs_v2_p.read_text(encoding="utf-8")) if cs_v2_p.exists() else {}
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
    exp_roi = compute_bfsi_roi_economics(recall=float(cs["call_level_distress_recall"]), call_far=float(comb_far), false_freeze_slippage_cost_inr=0.0)
    full_roi = compute_bfsi_roi_economics(recall=float(cs["call_level_distress_recall"]), call_far=float(cs["call_level_false_handoff_rate"]), false_freeze_slippage_cost_inr=0.0)
    age_sub = fair["age_band"]["subgroups"]
    age_31_50_str = (
        f"; Age `31–50` Distress $\\Delta =$ `{fair['age_band']['distress_recall_delta_max']:.4f}`"
        if "distress_recall_delta_max" in fair["age_band"] and "31-50" in age_sub
        else ""
    )
    ens_c = db.get("ensemble_config", {})
    raw_ver = str(ens_c.get("model_version", DEFAULT_MODEL_VERSION))
    ver_tag = raw_ver.replace("eqlizer-", "")
    boot_section = s1.get("v52_paired_speaker_bootstrap_en_test") or s1.get("part_a_paired_speaker_bootstrap_en_test") or {}
    boot_delta = boot_section.get("paired_delta_uar", {})
    v52_vs_lr = boot_delta.get("v52_vs_logreg") or boot_delta.get("log_poe_vs_logreg", {})
    v52_vs_base = boot_delta.get("v52_vs_base_db") or boot_delta.get("gbdt_vs_dual_branch_nn", {})
    boot_note = ""
    if v52_vs_lr and v52_vs_base:
        if "v52_vs_logreg" in boot_delta:
            boot_note = (
                f"; paired 18-spk bootstrap: {ver_tag} vs LogReg `Δ={v52_vs_lr['point_diff']:+.4f}` (`p={v52_vs_lr['two_sided_p']:.3f}`), "
                f"{ver_tag} vs Base DB `Δ={v52_vs_base['point_diff']:+.4f}` (`p={v52_vs_base['two_sided_p']:.3f}`)"
            )
        else:
            boot_note = (
                f"; paired 18-spk bootstrap: Log-PoE vs LogReg `Δ={v52_vs_lr['point_diff']:+.4f}` (`p={v52_vs_lr['two_sided_p']:.3f}`, tie), "
                f"GBDT vs DB-NN `Δ={v52_vs_base['point_diff']:+.4f}` (`p={v52_vs_base['two_sided_p']:.3f}`)"
            )
    n100_ci = cs100 if cs100 else (swp.get("held_out_test_result", {}).get("held_out_test_n100_tight_ci") or {})
    n100_note = (
        f"; `n=100` tight CI: `{n100_ci['call_level_distress_recall']:.1%}` recall @ "
        f"`{n100_ci['call_level_false_handoff_rate']:.1%}` full / "
        f"`{n100_ci['combined_non_distress_exposure_far']:.1%}` exposure FAR (`{n100_ci['median_time_to_latch_sec']}s` median latch)"
        if n100_ci
        else ""
    )
    v2_note = ""
    if cs_v2:
        ears_d = (cs_v2.get("ears_track_b_50_60s") or {}).get("deployed_gate") or {}
        sim_d = (cs_v2.get("simsamu_track_c_native_8k") or {}).get("frightened_vs_calm_roles") or {}
        if ears_d:
            ang_s = f", anger FAR `{ears_d['anger_negative_far']:.1%}`" if ears_d.get("anger_negative_far") is not None else ""
            by_role = (cs_v2.get("simsamu_track_c_native_8k") or {}).get("by_role") or {}
            ca_roles = [by_role[r] for r in ("Cooperative", "Procedural", "Impassive", "Angry") if r in by_role]
            calm_roles = [by_role[r] for r in ("Cooperative", "Procedural", "Impassive") if r in by_role]
            if ca_roles:
                rdis_far = sum(float(x["latched_distress_rate"]) * int(x["n_calls"]) for x in ca_roles) / max(
                    sum(int(x["n_calls"]) for x in ca_roles), 1
                )
                calm_n = max(sum(int(x["n_calls"]) for x in calm_roles), 1)
                calm_unc = sum(float(x.get("latched_uncertainty_rate", 0.0)) * int(x["n_calls"]) for x in calm_roles) / calm_n
                calm_deesc = sum(float(x.get("latched_deescalation_rate", 0.0)) * int(x["n_calls"]) for x in calm_roles) / calm_n
                sim_s = (
                    f"; `SIMSAMU` `{rdis_far:.1%}` calm/angry `R-DIS` "
                    f"(`{sim_d.get('deployed_far', 0.0):.1%}` calm `R-DEESC` / `{calm_unc:.1%}` unc"
                    f"{'' if abs(calm_deesc - float(sim_d.get('deployed_far', 0.0))) < 1e-3 else f', {calm_deesc:.1%} deesc'}, "
                    f"AUROC `{sim_d.get('auroc_mean_p', 0.0):.3f}`)"
                    if sim_d
                    else f"; `SIMSAMU` `{rdis_far:.1%}` calm/angry `R-DIS`"
                )
            elif sim_d:
                sim_s = f"; `SIMSAMU` `{sim_d['deployed_far']:.1%}` any-latch (AUROC `{sim_d.get('auroc_mean_p', 0.0):.3f}`)"
            else:
                sim_s = ""
            v2_note = (
                f"; ext. 50–60s `Meta EARS` (`n=200`): `{ears_d['call_level_distress_recall']:.1%}` recall @ "
                f"`{ears_d['call_level_false_handoff_rate']:.1%}` full / `{ears_d['combined_non_distress_exposure_far']:.1%}` exp. FAR{ang_s}{sim_s}"
            )
    prec_str = ""
    if exp_roi and full_roi:
        full_val = full_roi["phase2_3_distress_routing_net_value_inr"]
        exp_val = exp_roi["phase2_3_distress_routing_net_value_inr"]
        full_fmt = f"+₹{full_val:,.0f}" if full_val >= 0 else f"-₹{abs(full_val):,.0f}"
        exp_fmt = f"+₹{exp_val:,.0f}" if exp_val >= 0 else f"-₹{abs(exp_val):,.0f}"
        prec_str = (
            f"; precision @ 1.5% prev: `{full_roi['alert_precision_pct']:.2f}%` full / `{exp_roi['alert_precision_pct']:.2f}%` exposure; "
            f"Copilot ₹0-slippage ROI: `{full_fmt}` / `{exp_fmt}` + Phase 1 QA `+₹35,000`"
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
        dom_cal = ho.get("domain_calibrated_5class_metrics") or {}
        dom_cal_note = ""
        if dom_cal:
            d_per = dom_cal.get("per_class_recall") or {}
            dom_cal_note = (
                f"; 2-spk post-hoc 5-cls cal -> UAR `{dom_cal.get('uar_5class', 0.0):.4f}`, "
                f"`stressed` `{d_per.get('stressed', 0.0):.1%}`, `resigned` `{d_per.get('resigned', 0.0):.1%}`"
            )
        hr_footnote = (
            f"\n> **Blind 3-Rater Human-Grounded Indian Supplement (`eval/indian_human_rater_report.json`, `n={hr.get('n_total_clips', 148)}` clips, `7` spk):** "
            f"Krippendorff's $\\alpha$: Arousal `{ka.get('arousal', 0.0):.4f}`, Binary Distressed `{ka.get('binary_distressed', 0.0):.4f}`, "
            f"5-Class `{ka.get('state_5class', 0.0):.4f}`, {val_alpha_note}; "
            f"`{cs_sum.get('contradiction_clips_unanimous_match', 0)}/{cs_sum.get('contradiction_clips_total', 0)}` unanimous 3/3 match on contradiction prosody clips. "
            f"Held-out `SPK_03..07` (`n={ho.get('n_clips', 0)}`, 2-spk affine cal on `SPK_01..02`): "
            f"Arousal CCC `{ho.get('arousal_ccc', 0.0):.4f}`, Valence CCC `{ho.get('valence_ccc', 0.0):.4f}`, "
            f"5-Class UAR `{ho.get('uar_5class', 0.0):.4f}`{dom_cal_note} (all-148 binary distress AUROC `{az.get('binary_distress_auroc', 0.0):.4f}` / held-out `{ho.get('binary_distress_auroc', 0.0):.4f}`).\n"
        )

    if ens_c.get("ssl_specialist_onnx"):
        ssl_name = Path(str(ens_c["ssl_specialist_onnx"])).name
        promo_desc = (
            f"Hybrid {ver_tag} (`{ssl_name}` contiguous L0–L5 2.0 s PSTN SSL + "
            f"`dual_branch_fp32.onnx` + HistGBDT ONNX, `pcen_v2_8k`) + Hardened SafetyGate & CRM Staging"
        )
    else:
        promo_desc = (
            f"Dual-Specialist {ver_tag} (`dual_branch_fp32.onnx` v4.1 + SSL-distilled "
            f"`dual_branch_stage_c_fp32.onnx` + `<1 ms` HistGBDT ONNX, `pcen_v2_8k`) + Hardened SafetyGate & CRM Staging"
        )

    ka_top = hr.get("krippendorff_alpha", {}) if hr else {}
    ho_top = hr.get("held_out_indian_metrics", {}) if hr else {}
    if ho_top:
        arousal_val_cell = (
            f"**{db_m['arousal_ccc']:.4f}** *(EN label proxy)*; "
            f"**{ho_top['arousal_ccc']:.4f}** *(Indian human-rated GT)* "
            f"(Tier-0 EN proxy: `{t0_m['arousal_ccc']:.4f}`)"
        )
        valence_val_cell = (
            f"**{db_m['valence_ccc']:.4f}** *(EN label proxy)*; "
            f"**{ho_top['valence_ccc']:.4f}** *(Indian human-rated GT)* "
            f"(Tier-0 EN proxy: `{t0_m['valence_ccc']:.4f}`)"
        )
        arousal_set_cell = (
            f"**Formulaic Proxy:** EN `CREMA-D + RAVDESS` (`n={n_test_en}`, {n_en_spk} spk, Russell circumplex proxy from discrete labels) · "
            f"**Human-Rated GT:** Held-out Indian `SPK_03..07` (`n={ho_top.get('n_clips', 104)}`, blind 3-rater continuous GT, $\\alpha=$ `{ka_top.get('arousal', 0.0):.4f}`)"
        )
        valence_set_cell = (
            f"**Formulaic Proxy:** EN `CREMA-D + RAVDESS` (`n={n_test_en}`, {n_en_spk} spk, Russell circumplex proxy from discrete labels) · "
            f"**Human-Rated GT:** Held-out Indian `SPK_03..07` (`n={ho_top.get('n_clips', 104)}`, blind 3-rater continuous GT, $\\alpha=$ `{ka_top.get('valence', 0.0):.4f}`)"
        )
    else:
        arousal_val_cell = f"**{db_m['arousal_ccc']:.4f}** *(EN label proxy)* (Tier-0 EN proxy: `{t0_m['arousal_ccc']:.4f}`)"
        valence_val_cell = f"**{db_m['valence_ccc']:.4f}** *(EN label proxy)* (Tier-0 EN proxy: `{t0_m['valence_ccc']:.4f}`)"
        arousal_set_cell = f"Held-out EN `CREMA-D + RAVDESS` (`n={n_test_en}`, {n_en_spk} unseen spk, 8 kHz, formulaic Russell circumplex proxy from discrete labels)"
        valence_set_cell = arousal_set_cell

    md = f"""# EQlizer {ver_tag} — Results Summary Table (`constraints.md` §5 & §8)

*Generated reproducibly via `make reproduce` (`eval/reproduce_all.py`: `dual_branch_results.json`, `invariance_results.json`, `call_sim_results.json`, `call_sim_results_100.json`, `call_sim_v2_results.json` when mounted, `fairness_results.json`, Indian eval/rater reports) on frozen speaker-independent held-out splits (`{corpora_str}`, 50/50 clean+noisy unseen `G.711 A-law`). Promoted runtime: {promo_desc}.*

| # | Official Metric (`constraints.md` §5) | EQlizer Value | Test Set Used | Baseline Value |
|---:|---|---|---|---|
| 1a | **Arousal CCC** | {arousal_val_cell} | {arousal_set_cell} | `eGeMAPS+Ridge` (EN proxy): `{b1_m['arousal_ccc']:.4f}` |
| 1b | **Valence CCC** | {valence_val_cell} | {valence_set_cell} | `eGeMAPS+Ridge` (EN proxy): `{b1_m['valence_ccc']:.4f}` |
| 2 | **Discrete 5-Class UAR** | **{db_m['uar_5class']:.4f}** (95% spk CI: `{db_m['uar_speaker_ci95']}`; traj: `{db_m.get('uar_5class_traj', db_m.get('uar_5class_cold', db_m['uar_5class'])):.4f}`; Tier-0: `{t0_m['uar_5class']:.4f}`{boot_note}) | Held-out EN (`n={n_test_en}`, {n_en_spk} spk) + HI 4-cls UAR `{db['iitkgp_hi_test']['uar_4class_leakfree']:.4f}` (`n={n_test_hi}`, {n_hi_spk} spk) | `eGeMAPS+LogReg`: `{db.get('baseline_logreg_en_uar_cold', b1_m['uar_5class']):.4f}` |
| 3 | **Content-Invariance Ablation** | Matched-text UAR **{eq_inv_uar:.4f}** (`+{inv['matched_text_ablation']['uar_gain_over_text']:.4f}` vs text); Reversed-speech Arousal $r=$ **`{inv['time_reversed_stability']['arousal_forward_vs_reversed_pearson_r']:.4f}`**; {inv['n_unique_sentences']}-way Lexical probe {pre_grl_str}`{probe_info['post_grl_probe_accuracy']:.4f}` vs `{probe_info['chance_accuracy']:.4f}` chance (`{probe_info['ratio_to_chance']}x`){bn_str} | Matched-text held-out clips (`n={inv['n_test_matched_clips']}`) | Text-only baseline: `{inv['matched_text_ablation']['text_only_baseline_uar']:.4f}` |
| 4 | **PTP Commitment Credibility (Stretch)** | **not attempted** *(gated behind Core-Complete per `DECISIONS.md`)* | — | — |
| 5 | **Distress Recall @ Stated Call-Level FAR** | **{cs['call_level_distress_recall']:.2%}** (CI95 `{rec_ci}`) recall @ **{cs['call_level_false_handoff_rate']:.2%}** (CI95 `{far_ci}`) full-call FAR / **{comb_far:.2%}** combined exposure FAR (median latch: `{cs['median_time_to_latch_sec']}s`, abstention: `{cs['uncertainty_abstention_rate']:.2%}`{n100_note}{v2_note}{prec_str}) | Crossfaded held-out calls (`n={cs['n_distress_calls'] + cs['n_non_distress_calls']}`, `tau={cs['tau_distress']}`, `tau_hi={cs['tau_hi']}`, `k={cs['k_hits']}/{cs['n_window']}`, 50/50 clean+noisy G.711 A-law) | Unweighted frame softmax (1-frame latches >80% FAR) |
| 6 | **Demographic Fairness Gaps ($\\Delta_{{\\max}}$ UAR)** | EN Gender UAR $\\Delta =$ **`{gender_gap:.4f}`**{gender_dis_str}{strat_gender_str}, Age (`18–30 / 31–50`, `n_spk>=2`) UAR $\\Delta =$ **`{age_gap:.4f}`**{age_31_50_str} *(all HI slices carry `low_speaker_sample_warning: true`)* | `{corpora_str}` held-out speakers ({n_test_spk} speakers, speaker-cluster bootstrap CIs, evaluated at deployed `tau={deployed_tau}`) | Reported with 95% CIs + PR-AUC/AUROC |
| 7 | **Streaming CPU Latency (1 Hz vs `<500 ms` SLA)** | **`p50 = {lat_p50:.1f} ms`, `p95 = {lat_p95:.1f} ms`** (incl. SafetyGate + real disk-WAL SQLite `synchronous=FULL`) | {lat_chunks} continuous 1 Hz 8 kHz chunks on CPU | Real `WavLM-Base` L0–L6 FP32: `1,867.3 ms p95` (killed) |
{hr_footnote}"""
    out_md = root / "report" / "results_summary_table.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


def _manifest_audio_mounted(manifest_csv: Path) -> bool:
    """Return True if `manifest_csv` exists and at least one referenced test WAV is present on disk."""
    if not manifest_csv.exists():
        return False
    seen_corpora: set[str] = set()
    with manifest_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split") != "test":
                continue
            corpus = str(row.get("corpus", ""))
            if corpus in seen_corpora:
                continue
            seen_corpora.add(corpus)
            if Path(str(row.get("wav_path", ""))).exists():
                return True
    return False


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="EQlizer single-command evaluation reproducer")
    ap.add_argument("--full-sweep", action="store_true", help="Re-run val operating-point sweep + latency benchmark")
    ap.add_argument(
        "--summary-only",
        action="store_true",
        help="Regenerate report/results_summary_table.md from tracked eval/*.json without raw audio corpora",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if models/ or raw audio corpora for manifest_frozen.csv are missing",
    )
    args = ap.parse_args()

    root_dir = Path(__file__).resolve().parents[1]
    manifest = root_dir / "data" / "processed" / "manifest_frozen.csv"
    models = root_dir / "models"

    if args.summary_only:
        generate_results_summary_table(root_dir)
        sys.exit(0)

    has_models = (models / "dual_branch_fp32.onnx").exists() and (models / "ensemble_config.json").exists()
    if not has_models:
        print(
            "[ERROR] Required runtime models missing in 'models/'.\n"
            "  Fetch & verify models first:\n"
            "    python scripts/fetch_models.py\n"
            "  Or regenerate the summary table from tracked eval/*.json artifacts only:\n"
            "    python eval/reproduce_all.py --summary-only",
            file=sys.stderr,
        )
        sys.exit(1)

    if not _manifest_audio_mounted(manifest):
        print(
            "[WARN] Raw audio corpora for data/processed/manifest_frozen.csv are not mounted on disk.\n"
            "  Full raw-corpus benchmark re-evaluation requires downloading the public datasets\n"
            "  listed in README.md and running `python data/splits.py` first.\n"
            "  Regenerating report/results_summary_table.md from tracked eval/*.json artifacts instead.\n"
            "  For zero-corpus live ONNX verification on tracked demo WAVs, run:\n"
            "    python scripts/verify_reproducibility.py",
            file=sys.stderr if args.strict else sys.stdout,
        )
        generate_results_summary_table(root_dir)
        sys.exit(1 if args.strict else 0)

    from eval.call_sim import simulate_calls_and_eval
    from eval.call_sim_v2 import run_call_sim_v2
    from eval.eval_dual_branch import evaluate_dual_branch_results
    from eval.fairness import run_fairness_audit
    from eval.invariance import run_invariance_suite

    cache_npz = root_dir / "data" / "processed" / "features_cache_8k.npz"
    ens_cfg_p = models / "ensemble_config.json"
    ens_cfg = json.loads(ens_cfg_p.read_text(encoding="utf-8")) if ens_cfg_p.exists() else {}
    has_configured_specialist = any(
        bool(ens_cfg.get(k)) and ((models / Path(str(ens_cfg[k])).name).exists() or Path(str(ens_cfg[k])).exists())
        for k in ("ssl_specialist_onnx", "aux_dual_branch_onnx")
    )
    if cache_npz.exists() and (
        has_configured_specialist
        or (models / "ssl_pstn_6l_v7_fp32.onnx").exists()
        or (models / "ssl_pstn_6l_fp32.onnx").exists()
        or (models / "dual_branch_stage_c_fp32.onnx").exists()
    ):
        from eval.stage1_calibration import run_v52_paired_bootstrap
        from runtime.normaliser import NormaliserPriors

        with manifest.open("r", encoding="utf-8") as _f:
            _base_rows = list(csv.DictReader(_f))
        _cd = np.load(cache_npz)
        _rows = [_base_rows[int(i)] for i in _cd["manifest_indices"]]
        _pd = np.load(models / "priors_egemaps_8k.npz")
        _priors = NormaliserPriors(mu_pop=_pd["mu_pop"], sigma_pop=_pd["sigma_pop"])
        _v52_boot = run_v52_paired_bootstrap(
            root_dir,
            _rows,
            _cd["X_raw"].astype(np.float32),
            _cd["M_all"].astype(np.float32),
            _priors,
        )
        _s1_path = root_dir / "eval" / "stage1_calibration_results.json"
        _s1_obj = json.loads(_s1_path.read_text(encoding="utf-8")) if _s1_path.exists() else {}
        _s1_obj["v52_paired_speaker_bootstrap_en_test"] = _v52_boot
        _s1_path.write_text(json.dumps(_s1_obj, indent=2), encoding="utf-8")
    if (models / "dual_branch_fp32.onnx").exists() and manifest.exists():
        evaluate_dual_branch_results(root_dir)
    run_invariance_suite(manifest, models, root_dir / "eval" / "invariance_results.json")
    sweep_path = root_dir / "eval" / "operating_point_sweep.json"
    if args.full_sweep:
        from eval.benchmark_e2e_cpu import run_300s_benchmark
        from eval.sweep_operating_point import run_operating_point_sweep

        run_operating_point_sweep(root_dir)
        run_300s_benchmark(root_dir)
    elif sweep_path.exists() or (models / "ensemble_config.json").exists():
        gcfg = load_runtime_gate_config(models, fallback_sweep_json=sweep_path)
        cs_kwargs = dict(
            tau_distress=gcfg.tau_distress,
            tau_hi=gcfg.tau_hi,
            k_hits=gcfg.k_hits,
            n_window=gcfg.n_window,
            quad_min_p_distress=gcfg.quad_min_p_distress,
            cusum_threshold=gcfg.cusum_threshold,
            cusum_drift=gcfg.cusum_drift,
            cusum_prior=gcfg.cusum_prior,
            max_norm_entropy=gcfg.max_norm_entropy,
            entropy_abstain_floor=gcfg.entropy_abstain_floor,
        )
        simulate_calls_and_eval(
            manifest,
            models,
            root_dir / "eval" / "call_sim_results.json",
            n_calls_per_class=30,
            **cs_kwargs,
        )
        res_100 = simulate_calls_and_eval(
            manifest,
            models,
            root_dir / "eval" / "call_sim_results_100.json",
            n_calls_per_class=100,
            **cs_kwargs,
        )
        if sweep_path.exists():
            swp_doc = json.loads(sweep_path.read_text(encoding="utf-8"))
            ht = swp_doc.get("held_out_test_result")
            if isinstance(ht, dict):
                ht["held_out_test_n100_tight_ci"] = {
                    "n_calls_per_class": 100,
                    "call_level_distress_recall": res_100["call_level_distress_recall"],
                    "call_level_distress_recall_ci95": res_100["call_level_distress_recall_ci95"],
                    "call_level_false_handoff_rate": res_100["call_level_false_handoff_rate"],
                    "call_level_false_handoff_rate_ci95": res_100["call_level_false_handoff_rate_ci95"],
                    "combined_non_distress_exposure_far": res_100["combined_non_distress_exposure_far"],
                    "combined_non_distress_exposure_far_ci95": res_100["combined_non_distress_exposure_far_ci95"],
                    "median_time_to_latch_sec": res_100["median_time_to_latch_sec"],
                }
                sweep_path.write_text(json.dumps(swp_doc, indent=2), encoding="utf-8")
    else:
        simulate_calls_and_eval(manifest, models, root_dir / "eval" / "call_sim_results.json", n_calls_per_class=30)
        simulate_calls_and_eval(manifest, models, root_dir / "eval" / "call_sim_results_100.json", n_calls_per_class=100)
    run_call_sim_v2(root_dir)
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
