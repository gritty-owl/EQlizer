"""Generate high-signal architecture & empirical diagnostic figures for EQlizer Technical Report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from eval.metrics import compute_bfsi_roi_economics


def build_crm_architecture_figure(out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(
        50,
        39.5,
        "EQlizer v7.0 — Zero-ASR Perception -> Lean SafetyGate Kernel -> Hardened CRM Staging Architecture",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0f2942",
    )

    boxes = [
        (
            2.0,
            19.0,
            17.0,
            16.5,
            "#edf2f7",
            "#2b6cb0",
            "1. 8 kHz Telephony DSP\n& Prior Normaliser",
            "• 300–3.4 kHz causal BP\n• Sobbing-safe VAD\n• Prior-clamped 93-d\n  eGeMAPS (±1σ_pop)\n• 3-ch PCEN + 2s 16k win\n• Zero ASR / text",
        ),
        (
            21.5,
            19.0,
            17.5,
            16.5,
            "#ebf8ff",
            "#2c5282",
            "2. Hybrid 6L-v7 SSL +\nDB & GBDT ONNX",
            "• 6L-v7 SSL (L0-L5, 364M)\n• + Base DB (v4.1) + GBDT\n• Gated EB Baseline ρ=0.28\n• pcen_v2_8k / <1e-4 diff\n• 94.7 ms p50 / 105.5 ms p95\n• 107 calls / 64-core",
        ),
        (
            41.5,
            19.0,
            18.5,
            16.5,
            "#fff5f5",
            "#c53030",
            "3. SafetyGate v7.0\n(Lean Kernel)",
            "• 168/168 (100%) mutants\n• Consent / Calling hours\n• Stage-1: ent>0.94 & p>=0.03\n• Classic 5-of-7 @ tau=0.55\n• Circumplex R-HARDSHIP/ELEV\n• Promo Unc/Deesc; no reset()",
        ),
        (
            62.5,
            19.0,
            17.5,
            16.5,
            "#fefcbf",
            "#b7791f",
            "4. crm_policy.py\n(Resolve Once)",
            "• eqlizer-crm-policy-v1.0\n• 43/43 (100%) mutants\n• Configurable NBFC DPD:\n  0–79 / 80–88 / 89–90 / ≥91d\n• Freezes call_id+token+dpd\n• Outbox relay (worker.py)",
        ),
        (
            82.5,
            19.0,
            15.5,
            16.5,
            "#f0fff4",
            "#2f855a",
            "5. SQLite WAL (FULL)\n& Dispatcher",
            "• 1-shot SOFT lock\n  (24h bot suppression)\n• 1-click Confirm ->\n  CONFIRMED_HARD\n• SHA-256 Intent Hash\n• Expiry/Resolve guards",
        ),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#0f2942")
        ax.text(x + 0.8, y + h - 6.0, body, ha="left", va="top", fontsize=7.2, color="#1a202c", linespacing=1.35)

    for x1, x2 in ((19.3, 21.3), (39.3, 41.3), (60.3, 62.3), (80.3, 82.3)):
        ax.annotate(
            "",
            xy=(x2, 27.2),
            xytext=(x1, 27.2),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color="#2d3748", lw=1.6),
        )

    # Bottom lifecycle / governance swimlane
    gov_patch = FancyBboxPatch(
        (2.0, 2.5),
        96.0,
        12.0,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor="#f7fafc",
        edgecolor="#4a5568",
        linewidth=1.2,
    )
    ax.add_patch(gov_patch)
    ax.text(
        50,
        12.7,
        "Closed-Loop Lock Lifecycle, Drift Protection & DPDP Retention Guarantees",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1a202c",
    )
    cols = [
        (4.0, "SOFT -> CONFIRMED Upgrade:\nR-DISTRESS logs 24h soft bot lock;\nhard cool-off needs Agent Confirm"),
        (28.5, "No Resurrection / Conflict Guard:\nSupervisor resolve (UPDATE) & expiry\nblock late confirm (LockStateConflict)"),
        (53.5, "Cross-Call & Replay Safety:\nSpec freezes call_id+token+dpd;\n2nd-agent replay via SHA-256 hash"),
        (77.5, "DPDP 5-Table & RAM Flush:\nCall-atomic legal_hold + archive erase;\nnormaliser & EMA reset on withdrawal"),
    ]
    for cx, txt in cols:
        ax.text(cx, 9.8, txt, ha="left", va="top", fontsize=7.1, color="#2d3748", linespacing=1.35)

    ax.annotate(
        "",
        xy=(90.2, 15.0),
        xytext=(90.2, 18.6),
        arrowprops=dict(arrowstyle="<->,head_width=0.35,head_length=0.45", color="#2f855a", lw=1.4),
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def build_roi_and_bootstrap_figure(root: Path, out_png: Path) -> None:
    s1 = json.loads((root / "eval" / "stage1_calibration_results.json").read_text(encoding="utf-8"))
    swp = json.loads((root / "eval" / "operating_point_sweep.json").read_text(encoding="utf-8"))
    v52_boot = s1.get("v52_paired_speaker_bootstrap_en_test")
    if v52_boot:
        deltas = v52_boot["paired_delta_uar"]
        items = [
            (f"v7.0 vs Stage-C DB\n(p = {deltas['v52_vs_stage_c_db']['two_sided_p']:.3f})", deltas["v52_vs_stage_c_db"]),
            (f"v7.0 vs Base DB (v4.1)\n(p = {deltas['v52_vs_base_db']['two_sided_p']:.3f})", deltas["v52_vs_base_db"]),
            (f"Base DB vs LogReg\n(p = {deltas['base_db_vs_logreg']['two_sided_p']:.3f})", deltas["base_db_vs_logreg"]),
            (f"v7.0 vs LogReg\n(p = {deltas['v52_vs_logreg']['two_sided_p']:.3f})", deltas["v52_vs_logreg"]),
        ]
    else:
        deltas = s1["part_a_paired_speaker_bootstrap_en_test"]["paired_delta_uar"]
        items = [
            ("GBDT vs DB-NN\n(p = 0.011 *)", deltas["gbdt_vs_dual_branch_nn"]),
            ("GBDT vs LogReg\n(p = 0.668, tie)", deltas["gbdt_vs_logreg"]),
            ("Linear Blend vs LogReg\n(p = 0.810, tie)", deltas["linear_vs_logreg"]),
            ("Log-PoE vs LogReg\n(p = 0.953, tie)", deltas["log_poe_vs_logreg"]),
        ]
    test_res = swp["held_out_test_result"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Paired 18-Speaker Bootstrap Delta UAR
    y_pos = np.arange(len(items))[::-1]
    for idx, (label, d) in enumerate(items):
        y = y_pos[idx]
        pt = d["point_diff"] * 100.0
        lo = d["ci95"][0] * 100.0
        hi = d["ci95"][1] * 100.0
        col = "#2b6cb0" if d["significant_at_0_05"] else "#718096"
        ax1.errorbar(
            pt,
            y,
            xerr=[[pt - lo], [hi - pt]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.2,
            capsize=4,
            markersize=6.5,
        )
        ax1.text(pt, y + 0.20, f"{pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]", ha="center", va="bottom", fontsize=7.6, color="#1a202c")

    ax1.axvline(0.0, color="#c53030", linestyle="--", linewidth=1.3, label="Zero Difference (Tie)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items], fontsize=8.0)
    ax1.set_xlabel("Paired Δ UAR (percentage points, EN test 18 speakers)", fontsize=8.4)
    ax1.set_title("A. Paired Speaker-Cluster Bootstrap (2,000 Draws)", fontsize=9.5, fontweight="bold", color="#0f2942")
    ax1.set_xlim(-6.5, 14.5)
    ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", fontsize=7.5)

    # Panel B: Phase 2/3 ROI vs FAR at Held-Out Recall (1.5% prevalence)
    fars = np.linspace(0.0, 0.25, 51)
    rec_val = float(test_res["call_level_distress_recall"])
    exp_far = float(test_res["combined_non_distress_exposure_far"])
    full_far = float(test_res["call_level_false_handoff_rate"])
    be_far = float(test_res.get("break_even_far_at_zero_slippage_pct", 12.39))

    roi_slip0 = [
        compute_bfsi_roi_economics(recall=rec_val, call_far=float(f), r_prevent=0.10, false_freeze_slippage_cost_inr=0.0)[
            "phase2_3_distress_routing_net_value_inr"
        ]
        / 1000.0
        for f in fars
    ]
    roi_slip250 = [
        compute_bfsi_roi_economics(recall=rec_val, call_far=float(f), r_prevent=0.10, false_freeze_slippage_cost_inr=250.0)[
            "phase2_3_distress_routing_net_value_inr"
        ]
        / 1000.0
        for f in fars
    ]

    ax2.plot(fars * 100.0, roi_slip0, color="#2f855a", linewidth=2.2, label="Copilot / Soft Bot (₹0 slippage)")
    ax2.plot(fars * 100.0, roi_slip250, color="#c53030", linewidth=2.0, linestyle="-.", label="Auto-Freeze (₹250 slippage)")
    ax2.axhline(0.0, color="#4a5568", linewidth=1.0)
    ax2.axhline(35.0, color="#2b6cb0", linestyle=":", linewidth=1.6, label="Phase 1 Standalone Batch QA (+₹35k)")
    ax2.axvline(be_far, color="#b7791f", linestyle="--", linewidth=1.3, label=f"Break-Even FAR ({be_far:.2f}%)")

    exp_y = test_res["held_out_bfsi_roi_10k"]["phase2_3_distress_routing_net_value_inr"] / 1000.0
    full_y = test_res["held_out_bfsi_roi_full_call_far_10k"]["phase2_3_distress_routing_net_value_inr"] / 1000.0
    if abs(exp_far - full_far) < 1e-4:
        ax2.scatter([exp_far * 100.0], [exp_y], color="#2f855a", s=60, zorder=5)
        ax2.annotate(
            f"Full & Exposure FAR\n({exp_far:.2%}, +₹{exp_y:.1f}k)",
            xy=(exp_far * 100.0, exp_y),
            xytext=(5.8, exp_y - 12.0),
            fontsize=7.3,
            arrowprops=dict(arrowstyle="->", color="#2f855a", lw=1.0),
        )
        ymin, ymax = ax2.get_ylim()
        ax2.set_ylim(ymin, max(ymax, exp_y + 42.0))
    else:
        ax2.scatter([exp_far * 100.0], [exp_y], color="#2f855a", s=55, zorder=5)
        ax2.scatter([full_far * 100.0], [full_y], color="#d69e2e", s=55, zorder=5)
        ax2.annotate(
            f"Exposure FAR\n({exp_far:.2%}, +₹{exp_y:.1f}k)",
            xy=(exp_far * 100.0, exp_y),
            xytext=(exp_far * 100.0 - 8.5, exp_y + 62),
            fontsize=7.3,
            arrowprops=dict(arrowstyle="->", color="#2f855a", lw=1.0),
        )
        ax2.annotate(
            f"Full-Call FAR\n({full_far:.2%}, ₹{full_y:.1f}k)",
            xy=(full_far * 100.0, full_y),
            xytext=(full_far * 100.0 + 1.0, full_y - 125),
            fontsize=7.3,
            arrowprops=dict(arrowstyle="->", color="#b7791f", lw=1.0),
        )

    ax2.set_xlabel("Call-Level False Handoff Rate — FAR (%)", fontsize=8.4)
    ax2.set_ylabel("Phase 2/3 Net Value (₹ Thousands / 10k Calls)", fontsize=8.4)
    ax2.set_title(f"B. Phase 2/3 ROI vs FAR (1.5% Prev., {rec_val:.2%} Recall, r=10%)", fontsize=9.5, fontweight="bold", color="#0f2942")
    ax2.set_xlim(0, 25)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=7.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def build_v70_progression_figure(root: Path, out_png: Path) -> None:
    v5_dir = root / "models_v5_2_backup" / "eval_snapshot"
    v6_dir = root / "models_v6_0_backup" / "eval_v6_0"
    if not (v5_dir.exists() and v6_dir.exists()):
        if out_png.exists():
            print(f"Skipping v70_benchmark_progression.png regeneration (backup dirs absent); keeping {out_png}")
            return
        raise FileNotFoundError(f"Missing backup eval directories: {v5_dir} and/or {v6_dir}")
    ev_dir = root / "eval"
    c2_v7 = json.loads((ev_dir / "call_sim_v2_results.json").read_text(encoding="utf-8"))
    db_v6 = json.loads((v6_dir / "dual_branch_results.json").read_text(encoding="utf-8")) if v6_dir.exists() else {}
    db_v7 = json.loads((ev_dir / "dual_branch_results.json").read_text(encoding="utf-8"))
    ind_v6 = json.loads((v6_dir / "indian_eval_results.json").read_text(encoding="utf-8")) if v6_dir.exists() else {}
    ind_v7 = json.loads((ev_dir / "indian_eval_results.json").read_text(encoding="utf-8"))
    swp_v6 = json.loads((v6_dir / "operating_point_sweep.json").read_text(encoding="utf-8")) if v6_dir.exists() else {}
    swp_v7 = json.loads((ev_dir / "operating_point_sweep.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: 50-60 s Realistic Unseen Meta EARS (Track B) + IITKGP AMR-NB Drift (v6.0 vs v7.0)
    labels_a = [
        "EARS Win\nAUROC",
        "EARS Win\nPR-AUC",
        "EARS Call\nRecall",
        "EARS Full\nFAR (↓)",
        "EARS Anger\nFAR (↓)",
        "HI AMR-NB\nNeu->Dis (↓)",
    ]
    v6_ears_rec = 0.37
    v6_ears_far = 0.11
    v6_ears_ang = 0.20
    v6_ears_auc = 0.6316
    v6_ears_pr = 0.4860
    v6_amr_nd = float(ind_v6.get("amrnb_4.75k_babble10db", {}).get("iitkgp_hindi_unseen_2m2f", {}).get("neutral_to_distressed_rate", 0.2083))

    tb = c2_v7["ears_track_b_50_60s"]
    v7_a = [
        tb["window_metrics"]["window_auroc"] * 100.0,
        tb["window_metrics"]["window_pr_auc"] * 100.0,
        tb["deployed_gate"]["call_level_distress_recall"] * 100.0,
        tb["deployed_gate"]["call_level_false_handoff_rate"] * 100.0,
        tb["deployed_gate"]["anger_negative_far"] * 100.0,
        float(ind_v7["amrnb_4.75k_babble10db"]["iitkgp_hindi_unseen_2m2f"]["neutral_to_distressed_rate"]) * 100.0,
    ]
    v6_a = [v6_ears_auc * 100.0, v6_ears_pr * 100.0, v6_ears_rec * 100.0, v6_ears_far * 100.0, v6_ears_ang * 100.0, v6_amr_nd * 100.0]

    x_a = np.arange(len(labels_a))
    w = 0.36
    b1 = ax1.bar(x_a - w / 2, v6_a, width=w, color="#a0aec0", label="Locked v6.0")
    b2 = ax1.bar(x_a + w / 2, v7_a, width=w, color="#2b6cb0", label="Promoted v7.0")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=7.6)
    ax1.set_ylabel("Percentage (%)", fontsize=8.2)
    ax1.set_ylim(0, 92)
    ax1.set_title("A. 50–60s Meta EARS (20 Unseen Spk) & HI AMR-NB (v6.0 → v7.0)", fontsize=9.1, fontweight="bold", color="#0f2942")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel B: Core EN/HI/External Progression (v5.2 -> v6.0 -> v7.0)
    db_v5 = json.loads((v5_dir / "dual_branch_results.json").read_text(encoding="utf-8"))
    swp_v5 = json.loads((v5_dir / "operating_point_sweep.json").read_text(encoding="utf-8"))
    st_v5 = json.loads((v5_dir / "stage_c_external_eval.json").read_text(encoding="utf-8"))
    st_v6 = json.loads((v6_dir / "stage_c_external_eval.json").read_text(encoding="utf-8"))
    st_v7 = json.loads((ev_dir / "stage_c_external_eval.json").read_text(encoding="utf-8"))
    labels_b = ["EN A-CCC", "EN V-CCC", "HI AUROC", "HI PR-AUC", "n=100 FAR (↓)", "SUBESCO AUC"]
    v52_b = [
        db_v5["dual_branch_metrics"]["arousal_ccc"] * 100.0,
        db_v5["dual_branch_metrics"]["valence_ccc"] * 100.0,
        db_v5["iitkgp_hi_test"]["binary_distress_auroc"] * 100.0,
        db_v5["iitkgp_hi_test"]["binary_distress_pr_auc"] * 100.0,
        swp_v5["held_out_test_result"]["held_out_test_n100_tight_ci"]["call_level_false_handoff_rate"] * 100.0,
        st_v5["corpora"]["SUBESCO_ext_test"]["binary_distress_auroc"] * 100.0,
    ]
    v60_b = [
        db_v6["dual_branch_metrics"]["arousal_ccc"] * 100.0,
        db_v6["dual_branch_metrics"]["valence_ccc"] * 100.0,
        db_v6["iitkgp_hi_test"]["binary_distress_auroc"] * 100.0,
        db_v6["iitkgp_hi_test"]["binary_distress_pr_auc"] * 100.0,
        swp_v6["held_out_test_result"]["held_out_test_n100_tight_ci"]["call_level_false_handoff_rate"] * 100.0,
        st_v6["corpora"]["SUBESCO_ext_test"]["binary_distress_auroc"] * 100.0,
    ]
    v70_b = [
        db_v7["dual_branch_metrics"]["arousal_ccc"] * 100.0,
        db_v7["dual_branch_metrics"]["valence_ccc"] * 100.0,
        db_v7["iitkgp_hi_test"]["binary_distress_auroc"] * 100.0,
        db_v7["iitkgp_hi_test"]["binary_distress_pr_auc"] * 100.0,
        swp_v7["held_out_test_result"]["held_out_test_n100_tight_ci"]["call_level_false_handoff_rate"] * 100.0,
        st_v7["corpora"]["SUBESCO_ext_test"]["binary_distress_auroc"] * 100.0,
    ]
    x_b = np.arange(len(labels_b))
    w2 = 0.26
    ax2.bar(x_b - w2, v52_b, width=w2, color="#cbd5e0", label="v5.2 (Base+StageC DB)")
    ax2.bar(x_b, v60_b, width=w2, color="#63b3ed", label="v6.0 (6L SSL Hybrid)")
    b3 = ax2.bar(x_b + w2, v70_b, width=w2, color="#2f855a", label="v7.0 (6L-v7 + EB Base)")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1a202c")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=7.6)
    ax2.set_ylabel("Score × 100 / FAR (%)", fontsize=8.2)
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Model Trajectory Across Benchmarks (v5.2 → v6.0 → v7.0)", fontsize=9.1, fontweight="bold", color="#0f2942")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    build_crm_architecture_figure(root_dir / "report" / "figs" / "crm_architecture_flow.png")
    build_roi_and_bootstrap_figure(root_dir, root_dir / "report" / "figs" / "roi_and_bootstrap_diagnostics.png")
    build_v70_progression_figure(root_dir, root_dir / "report" / "figs" / "v70_benchmark_progression.png")
    print("Generated report/figs/crm_architecture_flow.png, roi_and_bootstrap_diagnostics.png, and v70_benchmark_progression.png")
