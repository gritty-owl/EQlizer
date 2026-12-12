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
        "EQlizer v3.3.2 — Zero-ASR Perception -> Lean SafetyGate Kernel -> Hardened CRM Staging Architecture",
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
            "• 300–3.4 kHz causal BP\n• Sobbing-safe VAD\n• Prior-clamped 93-d\n  eGeMAPS (±1σ_pop)\n• 3-ch 8 kHz Log-Mel\n• Zero ASR / text",
        ),
        (
            21.5,
            19.0,
            17.5,
            16.5,
            "#ebf8ff",
            "#2c5282",
            "2. Dual-Branch + GBDT\nONNX (log_poe)",
            "• Log-Mel SE-ResNet+\n  BiGRU (FP32)\n• 5-cls + bin HistGBDT\n• w_cls=0.55, w_bin=0.65\n• 35.2 ms p50 / 37.9 ms p95\n• 644 calls / 64-core",
        ),
        (
            41.5,
            19.0,
            18.5,
            16.5,
            "#fff5f5",
            "#c53030",
            "3. SafetyGate v3.3\n(Lean Kernel)",
            "• 119/119 (100%) mutants\n• Consent / Calling hours\n• Issue 1: ent>0.90 &\n  p_dis>=0.03 (Probe O)\n• Issue 2: 1-time Unc->Dis\n• Zero reset()/unlatch()",
        ),
        (
            62.5,
            19.0,
            17.5,
            16.5,
            "#fefcbf",
            "#b7791f",
            "4. crm_policy.py\n(Resolve Once)",
            "• eqlizer-crm-policy-v1.0\n• Configurable NBFC\n  DPD Bands:\n  0–79 / 80–88 /\n  89–90 / ≥91 days\n• Freezes StagedCrmSpec",
        ),
        (
            82.5,
            19.0,
            15.5,
            16.5,
            "#f0fff4",
            "#2f855a",
            "5. SQLite WAL (FULL)\n& Dispatcher",
            "• 1-shot SOFT lock\n  (24h bot suppression)\n• 1-click Confirm ->\n  CONFIRMED_HARD\n• SHA-256 Intent Hash\n• Idempotency-Key",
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
        (28.5, "No Mid-Call Resurrection:\nSupervisor soft-resolve (UPDATE)\nblocks re-lock via UNIQUE index"),
        (53.5, "Drift & Replay Safety:\nDrifted DPD/elig blocked; 2nd-agent\nretries replay via business-intent hash"),
        (77.5, "DPDP & Offline Batch QA:\nSymmetric per-call legal_hold retention;\nBatch QA requires --consent-manifest"),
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
    deltas = s1["part_a_paired_speaker_bootstrap_en_test"]["paired_delta_uar"]
    test_res = swp["held_out_test_result"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Paired 18-Speaker Bootstrap Delta UAR
    items = [
        ("GBDT vs DB-NN\n(p = 0.011 *)", deltas["gbdt_vs_dual_branch_nn"]),
        ("GBDT vs LogReg\n(p = 0.668, tie)", deltas["gbdt_vs_logreg"]),
        ("Linear Blend vs LogReg\n(p = 0.810, tie)", deltas["linear_vs_logreg"]),
        ("Log-PoE vs LogReg\n(p = 0.953, tie)", deltas["log_poe_vs_logreg"]),
    ]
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
    ax1.set_xlim(-7.5, 12.0)
    ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="lower right", fontsize=7.5)

    # Panel B: Phase 2/3 ROI vs FAR at 20% Recall (tau=0.325, 1.5% prevalence)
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
    ax2.set_title("B. Phase 2/3 ROI vs FAR (1.5% Prev., 20% Recall, r=10%)", fontsize=9.5, fontweight="bold", color="#0f2942")
    ax2.set_xlim(0, 25)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=7.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    build_crm_architecture_figure(root_dir / "report" / "figs" / "crm_architecture_flow.png")
    build_roi_and_bootstrap_figure(root_dir, root_dir / "report" / "figs" / "roi_and_bootstrap_diagnostics.png")
    print("Generated report/figs/crm_architecture_flow.png and roi_and_bootstrap_diagnostics.png")
