"""Fast 1-Pass Recall-Constrained Validation Operating-Point Sweep for SafetyGate (constraints.md §10).

Streams 34 validation crossfaded calls per class (exact 2 calls x 17 unseen val speakers,
50/50 clean+noisy G.711 A-law) ONCE through the real ONNX ensemble pipeline, caches 1 Hz
WindowObservation traces, sweeps (tau_distress, tau_hi, k_hits, n_window) using Stage 1
entropy guard (max_norm_entropy=0.90, entropy_abstain_floor=0.03) to maximize recall
subject to FAR <= 12%, then evaluates the frozen operating point ONCE on `split == 'test'`.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.call_sim import (
    crossfade_concat,
    degrade_pstn_mix_8k,
    is_unambiguous_distress_row,
    simulate_calls_and_eval,
)
from eval.metrics import compute_bfsi_roi_economics
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def _collect_val_traces(manifest_csv: Path, models_dir: Path, n_calls_per_class: int = 24, clips_per_call: int = 8):
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        flag = is_unambiguous_distress_row(r)
        if flag is None:
            continue
        by_spk[r["speaker_id"]]["distress" if flag else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    dual_path = models_dir / "dual_branch_fp32.onnx"
    pred = (
        OnnxDualBranchPredictor(dual_path, n_threads=2)
        if dual_path.exists()
        else OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
    )
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(101)
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)

    traces: list[tuple[str, float | None, list[WindowObservation]]] = []
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]
            is_clean_call = (c_idx % 2 == 0)
            clips = []
            onset_sec: float | None = None
            cur_samples = 0
            for k in range(clips_per_call):
                use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                wav = degrade_pstn_mix_8k(_load_wav_8k(row["wav_path"], apply_peak_norm=False), is_clean=is_clean_call, rng=rng)
                if k == 0:
                    onset_samples = 0
                    cur_samples = len(wav)
                else:
                    overlap = min(fade_n, cur_samples // 2, len(wav) // 2)
                    onset_samples = cur_samples - overlap
                    cur_samples = cur_samples + len(wav) - overlap
                if use_d and onset_sec is None:
                    onset_sec = onset_samples / float(SR_8K)
                clips.append(wav)

            pcm = crossfade_concat(clips, fade_ms=fade_ms, sr=SR_8K)
            store = DPDPAuditStore(":memory:")
            ctx = GateContext(call_id=f"VAL-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
            sess = StreamingSession(
                ctx=ctx, audit_store=store, predictor=pred, egemaps_extractor=ext, normaliser_priors=priors, apply_dsp=False
            )
            obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
            store.close()
            traces.append((call_type, onset_sec, obs_seq))
    return traces


def run_operating_point_sweep(root: Path, max_far_cap: float = 0.12) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    models = root / "models"
    cfg_path = models / "ensemble_config.json"
    ens_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cal_floor = float(ens_cfg.get("stage1_calibrated_entropy_abstain_floor", 0.03))
    cal_max_ent = float(ens_cfg.get("stage1_calibrated_max_norm_entropy", 0.90))

    n_val_per_cls = 34
    total_exposure = 2 * n_val_per_cls
    traces = _collect_val_traces(manifest, models, n_calls_per_class=n_val_per_cls, clips_per_call=8)

    tau_grid = (0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 0.325, 0.35, 0.375, 0.40, 0.45, 0.50, 0.55)
    candidates = [
        (tau, tau_hi, k, n)
        for tau in tau_grid
        for tau_hi in (0.55, 0.70, 0.85)
        for (k, n) in ((3, 5), (4, 6), (5, 7))
    ]
    sweep_rows = []

    for tau, tau_hi, k, n in candidates:
        tp, fp, prem_fp = 0, 0, 0
        q_min = max(tau, 0.25)
        for call_type, onset_sec, obs_seq in traces:
            g = SafetyGate(
                cfg=GateConfig(
                    tau_distress=tau,
                    tau_hi=tau_hi,
                    k_hits=k,
                    n_window=n,
                    quad_min_p_distress=q_min,
                    entropy_abstain_floor=cal_floor,
                    max_norm_entropy=cal_max_ent,
                )
            )
            ctx = GateContext(call_id="SWEEP", borrower_token="SPK_SWEEP")
            first_dis_t: float | None = None
            first_other_lock = False
            for o in obs_seq:
                dec = g.decide(o, ctx)
                if dec.latched_in_call:
                    if "R-DISTRESS" in dec.reason_codes:
                        first_dis_t = o.t_sec
                    else:
                        first_other_lock = True
                    break

            if call_type == "distress":
                if first_dis_t is not None:
                    if onset_sec is not None and first_dis_t <= onset_sec:
                        prem_fp += 1
                    else:
                        tp += 1
            else:
                if first_dis_t is not None or first_other_lock:
                    fp += 1

        rec = tp / float(n_val_per_cls)
        non_dis_far = fp / float(n_val_per_cls)
        prem_rate = prem_fp / float(n_val_per_cls)
        # Exact combined non-distress exposure denominator: 24 full non-distress + 24 pre-onset prefixes = 48
        combined_far = (fp + prem_fp) / float(total_exposure)

        roi = compute_bfsi_roi_economics(
            recall=rec,
            call_far=combined_far,
            false_freeze_slippage_cost_inr=0.0,
        )
        entry = {
            "tau": tau,
            "tau_hi": tau_hi,
            "k": k,
            "n": n,
            "quad_min_p_distress": round(q_min, 4),
            "entropy_abstain_floor": cal_floor,
            "max_norm_entropy": cal_max_ent,
            "val_recall": round(rec, 4),
            "val_far": round(non_dis_far, 4),
            "val_premature_fp_rate": round(prem_rate, 4),
            "val_combined_exposure_far": round(combined_far, 4),
            "val_alert_precision_pct": roi["alert_precision_pct"],
            "val_phase2_3_routing_net_inr_per_10k": roi["phase2_3_distress_routing_net_value_inr"],
            "val_net_value_inr_per_10k": roi["net_value_inr"],
        }
        sweep_rows.append(entry)

    # Recall-constrained selection: maximize recall subject to non-distress FAR <= max_far_cap & combined FAR <= max_far_cap
    feasible = [
        r for r in sweep_rows
        if r["val_far"] <= max_far_cap + 1e-9 and r["val_combined_exposure_far"] <= max_far_cap + 1e-9
    ]
    if feasible:
        feasible.sort(
            key=lambda r: (
                -r["val_recall"],
                -r["val_phase2_3_routing_net_inr_per_10k"],
                r["val_combined_exposure_far"],
                r["val_far"],
                -r["tau"],
            )
        )
        best_cfg = feasible[0]
        top5 = feasible[:5]
        selection_mode = f"max_recall_subject_to_far_le_{max_far_cap:.2f}"
    else:
        sweep_rows.sort(
            key=lambda r: (
                r["val_combined_exposure_far"],
                -r["val_recall"],
                -r["val_phase2_3_routing_net_inr_per_10k"],
            )
        )
        best_cfg = sweep_rows[0]
        top5 = sweep_rows[:5]
        selection_mode = "fallback_min_combined_far"

    test_res = simulate_calls_and_eval(
        manifest,
        models,
        root / "eval" / "call_sim_results.json",
        split="test",
        n_calls_per_class=30,
        clips_per_call=8,
        tau_distress=float(best_cfg["tau"]),
        tau_hi=float(best_cfg["tau_hi"]),
        k_hits=int(best_cfg["k"]),
        n_window=int(best_cfg["n"]),
        quad_min_p_distress=float(best_cfg["quad_min_p_distress"]),
    )
    comb_test_far = float(test_res["combined_non_distress_exposure_far"])
    full_test_far = float(test_res["call_level_false_handoff_rate"])
    rec_test = float(test_res["call_level_distress_recall"])
    test_roi_0 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=0.0,
    )
    test_roi_250 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=250.0,
    )
    test_roi_500 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=500.0,
    )
    full_roi_0 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=0.0,
    )
    full_roi_250 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=250.0,
    )
    full_roi_500 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=500.0,
    )
    be_far_pct = round(min(100.0, 100.0 * test_roi_0["true_catches"] * (0.10 * 20000.0 - 48.0) / (9850.0 * 48.0)), 2)
    test_res["prevalence_assumption"] = 0.015
    test_res["break_even_far_at_zero_slippage_pct"] = be_far_pct
    test_res["held_out_bfsi_roi_10k"] = test_roi_0
    test_res["held_out_bfsi_roi_full_call_far_10k"] = full_roi_0
    test_res["held_out_bfsi_roi_slippage_sensitivity_10k"] = {
        "slippage_0_inr": test_roi_0["phase2_3_distress_routing_net_value_inr"],
        "slippage_250_inr": test_roi_250["phase2_3_distress_routing_net_value_inr"],
        "slippage_500_inr": test_roi_500["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_0_inr": full_roi_0["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_250_inr": full_roi_250["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_500_inr": full_roi_500["phase2_3_distress_routing_net_value_inr"],
        "phase1_batch_qa_savings_inr": test_roi_0["phase1_batch_qa_savings_inr"],
    }

    out = {
        "selection_objective": selection_mode,
        "deployed_tau_distress": float(best_cfg["tau"]),
        "entropy_abstain_floor": cal_floor,
        "max_norm_entropy": cal_max_ent,
        "n_val_calls_per_class": n_val_per_cls,
        "val_sweep_top5": top5,
        "selected_val_operating_point": best_cfg,
        "held_out_test_result": test_res,
    }
    (root / "eval" / "operating_point_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_operating_point_sweep(Path(__file__).resolve().parents[1])
