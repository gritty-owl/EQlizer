"""Fast 1-Pass Validation Operating-Point Sweep for SafetyGate (constraints.md §10).

Streams 24 validation crossfaded calls ONCE through the real ONNX pipeline, caches
the 1 Hz WindowObservation traces in RAM, sweeps (tau_distress, tau_hi, k_hits, n_window)
in milliseconds to minimize expected BFSI cost, then evaluates the frozen operating
point ONCE on `split == 'test'` (saving `eval/call_sim_results.json`).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.call_sim import crossfade_concat, simulate_calls_and_eval
from eval.metrics import compute_bfsi_roi_economics
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxEnsemblePredictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def _collect_val_traces(manifest_csv: Path, models_dir: Path, n_calls_per_class: int = 24, clips_per_call: int = 8):
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        by_spk[r["speaker_id"]]["distress" if r["state_label"] == "distressed" else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxEnsemblePredictor.from_models_dir(models_dir, n_threads=2)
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
            clips = []
            onset_sec: float | None = None
            cur_samples = 0
            for k in range(clips_per_call):
                use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                wav = _degrade_8k(_load_wav_8k(row["wav_path"]), "test", rng)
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


def run_operating_point_sweep(root: Path) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    models = root / "models"
    n_val_per_cls = 24
    traces = _collect_val_traces(manifest, models, n_calls_per_class=n_val_per_cls, clips_per_call=8)

    candidates = [
        (tau, tau_hi, k, n, q_min)
        for tau in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
        for tau_hi in (0.70, 0.85)
        for (k, n) in ((2, 4), (3, 5), (4, 6), (5, 7))
        for q_min in sorted({round(tau, 2), round(max(tau, 0.30), 2)})
    ]
    sweep_rows = []

    for tau, tau_hi, k, n, q_min in candidates:
        tp, fp, prem_fp = 0, 0, 0
        for call_type, onset_sec, obs_seq in traces:
            g = SafetyGate(cfg=GateConfig(tau_distress=tau, tau_hi=tau_hi, k_hits=k, n_window=n, quad_min_p_distress=q_min))
            ctx = GateContext(call_id="SWEEP", borrower_token="SPK_SWEEP")
            first_dis_t: float | None = None
            first_other_lock = False
            for o in obs_seq:
                dec = g.decide(o, ctx)
                if dec.account_locked_sqlite:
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
        # Penalize both non-distress false alarms and premature pre-onset false latches
        eff_far = (fp + prem_fp) / float(n_val_per_cls)
        # Prevalence-weighted (1.5% distress base rate) BFSI unit economics objective!
        roi = compute_bfsi_roi_economics(recall=rec, call_far=min(eff_far, 1.0))
        net_val = roi["net_value_inr"]
        entry = {
            "tau": tau,
            "tau_hi": tau_hi,
            "k": k,
            "n": n,
            "quad_min_p_distress": q_min,
            "val_recall": round(rec, 4),
            "val_far": round(fp / float(n_val_per_cls), 4),
            "val_premature_fp_rate": round(prem_fp / float(n_val_per_cls), 4),
            "val_alert_precision_pct": roi["alert_precision_pct"],
            "val_net_value_inr_per_10k": net_val,
        }
        sweep_rows.append(entry)

    # Stability guard: prefer val_far <= 0.05 (fallback <= 0.0833 if empty) and conservative tie-break
    eligible = [r for r in sweep_rows if r["val_far"] <= 0.0501]
    if not eligible:
        eligible = [r for r in sweep_rows if r["val_far"] <= 0.0834]
    if not eligible:
        eligible = sweep_rows

    def _sel_key(r: dict) -> tuple:
        return (
            float(r["val_net_value_inr_per_10k"]),
            -float(r["val_far"]),
            -float(r["val_premature_fp_rate"]),
            float(r["tau_hi"]),
            int(r["k"]),
        )

    best_cfg = max(eligible, key=_sel_key)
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
    eff_test_far = min(
        float(test_res["call_level_false_handoff_rate"]) + float(test_res["premature_pre_onset_latch_rate"]),
        1.0,
    )
    test_res["effective_call_far_incl_premature"] = round(eff_test_far, 4)
    test_roi = compute_bfsi_roi_economics(
        recall=test_res["call_level_distress_recall"],
        call_far=eff_test_far,
    )
    test_res["held_out_bfsi_roi_10k"] = test_roi

    top5 = sorted(eligible, key=_sel_key, reverse=True)[:5]
    out = {
        "val_sweep_top5": top5,
        "selected_val_operating_point": best_cfg,
        "held_out_test_result": test_res,
        "test_summary": {
            "test_rec": test_res["call_level_distress_recall"],
            "test_far": test_res["call_level_false_handoff_rate"],
            "test_prem": test_res["premature_pre_onset_latch_rate"],
            "test_abs": test_res["uncertainty_abstention_rate"],
            "test_prec": test_roi["alert_precision_pct"],
            "test_roi": test_roi["net_value_inr"],
        },
    }
    (root / "eval" / "operating_point_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_operating_point_sweep(Path(__file__).resolve().parents[1])
