"""Fast 1-Pass Validation Operating-Point Sweep for SafetyGate (constraints.md §10).

Streams 72 validation crossfaded calls (36 per class) ONCE through the real ONNX
pipeline, caches the 1 Hz WindowObservation traces in RAM, sweeps the full
SafetyGate operating-point grid with a hard `val_far <= 0.10` constraint, then
evaluates the frozen winning operating point ONCE on `split == 'test'` (saving
`eval/call_sim_results.json` and `eval/operating_point_sweep.json`).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from eval.call_sim import build_simulated_calls, load_predictor, simulate_calls_and_eval
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession


def _apply_ema(obs_seq: list[WindowObservation], ema_alpha: float) -> list[WindowObservation]:
    """Re-smooth cached raw (ema_alpha=1.0) observations with a given ema_alpha."""
    if abs(ema_alpha - 1.0) < 1e-9:
        return obs_seq
    out: list[WindowObservation] = []
    ema_a: float | None = None
    ema_v: float | None = None
    ema_p: np.ndarray | None = None
    for obs in obs_seq:
        p_arr = np.asarray(obs.probs, dtype=np.float64)
        if ema_a is None or not math.isfinite(ema_a):
            ema_a, ema_v, ema_p = obs.arousal, obs.valence, p_arr
        else:
            ema_a = ema_alpha * obs.arousal + (1.0 - ema_alpha) * ema_a
            ema_v = ema_alpha * obs.valence + (1.0 - ema_alpha) * ema_v
            ema_p = ema_alpha * p_arr + (1.0 - ema_alpha) * ema_p
            ema_p = ema_p / max(float(np.sum(ema_p)), 1e-9)
        out.append(
            replace(
                obs,
                arousal=float(np.clip(ema_a, -1.0, 1.0)),
                valence=float(np.clip(ema_v, -1.0, 1.0)),
                probs=tuple(float(x) for x in ema_p),
            )
        )
    return out


def _collect_val_traces(
    manifest_csv: Path,
    models_dir: Path,
    model_type: str = "dual_branch",
    n_calls_per_class: int = 36,
    clips_per_call: int = 8,
) -> list[tuple[str, list[WindowObservation]]]:
    calls = build_simulated_calls(
        manifest_csv=manifest_csv,
        split="val",
        n_calls_per_class=n_calls_per_class,
        clips_per_call=clips_per_call,
        seed=101,
    )
    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = load_predictor(models_dir, model_type=model_type, n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    traces: list[tuple[str, list[WindowObservation]]] = []
    for call_type, spk, c_idx, pcm, _ in calls:
        store = DPDPAuditStore(":memory:")
        ctx = GateContext(call_id=f"VAL-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
        # Collect unsmoothed (ema_alpha=1.0) observations so any ema_alpha can be swept in RAM.
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=pred,
            egemaps_extractor=ext,
            normaliser_priors=priors,
            ema_alpha=1.0,
        )
        obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
        store.close()
        traces.append((call_type, obs_seq))
    return traces


def _selection_key(row: dict, far_limit: float = 0.10) -> tuple[int, float, float, float]:
    """Rank configs enforcing val_far <= far_limit, maximizing recall then minimizing FAR/cost."""
    if row["val_far"] <= far_limit + 1e-9:
        return (0, -row["val_recall"], row["val_far"], row["expected_cost"])
    return (1, row["val_far"], -row["val_recall"], row["expected_cost"])


def _sweep_single_model(
    manifest: Path,
    models: Path,
    model_type: str,
    n_calls_per_class: int = 36,
    clips_per_call: int = 8,
    far_limit: float = 0.10,
) -> dict:
    raw_traces = _collect_val_traces(
        manifest,
        models,
        model_type=model_type,
        n_calls_per_class=n_calls_per_class,
        clips_per_call=clips_per_call,
    )

    ema_alphas = (0.45, 0.65)
    traces_by_alpha = {
        al: [(ct, _apply_ema(seq, al)) for ct, seq in raw_traces]
        for al in ema_alphas
    }

    w_miss, w_fa = 10.0, 1.0
    sweep_rows: list[dict] = []
    ctx = GateContext(call_id="SWEEP", borrower_token="SPK_SWEEP")

    for ema_alpha in ema_alphas:
        traces = traces_by_alpha[ema_alpha]
        for tau in (0.22, 0.26, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            for tau_hi in (0.65, 0.75, 0.85):
                for k, n in ((2, 4), (3, 5), (4, 6), (5, 7)):
                    for quad_min_p in (0.45, 0.55, 0.65, 1.0):
                        for quad_streak in (2, 3):
                            for max_ent in (0.90, 0.94):
                                for max_abs in (8, 12):
                                    cfg = GateConfig(
                                        tau_distress=tau,
                                        tau_hi=tau_hi,
                                        k_hits=k,
                                        n_window=n,
                                        quad_min_p_distress=quad_min_p,
                                        quad_streak_req=quad_streak,
                                        hi_streak_req=2,
                                        max_norm_entropy=max_ent,
                                        max_abstain_streak=max_abs,
                                    )
                                    tp, fp, pu_distress = 0, 0, 0
                                    for call_type, obs_seq in traces:
                                        g = SafetyGate(cfg=cfg)
                                        latched = False
                                        hit_pu = False
                                        for o in obs_seq:
                                            dec = g.decide(o, ctx)
                                            if "R-PERSISTENT-UNCERTAINTY" in dec.reason_codes:
                                                hit_pu = True
                                            if dec.account_locked_sqlite:
                                                latched = True
                                                break
                                        if call_type == "distress":
                                            if latched:
                                                tp += 1
                                            if hit_pu:
                                                pu_distress += 1
                                        elif latched:
                                            fp += 1
                                    rec = tp / float(n_calls_per_class)
                                    far = fp / float(n_calls_per_class)
                                    cost = w_miss * (1.0 - rec) + w_fa * far
                                    sweep_rows.append(
                                        {
                                            "model_type": model_type,
                                            "tau_distress": tau,
                                            "tau_hi": tau_hi,
                                            "k_hits": k,
                                            "n_window": n,
                                            "quad_min_p_distress": quad_min_p,
                                            "quad_streak_req": quad_streak,
                                            "hi_streak_req": 2,
                                            "max_norm_entropy": max_ent,
                                            "max_abstain_streak": max_abs,
                                            "ema_alpha": ema_alpha,
                                            "val_recall": round(rec, 4),
                                            "val_far": round(far, 4),
                                            "val_persistent_uncertainty_distress_calls": pu_distress,
                                            "expected_cost": round(cost, 4),
                                        }
                                    )

    ranked = sorted(sweep_rows, key=lambda r: _selection_key(r, far_limit=far_limit))
    best_cfg = ranked[0]
    return {
        "model_type": model_type,
        "n_val_calls_per_class": n_calls_per_class,
        "feasible_far_le_10pct": best_cfg["val_far"] <= far_limit + 1e-9,
        "val_sweep_top5": ranked[:5],
        "selected_val_operating_point": best_cfg,
    }


def run_operating_point_sweep(root: Path, model_type: str = "both") -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    models = root / "models"

    if model_type == "both":
        candidates = ("dual_branch", "tier0")
    elif model_type in ("dual_branch", "tier0"):
        candidates = (model_type,)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Expected 'dual_branch', 'tier0', or 'both'.")

    per_model = {
        m: _sweep_single_model(manifest, models, model_type=m, n_calls_per_class=36, clips_per_call=8, far_limit=0.10)
        for m in candidates
    }
    winning_model = min(candidates, key=lambda m: _selection_key(per_model[m]["selected_val_operating_point"], 0.10))
    winner = per_model[winning_model]
    best_cfg = winner["selected_val_operating_point"]

    test_res = simulate_calls_and_eval(
        manifest,
        models,
        root / "eval" / "call_sim_results.json",
        split="test",
        n_calls_per_class=24,
        clips_per_call=8,
        tau_distress=float(best_cfg["tau_distress"]),
        tau_hi=float(best_cfg["tau_hi"]),
        k_hits=int(best_cfg["k_hits"]),
        n_window=int(best_cfg["n_window"]),
        model_type=str(best_cfg["model_type"]),
        quad_min_p_distress=float(best_cfg["quad_min_p_distress"]),
        quad_streak_req=int(best_cfg["quad_streak_req"]),
        hi_streak_req=int(best_cfg["hi_streak_req"]),
        max_norm_entropy=float(best_cfg["max_norm_entropy"]),
        max_abstain_streak=int(best_cfg["max_abstain_streak"]),
        ema_alpha=float(best_cfg["ema_alpha"]),
    )

    out = {
        "winning_model_type": winning_model,
        "val_sweep_top5": winner["val_sweep_top5"],
        "selected_val_operating_point": best_cfg,
        "held_out_test_result": test_res,
        "per_model_val_summary": {
            m: {
                "feasible_far_le_10pct": r["feasible_far_le_10pct"],
                "selected_val_operating_point": r["selected_val_operating_point"],
                "val_sweep_top5": r["val_sweep_top5"],
            }
            for m, r in per_model.items()
        },
    }
    (root / "eval" / "operating_point_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep SafetyGate operating point on validation split.")
    parser.add_argument("--model", choices=("tier0", "dual_branch", "both"), default="both")
    args = parser.parse_args()
    run_operating_point_sweep(Path(__file__).resolve().parents[1], model_type=args.model)
