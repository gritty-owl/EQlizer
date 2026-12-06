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
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def _collect_val_traces(manifest_csv: Path, models_dir: Path, n_calls_per_class: int = 12, clips_per_call: int = 8):
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        by_spk[r["speaker_id"]]["distress" if r["state_label"] == "distressed" else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(101)

    traces: list[tuple[str, list[WindowObservation]]] = []
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]
            clips = []
            for k in range(clips_per_call):
                use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                clips.append(_degrade_8k(_load_wav_8k(row["wav_path"]), "test", rng))

            pcm = crossfade_concat(clips, fade_ms=150.0, sr=SR_8K)
            store = DPDPAuditStore(":memory:")
            ctx = GateContext(call_id=f"VAL-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
            sess = StreamingSession(ctx=ctx, audit_store=store, predictor=pred, egemaps_extractor=ext, normaliser_priors=priors)
            obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
            store.close()
            traces.append((call_type, obs_seq))
    return traces


def run_operating_point_sweep(root: Path) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    models = root / "models"
    traces = _collect_val_traces(manifest, models, n_calls_per_class=12, clips_per_call=8)

    candidates = [
        (tau, tau_hi, k, n)
        for tau in (0.35, 0.40, 0.45, 0.50, 0.55)
        for tau_hi in (0.75, 0.85)
        for (k, n) in ((3, 5), (4, 6), (5, 7))
    ]
    w_miss, w_fa = 10.0, 1.0
    sweep_rows = []
    best_cfg, best_cost = None, 1e9

    for tau, tau_hi, k, n in candidates:
        tp, fp = 0, 0
        for call_type, obs_seq in traces:
            g = SafetyGate(cfg=GateConfig(tau_distress=tau, tau_hi=tau_hi, k_hits=k, n_window=n))
            ctx = GateContext(call_id="SWEEP", borrower_token="SPK_SWEEP")
            latched = any(g.decide(o, ctx).account_locked_sqlite for o in obs_seq)
            if call_type == "distress" and latched:
                tp += 1
            elif call_type == "non_distress" and latched:
                fp += 1
        rec = tp / 12.0
        far = fp / 12.0
        cost = w_miss * (1.0 - rec) + w_fa * far
        entry = {"tau": tau, "tau_hi": tau_hi, "k": k, "n": n, "val_recall": round(rec, 4), "val_far": round(far, 4), "expected_cost": round(cost, 4)}
        sweep_rows.append(entry)
        if cost < best_cost or (abs(cost - best_cost) < 1e-6 and far < (best_cfg or {}).get("val_far", 1.0)):
            best_cost = cost
            best_cfg = entry

    assert best_cfg is not None
    test_res = simulate_calls_and_eval(
        manifest,
        models,
        root / "eval" / "call_sim_results.json",
        split="test",
        n_calls_per_class=16,
        clips_per_call=8,
        tau_distress=float(best_cfg["tau"]),
        tau_hi=float(best_cfg["tau_hi"]),
        k_hits=int(best_cfg["k"]),
        n_window=int(best_cfg["n"]),
    )

    out = {"val_sweep_top5": sorted(sweep_rows, key=lambda r: (r["expected_cost"], r["val_far"]))[:5], "selected_val_operating_point": best_cfg, "held_out_test_result": test_res}
    (root / "eval" / "operating_point_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_operating_point_sweep(Path(__file__).resolve().parents[1])
