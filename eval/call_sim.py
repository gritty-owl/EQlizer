"""Same-Speaker Crossfaded Call Simulator for Call-Level Distress Recall & FAR (constraints.md §5 #5).

Concatenates held-out clips from the SAME speaker with 150 ms raised-cosine crossfades
so there are no digital step discontinuities, then streams 1 Hz through the real
StreamingSession + SafetyGate v3.1 to measure:
- Call-level distress recall
- Call-level false-handoff rate (FAR) on non-distress calls
- Median time-to-latch (seconds from distress segment onset)
- Per-window uncertainty abstention rate
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import GateContext
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def load_predictor(models_dir: Path, model_type: str = "dual_branch", n_threads: int = 2):
    """Instantiate an ONNX predictor ('dual_branch' or 'tier0') from models_dir."""
    if model_type == "dual_branch":
        return OnnxDualBranchPredictor(models_dir / "dual_branch_fp32.onnx", n_threads=n_threads)
    if model_type == "tier0":
        return OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=n_threads)
    raise ValueError(f"Unsupported model_type: {model_type!r}. Expected 'dual_branch' or 'tier0'.")


def crossfade_concat(clips: list[np.ndarray], fade_ms: float = 150.0, sr: int = SR_8K) -> np.ndarray:
    """Concatenate clips with raised-cosine crossfades to eliminate splice discontinuities."""
    if not clips:
        return np.zeros(sr, dtype=np.float32)
    fade_n = int(sr * fade_ms / 1000.0)
    out = clips[0].astype(np.float32).copy()
    for nxt in clips[1:]:
        nxt_f = nxt.astype(np.float32)
        f = min(fade_n, len(out) // 2, len(nxt_f) // 2)
        if f > 0:
            t = np.linspace(0.0, np.pi, f, dtype=np.float32)
            w_out = 0.5 * (1.0 + np.cos(t))
            w_in = 1.0 - w_out
            out[-f:] = out[-f:] * w_out + nxt_f[:f] * w_in
            out = np.concatenate([out, nxt_f[f:]])
        else:
            out = np.concatenate([out, nxt_f])
    return out


def build_simulated_calls(
    manifest_csv: Path,
    split: str = "test",
    n_calls_per_class: int = 24,
    clips_per_call: int = 8,
    seed: int = 2026,
) -> list[tuple[str, str, int, np.ndarray, float | None]]:
    """Build deterministic same-speaker crossfaded calls for a given split."""
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        bucket = "distress" if r["state_label"] == "distressed" else "non_distress"
        by_spk[r["speaker_id"]][bucket].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    if not speakers:
        raise ValueError(f"No speakers with both distress and non_distress clips in split={split!r}")

    rng = np.random.default_rng(seed)
    calls: list[tuple[str, str, int, np.ndarray, float | None]] = []
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]

            chosen_clips: list[np.ndarray] = []
            distress_onset_sec: float | None = None
            cur_sec = 0.0

            for k in range(clips_per_call):
                use_distress = (call_type == "distress") and (k >= clips_per_call // 2)
                pool = d_pool if use_distress else nd_pool
                row = pool[int(rng.integers(0, len(pool)))]
                if use_distress and distress_onset_sec is None:
                    distress_onset_sec = cur_sec
                wav = _degrade_8k(_load_wav_8k(row["wav_path"]), "test", rng)
                chosen_clips.append(wav)
                cur_sec += len(wav) / float(SR_8K)

            call_pcm = crossfade_concat(chosen_clips, fade_ms=150.0, sr=SR_8K)
            calls.append((call_type, spk, c_idx, call_pcm, distress_onset_sec))
    return calls


def simulate_calls_and_eval(
    manifest_csv: Path,
    models_dir: Path,
    out_json: Path,
    split: str = "test",
    n_calls_per_class: int = 24,
    clips_per_call: int = 8,
    tau_distress: float = 0.45,
    tau_hi: float = 0.75,
    k_hits: int = 3,
    n_window: int = 5,
    model_type: str = "dual_branch",
    quad_min_p_distress: float = 0.30,
    quad_streak_req: int = 2,
    hi_streak_req: int = 2,
    max_norm_entropy: float = 0.88,
    max_abstain_streak: int = 8,
    ema_alpha: float = 0.45,
    seed: int = 2026,
) -> dict:
    """Stream synthetic crossfaded calls through StreamingSession + SafetyGate and log metrics."""
    calls = build_simulated_calls(
        manifest_csv=manifest_csv,
        split=split,
        n_calls_per_class=n_calls_per_class,
        clips_per_call=clips_per_call,
        seed=seed,
    )
    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = load_predictor(models_dir, model_type=model_type, n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    tp_calls, fp_calls = 0, 0
    time_to_latch_list: list[float] = []
    total_voiced_windows = 0
    abstain_windows = 0
    persistent_uncertainty_by_class = {"non_distress": 0, "distress": 0}

    cfg = GateConfig(
        tau_distress=tau_distress,
        tau_hi=tau_hi,
        k_hits=k_hits,
        n_window=n_window,
        quad_min_p_distress=quad_min_p_distress,
        quad_streak_req=quad_streak_req,
        hi_streak_req=hi_streak_req,
        max_norm_entropy=max_norm_entropy,
        max_abstain_streak=max_abstain_streak,
    )

    for call_type, spk, c_idx, call_pcm, distress_onset_sec in calls:
        store = DPDPAuditStore(":memory:")
        ctx = GateContext(call_id=f"SIM-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=pred,
            egemaps_extractor=ext,
            normaliser_priors=priors,
            gate_cfg=cfg,
            ema_alpha=ema_alpha,
        )

        latched_distress_at: float | None = None
        hit_persistent_uncertainty = False
        n_secs = len(call_pcm) // SR_8K
        for s in range(n_secs):
            out = sess.step_1s(call_pcm[s * SR_8K : (s + 1) * SR_8K])
            if out.observation.voiced_ratio >= 0.15:
                total_voiced_windows += 1
                if "R-UNCERTAIN-AUDIO" in out.decision.reason_codes:
                    abstain_windows += 1
            if "R-PERSISTENT-UNCERTAINTY" in out.decision.reason_codes:
                hit_persistent_uncertainty = True
            if out.decision.account_locked_sqlite and latched_distress_at is None:
                latched_distress_at = out.observation.t_sec

        store.close()
        if hit_persistent_uncertainty:
            persistent_uncertainty_by_class[call_type] += 1
        if call_type == "distress" and latched_distress_at is not None:
            tp_calls += 1
            if distress_onset_sec is not None:
                time_to_latch_list.append(max(0.0, latched_distress_at - distress_onset_sec))
        elif call_type == "non_distress" and latched_distress_at is not None:
            fp_calls += 1

    recall = tp_calls / max(n_calls_per_class, 1)
    far = fp_calls / max(n_calls_per_class, 1)
    abstain_rate = abstain_windows / max(total_voiced_windows, 1)
    persistent_total = (
        persistent_uncertainty_by_class["distress"]
        + persistent_uncertainty_by_class["non_distress"]
    )

    res = {
        "model_type": model_type,
        "split": split,
        "tau_distress": tau_distress,
        "gate_config": {
            "tau_distress": tau_distress,
            "tau_hi": tau_hi,
            "k_hits": k_hits,
            "n_window": n_window,
            "quad_min_p_distress": quad_min_p_distress,
            "quad_streak_req": quad_streak_req,
            "hi_streak_req": hi_streak_req,
            "max_norm_entropy": max_norm_entropy,
            "max_abstain_streak": max_abstain_streak,
            "ema_alpha": ema_alpha,
        },
        "n_distress_calls": n_calls_per_class,
        "n_non_distress_calls": n_calls_per_class,
        "call_level_distress_recall": round(recall, 4),
        "call_level_false_handoff_rate": round(far, 4),
        "median_time_to_latch_sec": round(float(np.median(time_to_latch_list)), 2) if time_to_latch_list else None,
        "uncertainty_abstention_rate": round(abstain_rate, 4),
        "persistent_uncertainty_calls": persistent_total,
        "persistent_uncertainty_calls_by_class": persistent_uncertainty_by_class,
        "note": "Synthetic crossfaded RAVDESS/CREMA-D calls; uncut multi-turn Indian call FAR reported separately.",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate same-speaker crossfaded calls and evaluate SafetyGate.")
    parser.add_argument("--model", choices=("dual_branch", "tier0"), default="dual_branch")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n-calls", type=int, default=24)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    simulate_calls_and_eval(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "call_sim_results.json",
        split=args.split,
        n_calls_per_class=args.n_calls,
        model_type=args.model,
    )
