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


def simulate_calls_and_eval(
    manifest_csv: Path,
    models_dir: Path,
    out_json: Path,
    split: str = "test",
    n_calls_per_class: int = 30,
    clips_per_call: int = 8,
    tau_distress: float = 0.55,
    tau_hi: float = 0.85,
    k_hits: int = 3,
    n_window: int = 5,
    quad_min_p_distress: float | None = None,
) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        bucket = "distress" if r["state_label"] == "distressed" else "non_distress"
        by_spk[r["speaker_id"]][bucket].append(r)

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
    rng = np.random.default_rng(2026)

    tp_calls, fp_calls, premature_fp_calls, non_distress_lock_calls = 0, 0, 0, 0
    time_to_latch_list: list[float] = []
    total_voiced_windows = 0
    abstain_windows = 0
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)

    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            nd_pool = by_spk[spk]["non_distress"]
            d_pool = by_spk[spk]["distress"]

            chosen_clips: list[np.ndarray] = []
            distress_onset_sec: float | None = None
            cur_samples = 0

            for k in range(clips_per_call):
                use_distress = (call_type == "distress") and (k >= clips_per_call // 2)
                row = d_pool[int(rng.integers(0, len(d_pool)))] if use_distress else nd_pool[int(rng.integers(0, len(nd_pool)))]
                wav = _degrade_8k(_load_wav_8k(row["wav_path"]), "test", rng)
                if k == 0:
                    onset_samples = 0
                    cur_samples = len(wav)
                else:
                    overlap = min(fade_n, cur_samples // 2, len(wav) // 2)
                    onset_samples = cur_samples - overlap
                    cur_samples = cur_samples + len(wav) - overlap
                if use_distress and distress_onset_sec is None:
                    distress_onset_sec = onset_samples / float(SR_8K)
                chosen_clips.append(wav)

            call_pcm = crossfade_concat(chosen_clips, fade_ms=fade_ms, sr=SR_8K)
            store = DPDPAuditStore(":memory:")
            ctx = GateContext(call_id=f"SIM-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
            q_min = quad_min_p_distress if quad_min_p_distress is not None else max(tau_distress, 0.30)
            cfg = GateConfig(
                tau_distress=tau_distress,
                tau_hi=tau_hi,
                k_hits=k_hits,
                n_window=n_window,
                quad_min_p_distress=q_min,
            )
            sess = StreamingSession(
                ctx=ctx, audit_store=store, predictor=pred, egemaps_extractor=ext, normaliser_priors=priors, gate_cfg=cfg, apply_dsp=False
            )

            latched_distress_at: float | None = None
            latched_other_at: float | None = None
            n_secs = len(call_pcm) // SR_8K
            for s in range(n_secs):
                out = sess.step_1s(call_pcm[s * SR_8K : (s + 1) * SR_8K])
                if out.observation.voiced_ratio >= 0.15:
                    total_voiced_windows += 1
                    if "R-UNCERTAIN-AUDIO" in out.decision.reason_codes:
                        abstain_windows += 1
                if out.decision.account_locked_sqlite and latched_distress_at is None and latched_other_at is None:
                    if "R-DISTRESS" in out.decision.reason_codes:
                        latched_distress_at = out.observation.t_sec
                    else:
                        latched_other_at = out.observation.t_sec

            store.close()
            if latched_other_at is not None:
                non_distress_lock_calls += 1
                if call_type == "non_distress":
                    fp_calls += 1
            elif call_type == "distress" and latched_distress_at is not None:
                # A latch at t_sec <= distress_onset_sec fired BEFORE any distress audio entered the buffer!
                if distress_onset_sec is not None and latched_distress_at <= distress_onset_sec:
                    premature_fp_calls += 1
                else:
                    tp_calls += 1
                    if distress_onset_sec is not None:
                        time_to_latch_list.append(latched_distress_at - distress_onset_sec)
            elif call_type == "non_distress" and latched_distress_at is not None:
                fp_calls += 1

    recall = tp_calls / max(n_calls_per_class, 1)
    far = fp_calls / max(n_calls_per_class, 1)
    premature_rate = premature_fp_calls / max(n_calls_per_class, 1)
    abstain_rate = abstain_windows / max(total_voiced_windows, 1)

    res = {
        "split": split,
        "tau_distress": tau_distress,
        "tau_hi": tau_hi,
        "k_hits": k_hits,
        "n_window": n_window,
        "quad_min_p_distress": quad_min_p_distress if quad_min_p_distress is not None else max(tau_distress, 0.30),
        "n_distress_calls": n_calls_per_class,
        "n_non_distress_calls": n_calls_per_class,
        "call_level_distress_recall": round(recall, 4),
        "call_level_false_handoff_rate": round(far, 4),
        "premature_pre_onset_latch_rate": round(premature_rate, 4),
        "non_distress_reason_locks": non_distress_lock_calls,
        "median_time_to_latch_sec": round(float(np.median(time_to_latch_list)), 2) if time_to_latch_list else None,
        "uncertainty_abstention_rate": round(abstain_rate, 4),
        "note": "Sample-accurate crossfaded onset tracking; premature pre-onset latches excluded from TPs.",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    simulate_calls_and_eval(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "call_sim_results.json",
    )
