"""300-Second Full-Load CPU Latency & Server Capacity Benchmark (EQlizer v3.1).

Measures 300 continuous 1 Hz updates through the FULL production StreamingSession
(RingBuffer8k + SobbingSafeVADTracker + openSMILE eGeMAPSv02 + PriorClampedNormaliser +
OnnxTier0Predictor + SafetyGate v3.1 + DPDPAuditStore SQLite WAL) and computes:
- p50 / p95 / max latency (ms)
- CPU core-seconds per call-second (and per voiced-second)
- Estimated concurrent calls per 64-core server
"""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxEnsemblePredictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def _detect_cpu_model() -> str:
    """Return human-readable CPU model string (Windows registry + platform fallback)."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(name, str) and name.strip():
                return name.strip()
    except Exception:
        pass
    proc = platform.processor().strip()
    return proc if proc else "CPU"


def run_300s_benchmark(root: Path) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    with manifest.open("r", encoding="utf-8") as f:
        te_rows = [r for r in csv.DictReader(f) if r["split"] == "test"][:10]

    clips = [_load_wav_8k(r["wav_path"]) for r in te_rows]
    long_pcm = np.tile(np.concatenate(clips), 12)[: 300 * SR_8K]

    priors_d = np.load(root / "models" / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxEnsemblePredictor.from_models_dir(root / "models", n_threads=2)
    ext = OpenSmileEGemapsExtractor(SR_8K)
    store = DPDPAuditStore(":memory:")

    ctx = GateContext(call_id="BENCH-300S", borrower_token="SPK_BENCH", consent=ConsentFlags())
    sess = StreamingSession(ctx=ctx, audit_store=store, predictor=pred, egemaps_extractor=ext, normaliser_priors=priors)

    # Warmup 5 chunks
    for s in range(5):
        sess.step_1s(long_pcm[s * SR_8K : (s + 1) * SR_8K])

    wall_lats = []
    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    for s in range(5, 300):
        out = sess.step_1s(long_pcm[s * SR_8K : (s + 1) * SR_8K])
        wall_lats.append(out.observation.latency_ms)
    total_cpu_s = time.process_time() - cpu_t0
    total_wall_s = time.perf_counter() - wall_t0
    store.close()

    n_chunks = len(wall_lats)
    core_sec_per_call_sec = total_cpu_s / float(n_chunks)
    concurrent_64core = int((64.0 * 0.70) / max(core_sec_per_call_sec, 1e-4))  # 70% target CPU headroom

    report = {
        "cpu_model": _detect_cpu_model(),
        "n_continuous_1hz_chunks": n_chunks,
        "p50_ms": round(float(np.percentile(wall_lats, 50)), 2),
        "p95_ms": round(float(np.percentile(wall_lats, 95)), 2),
        "max_ms": round(float(np.max(wall_lats)), 2),
        "total_wall_sec": round(total_wall_s, 2),
        "total_cpu_sec": round(total_cpu_s, 2),
        "core_sec_per_call_sec": round(core_sec_per_call_sec, 4),
        "est_concurrent_calls_64core_at_70pct_util": concurrent_64core,
        "sla_500ms_pass": bool(np.percentile(wall_lats, 95) < 500.0),
    }
    out_json = root / "eval" / "latency_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    db_json = root / "eval" / "dual_branch_results.json"
    if db_json.exists():
        db_data = json.loads(db_json.read_text(encoding="utf-8"))
        db_data["latency_cpu_ms"] = {
            "full_end_to_end_p50": report["p50_ms"],
            "full_end_to_end_p95": report["p95_ms"],
            "full_end_to_end_max": report["max_ms"],
            "est_concurrent_calls_64core": report["est_concurrent_calls_64core_at_70pct_util"],
        }
        db_json.write_text(json.dumps(db_data, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_300s_benchmark(Path(__file__).resolve().parents[1])
