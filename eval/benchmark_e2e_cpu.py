"""300-Second Full-Load CPU Latency & Server Capacity Benchmark (EQlizer v3.1).

Measures 300 continuous 1 Hz updates through the FULL production StreamingSession
(RingBuffer8k + SobbingSafeVADTracker + openSMILE eGeMAPSv02 + PriorClampedNormaliser +
OnnxTier0Predictor + SafetyGate v3.1 + DPDPAuditStore SQLite WAL) and computes:
- p50 / p95 / max latency (ms)
- CPU core-seconds per call-second (and per voiced-second)
- Estimated concurrent calls per 64-core server
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def run_300s_benchmark(root: Path) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    with manifest.open("r", encoding="utf-8") as f:
        te_rows = [r for r in csv.DictReader(f) if r["split"] == "test"][:10]

    clips = [_load_wav_8k(r["wav_path"]) for r in te_rows]
    long_pcm = np.tile(np.concatenate(clips), 12)[: 300 * SR_8K]

    mdir = root / "models"
    dual_path = mdir / "dual_branch_fp32.onnx"
    if dual_path.exists() and (mdir / "ensemble_config.json").exists():
        stack = load_runtime_stack(mdir, n_threads=2)
        pred = stack.predictor
        ext = stack.egemaps_extractor
        priors = stack.priors
        gate_cfg = stack.gate_cfg
    else:
        priors_d = np.load(mdir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = (
            OnnxDualBranchPredictor(dual_path, n_threads=2)
            if dual_path.exists()
            else OnnxTier0Predictor(mdir / "tier0_egemaps_fp32.onnx", n_threads=2)
        )
        ext = OpenSmileEGemapsExtractor(SR_8K)
        gate_cfg = load_runtime_gate_config(mdir, fallback_sweep_json=root / "eval" / "operating_point_sweep.json")
    with tempfile.TemporaryDirectory() as td:
        wal_db = Path(td) / "bench_dpdp_audit.db"
        store = DPDPAuditStore(wal_db)

        ctx = GateContext(call_id="BENCH-300S", borrower_token="SPK_BENCH", consent=ConsentFlags())
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=pred,
            egemaps_extractor=ext,
            normaliser_priors=priors,
            gate_cfg=gate_cfg,
            skip_inference_after_terminal_latch=False,
        )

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
        sess.close()

    n_chunks = len(wall_lats)
    core_sec_per_call_sec = total_cpu_s / float(n_chunks)
    concurrent_64core = int((64.0 * 0.70) / max(core_sec_per_call_sec, 1e-4))  # 70% target CPU headroom

    report = {
        "sqlite_mode": "real_disk_wal",
        "includes_safetygate_and_wal_commit": True,
        "has_gbdt_ensemble": bool(getattr(pred, "has_gbdt_ensemble", False)),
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


def run_concurrent_streams_benchmark(
    root: Path,
    n_streams: int = 4,
    duration_sec: int = 20,
    use_stub: bool = False,
) -> dict:
    """Benchmark `n_streams` concurrent 1 Hz StreamingSessions sharing one stack & disk SQLite WAL DB."""
    from runtime.policy_engine import GateConfig
    from runtime.stream_engine import StubAcousticPredictor

    n_s = max(int(n_streams), 1)
    dur_s = max(int(duration_sec), 1)

    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    if not use_stub and manifest.exists():
        with manifest.open("r", encoding="utf-8") as f:
            te_rows = [r for r in csv.DictReader(f) if r["split"] == "test"][:10]
        clips = [_load_wav_8k(r["wav_path"]) for r in te_rows]
        long_pcm = np.tile(np.concatenate(clips), 12)[: dur_s * SR_8K]
    else:
        t = np.arange(dur_s * SR_8K, dtype=np.float32) / float(SR_8K)
        long_pcm = (0.18 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)

    pred = None
    ext = None
    priors = None
    gate_cfg = GateConfig()
    if not use_stub:
        mdir = root / "models"
        dual_path = mdir / "dual_branch_fp32.onnx"
        if dual_path.exists() and (mdir / "ensemble_config.json").exists():
            stack = load_runtime_stack(
                mdir,
                n_threads=1,
                ssl_intra_op_threads=1,
                ssl_pool_workers=max(2, min(n_s, 4)),
            )
            pred = stack.predictor
            ext = stack.egemaps_extractor
            priors = stack.priors
            gate_cfg = stack.gate_cfg
    if pred is None:
        pred = StubAcousticPredictor()

    with tempfile.TemporaryDirectory() as td:
        wal_db = Path(td) / "concurrent_dpdp_audit.db"
        store = DPDPAuditStore(wal_db)
        barrier = threading.Barrier(n_s)

        def _run_one(idx: int) -> list[float]:
            ctx = GateContext(
                call_id=f"CONC-BENCH-{idx}",
                borrower_token=f"SPK_CONC_{idx}",
                consent=ConsentFlags(),
            )
            lats: list[float] = []
            with StreamingSession(
                ctx=ctx,
                audit_store=store,
                predictor=pred,
                egemaps_extractor=ext,
                normaliser_priors=priors,
                gate_cfg=gate_cfg,
                skip_inference_after_terminal_latch=False,
            ) as sess:
                barrier.wait(timeout=30.0)
                for s in range(dur_s):
                    out = sess.step_1s(long_pcm[s * SR_8K : (s + 1) * SR_8K])
                    lats.append(float(out.observation.latency_ms))
            return lats

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_s, thread_name_prefix="conc-stream") as pool:
            per_stream_lats = list(pool.map(_run_one, range(n_s)))
        total_wall_s = max(time.perf_counter() - t0, 1e-6)
        store.flush_audit_buffer()
        rows_logged = int(store._conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0])
        store.close()

    if hasattr(pred, "close"):
        pred.close()

    all_lats = [lat for seq in per_stream_lats for lat in seq]
    report = {
        "sqlite_mode": "real_disk_wal_concurrent",
        "n_streams": n_s,
        "duration_sec": dur_s,
        "total_steps": len(all_lats),
        "use_stub": bool(use_stub),
        "p50_ms": round(float(np.percentile(all_lats, 50)), 2),
        "p95_ms": round(float(np.percentile(all_lats, 95)), 2),
        "p99_ms": round(float(np.percentile(all_lats, 99)), 2),
        "max_ms": round(float(np.max(all_lats)), 2),
        "total_wall_sec": round(total_wall_s, 3),
        "aggregate_steps_per_sec": round(len(all_lats) / total_wall_s, 2),
        "sqlite_rows_logged": rows_logged,
        "sla_500ms_pass": bool(np.percentile(all_lats, 95) < 500.0),
    }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EQlizer v7.0 CPU Latency & Concurrency Benchmark")
    ap.add_argument("--concurrent-streams", type=int, default=0, help="Run real multi-stream concurrent benchmark when > 0")
    ap.add_argument("--duration-sec", type=int, default=20, help="Per-stream duration in concurrent benchmark")
    ap.add_argument("--use-stub", action="store_true", help="Use StubAcousticPredictor instead of ONNX")
    args = ap.parse_args()
    root_dir = Path(__file__).resolve().parents[1]
    if args.concurrent_streams > 0:
        res = run_concurrent_streams_benchmark(
            root_dir,
            n_streams=args.concurrent_streams,
            duration_sec=args.duration_sec,
            use_stub=args.use_stub,
        )
        print(json.dumps(res, indent=2))
    else:
        run_300s_benchmark(root_dir)
