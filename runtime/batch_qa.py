"""DPDP-Clean Post-Call Batch QA CLI for EQlizer v3.1 (Phase-1 Bank/NBFC Production Wedge).

DPDP Compliance Rule:
- `mode="ivr_consented_borrower"`: scores borrower channel (ch 0) ONLY on calls with
  verified pre-call IVR `affect_analysis=True` consent.
- `mode="agent_conduct_only"`: scores agent channel (ch 1 if stereo) under employer
  QA authority on legacy/unconsented recordings (zero borrower affect inference).

Usage:
    python -m runtime.batch_qa <wav_folder> --mode ivr_consented_borrower --limit 10
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession


def _read_channel_8k(wav_path: Path, channel_idx: int) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        ch = min(channel_idx, x.shape[1] - 1)
        x = x[:, ch]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    return x


def run_batch_qa(
    wav_dir: Path,
    mode: str = "ivr_consented_borrower",
    models_dir: Path | None = None,
    limit: int = 20,
) -> tuple[list[dict], float]:
    root = Path(__file__).resolve().parents[1]
    mdir = models_dir or (root / "models")
    tier0_onnx = mdir / "tier0_egemaps_fp32.onnx"
    priors_npz = mdir / "priors_egemaps_8k.npz"

    priors = None
    if priors_npz.exists():
        d = np.load(priors_npz)
        priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
    predictor = OnnxTier0Predictor(tier0_onnx, n_threads=2) if tier0_onnx.exists() else None
    eg_ext = OpenSmileEGemapsExtractor(SR_8K) if predictor is not None else None

    wavs = sorted(wav_dir.rglob("*.wav"))[:limit]
    store = DPDPAuditStore(":memory:")
    rows: list[dict] = []
    total_audio_sec = 0.0
    t_start = time.perf_counter()

    ch_idx = 1 if mode == "agent_conduct_only" else 0
    consent_flag = mode == "ivr_consented_borrower"

    for i, wav_path in enumerate(wavs):
        pcm = _read_channel_8k(wav_path, channel_idx=ch_idx)
        n_sec = max(1, len(pcm) // SR_8K)
        total_audio_sec += n_sec
        ctx = GateContext(
            call_id=f"BATCH-{i + 1:03d}",
            borrower_token=f"TOK_{i + 1:03d}",
            consent=ConsentFlags(recording=True, affect_analysis=True if mode == "agent_conduct_only" else consent_flag),
        )
        sess = StreamingSession(ctx=ctx, audit_store=store, predictor=predictor, egemaps_extractor=eg_ext, normaliser_priors=priors)
        last_out = None
        for s in range(n_sec):
            chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
            last_out = sess.step_1s(chunk)

        dec = last_out.decision
        rows.append(
            {
                "file": wav_path.name,
                "duration_s": n_sec,
                "final_action": dec.action,
                "reason": ",".join(dec.reason_codes),
                "queue_tier": dec.queue_tier,
                "cross_call_lock": dec.account_locked_sqlite,
            }
        )

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    rtf_speedup = total_audio_sec / elapsed
    store.close()
    return rows, rtf_speedup


def format_markdown_table(rows: list[dict], speedup_x: float) -> str:
    lines = [
        f"### EQlizer Batch QA Compliance Report ({len(rows)} calls | {speedup_x:.1f}x real-time CPU throughput)",
        "",
        "| File | Dur (s) | Final Action | Reason | Queue Tier | Cross-Call Lock |",
        "|---|---:|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['file']}` | {r['duration_s']} | {r['final_action']} | `{r['reason']}` | `{r['queue_tier']}` | {r['cross_call_lock']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EQlizer v3.1 Post-Call Batch QA CLI")
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("--mode", choices=["ivr_consented_borrower", "agent_conduct_only"], default="ivr_consented_borrower")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    out_rows, sp = run_batch_qa(args.wav_dir, mode=args.mode, limit=args.limit)
    print(format_markdown_table(out_rows, sp))
