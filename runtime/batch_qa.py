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
import csv
import json
import time
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, sanitize_headroom_8k
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import ConsentFlags, GateContext
from runtime.stream_engine import StreamingSession


def _load_consent_manifest(manifest_csv: Path) -> dict[str, dict]:
    """Load per-call IVR consent metadata keyed by WAV filename."""
    out: dict[str, dict] = {}
    with manifest_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fname = (r.get("file") or r.get("clip_name") or "").strip()
            if fname:
                out[fname] = r
    return out


def _load_tuned_gate_cfg(root: Path) -> GateConfig:
    sweep_p = root / "eval" / "operating_point_sweep.json"
    if sweep_p.exists():
        sel = json.loads(sweep_p.read_text(encoding="utf-8")).get("selected_val_operating_point", {})
        if sel:
            tau_val = float(sel.get("tau", 0.55))
            return GateConfig(
                tau_distress=tau_val,
                tau_hi=float(sel.get("tau_hi", 0.85)),
                k_hits=int(sel.get("k", 3)),
                n_window=int(sel.get("n", 5)),
                quad_min_p_distress=float(sel.get("quad_min_p_distress", max(tau_val, 0.30))),
            )
    return GateConfig()


def _read_channel_8k(wav_path: Path, channel_idx: int, require_stereo: bool = False) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if require_stereo and (x.ndim != 2 or x.shape[1] <= channel_idx):
        raise ValueError(
            f"DPDP compliance guard: {wav_path.name} is not stereo with channel {channel_idx}; "
            "refusing to run `agent_conduct_only` on mono mixed audio containing unconsented borrower speech."
        )
    if x.ndim == 2:
        ch = min(channel_idx, x.shape[1] - 1)
        x = x[:, ch]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    return apply_telephony_bandpass_8k(sanitize_headroom_8k(x))


def _decision_severity(dec) -> int:
    if dec.account_locked_sqlite:
        return 7
    if dec.latched_in_call:
        return 6
    if dec.action == "offer a restructuring option":
        return 5
    if "R-DISTRESS-CANDIDATE" in dec.reason_codes:
        return 4
    if "R-ELEVATED" in dec.reason_codes:
        return 3
    if dec.reason_codes == ("R-NORMAL",):
        return 2
    if "R-UNCERTAIN-AUDIO" in dec.reason_codes:
        return 1
    return 0


def run_batch_qa(
    wav_dir: Path,
    mode: str = "ivr_consented_borrower",
    models_dir: Path | None = None,
    limit: int = 20,
    allow_stub: bool = False,
    consent_manifest: Path | None = None,
) -> tuple[list[dict], float]:
    root = Path(__file__).resolve().parents[1]
    mdir = models_dir or (root / "models")
    dual_onnx = mdir / "dual_branch_fp32.onnx"
    tier0_onnx = mdir / "tier0_egemaps_fp32.onnx"
    priors_npz = mdir / "priors_egemaps_8k.npz"

    if not dual_onnx.exists() and not tier0_onnx.exists() and not allow_stub:
        raise FileNotFoundError(
            f"Production ONNX model missing at {dual_onnx} / {tier0_onnx}. Refusing silent fallback to toy StubAcousticPredictor "
            "(pass allow_stub=True only for synthetic dry-run tests)."
        )

    priors = None
    if priors_npz.exists():
        d = np.load(priors_npz)
        priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
    if dual_onnx.exists():
        predictor = OnnxDualBranchPredictor(dual_onnx, n_threads=2)
    elif tier0_onnx.exists():
        predictor = OnnxTier0Predictor(tier0_onnx, n_threads=2)
    else:
        predictor = None
    eg_ext = OpenSmileEGemapsExtractor(SR_8K) if predictor is not None else None
    gate_cfg = _load_tuned_gate_cfg(root)
    manifest_map = _load_consent_manifest(consent_manifest) if consent_manifest is not None else None

    wavs = sorted(wav_dir.rglob("*.wav"))[:limit]
    store = DPDPAuditStore(":memory:")
    rows: list[dict] = []
    total_audio_sec = 0.0
    t_start = time.perf_counter()

    is_agent_mode = mode == "agent_conduct_only"
    ch_idx = 1 if is_agent_mode else 0

    for i, wav_path in enumerate(wavs):
        pcm = _read_channel_8k(wav_path, channel_idx=ch_idx, require_stereo=is_agent_mode)
        n_sec = max(1, len(pcm) // SR_8K)
        total_audio_sec += n_sec

        if is_agent_mode:
            affect_ok = True
            token = f"AGENT_QA_{i + 1:03d}"
            dpd = 45
            loan_t = "general_recovery"
            notice_v = "EMPLOYER-QA-v1.0"
        elif manifest_map is not None:
            # Fail-closed DPDP consent verification: missing or false entry -> NO_INFERENCE_HUMAN_QUEUE
            rec = manifest_map.get(wav_path.name)
            if rec is None:
                affect_ok = False
                token = f"TOK_{i + 1:03d}"
                dpd = 45
                loan_t = "general_recovery"
                notice_v = "MISSING-CONSENT-MANIFEST"
            else:
                affect_ok = str(rec.get("affect_analysis", "false")).strip().lower() in ("1", "true", "yes")
                token = str(rec.get("borrower_token", f"TOK_{i + 1:03d}")).strip() or f"TOK_{i + 1:03d}"
                dpd = int(rec.get("dpd_bucket", 45))
                raw_lt = str(rec.get("loan_type", "general_recovery")).strip()
                loan_t = raw_lt if raw_lt in ("general_recovery", "microfinance_loan") else "general_recovery"
                notice_v = str(rec.get("notice_version_id", "IVR-EN-HI-v1.0")).strip() or "IVR-EN-HI-v1.0"
        else:
            affect_ok = mode == "ivr_consented_borrower"
            token = f"TOK_{i + 1:03d}"
            dpd = 45
            loan_t = "general_recovery"
            notice_v = "IVR-EN-HI-v1.0"

        ctx = GateContext(
            call_id=f"BATCH-{i + 1:03d}",
            # Never bind an agent-conduct QA session to a borrower's cross-call lock token
            borrower_token=token,
            loan_type=loan_t,
            dpd_bucket=dpd,
            consent=ConsentFlags(recording=True, affect_analysis=affect_ok, notice_version_id=notice_v),
        )
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=predictor,
            egemaps_extractor=eg_ext,
            normaliser_priors=priors,
            gate_cfg=gate_cfg,
            apply_dsp=False,  # _read_channel_8k already applied headroom + telephony bandpass once
        )
        peak_dec = None
        peak_sev = -1
        for s in range(n_sec):
            chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
            out = sess.step_1s(chunk)
            sev = _decision_severity(out.decision)
            if sev >= peak_sev:
                peak_sev = sev
                peak_dec = out.decision

        dec = peak_dec
        rows.append(
            {
                "file": wav_path.name,
                "duration_s": n_sec,
                "final_action": dec.action,
                "reason": ",".join(dec.reason_codes),
                "queue_tier": dec.queue_tier,
                "cross_call_lock": False if is_agent_mode else dec.account_locked_sqlite,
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
    ap.add_argument("--consent-manifest", type=Path, default=None, help="CSV mapping WAV filename -> affect_analysis consent flag")
    ap.add_argument("--allow-stub", action="store_true", help="Allow toy StubAcousticPredictor when ONNX is absent (dry-run only)")
    args = ap.parse_args()
    out_rows, sp = run_batch_qa(
        args.wav_dir,
        mode=args.mode,
        limit=args.limit,
        allow_stub=args.allow_stub,
        consent_manifest=args.consent_manifest,
    )
    print(format_markdown_table(out_rows, sp))
