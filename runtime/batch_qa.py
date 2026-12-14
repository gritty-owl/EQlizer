"""DPDP-Clean Post-Call Batch QA CLI for EQlizer v7.0 (Phase-1 Bank/NBFC Production Wedge).

DPDP Compliance Rules:
- `mode="ivr_consented_borrower"`: scores borrower channel (ch 0) ONLY on calls with a
  verified per-call `--consent-manifest` where `affect_analysis=True` (fail-closed if omitted
  unless `allow_demo_unmanifested=True` is passed explicitly for synthetic dry-run tests).
- `mode="agent_conduct_only"`: scores isolated agent channel (ch 1 on stereo calls) under
  employer QA authority on legacy/unconsented recordings using dedicated agent-conduct
  scoring — never running borrower distress SafetyGate or writing borrower cross-call locks.

Usage:
    python -m runtime.batch_qa <wav_folder> --mode ivr_consented_borrower --consent-manifest consent.csv --limit 10
    python -m runtime.batch_qa <wav_folder> --mode agent_conduct_only --limit 10
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    sanitize_headroom_8k,
)
from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import CrmPolicyConfig
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import ConsentFlags, DEFAULT_MODEL_VERSION, GateContext, LoanType
from runtime.stream_engine import AcousticFrameProcessor, StreamingSession, StubAcousticPredictor

VALID_BATCH_QA_MODES: tuple[str, ...] = ("ivr_consented_borrower", "agent_conduct_only")


def _load_consent_manifest(manifest_csv: Path) -> dict[str, dict]:
    """Load per-call IVR consent metadata keyed by WAV filename."""
    out: dict[str, dict] = {}
    with manifest_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fname = (r.get("file") or r.get("clip_name") or "").strip()
            if fname:
                out[fname] = r
    return out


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
    return np.clip(apply_telephony_bandpass_8k(sanitize_headroom_8k(x)), -0.9999, 0.9999).astype(np.float32)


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


def _evaluate_agent_conduct_stream(
    pcm: np.ndarray,
    wav_name: str,
    n_sec: int,
    predictor,
    eg_ext: OpenSmileEGemapsExtractor | None,
    priors: NormaliserPriors | None,
    gate_cfg: GateConfig,
    ema_alpha: float = 0.45,
) -> dict:
    """Evaluate isolated agent stereo channel purely for conduct QA (never runs borrower SafetyGate or locks)."""
    active_pred = predictor or StubAcousticPredictor()
    processor = AcousticFrameProcessor(
        predictor=active_pred,
        egemaps_extractor=eg_ext,
        normaliser_priors=priors,
        apply_dsp=False,
    )

    ema_a: float | None = None
    ema_p: np.ndarray | None = None
    voiced_windows = 0
    low_snr_windows = 0
    elevated_hostility_windows = 0
    high_hostility_windows = 0
    peak_p_angry = 0.0
    peak_arousal = -1.0
    corrupt_audio_detected = False

    try:
        for s in range(n_sec):
            chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
            frame = processor.analyze_chunk(
                chunk,
                min_voiced_ratio=gate_cfg.min_voiced_ratio,
                skip_inference_on_silence=True,
                force_skip_inference=False,
            )
            if frame.corrupt_pcm or not frame.raw_finite:
                corrupt_audio_detected = True
                break
            if not frame.ran_inference or not frame.is_voiced:
                continue

            voiced_windows += 1
            if frame.snr_db < gate_cfg.min_snr_db:
                low_snr_windows += 1

            a_raw = frame.a_raw
            p_arr = frame.p_arr
            if ema_a is None or ema_p is None:
                ema_a, ema_p = a_raw, p_arr
            else:
                ema_a = ema_alpha * a_raw + (1.0 - ema_alpha) * ema_a
                ema_p = ema_alpha * p_arr + (1.0 - ema_alpha) * ema_p
                ema_p = ema_p / max(float(np.sum(ema_p)), 1e-9)

            p_stressed = float(ema_p[1])
            p_angry = float(ema_p[2])
            peak_p_angry = max(peak_p_angry, p_angry)
            peak_arousal = max(peak_arousal, float(ema_a))

            if p_angry >= gate_cfg.t_angry or (p_stressed >= gate_cfg.t_stressed and ema_a >= 0.40):
                elevated_hostility_windows += 1
            if p_angry >= 0.70:
                high_hostility_windows += 1
    finally:
        processor.close()

    if corrupt_audio_detected:
        final_action = "AGENT_AUDIO_CORRUPT_QA"
        reason = "R-AGENT-CORRUPT-AUDIO"
        queue_tier = "TIER2_TECH_FALLBACK"
    elif elevated_hostility_windows >= 3 or high_hostility_windows >= 2:
        final_action = "AGENT_CONDUCT_SUPERVISOR_REVIEW"
        reason = "R-AGENT-HOSTILITY"
        queue_tier = "QA_AGENT_CONDUCT_HIGH"
    elif elevated_hostility_windows >= 1:
        final_action = "AGENT_CONDUCT_COACHING_FLAG"
        reason = "R-AGENT-ELEVATED"
        queue_tier = "QA_AGENT_CONDUCT_REVIEW"
    elif voiced_windows > 0 and low_snr_windows == voiced_windows:
        final_action = "AGENT_AUDIO_LOW_CLARITY"
        reason = "R-AGENT-LOW-SNR"
        queue_tier = "TIER2_LOW_SNR_QA"
    else:
        final_action = "AGENT_CONDUCT_OK"
        reason = "R-AGENT-NORMAL"
        queue_tier = "NONE"

    return {
        "file": wav_name,
        "duration_s": n_sec,
        "final_action": final_action,
        "reason": reason,
        "queue_tier": queue_tier,
        "crm_stage_code": "NONE",
        "cross_call_lock": False,
        "model_version": getattr(active_pred, "model_version", DEFAULT_MODEL_VERSION),
        "elevated_hostility_windows": elevated_hostility_windows,
        "peak_p_angry": round(peak_p_angry, 4),
    }


def _parse_manifest_row(rec: dict, row_idx: int) -> tuple[str, str, int, float, LoanType, bool, bool, str]:
    """Validate and parse a single consent-manifest CSV row; raises ValueError to fail closed per row."""
    default_call = f"BATCH-{row_idx + 1:03d}"
    default_tok = f"TOK_{row_idx + 1:03d}"
    call_id = str(rec.get("call_id") or default_call).strip() or default_call
    token = str(rec.get("borrower_token") or default_tok).strip() or default_tok

    raw_aff = str(rec.get("affect_analysis", "false")).strip().lower()
    if raw_aff in ("1", "true", "yes"):
        affect_ok = True
    elif raw_aff in ("0", "false", "no", ""):
        affect_ok = False
    else:
        raise ValueError(f"Invalid affect_analysis value: {rec.get('affect_analysis')!r}")

    raw_dpd = rec.get("dpd_bucket", 45)
    raw_dpd_s = str(raw_dpd).strip() if raw_dpd is not None else ""
    if not raw_dpd_s:
        dpd = 45
    else:
        try:
            dpd = int(raw_dpd_s)
        except ValueError as exc:
            raise ValueError(f"Invalid dpd_bucket: {raw_dpd!r}") from exc
        if dpd < 0:
            raise ValueError(f"Negative dpd_bucket: {dpd}")

    raw_ist = rec.get("ist_hour", 11.0)
    raw_ist_s = str(raw_ist).strip() if raw_ist is not None else ""
    if not raw_ist_s:
        ist_hour = 11.0
    else:
        try:
            ist_hour = float(raw_ist_s)
        except ValueError as exc:
            raise ValueError(f"Invalid ist_hour: {raw_ist!r}") from exc
        if not math.isfinite(ist_hour):
            raise ValueError(f"Non-finite ist_hour: {raw_ist!r}")

    raw_lt = str(rec.get("loan_type", "general_recovery")).strip() or "general_recovery"
    if raw_lt not in ("general_recovery", "microfinance_loan"):
        raise ValueError(f"Invalid loan_type: {raw_lt!r}")
    loan_t: LoanType = raw_lt  # type: ignore[assignment]

    raw_he = str(rec.get("hardship_eligible", "true")).strip().lower()
    if raw_he in ("0", "false", "no"):
        hardship_ok = False
    elif raw_he in ("1", "true", "yes", ""):
        hardship_ok = True
    else:
        raise ValueError(f"Invalid hardship_eligible: {rec.get('hardship_eligible')!r}")

    notice_v = str(rec.get("notice_version_id") or "IVR-EN-HI-v1.0").strip() or "IVR-EN-HI-v1.0"
    return call_id, token, dpd, ist_hour, loan_t, affect_ok, hardship_ok, notice_v


def run_batch_qa(
    wav_dir: Path,
    mode: str = "ivr_consented_borrower",
    models_dir: Path | None = None,
    limit: int = 20,
    allow_stub: bool = False,
    consent_manifest: Path | None = None,
    allow_demo_unmanifested: bool = False,
    crm_policy: CrmPolicyConfig | None = None,
    db_path: Path | str | None = None,
    jsonl_out: Path | None = None,
) -> tuple[list[dict], float]:
    if mode not in VALID_BATCH_QA_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_BATCH_QA_MODES}")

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

    is_agent_mode = mode == "agent_conduct_only"
    if not is_agent_mode:
        if consent_manifest is None and not allow_demo_unmanifested:
            raise ValueError(
                "DPDP compliance guard: --consent-manifest is required in `ivr_consented_borrower` mode "
                "(pass allow_demo_unmanifested=True only for synthetic dry-run tests)."
            )
        if consent_manifest is not None and not consent_manifest.exists():
            raise FileNotFoundError(f"Consent manifest not found: {consent_manifest}")

    if dual_onnx.exists():
        stack = load_runtime_stack(mdir, crm_policy=crm_policy, n_threads=2)
        predictor = stack.predictor
        eg_ext = stack.egemaps_extractor
        priors = stack.priors
        gate_cfg = stack.gate_cfg
    else:
        priors = None
        if priors_npz.exists():
            d = np.load(priors_npz)
            priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
        predictor = OnnxTier0Predictor(tier0_onnx, n_threads=2) if tier0_onnx.exists() else None
        eg_ext = OpenSmileEGemapsExtractor(SR_8K) if predictor is not None else None
        gate_cfg = load_runtime_gate_config(
            mdir, crm_policy=crm_policy, fallback_sweep_json=root / "eval" / "operating_point_sweep.json"
        )
    if predictor is None and not allow_stub:
        raise FileNotFoundError(
            f"No usable ONNX model loaded from {mdir}. Refusing silent fallback to StubAcousticPredictor."
        )
    manifest_map = _load_consent_manifest(consent_manifest) if consent_manifest is not None else None

    wavs = sorted(wav_dir.rglob("*.wav"))[:limit]
    store = DPDPAuditStore(db_path if db_path is not None else ":memory:")
    rows: list[dict] = []
    jsonl_records: list[dict] = []
    total_audio_sec = 0.0
    t_start = time.perf_counter()

    ch_idx = 1 if is_agent_mode else 0
    model_ver = getattr(predictor, "model_version", DEFAULT_MODEL_VERSION)

    for i, wav_path in enumerate(wavs):
        pcm = _read_channel_8k(wav_path, channel_idx=ch_idx, require_stereo=is_agent_mode)
        n_sec = max(1, len(pcm) // SR_8K)
        total_audio_sec += n_sec

        if is_agent_mode:
            row = _evaluate_agent_conduct_stream(
                pcm=pcm,
                wav_name=wav_path.name,
                n_sec=n_sec,
                predictor=predictor,
                eg_ext=eg_ext,
                priors=priors,
                gate_cfg=gate_cfg,
            )
            rows.append(row)
            jsonl_records.append({**row, "crm_spec": None, "manifest_error": None})
            continue

        manifest_error: str | None = None
        if manifest_map is not None:
            # Fail-closed DPDP consent & schema verification: missing or invalid entry -> NO_INFERENCE_HUMAN_QUEUE
            rec = manifest_map.get(wav_path.name)
            if rec is None:
                call_id = f"BATCH-{i + 1:03d}"
                affect_ok = False
                token = f"TOK_{i + 1:03d}"
                dpd = 45
                ist_hour = 11.0
                loan_t: LoanType = "general_recovery"
                hardship_ok = True
                notice_v = "MISSING-CONSENT-MANIFEST"
            else:
                try:
                    call_id, token, dpd, ist_hour, loan_t, affect_ok, hardship_ok, notice_v = _parse_manifest_row(
                        rec, i
                    )
                except ValueError as exc:
                    manifest_error = str(exc)
                    call_id = str(rec.get("call_id") or f"BATCH-{i + 1:03d}").strip() or f"BATCH-{i + 1:03d}"
                    token = str(rec.get("borrower_token") or f"TOK_{i + 1:03d}").strip() or f"TOK_{i + 1:03d}"
                    err_row = {
                        "file": wav_path.name,
                        "call_id": call_id,
                        "borrower_token": token,
                        "duration_s": n_sec,
                        "final_action": "NO_INFERENCE_HUMAN_QUEUE",
                        "reason": "R-MANIFEST-INVALID",
                        "queue_tier": "NONE",
                        "crm_stage_code": "NONE",
                        "cross_call_lock": False,
                        "model_version": model_ver,
                        "manifest_error": manifest_error,
                    }
                    rows.append(err_row)
                    jsonl_records.append({**err_row, "crm_spec": None})
                    continue
        else:
            call_id = f"BATCH-{i + 1:03d}"
            affect_ok = True
            token = f"TOK_{i + 1:03d}"
            dpd = 45
            ist_hour = 11.0
            loan_t = "general_recovery"
            hardship_ok = True
            notice_v = "DEMO-UNMANIFESTED"

        ctx = GateContext(
            call_id=call_id,
            borrower_token=token,
            loan_type=loan_t,
            ist_hour=ist_hour,
            dpd_bucket=dpd,
            hardship_eligible=hardship_ok,
            consent=ConsentFlags(recording=True, affect_analysis=affect_ok, notice_version_id=notice_v),
        )
        with StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=predictor,
            egemaps_extractor=eg_ext,
            normaliser_priors=priors,
            gate_cfg=gate_cfg,
            apply_dsp=False,  # _read_channel_8k already applied headroom + telephony bandpass once
        ) as sess:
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
        row = {
            "file": wav_path.name,
            "call_id": call_id,
            "borrower_token": token,
            "duration_s": n_sec,
            "final_action": dec.action,
            "reason": ",".join(dec.reason_codes),
            "queue_tier": dec.queue_tier,
            "crm_stage_code": dec.crm_staged_action or "NONE",
            "cross_call_lock": dec.account_locked_sqlite,
            "model_version": model_ver,
        }
        rows.append(row)
        jsonl_records.append(
            {
                **row,
                "crm_spec": dataclasses.asdict(dec.crm_spec) if dec.crm_spec is not None else None,
                "manifest_error": None,
            }
        )

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    rtf_speedup = total_audio_sec / elapsed
    store.close()
    if jsonl_out is not None:
        jsonl_p = Path(jsonl_out)
        jsonl_p.parent.mkdir(parents=True, exist_ok=True)
        jsonl_p.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in jsonl_records) + ("\n" if jsonl_records else ""),
            encoding="utf-8",
        )
    return rows, rtf_speedup


def format_markdown_table(rows: list[dict], speedup_x: float) -> str:
    lines = [
        f"### EQlizer Batch QA Compliance Report ({len(rows)} calls | {speedup_x:.1f}x real-time CPU throughput)",
        "",
        "| File | Dur (s) | Final Action | Reason | Queue Tier | CRM Stage | Cross-Call Lock |",
        "|---|---:|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['file']}` | {r['duration_s']} | {r['final_action']} | `{r['reason']}` | "
            f"`{r['queue_tier']}` | `{r.get('crm_stage_code', 'NONE')}` | {r['cross_call_lock']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EQlizer v7.0 Post-Call Batch QA CLI")
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("--mode", choices=VALID_BATCH_QA_MODES, default="ivr_consented_borrower")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument(
        "--consent-manifest",
        type=Path,
        default=None,
        help="Required CSV for ivr_consented_borrower mapping WAV filename -> affect_analysis consent flag",
    )
    ap.add_argument(
        "--allow-demo-unmanifested",
        action="store_true",
        help="Explicit opt-in to bypass --consent-manifest requirement (synthetic dry-run demos only)",
    )
    ap.add_argument("--allow-stub", action="store_true", help="Allow toy StubAcousticPredictor when ONNX is absent (dry-run only)")
    ap.add_argument("--db-path", type=Path, default=None, help="Optional SQLite audit/lock DB path for persistent Batch QA runs")
    ap.add_argument("--jsonl-out", type=Path, default=None, help="Optional JSONL path to export per-call QA & staged CRM specs")
    args = ap.parse_args()
    out_rows, sp = run_batch_qa(
        args.wav_dir,
        mode=args.mode,
        limit=args.limit,
        allow_stub=args.allow_stub,
        consent_manifest=args.consent_manifest,
        allow_demo_unmanifested=args.allow_demo_unmanifested,
        db_path=args.db_path,
        jsonl_out=args.jsonl_out,
    )
    print(format_markdown_table(out_rows, sp))
