"""Real-Time Dual-Track 1 Hz Inference & VAD Adapter for EQlizer Live Console.

Track A: Continuous 16 kHz int16 PCM -> 8 kHz float32 downsampling -> 1 Hz
         EQlizer StreamingSession + SafetyGate + isolated SQLite audit store.
Track B: Fast frame-level RMS+ZCR VAD endpointing on 16 kHz stream (configurable
         500-1200 ms silence, default 750 ms, min speech 450 ms) with echo-drop.
"""
from __future__ import annotations

import io
import json
import math
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import (
    OnnxDualBranchPredictor,
    OnnxTier0Predictor,
)
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, is_within_calling_window
from runtime.schemas import ConsentFlags, GateContext, GateDecision, STATE_NAMES
from runtime.stream_engine import StepOutput, StreamingSession

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
DEMO_WAVS_DIR = ROOT_DIR / "demo" / "wavs"
RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
OPERATING_POINT_PATH = ROOT_DIR / "eval" / "operating_point_sweep.json"
LIVE_AUDIT_DB_PATH = Path(__file__).resolve().parent / "live_demo_audit.db"

SR_16K = 16_000
_ONE_SEC_SAMPLES_8K = SR_8K


def _finite_or(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def pcm16k_bytes_to_float32(raw_bytes: bytes) -> np.ndarray:
    """Convert raw 16 kHz mono int16 PCM bytes to [-1.0, 1.0] float32."""
    if not raw_bytes:
        return np.empty(0, dtype=np.float32)
    usable = len(raw_bytes) - (len(raw_bytes) % 2)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    arr = np.frombuffer(raw_bytes[:usable], dtype=np.int16)
    return (arr.astype(np.float32) / 32768.0).reshape(-1)


def downsample_16k_to_8k(pcm_16k: np.ndarray) -> np.ndarray:
    """Anti-aliased 16 kHz -> 8 kHz downsampling."""
    if len(pcm_16k) == 0:
        return np.empty(0, dtype=np.float32)
    return sig.resample_poly(pcm_16k, 1, 2).astype(np.float32)


def pcm16k_float_to_wav_bytes(pcm_16k: np.ndarray) -> bytes:
    """Encode 16 kHz mono float32 PCM into in-memory 16-bit WAV bytes for STT."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(pcm_16k, dtype=np.float32), SR_16K, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def load_wav_as_16k_float32(wav_path: Path) -> np.ndarray:
    """Load any WAV file as mono 16 kHz float32 PCM."""
    pcm, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sr != SR_16K and len(pcm) > 0:
        g = int(np.gcd(sr, SR_16K))
        pcm = sig.resample_poly(pcm, SR_16K // g, sr // g).astype(np.float32)
    return pcm


def save_uploaded_wav_16k(raw_bytes: bytes, dest_path: Path) -> dict[str, Any]:
    """Validate an uploaded WAV, resample to 16 kHz mono PCM_16, and save to disk."""
    pcm, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if len(pcm) == 0:
        raise ValueError("Uploaded WAV contains zero audio samples")
    if sr != SR_16K:
        g = int(np.gcd(sr, SR_16K))
        pcm = sig.resample_poly(pcm, SR_16K // g, sr // g).astype(np.float32)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest_path, np.clip(pcm, -1.0, 1.0), SR_16K, format="WAV", subtype="PCM_16")
    return {
        "filename": dest_path.name,
        "source": "custom",
        "duration_sec": round(len(pcm) / float(SR_16K), 2),
    }


def resolve_recording_path(source: str, filename: str) -> Path | None:
    """Safely resolve a recording path from `custom` or `demo_wav`."""
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".wav"):
        return None
    if source == "custom":
        p = RECORDINGS_DIR / safe_name
    elif source == "demo_wav":
        p = DEMO_WAVS_DIR / safe_name
    else:
        return None
    return p if p.exists() and p.is_file() else None


def list_all_recordings() -> list[dict[str, Any]]:
    """List all playable WAVs from `live_console/recordings/` and `demo/wavs/`."""
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for source, folder in (("custom", RECORDINGS_DIR), ("demo_wav", DEMO_WAVS_DIR)):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.wav")):
            try:
                dur = round(float(sf.info(p).duration), 2)
            except Exception:
                dur = 0.0
            items.append({"filename": p.name, "source": source, "duration_sec": dur})
    return items


def _load_operating_point() -> tuple[GateConfig, dict[str, Any]]:
    if OPERATING_POINT_PATH.exists():
        data = json.loads(OPERATING_POINT_PATH.read_text(encoding="utf-8"))
        sel = data.get("selected_val_operating_point", {})
        cfg = GateConfig(
            tau_distress=float(sel.get("tau", 0.55)),
            tau_hi=float(sel.get("tau_hi", 0.85)),
            k_hits=int(sel.get("k", 3)),
            n_window=int(sel.get("n", 5)),
            quad_min_p_distress=float(
                sel.get("quad_min_p_distress", max(float(sel.get("tau", 0.55)), 0.30))
            ),
        )
        return cfg, sel
    return GateConfig(), {}


def _load_priors() -> NormaliserPriors | None:
    priors_file = MODELS_DIR / "priors_egemaps_8k.npz"
    if priors_file.exists():
        d = np.load(priors_file)
        return NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
    return None


def _build_predictor() -> tuple[Any, str]:
    dual_file = MODELS_DIR / "dual_branch_fp32.onnx"
    tier0_file = MODELS_DIR / "tier0_egemaps_fp32.onnx"
    if dual_file.exists():
        pred = OnnxDualBranchPredictor(dual_file, n_threads=2, use_ensemble=True)
        label = (
            "EQlizer v3.3.2 Ensemble (Dual-Branch + GBDT log_poe ONNX)"
            if pred.has_gbdt_ensemble
            else "Dual-Branch ONNX FP32"
        )
        return pred, label
    if tier0_file.exists():
        return (
            OnnxTier0Predictor(tier0_file, n_threads=2),
            "Tier-0 ONNX FP32",
        )
    raise FileNotFoundError(f"No ONNX models found in {MODELS_DIR}")


class RealtimeVADSegmenter:
    """Fast frame-level RMS+ZCR VAD endpointing on 16 kHz mono float32 stream."""

    def __init__(
        self,
        sample_rate: int = SR_16K,
        silence_ms: int = 750,
        min_speech_ms: int = 450,
    ) -> None:
        self.sr = sample_rate
        self.frame_samples = int(self.sr * 0.02)  # 20 ms = 320 samples
        self.set_silence_ms(silence_ms)
        self.min_speech_samples = int(self.sr * (min_speech_ms / 1000.0))
        self._noise_rms = 0.004
        self._pending = np.empty(0, dtype=np.float32)
        self._utterance_frames: list[np.ndarray] = []
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def set_silence_ms(self, silence_ms: int) -> None:
        clamped = max(500, min(int(silence_ms), 1200))
        self.silence_ms = clamped
        self.silence_samples_req = int(self.sr * (clamped / 1000.0))

    def reset(self) -> None:
        self._pending = np.empty(0, dtype=np.float32)
        self._utterance_frames.clear()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0

    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(frame)))))
        thr = max(0.014, self._noise_rms * 2.6)
        is_voiced = rms >= thr and zcr <= 0.45
        if not is_voiced:
            self._noise_rms = 0.96 * self._noise_rms + 0.04 * min(rms, 0.02)
        return is_voiced

    def push(self, pcm_16k: np.ndarray) -> list[np.ndarray]:
        """Push 16 kHz float32 samples; returns list of completed utterance arrays."""
        if len(pcm_16k) == 0:
            return []
        self._pending = np.concatenate([self._pending, pcm_16k])
        completed: list[np.ndarray] = []

        while len(self._pending) >= self.frame_samples:
            frame = self._pending[: self.frame_samples]
            self._pending = self._pending[self.frame_samples :]
            voiced = self._is_speech_frame(frame)

            if voiced:
                self._in_speech = True
                self._silence_samples = 0
                self._speech_samples += len(frame)
                self._utterance_frames.append(frame)
            elif self._in_speech:
                self._silence_samples += len(frame)
                self._utterance_frames.append(frame)
                if self._silence_samples >= self.silence_samples_req:
                    if self._speech_samples >= self.min_speech_samples:
                        completed.append(np.concatenate(self._utterance_frames).astype(np.float32))
                    self._utterance_frames.clear()
                    self._in_speech = False
                    self._speech_samples = 0
                    self._silence_samples = 0

        return completed

    def force_flush(self) -> np.ndarray | None:
        """Flush any buffered speech immediately (for manual Push-to-Talk override)."""
        if self._utterance_frames and self._speech_samples >= int(self.sr * 0.16):
            utt = np.concatenate(self._utterance_frames).astype(np.float32)
        else:
            utt = None
        self._utterance_frames.clear()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        return utt


class EQlizerRuntime:
    """Singleton holder for the loaded ONNX predictor, openSMILE, priors, and isolated DB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.gate_cfg, self.operating_point = _load_operating_point()
        self.priors = _load_priors()
        self.predictor, self.model_name = _build_predictor()
        self.egemaps_extractor = OpenSmileEGemapsExtractor(SR_8K)
        self.audit_store = DPDPAuditStore(LIVE_AUDIT_DB_PATH)
        self.warmup_latencies_ms: list[float] = []
        self.warmed_up = False

    def warmup(self, n_windows: int = 2) -> list[float]:
        """Run dummy 8 kHz windows at startup to eliminate first-tick cold-start jitter."""
        with self._lock:
            if self.warmed_up:
                return list(self.warmup_latencies_ms)
            mem_store = DPDPAuditStore(":memory:")
            ctx = GateContext(
                call_id="warmup-call",
                borrower_token="warmup-token",
                loan_type="general_recovery",
                ist_hour=11.0,
                dpd_bucket=30,
                hardship_eligible=True,
                consent=ConsentFlags(affect_analysis=True),
            )
            sess = StreamingSession(
                ctx=ctx,
                audit_store=mem_store,
                predictor=self.predictor,
                egemaps_extractor=self.egemaps_extractor,
                normaliser_priors=self.priors,
                gate_cfg=self.gate_cfg,
                apply_dsp=True,
            )
            t = np.arange(_ONE_SEC_SAMPLES_8K, dtype=np.float32) / float(SR_8K)
            dummy = (0.02 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            lats: list[float] = []
            for _ in range(n_windows):
                out = sess.step_1s(dummy)
                lats.append(round(float(out.observation.latency_ms), 2))
            self.warmup_latencies_ms = lats
            self.warmed_up = True
            return list(lats)

    def create_session(self, config: dict[str, Any] | None = None) -> "LiveCallSession":
        return LiveCallSession(runtime=self, config=config or {})

    def get_audit_snapshot(self, limit: int = 25) -> dict[str, Any]:
        with self._lock:
            locks = self.audit_store._conn.execute(
                """
                SELECT id, borrower_token, locked_ts_utc, expires_ts_utc,
                       source_call_id, reason_code, resolved_by_supervisor, resolved_ts_utc
                FROM locked_accounts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            events = self.audit_store._conn.execute(
                """
                SELECT id, ts_utc, call_id, borrower_token, loan_type,
                       consent_affect, action, reason_codes, queue_tier,
                       latched_in_call, account_locked
                FROM audit_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return {
                "db_path": str(LIVE_AUDIT_DB_PATH),
                "locked_accounts": [
                    {
                        "id": int(r[0]),
                        "borrower_token": r[1],
                        "locked_ts_utc": float(r[2]),
                        "expires_ts_utc": float(r[3]) if r[3] is not None else None,
                        "source_call_id": r[4],
                        "reason_code": r[5],
                        "resolved_by_supervisor": r[6],
                        "resolved_ts_utc": float(r[7]) if r[7] is not None else None,
                    }
                    for r in locks
                ],
                "recent_events": [
                    {
                        "id": int(r[0]),
                        "ts_utc": float(r[1]),
                        "call_id": r[2],
                        "borrower_token": r[3],
                        "loan_type": r[4],
                        "consent_affect": bool(r[5]),
                        "action": r[6],
                        "reason_codes": json.loads(r[7]),
                        "queue_tier": r[8],
                        "latched_in_call": bool(r[9]),
                        "account_locked": bool(r[10]),
                    }
                    for r in events
                ],
            }

    def reset_demo_audit(self) -> dict[str, int]:
        with self._lock:
            with self.audit_store._write_tx():
                cur_l = self.audit_store._conn.execute("DELETE FROM locked_accounts")
                cur_a = self.audit_store._conn.execute("DELETE FROM audit_logs")
                cur_d = self.audit_store._conn.execute("DELETE FROM agent_disputes")
                cur_c = self.audit_store._conn.execute("DELETE FROM confirmed_crm_events")
            return {
                "deleted_locks": cur_l.rowcount,
                "deleted_audit_logs": cur_a.rowcount,
                "deleted_disputes": cur_d.rowcount,
                "deleted_crm_events": cur_c.rowcount,
            }


def load_wav_8k_slices(wav_path: Path, slice_sec: float = 1.0) -> list[np.ndarray]:
    """Load a WAV file as mono 8 kHz float32 and split into 1-second slices."""
    pcm, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sr != SR_8K:
        g = int(np.gcd(sr, SR_8K))
        pcm = sig.resample_poly(pcm, SR_8K // g, sr // g).astype(np.float32)

    chunk_len = int(round(SR_8K * slice_sec))
    slices: list[np.ndarray] = []
    for start in range(0, len(pcm), chunk_len):
        chunk = pcm[start : start + chunk_len]
        if len(chunk) < chunk_len:
            if len(chunk) < SR_8K // 4 and slices:
                break
            padded = np.zeros(chunk_len, dtype=np.float32)
            padded[: len(chunk)] = chunk
            chunk = padded
        slices.append(chunk)
    return slices


def _lock_duration_label(locked: bool, dpd_bucket: int) -> str:
    if not locked:
        return "None"
    if dpd_bucket >= 80:
        return "24h Senior Callback Lock (DPD>=80)"
    return "7-Day Cooling-Off Lock"


def _build_agent_directive(
    action: str,
    rule_id: str,
    latched: bool,
    hardship_eligible: bool,
    dpd_bucket: int,
) -> str:
    if rule_id == "R-CONSENT" or action == "NO_INFERENCE_HUMAN_QUEUE":
        return (
            "DPDP §6(4) CONSENT WITHDRAWN: Halt affect inference immediately, "
            "inform borrower politely, and transfer to standard human queue."
        )
    if rule_id == "R-HOURS" or action == "BLOCK_OUTSIDE_CALLING_WINDOW":
        return (
            "RBI CALLING WINDOW VIOLATION: Do not discuss EMI or collections. "
            "Apologise for the timing and close the call immediately."
        )
    if latched or rule_id in ("R-DISTRESS", "R-ACCOUNT-LOCK", "R-DEESCALATION-FAILED"):
        if hardship_eligible:
            return (
                "HARD SAFETY LATCH ACTIVE (ZERO PAYMENT DEMANDS): Express calm empathy, "
                "stop all EMI/urgency asks, offer hardship restructuring / specialist callback, "
                "and close the collections ask."
            )
        return (
            "HARD SAFETY LATCH ACTIVE (ZERO PAYMENT DEMANDS): Express calm empathy, "
            "stop all EMI/urgency asks, and arrange a warm human specialist callback."
        )
    if rule_id == "R-DISTRESS-CANDIDATE":
        return "ELEVATED DISTRESS SIGNAL: Slow pace, soften tone, verify borrower comfort."
    if rule_id == "R-UNCERTAIN-AUDIO":
        return "LOW AUDIO CLARITY: Speak clearly and ask a simple clarifying question."
    if action == "offer a restructuring option" or rule_id == "R-HARDSHIP":
        return (
            "RESIGNED / HARDSHIP SIGNAL: Acknowledge difficulty and mention "
            f"{'policy-approved restructuring' if hardship_eligible else 'credit-review hardship callback'}."
        )
    if action == "slow down and empathise" or rule_id == "R-ELEVATED":
        return "ELEVATED STRESS/ANGER: Slow down, validate concern calmly before discussing next steps."
    return (
        f"NORMAL COLLECTIONS FLOW (DPD {dpd_bucket}): Remain polite and concise; "
        "confirm EMI due awareness or request a Promise-to-Pay (PTP) date."
    )


class LiveCallSession:
    """Thread-safe per-WebSocket-call dual-track session around EQlizer StreamingSession."""

    def __init__(self, runtime: EQlizerRuntime, config: dict[str, Any]) -> None:
        self.runtime = runtime
        self._lock = threading.Lock()
        self.call_id = str(config.get("call_id") or f"call-{uuid.uuid4().hex[:8]}")
        self.account_token = str(config.get("account_token") or "ACCT-DEMO-001")
        loan_raw = str(config.get("loan_type") or "general_recovery")
        self.loan_type = loan_raw if loan_raw in ("general_recovery", "microfinance_loan") else "general_recovery"
        self.ist_hour = float(config.get("ist_hour", 11.0))
        self.dpd_bucket = int(config.get("dpd_bucket", 45))
        self.restructuring_eligible = bool(config.get("restructuring_eligible", True))
        self.consent_granted = bool(config.get("consent_granted", True))
        self.agent_muted = bool(config.get("agent_muted", False))
        self.silence_ms = int(config.get("silence_ms", 750))
        self.agent_speaking = False

        self._pcm_8k_buf = np.empty(0, dtype=np.float32)
        self.vad = RealtimeVADSegmenter(sample_rate=SR_16K, silence_ms=self.silence_ms)

        ctx = GateContext(
            call_id=self.call_id,
            borrower_token=self.account_token,
            loan_type=self.loan_type,  # type: ignore[arg-type]
            ist_hour=self.ist_hour,
            dpd_bucket=self.dpd_bucket,
            hardship_eligible=self.restructuring_eligible,
            consent=ConsentFlags(affect_analysis=self.consent_granted),
        )
        self._session = StreamingSession(
            ctx=ctx,
            audit_store=self.runtime.audit_store,
            predictor=self.runtime.predictor,
            egemaps_extractor=self.runtime.egemaps_extractor,
            normaliser_priors=self.runtime.priors,
            gate_cfg=self.runtime.gate_cfg,
            apply_dsp=True,
        )
        self.last_gate_state: dict[str, Any] = self._build_initial_state()

    def _build_initial_state(self) -> dict[str, Any]:
        gate = self._session.gate
        ctx = self._session.ctx
        if not ctx.consent.affect_analysis:
            rule_id = "R-CONSENT"
            action = "NO_INFERENCE_HUMAN_QUEUE"
        elif not is_within_calling_window(ctx.loan_type, ctx.ist_hour):
            rule_id = "R-HOURS"
            action = "BLOCK_OUTSIDE_CALLING_WINDOW"
        elif gate.latched:
            rule_id = gate.latch_reason or "R-ACCOUNT-LOCK"
            action = "hand off to a human agent"
        else:
            rule_id = "R-NORMAL"
            action = "continue"

        return {
            "call_id": self.call_id,
            "account_token": self.account_token,
            "tick_sec": 0.0,
            "arousal": 0.0,
            "valence": 0.0,
            "probs": {name: (1.0 if i == 0 else 0.0) for i, name in enumerate(STATE_NAMES)},
            "top_class": STATE_NAMES[0],
            "distress_prob": 0.0,
            "abstained": False,
            "latency_ms": 0.0,
            "voiced_ratio": 0.0,
            "snr_db": 0.0,
            "gate_action": action,
            "rule_id": rule_id,
            "reason_codes": [rule_id],
            "latched": bool(gate.latched),
            "account_locked": bool(gate.account_locked),
            "prior_lock_reason": gate.prior_lock_reason,
            "queue_tier": "TIER1_URGENT_DISTRESS" if gate.latched else "NONE",
            "crm_action": (
                "STAGE_7D_COOLING_OFF_AND_HARDSHIP_TICKET (1-click Agent Confirm)"
                if gate.latched
                else None
            ),
            "lock_duration_label": _lock_duration_label(gate.account_locked, self.dpd_bucket),
            "consent_granted": bool(ctx.consent.affect_analysis),
            "consent_halted": not bool(ctx.consent.affect_analysis),
            "agent_muted": self.agent_muted,
            "agent_directive": _build_agent_directive(
                action, rule_id, gate.latched, self.restructuring_eligible, self.dpd_bucket
            ),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.last_gate_state)

    def set_agent_speaking(self, active: bool) -> None:
        with self._lock:
            self.agent_speaking = bool(active)
            if self.agent_speaking:
                self.vad.reset()

    def reset_vad(self) -> None:
        with self._lock:
            self.vad.reset()

    def force_flush_utterance(self) -> np.ndarray | None:
        with self._lock:
            return self.vad.force_flush()

    def reset_acoustic_baseline(self) -> None:
        """Reset only acoustic buffers/EWMA/normaliser for a new speaker clip.

        Preserves compliance context, SafetyGate latch state, and SQLite locks.
        """
        with self._lock:
            self._pcm_8k_buf = np.empty(0, dtype=np.float32)
            self.vad.reset()
            self._session.ring.flush()
            self._session._bp_filter.reset()
            self._session.normaliser = PriorClampedNormaliser(priors=self.runtime.priors)
            self._session._ema_a = None
            self._session._ema_v = None
            self._session._ema_p = None
            self._session._ema_d = None

    def update_config(self, config: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "loan_type" in config and config["loan_type"] in ("general_recovery", "microfinance_loan"):
                self.loan_type = str(config["loan_type"])
            if "ist_hour" in config:
                self.ist_hour = float(config["ist_hour"])
            if "dpd_bucket" in config:
                self.dpd_bucket = int(config["dpd_bucket"])
            if "restructuring_eligible" in config:
                self.restructuring_eligible = bool(config["restructuring_eligible"])
            if "silence_ms" in config:
                self.vad.set_silence_ms(int(config["silence_ms"]))
                self.silence_ms = self.vad.silence_ms
            if "agent_muted" in config:
                self.agent_muted = bool(config["agent_muted"])
                self.last_gate_state["agent_muted"] = self.agent_muted

            if "consent_granted" in config:
                new_consent = bool(config["consent_granted"])
                if not new_consent and self.consent_granted:
                    self._session.withdraw_consent_now()
                    self._pcm_8k_buf = np.empty(0, dtype=np.float32)
                self.consent_granted = new_consent

            self._session.ctx = replace(
                self._session.ctx,
                loan_type=self.loan_type,  # type: ignore[arg-type]
                ist_hour=self.ist_hour,
                dpd_bucket=self.dpd_bucket,
                hardship_eligible=self.restructuring_eligible,
                consent=replace(self._session.ctx.consent, affect_analysis=self.consent_granted),
            )
            if not self.consent_granted:
                self.last_gate_state = {
                    **self.last_gate_state,
                    "gate_action": "NO_INFERENCE_HUMAN_QUEUE",
                    "rule_id": "R-CONSENT",
                    "reason_codes": ["R-CONSENT"],
                    "consent_granted": False,
                    "consent_halted": True,
                    "agent_directive": _build_agent_directive(
                        "NO_INFERENCE_HUMAN_QUEUE",
                        "R-CONSENT",
                        self._session.gate.latched,
                        self.restructuring_eligible,
                        self.dpd_bucket,
                    ),
                }
            elif not is_within_calling_window(self.loan_type, self.ist_hour):  # type: ignore[arg-type]
                self.last_gate_state = {
                    **self.last_gate_state,
                    "gate_action": "BLOCK_OUTSIDE_CALLING_WINDOW",
                    "rule_id": "R-HOURS",
                    "reason_codes": ["R-HOURS"],
                    "consent_granted": True,
                    "consent_halted": False,
                    "agent_directive": _build_agent_directive(
                        "BLOCK_OUTSIDE_CALLING_WINDOW",
                        "R-HOURS",
                        self._session.gate.latched,
                        self.restructuring_eligible,
                        self.dpd_bucket,
                    ),
                }
            else:
                self.last_gate_state["consent_granted"] = True
                self.last_gate_state["consent_halted"] = False
            return dict(self.last_gate_state)

    def ingest_16k_pcm(self, raw_bytes: bytes) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        """Dual-track ingestion of continuous 16 kHz int16 PCM bytes.

        Returns `(ticks_1hz, completed_utterances_16k)`.
        If `agent_speaking` is True, drops frames immediately (zero-echo protection).
        """
        with self._lock:
            if self.agent_speaking:
                return [], []

            pcm_16k = pcm16k_bytes_to_float32(raw_bytes)
            if len(pcm_16k) == 0:
                return [], []

            # Track B: VAD endpointing on 16 kHz stream
            utterances = self.vad.push(pcm_16k)

            # Track A: Downsample 16 kHz -> 8 kHz and run 1 Hz EQlizer loop
            pcm_8k = downsample_16k_to_8k(pcm_16k)
            self._pcm_8k_buf = np.concatenate([self._pcm_8k_buf, pcm_8k])

            ticks: list[dict[str, Any]] = []
            while len(self._pcm_8k_buf) >= _ONE_SEC_SAMPLES_8K:
                chunk_8k = self._pcm_8k_buf[:_ONE_SEC_SAMPLES_8K]
                self._pcm_8k_buf = self._pcm_8k_buf[_ONE_SEC_SAMPLES_8K:]
                ticks.append(self._step_chunk_locked(chunk_8k))

            return ticks, utterances

    def step_chunk(self, chunk_8k: np.ndarray) -> dict[str, Any]:
        with self._lock:
            return self._step_chunk_locked(chunk_8k)

    def _step_chunk_locked(self, chunk_8k: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        pcm = np.asarray(chunk_8k, dtype=np.float32).reshape(-1)
        if len(pcm) != _ONE_SEC_SAMPLES_8K:
            if len(pcm) > _ONE_SEC_SAMPLES_8K:
                pcm = pcm[-_ONE_SEC_SAMPLES_8K:]
            else:
                pad = np.zeros(_ONE_SEC_SAMPLES_8K, dtype=np.float32)
                pad[: len(pcm)] = pcm
                pcm = pad

        out: StepOutput = self._session.step_1s(pcm)
        obs = out.observation
        dec: GateDecision = out.decision

        probs_dict = {
            name: round(_finite_or(obs.probs[i], 0.0), 4)
            for i, name in enumerate(STATE_NAMES)
        }
        if hasattr(self.runtime.predictor, "predict_discrete_class"):
            top_idx = int(self.runtime.predictor.predict_discrete_class(obs.probs))
        else:
            top_idx = int(np.argmax(obs.probs))
        top_class = STATE_NAMES[top_idx]
        distress_prob = (
            _finite_or(obs.distress_prob, 0.0)
            if obs.distress_prob is not None
            else _finite_or(obs.probs[4], 0.0)
        )
        rule_id = dec.reason_codes[0] if dec.reason_codes else "R-NORMAL"
        abstained = bool(
            dec.uncertainty_badge
            or "R-UNCERTAIN-AUDIO" in dec.reason_codes
            or "R-PERSISTENT-UNCERTAINTY" in dec.reason_codes
        )
        consent_halted = (not self._session.ctx.consent.affect_analysis) or ("R-CONSENT" in dec.reason_codes)

        crm_spec_dict = None
        if dec.crm_spec is not None:
            crm_spec_dict = {
                "code": dec.crm_spec.code,
                "endpoint": dec.crm_spec.endpoint,
                "queue_tier": dec.crm_spec.queue_tier,
                "cool_off_days": dec.crm_spec.cool_off_days,
                "callback_sla_hours": dec.crm_spec.callback_sla_hours,
                "confirmed_lock_mode": dec.crm_spec.confirmed_lock_mode,
            }

        total_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "call_id": self.call_id,
            "account_token": self.account_token,
            "tick_sec": float(obs.t_sec),
            "arousal": round(_finite_or(obs.arousal, 0.0), 4),
            "valence": round(_finite_or(obs.valence, 0.0), 4),
            "probs": probs_dict,
            "top_class": top_class,
            "distress_prob": round(distress_prob, 4),
            "abstained": abstained,
            "latency_ms": round(max(float(obs.latency_ms), total_ms), 2),
            "voiced_ratio": round(_finite_or(obs.voiced_ratio, 0.0), 3),
            "snr_db": round(_finite_or(obs.snr_db, 0.0), 2),
            "gate_action": dec.action,
            "rule_id": rule_id,
            "reason_codes": list(dec.reason_codes),
            "latched": bool(dec.latched_in_call),
            "account_locked": bool(dec.account_locked_sqlite),
            "prior_lock_reason": self._session.gate.prior_lock_reason,
            "queue_tier": dec.queue_tier,
            "crm_action": dec.crm_staged_action,
            "crm_spec": crm_spec_dict,
            "lock_transition_triggered": bool(dec.lock_transition_triggered),
            "lock_duration_label": _lock_duration_label(dec.account_locked_sqlite, self.dpd_bucket),
            "consent_granted": bool(self._session.ctx.consent.affect_analysis),
            "consent_halted": consent_halted,
            "agent_directive": _build_agent_directive(
                dec.action,
                rule_id,
                dec.latched_in_call,
                self.restructuring_eligible,
                self.dpd_bucket,
            ),
        }
        self.last_gate_state = payload
        return dict(payload)
