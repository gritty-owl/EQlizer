"""Real-Time Dual-Track 1 Hz Inference & VAD Adapter for EQlizer Live Console.

Track A: Continuous 16 kHz int16 PCM -> 8 kHz float32 downsampling -> 1 Hz
         EQlizer StreamingSession + SafetyGate + isolated SQLite audit store.
Track B: Fast frame-level RMS+ZCR VAD endpointing on 16 kHz stream (configurable
         500-1200 ms silence, default 750 ms, min speech 450 ms) with echo-drop.
"""
from __future__ import annotations

import csv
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

from eval.degrade import add_modulated_babble_noise
from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    sanitize_headroom_8k,
)
from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import CrmPolicyConfig, extract_trigger_reason, resolve_crm_spec
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.policy_engine import is_within_calling_window
from runtime.schemas import ConsentFlags, GateContext, GateDecision, STATE_NAMES, StagedCrmSpec
from runtime.stream_engine import StepOutput, StreamingSession

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
DEMO_WAVS_DIR = ROOT_DIR / "demo" / "wavs"
RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
OPERATING_POINT_PATH = ROOT_DIR / "eval" / "operating_point_sweep.json"
LIVE_AUDIT_DB_PATH = Path(__file__).resolve().parent / "live_demo_audit.db"

SR_16K = 16_000
_ONE_SEC_SAMPLES_8K = SR_8K
_DEFAULT_CRM_POLICY = CrmPolicyConfig()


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


def upsample_8k_to_16k(pcm_8k: np.ndarray) -> np.ndarray:
    """Anti-aliased 8 kHz -> 16 kHz upsampling."""
    if len(pcm_8k) == 0:
        return np.empty(0, dtype=np.float32)
    return np.clip(sig.resample_poly(pcm_8k, 2, 1), -0.9999, 0.9999).astype(np.float32)


def _clamp_snr_db(snr_db: Any, default: float = 10.0) -> float:
    try:
        val = float(snr_db)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(0.0, min(val, 30.0))


def apply_channel_noise_8k(
    pcm_8k: np.ndarray,
    *,
    g711: bool = False,
    babble: bool = False,
    babble_snr_db: float = 10.0,
    rng: np.random.Generator | None = None,
    phase_offset_sec: float = 0.0,
    ref_rms: float | None = None,
) -> np.ndarray:
    """Apply G.711 A-law telephony codec and/or modulated multi-talker babble noise to 8 kHz PCM."""
    x = np.asarray(pcm_8k, dtype=np.float32).reshape(-1)
    if len(x) == 0 or (not g711 and not babble):
        return x
    y = sanitize_headroom_8k(x)
    if g711:
        y = g711_alaw_codec(apply_telephony_bandpass_8k(y))
    if babble:
        snr = _clamp_snr_db(babble_snr_db, 10.0)
        r = rng or np.random.default_rng(42)
        if ref_rms is None:
            y = add_modulated_babble_noise(y, snr_db=snr, rng=r)
        else:
            # Streaming-safe modulated babble using running speech RMS floor so silence neither vanishes nor clips
            n = len(y)
            t = phase_offset_sec + (np.arange(n, dtype=np.float32) / float(SR_8K))
            raw = r.normal(0.0, 1.0, size=n).astype(np.float32)
            bab = apply_telephony_bandpass_8k(raw)
            env = (
                0.5
                + 0.3 * np.sin(2.0 * np.pi * 3.2 * t + 0.7)
                + 0.2 * np.sin(2.0 * np.pi * 5.7 * t)
            )
            bab = (bab * env).astype(np.float32)
            bab_rms = float(np.sqrt(np.mean(bab * bab) + 1e-12))
            chunk_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
            eff_sig_rms = max(chunk_rms, float(ref_rms), 0.02)
            target_noise_rms = eff_sig_rms / (10.0 ** (snr / 20.0))
            y = np.clip(y + bab * (target_noise_rms / bab_rms), -0.9999, 0.9999).astype(np.float32)
    return y.astype(np.float32)


def apply_channel_noise_to_16k_and_8k(
    pcm_16k: np.ndarray,
    *,
    g711: bool = False,
    babble: bool = False,
    babble_snr_db: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return channel-degraded `(pcm_16k, pcm_8k)` without redundant 8k->16k->8k loss."""
    p16 = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    p8 = downsample_16k_to_8k(p16)
    if not g711 and not babble:
        return p16, p8
    deg8 = apply_channel_noise_8k(
        p8,
        g711=g711,
        babble=babble,
        babble_snr_db=babble_snr_db,
        rng=np.random.default_rng(seed),
    )
    deg16 = upsample_8k_to_16k(deg8)
    return deg16, deg8


def extend_short_clip_pcm(
    pcm: np.ndarray,
    sr: int,
    *,
    repeat_count: int = 3,
    min_duration_sec: float = 5.5,
    gap_sec: float = 0.4,
) -> np.ndarray:
    """Repeat short clips (< min_duration_sec) with a brief pause (matching Streamlit 5/7 gate mode)."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or repeat_count <= 1:
        return arr
    if (len(arr) / float(sr)) >= min_duration_sec:
        return arr
    gap = np.zeros(int(sr * gap_sec), dtype=np.float32)
    return np.concatenate([arr, gap] * repeat_count).astype(np.float32)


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


_CATALOG_LOCK = threading.Lock()
_STREAMLIT_CATALOG_CACHE: dict[str, dict[str, dict[str, Any]]] | None = None
_STREAMLIT_LIST_CACHE: list[dict[str, Any]] | None = None


def _resolve_data_roots() -> list[Path]:
    """Return candidate repo roots (active worktree + main git repo root) for data assets."""
    roots: list[Path] = [ROOT_DIR]
    git_marker = ROOT_DIR / ".git"
    if git_marker.is_file():
        try:
            txt = git_marker.read_text(encoding="utf-8").strip()
            if txt.lower().startswith("gitdir:"):
                gdir = Path(txt.split(":", 1)[1].strip())
                # Worktree gitdir looks like <main_repo>/.git/worktrees/<name>
                if "worktrees" in gdir.parts:
                    idx = gdir.parts.index("worktrees")
                    git_dir = Path(*gdir.parts[:idx])
                    main_root = git_dir.parent
                    if main_root.exists() and main_root not in roots:
                        roots.append(main_root)
        except Exception:
            pass
    default_main = Path("D:/EQlizer")
    if default_main.exists() and default_main not in roots:
        roots.append(default_main)
    return roots


def _load_streamlit_catalog() -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Load & cache Streamlit clip catalogs (`indian_local`, `iitkgp_test`, `en_test`)."""
    global _STREAMLIT_CATALOG_CACHE, _STREAMLIT_LIST_CACHE
    with _CATALOG_LOCK:
        if _STREAMLIT_CATALOG_CACHE is not None and _STREAMLIT_LIST_CACHE is not None:
            return _STREAMLIT_CATALOG_CACHE, _STREAMLIT_LIST_CACHE

        by_source: dict[str, dict[str, dict[str, Any]]] = {
            "indian_local": {},
            "iitkgp_test": {},
            "en_test": {},
        }
        items: list[dict[str, Any]] = []
        roots = _resolve_data_roots()

        # 1. Consented Indian Set (EN + HI, 148 clips) from local_audio/meta.csv
        for r_root in roots:
            meta_p = r_root / "local_audio" / "meta.csv"
            if meta_p.exists():
                with meta_p.open("r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        wav_p = r_root / row["wav_path"]
                        clip_name = str(row.get("clip_name") or wav_p.name)
                        if not wav_p.exists() or clip_name in by_source["indian_local"]:
                            continue
                        try:
                            dur = round(float(row.get("duration_sec") or 0.0), 2)
                        except (TypeError, ValueError):
                            dur = 0.0
                        lang = str(row.get("language") or "EN").upper()
                        emo = str(row.get("elicited_state") or "unknown")
                        spk = str(row.get("speaker_token") or "")
                        ctype = str(row.get("clip_type") or "")
                        pid = str(row.get("prompt_id") or "")
                        entry = {
                            "filename": clip_name,
                            "source": "indian_local",
                            "duration_sec": dur,
                            "language": "HI" if lang == "HI" else "EN",
                            "emotion": emo,
                            "speaker": spk,
                            "clip_type": ctype,
                            "label": f"{spk} ({lang}, {ctype}) — {emo} [{pid}] ({dur}s)",
                            "path": wav_p,
                        }
                        by_source["indian_local"][clip_name] = entry
                        items.append({k: v for k, v in entry.items() if k != "path"})
                break

        # 2. Held-Out IITKGP-SEHSC Hindi Test + Held-Out EN Test (CREMA-D + RAVDESS)
        for r_root in roots:
            mf_p = r_root / "data" / "processed" / "manifest_frozen.csv"
            if mf_p.exists():
                with mf_p.open("r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if row.get("split") != "test":
                            continue
                        wav_p = Path(row["wav_path"])
                        if not wav_p.exists():
                            continue
                        corpus = str(row.get("corpus") or "")
                        clip_id = str(row.get("clip_id") or wav_p.stem)
                        safe_key = f"{clip_id}.wav" if not clip_id.lower().endswith(".wav") else clip_id
                        spk = str(row.get("speaker_id") or "")
                        gender = str(row.get("gender") or "")
                        raw_emo = str(row.get("raw_emotion") or "")
                        state_lbl = str(row.get("state_label") or raw_emo)
                        if corpus == "IITKGP-SEHSC":
                            if safe_key in by_source["iitkgp_test"]:
                                continue
                            entry = {
                                "filename": safe_key,
                                "source": "iitkgp_test",
                                "duration_sec": None,
                                "language": "HI",
                                "emotion": raw_emo or state_lbl,
                                "state_label": state_lbl,
                                "speaker": spk,
                                "clip_type": "iitkgp_test",
                                "label": f"{spk} ({gender}, HI) — {raw_emo} [{clip_id}]",
                                "path": wav_p,
                            }
                            by_source["iitkgp_test"][safe_key] = entry
                            items.append({k: v for k, v in entry.items() if k != "path"})
                        else:
                            if safe_key in by_source["en_test"]:
                                continue
                            entry = {
                                "filename": safe_key,
                                "source": "en_test",
                                "duration_sec": None,
                                "language": "EN",
                                "emotion": state_lbl,
                                "raw_emotion": raw_emo,
                                "speaker": spk,
                                "clip_type": corpus,
                                "label": f"{spk} ({gender}, {corpus}) — {state_lbl}/{raw_emo} [{clip_id}]",
                                "path": wav_p,
                            }
                            by_source["en_test"][safe_key] = entry
                            items.append({k: v for k, v in entry.items() if k != "path"})
                break

        _STREAMLIT_CATALOG_CACHE = by_source
        _STREAMLIT_LIST_CACHE = items
        return by_source, items


def resolve_recording_path(source: str, filename: str) -> Path | None:
    """Safely resolve a recording path from allowlisted local or Streamlit catalogs."""
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".wav"):
        return None
    if source == "custom":
        p = RECORDINGS_DIR / safe_name
        return p if p.exists() and p.is_file() else None
    if source == "demo_wav":
        p = DEMO_WAVS_DIR / safe_name
        return p if p.exists() and p.is_file() else None
    if source in ("indian_local", "iitkgp_test", "en_test"):
        by_source, _ = _load_streamlit_catalog()
        rec = by_source.get(source, {}).get(safe_name)
        if rec is not None:
            p = rec["path"]
            return p if p.exists() and p.is_file() else None
    return None


def get_recording_metadata(source: str, filename: str) -> dict[str, Any] | None:
    """Return catalog metadata (language/emotion/speaker) if available."""
    safe_name = Path(filename).name
    if safe_name != filename:
        return None
    if source in ("indian_local", "iitkgp_test", "en_test"):
        by_source, _ = _load_streamlit_catalog()
        rec = by_source.get(source, {}).get(safe_name)
        if rec is not None:
            return {k: v for k, v in rec.items() if k != "path"}
    return None


def list_all_recordings() -> list[dict[str, Any]]:
    """List all playable WAVs from custom, demo/wavs, and Streamlit test/consented catalogs."""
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
            lang = "HI" if p.name.lower().startswith(("iitkgp_", "hi_")) else "EN"
            items.append(
                {
                    "filename": p.name,
                    "source": source,
                    "duration_sec": dur,
                    "language": lang,
                    "emotion": "",
                    "speaker": "",
                    "clip_type": source,
                    "label": f"{p.name} ({dur}s)",
                }
            )
    _, st_items = _load_streamlit_catalog()
    items.extend(st_items)
    return items


def _load_ema_alpha_distress() -> float | None:
    cfg_file = MODELS_DIR / "ensemble_config.json"
    if cfg_file.exists():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        val = cfg.get("ema_alpha_distress")
        if val is not None:
            return float(val)
    return None


class RealtimeVADSegmenter:
    """Fast frame-level RMS+ZCR VAD endpointing on 16 kHz mono float32 stream."""

    def __init__(
        self,
        sample_rate: int = SR_16K,
        silence_ms: int = 750,
        min_speech_ms: int = 450,
        max_utterance_ms: int = 15_000,
    ) -> None:
        self.sr = sample_rate
        self.frame_samples = int(self.sr * 0.02)  # 20 ms = 320 samples
        self.set_silence_ms(silence_ms)
        self.min_speech_samples = int(self.sr * (min_speech_ms / 1000.0))
        self.max_utterance_samples = max(int(self.sr * (max_utterance_ms / 1000.0)), self.min_speech_samples)
        self._noise_rms = 0.004
        self._pending = np.empty(0, dtype=np.float32)
        self._utterance_frames: list[np.ndarray] = []
        self._utterance_samples = 0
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
        self._utterance_samples = 0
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
                self._utterance_samples += len(frame)
                if self._utterance_samples >= self.max_utterance_samples:
                    completed.append(np.concatenate(self._utterance_frames).astype(np.float32))
                    self._utterance_frames.clear()
                    self._utterance_samples = 0
                    self._in_speech = False
                    self._speech_samples = 0
                    self._silence_samples = 0
            elif self._in_speech:
                self._silence_samples += len(frame)
                self._utterance_frames.append(frame)
                self._utterance_samples += len(frame)
                if (
                    self._silence_samples >= self.silence_samples_req
                    or self._utterance_samples >= self.max_utterance_samples
                ):
                    if self._speech_samples >= self.min_speech_samples:
                        completed.append(np.concatenate(self._utterance_frames).astype(np.float32))
                    self._utterance_frames.clear()
                    self._utterance_samples = 0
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
        self._utterance_samples = 0
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        return utt


class EQlizerRuntime:
    """Singleton holder for the loaded v7.0 ONNX ensemble, openSMILE, priors, and isolated DB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        stack = load_runtime_stack(MODELS_DIR, n_threads=2, require_artifact_hashes=False)
        self.gate_cfg = load_runtime_gate_config(MODELS_DIR, fallback_sweep_json=OPERATING_POINT_PATH)
        self.priors = stack.priors
        self.predictor = stack.predictor
        self.model_name = stack.model_label
        self.model_version = stack.model_version
        self.dsp_schema = stack.dsp_schema
        self.ema_alpha_distress = _load_ema_alpha_distress()
        self.egemaps_extractor = stack.egemaps_extractor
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
                ema_alpha_distress=self.ema_alpha_distress,
                apply_dsp=True,
            )
            t = np.arange(_ONE_SEC_SAMPLES_8K, dtype=np.float32) / float(SR_8K)
            dummy = (0.02 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            lats: list[float] = []
            try:
                for _ in range(n_windows):
                    out = sess.step_1s(dummy)
                    lats.append(round(float(out.observation.latency_ms), 2))
            finally:
                sess.close()
            self.warmup_latencies_ms = lats
            self.warmed_up = True
            return list(lats)

    def create_session(self, config: dict[str, Any] | None = None) -> "LiveCallSession":
        return LiveCallSession(runtime=self, config=config or {})

    def get_audit_snapshot(self, limit: int = 25) -> dict[str, Any]:
        now = time.time()
        self.audit_store.flush_audit_buffer()
        with self.audit_store._lock:
            locks = self.audit_store._conn.execute(
                """
                SELECT id, borrower_token, locked_ts_utc, expires_ts_utc,
                       source_call_id, reason_code, lock_mode, policy_version,
                       confirmed_by, resolved_by_supervisor, resolved_ts_utc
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
            crm_events = self.audit_store.get_confirmed_crm_events(limit=limit)
            legal_holds = self.audit_store.get_active_legal_holds(now_ts=now)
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
                        "lock_mode": r[6],
                        "policy_version": r[7],
                        "confirmed_by": r[8],
                        "resolved_by_supervisor": r[9],
                        "resolved_ts_utc": float(r[10]) if r[10] is not None else None,
                        "is_active": bool(
                            r[9] is None and (r[3] is None or float(r[3]) > now)
                        ),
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
                "confirmed_crm_events": crm_events,
                "active_legal_holds": legal_holds,
            }

    def supervisor_resolve_lock(self, borrower_token: str, supervisor_id: str = "SUP-CONSOLE") -> bool:
        return self.audit_store.supervisor_resolve_lock(borrower_token, supervisor_id)

    def reset_demo_audit(self) -> dict[str, int]:
        with self.audit_store._write_tx():
            self.audit_store._pending_audit_rows.clear()
            cur_l = self.audit_store._conn.execute("DELETE FROM locked_accounts")
            cur_la = self.audit_store._conn.execute("DELETE FROM locked_accounts_migration_archive")
            cur_a = self.audit_store._conn.execute("DELETE FROM audit_logs")
            cur_d = self.audit_store._conn.execute("DELETE FROM agent_disputes")
            cur_c = self.audit_store._conn.execute("DELETE FROM confirmed_crm_events")
            cur_h = self.audit_store._conn.execute("DELETE FROM call_legal_holds")
        return {
            "deleted_locks": cur_l.rowcount,
            "deleted_lock_archive": cur_la.rowcount,
            "deleted_audit_logs": cur_a.rowcount,
            "deleted_disputes": cur_d.rowcount,
            "deleted_crm_events": cur_c.rowcount,
            "deleted_legal_holds": cur_h.rowcount,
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


def _crm_spec_to_dict(spec: StagedCrmSpec | None) -> dict[str, Any] | None:
    if spec is None:
        return None
    return {
        "policy_version": spec.policy_version,
        "code": spec.code,
        "endpoint": spec.endpoint,
        "queue_tier": spec.queue_tier,
        "trigger_reason": spec.trigger_reason,
        "dpd_days": spec.dpd_days,
        "hardship_eligible": spec.hardship_eligible,
        "cool_off_days": spec.cool_off_days,
        "callback_sla_hours": spec.callback_sla_hours,
        "soft_lock_ttl_sec": spec.soft_lock_ttl_sec,
        "confirmed_lock_ttl_sec": spec.confirmed_lock_ttl_sec,
        "confirmed_lock_mode": spec.confirmed_lock_mode,
        "policy_eligibility_check_required": spec.policy_eligibility_check_required,
        "prior_lock_id": spec.prior_lock_id,
    }


def _lock_duration_label(
    locked: bool,
    dpd_bucket: int,
    crm_spec: StagedCrmSpec | None = None,
    lock_mode: str | None = None,
) -> str:
    if not locked:
        return "None"
    if lock_mode == "CONFIRMED_HARD_COOLOFF":
        return "7-Day Hard Cool-Off (Confirmed)"
    if lock_mode == "CONFIRMED_PRIORITY_CALLBACK":
        return "24h Priority Callback (Confirmed)"
    if lock_mode == "CONFIRMED_SAME_DAY_REVIEW":
        return "4h Same-Day Specialist Review (Confirmed)"
    if lock_mode == "CONFIRMED_POST_THRESHOLD_REVIEW":
        return "72h Post-NPA Hardship Review (Confirmed)"

    code = crm_spec.code if crm_spec is not None else None
    if code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING":
        return "Existing Cross-Call Lock (Specialist Routing)"
    if code == "STAGE_POST_THRESHOLD_HARDSHIP_REVIEW" or dpd_bucket > 90:
        return "Soft 24h Lock -> 72h Post-NPA Review (DPD >90)"
    if code == "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW" or dpd_bucket >= 89:
        return "Soft 4h Lock -> 4h Same-Day Review (DPD 89-90)"
    if code == "STAGE_PRIORITY_HARDSHIP_CALLBACK" or dpd_bucket >= 80:
        return "Soft 24h Lock -> 24h Priority Callback (DPD 80-88)"
    return "Soft 24h Bot Lock -> 7d Cool-Off (1-Click Confirm)"


def _build_agent_directive(
    action: str,
    rule_id: str,
    latched: bool,
    hardship_eligible: bool,
    dpd_bucket: int,
    reason_codes: tuple[str, ...] | list[str] = (),
) -> str:
    trigger = extract_trigger_reason(tuple(reason_codes)) if reason_codes else rule_id
    if rule_id == "R-CONSENT" or action == "NO_INFERENCE_HUMAN_QUEUE":
        if latched:
            return (
                f"DPDP §6(4) CONSENT WITHDRAWN (PRIOR {trigger or 'LATCH'} PRESERVED): "
                "Halt affect inference immediately, honor active safety handoff, and transfer to human queue."
            )
        return (
            "DPDP §6(4) CONSENT WITHDRAWN: Halt affect inference immediately, "
            "inform borrower politely, and transfer to standard human queue."
        )
    if rule_id == "R-HOURS" or action == "BLOCK_OUTSIDE_CALLING_WINDOW":
        return (
            "RBI CALLING WINDOW VIOLATION: Do not discuss EMI or collections. "
            "Apologise for the timing and close the call immediately."
        )
    if trigger == "R-PERSISTENT-UNCERTAINTY":
        return (
            "LOW-SNR QUALITY HANDOFF (TIER2_LOW_SNR_QA, NO ACCOUNT LOCK): Heavy line noise prevented "
            "reliable audio checks. Pause collections and offer a clearer-line human callback."
        )
    if trigger == "R-CORRUPT-STATE":
        return (
            "TELEMETRY FALLBACK HANDOFF (TIER2_TECH_FALLBACK, NO ACCOUNT LOCK): Audio telemetry fault "
            "triggered fail-closed handoff. Connect borrower cleanly to a human representative."
        )
    if trigger == "R-DEESCALATION-FAILED":
        return (
            "SUPERVISOR WARM TRANSFER (TIER1_SUPERVISOR_ESCALATION, NO ACCOUNT LOCK): Sustained elevated "
            "frustration/anger did not de-escalate. Pause payment asks and warm-transfer to a senior supervisor."
        )
    if latched or trigger in ("R-DISTRESS", "R-ACCOUNT-LOCK"):
        if hardship_eligible and dpd_bucket <= 90:
            return (
                "HARD SAFETY LATCH ACTIVE (ZERO PAYMENT DEMANDS): Express calm empathy, "
                "stop all EMI/urgency asks, stage hardship restructuring / specialist callback, "
                "and close the collections ask."
            )
        return (
            "HARD SAFETY LATCH ACTIVE (ZERO PAYMENT DEMANDS): Express calm empathy, "
            "stop all EMI/urgency asks, and arrange a warm human care specialist callback."
        )
    if rule_id == "R-DISTRESS-CANDIDATE":
        return "ELEVATED DISTRESS SIGNAL: Slow pace, soften tone, verify borrower comfort."
    if rule_id == "R-UNCERTAIN-AUDIO":
        return "LOW AUDIO CLARITY: Speak clearly and ask a simple clarifying question."
    if action == "offer a restructuring option" or rule_id == "R-HARDSHIP":
        if hardship_eligible and dpd_bucket <= 90:
            return (
                "RESIGNED / HARDSHIP SIGNAL (R-HARDSHIP): Acknowledge difficulty and mention "
                "policy-approved restructuring options."
            )
        return (
            "RESIGNED / HARDSHIP SIGNAL (R-HARDSHIP): Acknowledge difficulty and log a "
            "credit-review hardship callback (policy eligibility / DPD >90 check required)."
        )
    if action == "slow down and empathise" or rule_id == "R-ELEVATED":
        return "ELEVATED STRESS/ANGER (R-ELEVATED): Slow down, validate concern calmly before discussing next steps."
    return (
        f"NORMAL COLLECTIONS FLOW (DPD {dpd_bucket}): Remain polite and concise; "
        "confirm EMI due awareness or request a Promise-to-Pay (PTP) date."
    )


def _describe_dpd_band(dpd_bucket: int) -> dict[str, Any]:
    if dpd_bucket > 90:
        return {
            "band_label": "Band 4: Post-NPA (>90 DPD)",
            "sla_label": "72-hour post-threshold hardship credit review",
            "expected_code": "STAGE_POST_THRESHOLD_HARDSHIP_REVIEW",
            "expected_lock_mode": "CONFIRMED_POST_THRESHOLD_REVIEW",
            "cool_off_days": None,
            "callback_sla_hours": 72.0,
        }
    if dpd_bucket >= 89:
        return {
            "band_label": "Band 3: NPA Edge (89-90 DPD)",
            "sla_label": "4-hour same-day specialist review",
            "expected_code": "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW",
            "expected_lock_mode": "CONFIRMED_SAME_DAY_REVIEW",
            "cool_off_days": None,
            "callback_sla_hours": 4.0,
        }
    if dpd_bucket >= 80:
        return {
            "band_label": "Band 2: NPA Cliff (80-88 DPD)",
            "sla_label": "24-hour priority hardship callback",
            "expected_code": "STAGE_PRIORITY_HARDSHIP_CALLBACK",
            "expected_lock_mode": "CONFIRMED_PRIORITY_CALLBACK",
            "cool_off_days": None,
            "callback_sla_hours": 24.0,
        }
    return {
        "band_label": "Band 1: Pre-Cliff (0-79 DPD)",
        "sla_label": "7-day cooling-off dialer pause + hardship ticket",
        "expected_code": "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET",
        "expected_lock_mode": "CONFIRMED_HARD_COOLOFF",
        "cool_off_days": 7,
        "callback_sla_hours": None,
    }


def _build_crm_policy_summary(
    ctx: GateContext,
    action: str,
    rule_id: str,
    latched: bool,
    crm_spec: StagedCrmSpec | None,
    crm_confirmed: bool,
    lock_mode: str | None,
) -> dict[str, Any]:
    band = _describe_dpd_band(ctx.dpd_bucket)
    rbi_window = "09:00-18:00 IST" if ctx.loan_type == "microfinance_loan" else "08:00-19:00 IST"
    auto_restructure_allowed = bool(ctx.hardship_eligible and ctx.dpd_bucket <= _DEFAULT_CRM_POLICY.npa_threshold)

    if crm_spec is not None:
        active_code = crm_spec.code
        active_tier = crm_spec.queue_tier
        cool_off = crm_spec.cool_off_days
        sla_hours = crm_spec.callback_sla_hours
        confirmed_mode = crm_spec.confirmed_lock_mode
        elig_check_req = crm_spec.policy_eligibility_check_required
        endpoint = crm_spec.endpoint
    else:
        active_code = None
        active_tier = "NONE"
        cool_off = band["cool_off_days"]
        sla_hours = band["callback_sla_hours"]
        confirmed_mode = band["expected_lock_mode"]
        elig_check_req = not auto_restructure_allowed
        endpoint = None

    return {
        "policy_version": _DEFAULT_CRM_POLICY.policy_version_tag(),
        "loan_type": ctx.loan_type,
        "rbi_calling_window_ist": rbi_window,
        "dpd_days": ctx.dpd_bucket,
        "dpd_band": band["band_label"],
        "dpd_band_sla": band["sla_label"],
        "restructuring_eligible": ctx.hardship_eligible,
        "auto_restructuring_allowed": auto_restructure_allowed,
        "policy_eligibility_check_required": elig_check_req,
        "active_rule_id": rule_id,
        "active_action": action,
        "latched": latched,
        "crm_stage_code": active_code,
        "expected_distress_code": band["expected_code"],
        "queue_tier": active_tier,
        "cool_off_days": cool_off,
        "callback_sla_hours": sla_hours,
        "lock_mode": lock_mode,
        "confirmed_lock_mode": confirmed_mode,
        "crm_confirmed": crm_confirmed,
        "endpoint": endpoint,
    }


def _sanitize_language_mode(val: Any, default: str = "auto") -> str:
    raw = str(val or "").strip().lower()
    return raw if raw in ("auto", "en", "hi") else default


def _sanitize_ist_hour(val: Any, default: float = 11.0) -> float:
    try:
        h = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(h):
        return default
    return max(0.0, min(23.99, h))


def _sanitize_dpd_bucket(val: Any, default: int = 45) -> int:
    try:
        d = int(val)
    except (TypeError, ValueError):
        return default
    return max(0, min(d, 3650))


class LiveCallSession:
    """Thread-safe per-WebSocket-call dual-track session around EQlizer StreamingSession."""

    def __init__(self, runtime: EQlizerRuntime, config: dict[str, Any]) -> None:
        self.runtime = runtime
        self._lock = threading.Lock()
        self.call_id = str(config.get("call_id") or f"call-{uuid.uuid4().hex[:8]}")
        self.account_token = str(config.get("account_token") or "ACCT-DEMO-001").strip() or "ACCT-DEMO-001"
        loan_raw = str(config.get("loan_type") or "general_recovery")
        self.loan_type = loan_raw if loan_raw in ("general_recovery", "microfinance_loan") else "general_recovery"
        self.ist_hour = _sanitize_ist_hour(config.get("ist_hour", 11.0), 11.0)
        self.dpd_bucket = _sanitize_dpd_bucket(config.get("dpd_bucket", 45), 45)
        self.restructuring_eligible = bool(config.get("restructuring_eligible", True))
        self.consent_granted = bool(config.get("consent_granted", True))
        self.agent_muted = bool(config.get("agent_muted", False))
        self.silence_ms = int(config.get("silence_ms", 750))
        self.language_mode = _sanitize_language_mode(config.get("language_mode", "auto"), "auto")
        self.noise_g711 = bool(config.get("noise_g711", False))
        self.noise_babble = bool(config.get("noise_babble", False))
        self.babble_snr_db = _clamp_snr_db(config.get("babble_snr_db", 10.0), 10.0)
        self.agent_speaking = False

        self._pcm_8k_buf = np.empty(0, dtype=np.float32)
        self._noise_rng = np.random.default_rng(42)
        self._noise_phase_sec = 0.0
        self._speech_rms_ema = 0.03
        self.vad = RealtimeVADSegmenter(sample_rate=SR_16K, silence_ms=self.silence_ms)
        self._last_staged_decision: GateDecision | None = None
        self._last_staged_ctx: GateContext | None = None
        self._confirmed_crm_event: dict[str, Any] | None = None

        ctx = GateContext(
            call_id=self.call_id,
            borrower_token=self.account_token,
            loan_type=self.loan_type,  # type: ignore[arg-type]
            ist_hour=self.ist_hour,
            dpd_bucket=self.dpd_bucket,
            hardship_eligible=self.restructuring_eligible,
            consent=ConsentFlags(affect_analysis=self.consent_granted),
        )
        # Keep skip_inference_after_terminal_latch=False so live_console shows real canonical
        # post-latch vocal telemetry using StreamingSession's parallel SSL pool + causal baseline
        # while SafetyGate stays irreversibly latched with zero duplicate SQLite lock writes.
        self._session = StreamingSession(
            ctx=ctx,
            audit_store=self.runtime.audit_store,
            predictor=self.runtime.predictor,
            egemaps_extractor=self.runtime.egemaps_extractor,
            normaliser_priors=self.runtime.priors,
            gate_cfg=self.runtime.gate_cfg,
            ema_alpha_distress=self.runtime.ema_alpha_distress,
            apply_dsp=True,
            skip_inference_after_terminal_latch=False,
        )
        self.last_gate_state: dict[str, Any] = self._build_initial_state()

    def _build_initial_state(self) -> dict[str, Any]:
        gate = self._session.gate
        ctx = self._session.ctx
        latched = bool(gate.latched)
        latched_spec: StagedCrmSpec | None = gate._resolve_latched_spec(ctx) if latched else None
        latch_codes = gate._latch_reason_codes() if latched else ()
        active_lock = self.runtime.audit_store.get_active_lock(self.account_token) if gate.account_locked else None
        lock_mode = active_lock.get("lock_mode") if active_lock else None

        if not ctx.consent.affect_analysis:
            rule_id = "R-CONSENT"
            action = "NO_INFERENCE_HUMAN_QUEUE"
            reason_codes = ("R-CONSENT",) + latch_codes if latched else ("R-CONSENT",)
        elif not is_within_calling_window(ctx.loan_type, ctx.ist_hour):
            rule_id = "R-HOURS"
            action = "BLOCK_OUTSIDE_CALLING_WINDOW"
            reason_codes = ("R-HOURS",) + latch_codes if latched else ("R-HOURS",)
        elif latched:
            rule_id = gate.latch_reason or "R-ACCOUNT-LOCK"
            action = "hand off to a human agent"
            reason_codes = latch_codes
        else:
            rule_id = "R-NORMAL"
            action = "continue"
            reason_codes = ("R-NORMAL",)

        if latched and latched_spec is not None:
            self._last_staged_decision = gate._latched_decision(ctx)
            self._last_staged_ctx = ctx

        return {
            "call_id": self.call_id,
            "account_token": self.account_token,
            "tick_sec": 0.0,
            "arousal": 0.0,
            "valence": 0.0,
            "probs": None,
            "dominant_emotion": "abstain",
            "top_class": "abstain",
            "distress_prob": 0.0,
            "is_voiced": False,
            "abstain": True,
            "abstained": False,
            "latency_ms": 0.0,
            "voiced_ratio": 0.0,
            "snr_db": 0.0,
            "gate_action": action,
            "display_action": action,
            "rule_id": rule_id,
            "reason_codes": list(reason_codes),
            "latched": latched,
            "account_locked": bool(gate.account_locked),
            "prior_lock_reason": gate.prior_lock_reason,
            "queue_tier": latched_spec.queue_tier if latched_spec is not None else "NONE",
            "crm_action": latched_spec.code if latched_spec is not None else None,
            "crm_spec": _crm_spec_to_dict(latched_spec),
            "crm_confirmed": self._confirmed_crm_event is not None,
            "lock_mode": lock_mode,
            "lock_transition_triggered": False,
            "deescalation_windows_active": 0,
            "clarification_cue": None,
            "lock_duration_label": _lock_duration_label(
                bool(gate.account_locked), self.dpd_bucket, latched_spec, lock_mode
            ),
            "consent_granted": bool(ctx.consent.affect_analysis),
            "consent_halted": not bool(ctx.consent.affect_analysis),
            "agent_muted": self.agent_muted,
            "language_mode": self.language_mode,
            "noise_g711": self.noise_g711,
            "noise_babble": self.noise_babble,
            "babble_snr_db": self.babble_snr_db,
            "crm_policy_summary": _build_crm_policy_summary(
                ctx,
                action,
                rule_id,
                latched,
                latched_spec,
                self._confirmed_crm_event is not None,
                lock_mode,
            ),
            "agent_directive": _build_agent_directive(
                action,
                rule_id,
                latched,
                self.restructuring_eligible,
                self.dpd_bucket,
                reason_codes,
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
            if not self.consent_granted or not is_within_calling_window(self.loan_type, self.ist_hour):  # type: ignore[arg-type]
                self.vad.reset()
                return None
            return self.vad.force_flush()

    def reset_acoustic_baseline(self) -> None:
        """Reset only acoustic buffers/PCEN/VAD/EWMA/normaliser for a new speaker clip.

        Preserves compliance context, SafetyGate latch state, and SQLite locks.
        """
        with self._lock:
            self._pcm_8k_buf = np.empty(0, dtype=np.float32)
            self.vad.reset()
            self._session._processor.flush_ram()
            self._session.vad.reset()
            self._session._ema_a = None
            self._session._ema_v = None
            self._session._ema_p = None
            self._session._ema_d = None
            self._session._cb_window.clear()

    def confirm_staged_crm(self, agent_id: str = "AGENT-CONSOLE") -> dict[str, Any]:
        """Execute 1-click human confirmation of the staged StagedCrmSpec via ActionDispatcher."""
        with self._lock:
            if self._last_staged_decision is None or self._last_staged_decision.crm_spec is None:
                raise ValueError("No CRM action is currently staged for this call")
            event = self._session.dispatcher.confirm_crm_action(
                self._session.ctx,
                self._last_staged_decision,
                agent_id=agent_id,
            )
            self._confirmed_crm_event = event
            active_lock = self.runtime.audit_store.get_active_lock(self.account_token)
            lock_mode = active_lock.get("lock_mode") if active_lock else None
            spec = self._last_staged_decision.crm_spec
            self.last_gate_state = {
                **self.last_gate_state,
                "crm_confirmed": True,
                "lock_mode": lock_mode,
                "lock_duration_label": _lock_duration_label(
                    bool(self._session.gate.account_locked),
                    self.dpd_bucket,
                    spec,
                    lock_mode,
                ),
                "crm_policy_summary": _build_crm_policy_summary(
                    self._session.ctx,
                    str(self.last_gate_state.get("gate_action", "hand off to a human agent")),
                    str(self.last_gate_state.get("rule_id", "R-DISTRESS")),
                    bool(self._session.gate.latched),
                    spec,
                    True,
                    lock_mode,
                ),
            }
            return {"event": event, "gate_state": dict(self.last_gate_state)}

    def close(self) -> None:
        with self._lock:
            self._session.close()

    def update_config(self, config: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "loan_type" in config and config["loan_type"] in ("general_recovery", "microfinance_loan"):
                self.loan_type = str(config["loan_type"])
            if "ist_hour" in config:
                self.ist_hour = _sanitize_ist_hour(config["ist_hour"], self.ist_hour)
            if "dpd_bucket" in config:
                self.dpd_bucket = _sanitize_dpd_bucket(config["dpd_bucket"], self.dpd_bucket)
            if "restructuring_eligible" in config:
                self.restructuring_eligible = bool(config["restructuring_eligible"])
            if "silence_ms" in config:
                try:
                    self.vad.set_silence_ms(int(config["silence_ms"]))
                    self.silence_ms = self.vad.silence_ms
                except (TypeError, ValueError):
                    pass
            if "agent_muted" in config:
                self.agent_muted = bool(config["agent_muted"])
            if "language_mode" in config:
                self.language_mode = _sanitize_language_mode(config["language_mode"], self.language_mode)
            if "noise_g711" in config:
                self.noise_g711 = bool(config["noise_g711"])
            if "noise_babble" in config:
                self.noise_babble = bool(config["noise_babble"])
            if "babble_snr_db" in config:
                self.babble_snr_db = _clamp_snr_db(config["babble_snr_db"], self.babble_snr_db)

            if "consent_granted" in config:
                new_consent = bool(config["consent_granted"])
                if not new_consent and self.consent_granted:
                    self._session.withdraw_consent_now()
                    self._pcm_8k_buf = np.empty(0, dtype=np.float32)
                    self.vad.reset()
                self.consent_granted = new_consent

            self._session.ctx = replace(
                self._session.ctx,
                loan_type=self.loan_type,  # type: ignore[arg-type]
                ist_hour=self.ist_hour,
                dpd_bucket=self.dpd_bucket,
                hardship_eligible=self.restructuring_eligible,
                consent=replace(self._session.ctx.consent, affect_analysis=self.consent_granted),
            )

            gate = self._session.gate
            ctx = self._session.ctx
            latched = bool(gate.latched)
            latched_spec = gate._resolve_latched_spec(ctx) if latched else None
            latch_codes = gate._latch_reason_codes() if latched else ()
            active_lock = self.runtime.audit_store.get_active_lock(self.account_token) if gate.account_locked else None
            lock_mode = active_lock.get("lock_mode") if active_lock else None

            if not self.consent_granted:
                rule_id = "R-CONSENT"
                action = "NO_INFERENCE_HUMAN_QUEUE"
                reason_codes = ("R-CONSENT",) + latch_codes if latched else ("R-CONSENT",)
                self.last_gate_state = {
                    **self.last_gate_state,
                    "gate_action": action,
                    "display_action": action,
                    "rule_id": rule_id,
                    "reason_codes": list(reason_codes),
                    "latched": latched,
                    "account_locked": bool(gate.account_locked),
                    "queue_tier": latched_spec.queue_tier if latched_spec is not None else "NONE",
                    "crm_action": latched_spec.code if latched_spec is not None else None,
                    "crm_spec": _crm_spec_to_dict(latched_spec),
                    "lock_mode": lock_mode,
                    "lock_duration_label": _lock_duration_label(
                        bool(gate.account_locked), self.dpd_bucket, latched_spec, lock_mode
                    ),
                    "consent_granted": False,
                    "consent_halted": True,
                    "agent_muted": self.agent_muted,
                    "language_mode": self.language_mode,
                    "noise_g711": self.noise_g711,
                    "noise_babble": self.noise_babble,
                    "babble_snr_db": self.babble_snr_db,
                    "crm_policy_summary": _build_crm_policy_summary(
                        ctx,
                        action,
                        rule_id,
                        latched,
                        latched_spec,
                        self._confirmed_crm_event is not None,
                        lock_mode,
                    ),
                    "agent_directive": _build_agent_directive(
                        action,
                        rule_id,
                        latched,
                        self.restructuring_eligible,
                        self.dpd_bucket,
                        reason_codes,
                    ),
                }
            elif not is_within_calling_window(self.loan_type, self.ist_hour):  # type: ignore[arg-type]
                rule_id = "R-HOURS"
                action = "BLOCK_OUTSIDE_CALLING_WINDOW"
                reason_codes = ("R-HOURS",) + latch_codes if latched else ("R-HOURS",)
                self.vad.reset()
                self.last_gate_state = {
                    **self.last_gate_state,
                    "gate_action": action,
                    "display_action": action,
                    "rule_id": rule_id,
                    "reason_codes": list(reason_codes),
                    "latched": latched,
                    "account_locked": bool(gate.account_locked),
                    "queue_tier": latched_spec.queue_tier if latched_spec is not None else "NONE",
                    "crm_action": latched_spec.code if latched_spec is not None else None,
                    "crm_spec": _crm_spec_to_dict(latched_spec),
                    "lock_mode": lock_mode,
                    "lock_duration_label": _lock_duration_label(
                        bool(gate.account_locked), self.dpd_bucket, latched_spec, lock_mode
                    ),
                    "consent_granted": True,
                    "consent_halted": False,
                    "agent_muted": self.agent_muted,
                    "language_mode": self.language_mode,
                    "noise_g711": self.noise_g711,
                    "noise_babble": self.noise_babble,
                    "babble_snr_db": self.babble_snr_db,
                    "crm_policy_summary": _build_crm_policy_summary(
                        ctx,
                        action,
                        rule_id,
                        latched,
                        latched_spec,
                        self._confirmed_crm_event is not None,
                        lock_mode,
                    ),
                    "agent_directive": _build_agent_directive(
                        action,
                        rule_id,
                        latched,
                        self.restructuring_eligible,
                        self.dpd_bucket,
                        reason_codes,
                    ),
                }
            else:
                # Properly restore active or latched state whenever R-CONSENT / R-HOURS clears
                if latched:
                    rule_id = gate.latch_reason or "R-DISTRESS"
                    action = "hand off to a human agent"
                    reason_codes = latch_codes
                else:
                    prev_rule = str(self.last_gate_state.get("rule_id", "R-NORMAL"))
                    if prev_rule in ("R-CONSENT", "R-HOURS"):
                        rule_id = "R-NORMAL"
                        action = "continue"
                        reason_codes = ("R-NORMAL",)
                    else:
                        rule_id = prev_rule
                        action = str(self.last_gate_state.get("gate_action", "continue"))
                        reason_codes = tuple(self.last_gate_state.get("reason_codes") or [rule_id])
                active_spec = latched_spec if latched else (
                    self._last_staged_decision.crm_spec
                    if (self._last_staged_decision is not None and rule_id != "R-NORMAL")
                    else None
                )
                self.last_gate_state = {
                    **self.last_gate_state,
                    "gate_action": action,
                    "display_action": action,
                    "rule_id": rule_id,
                    "reason_codes": list(reason_codes),
                    "latched": latched,
                    "account_locked": bool(gate.account_locked),
                    "queue_tier": latched_spec.queue_tier if latched_spec is not None else self.last_gate_state.get("queue_tier", "NONE"),
                    "crm_action": latched_spec.code if latched_spec is not None else (
                        None if rule_id == "R-NORMAL" else self.last_gate_state.get("crm_action")
                    ),
                    "crm_spec": _crm_spec_to_dict(latched_spec) if latched else (
                        None if rule_id == "R-NORMAL" else self.last_gate_state.get("crm_spec")
                    ),
                    "lock_mode": lock_mode,
                    "lock_duration_label": _lock_duration_label(
                        bool(gate.account_locked), self.dpd_bucket, latched_spec, lock_mode
                    ),
                    "consent_granted": True,
                    "consent_halted": False,
                    "agent_muted": self.agent_muted,
                    "language_mode": self.language_mode,
                    "noise_g711": self.noise_g711,
                    "noise_babble": self.noise_babble,
                    "babble_snr_db": self.babble_snr_db,
                    "crm_policy_summary": _build_crm_policy_summary(
                        ctx,
                        action,
                        rule_id,
                        latched,
                        active_spec,
                        self._confirmed_crm_event is not None,
                        lock_mode,
                    ),
                    "agent_directive": _build_agent_directive(
                        action,
                        rule_id,
                        latched,
                        self.restructuring_eligible,
                        self.dpd_bucket,
                        reason_codes,
                    ),
                }
            return dict(self.last_gate_state)

    def ingest_16k_pcm(self, raw_bytes: bytes) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        """Dual-track ingestion of continuous 16 kHz int16 PCM bytes.

        Returns `(ticks_1hz, completed_utterances_16k)`.
        If `agent_speaking` is True, drops frames immediately (zero-echo protection).
        If DPDP consent is withdrawn or RBI calling window is closed, Track B VAD
        never buffers utterances for external STT.
        """
        with self._lock:
            if self.agent_speaking:
                return [], []

            pcm_16k = pcm16k_bytes_to_float32(raw_bytes)
            if len(pcm_16k) == 0:
                return [], []

            pcm_8k = downsample_16k_to_8k(pcm_16k)
            if self.noise_g711 or self.noise_babble:
                raw_rms = float(np.sqrt(np.mean(pcm_8k * pcm_8k) + 1e-12))
                if raw_rms > 0.015:
                    self._speech_rms_ema = 0.85 * self._speech_rms_ema + 0.15 * raw_rms
                pcm_8k = apply_channel_noise_8k(
                    pcm_8k,
                    g711=self.noise_g711,
                    babble=self.noise_babble,
                    babble_snr_db=self.babble_snr_db,
                    rng=self._noise_rng,
                    phase_offset_sec=self._noise_phase_sec,
                    ref_rms=self._speech_rms_ema,
                )
                self._noise_phase_sec += len(pcm_8k) / float(SR_8K)
                vad_pcm_16k = upsample_8k_to_16k(pcm_8k)
            else:
                vad_pcm_16k = pcm_16k

            # Track B: VAD endpointing on 16 kHz stream (strictly gated by DPDP consent & RBI hours)
            if self.consent_granted and is_within_calling_window(self.loan_type, self.ist_hour):  # type: ignore[arg-type]
                utterances = self.vad.push(vad_pcm_16k)
            else:
                self.vad.reset()
                utterances = []

            # Track A: Run 1 Hz EQlizer loop on 8 kHz stream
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

        if dec.crm_spec is not None:
            self._last_staged_decision = dec
            self._last_staged_ctx = self._session.ctx

        rule_id = dec.reason_codes[0] if dec.reason_codes else "R-NORMAL"
        abstained = bool(
            dec.uncertainty_badge
            or "R-UNCERTAIN-AUDIO" in dec.reason_codes
            or "R-PERSISTENT-UNCERTAINTY" in dec.reason_codes
        )
        consent_halted = (not self._session.ctx.consent.affect_analysis) or ("R-CONSENT" in dec.reason_codes)
        is_voiced = bool(
            (not consent_halted)
            and math.isfinite(obs.voiced_ratio)
            and obs.voiced_ratio >= self._session.gate.cfg.min_voiced_ratio
            and "R-SILENCE-WAIT" not in dec.reason_codes
        )
        abstain = bool(abstained or not is_voiced)

        tel_a = _finite_or(obs.arousal, 0.0)
        tel_v = _finite_or(obs.valence, 0.0)
        tel_probs_arr = np.array([_finite_or(p, 0.0) for p in obs.probs], dtype=np.float64)
        p_sum = float(np.sum(tel_probs_arr))
        if p_sum > 1e-9:
            tel_probs_arr = tel_probs_arr / p_sum
        tel_distress = (
            _finite_or(obs.distress_prob, 0.0)
            if obs.distress_prob is not None
            else _finite_or(tel_probs_arr[4], 0.0)
        )

        if abstain:
            probs_dict = None
            top_class = "abstain"
            distress_prob = 0.0 if not is_voiced else tel_distress
        else:
            probs_dict = {
                name: round(_finite_or(tel_probs_arr[i], 0.0), 4)
                for i, name in enumerate(STATE_NAMES)
            }
            if hasattr(self.runtime.predictor, "predict_discrete_class"):
                top_idx = int(self.runtime.predictor.predict_discrete_class(tel_probs_arr))
            else:
                top_idx = int(np.argmax(tel_probs_arr))
            top_class = STATE_NAMES[top_idx]
            distress_prob = tel_distress

        active_lock = self.runtime.audit_store.get_active_lock(self.account_token) if dec.account_locked_sqlite else None
        lock_mode = active_lock.get("lock_mode") if active_lock else None
        crm_spec_dict = _crm_spec_to_dict(dec.crm_spec)

        total_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "call_id": self.call_id,
            "account_token": self.account_token,
            "tick_sec": float(obs.t_sec),
            "arousal": round(tel_a, 4),
            "valence": round(tel_v, 4),
            "probs": probs_dict,
            "dominant_emotion": top_class,
            "top_class": top_class,
            "distress_prob": round(distress_prob, 4),
            "is_voiced": is_voiced,
            "abstain": abstain,
            "abstained": abstained,
            "latency_ms": round(max(float(obs.latency_ms), total_ms), 2),
            "voiced_ratio": round(_finite_or(obs.voiced_ratio, 0.0), 3),
            "snr_db": round(_finite_or(obs.snr_db, 0.0), 2),
            "gate_action": dec.action,
            "display_action": out.display_action,
            "rule_id": rule_id,
            "reason_codes": list(dec.reason_codes),
            "latched": bool(dec.latched_in_call),
            "account_locked": bool(dec.account_locked_sqlite),
            "prior_lock_reason": self._session.gate.prior_lock_reason,
            "queue_tier": dec.queue_tier,
            "crm_action": dec.crm_staged_action,
            "crm_spec": crm_spec_dict,
            "crm_confirmed": self._confirmed_crm_event is not None,
            "lock_mode": lock_mode,
            "lock_transition_triggered": bool(dec.lock_transition_triggered),
            "deescalation_windows_active": int(dec.deescalation_windows_active),
            "clarification_cue": dec.clarification_cue,
            "lock_duration_label": _lock_duration_label(
                bool(dec.account_locked_sqlite), self.dpd_bucket, dec.crm_spec, lock_mode
            ),
            "consent_granted": bool(self._session.ctx.consent.affect_analysis),
            "consent_halted": consent_halted,
            "agent_muted": self.agent_muted,
            "language_mode": self.language_mode,
            "noise_g711": self.noise_g711,
            "noise_babble": self.noise_babble,
            "babble_snr_db": self.babble_snr_db,
            "crm_policy_summary": _build_crm_policy_summary(
                self._session.ctx,
                dec.action,
                rule_id,
                bool(dec.latched_in_call),
                dec.crm_spec,
                self._confirmed_crm_event is not None,
                lock_mode,
            ),
            "agent_directive": _build_agent_directive(
                dec.action,
                rule_id,
                dec.latched_in_call,
                self.restructuring_eligible,
                self.dpd_bucket,
                dec.reason_codes,
            ),
        }
        self.last_gate_state = payload
        return dict(payload)
