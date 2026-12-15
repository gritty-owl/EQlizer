"""Zero-Dependency Offline Web Backend for EQlizer v7.0 Dynamic Copilot & CRM Cockpit.

Serves `demo/web/` and exposes real-time REST endpoints backed by:
- `runtime/loader.py` + `StreamingSession` (or zero-CPU dynamic traces under `--cached`)
- `runtime/policy_engine.py` (`SafetyGate`) & `runtime/crm_policy.py`
- `runtime/audit_store.py` (SQLite WAL Schema v3) & `runtime/dispatcher.py`
- `outbox_relay/worker.py` (`OutboxRelayWorker` + `CircuitBreaker`)
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import mimetypes
import threading
import time
import uuid
from dataclasses import dataclass, field, replace as dc_replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import scipy.signal as sig
import soundfile as sf

from demo.dynamic_scenarios import (
    DYNAMIC_SCENARIOS,
    DynamicScenarioDef,
    ScenarioPhase,
    get_scenario,
    phase_for_second,
    scenario_to_dict,
    synthesize_dynamic_scenario_audio,
)
from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import compute_bfsi_roi_economics
from outbox_relay import CircuitBreaker, OutboxRelayWorker, RelayResult
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec, sanitize_headroom_8k
from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import CrmPolicyConfig, POLICY_VERSION
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import (
    ConsentFlags,
    DEFAULT_MODEL_VERSION,
    GateContext,
    IdempotencyConflictError,
    LoanType,
    LockStateConflictError,
    STATE_NAMES,
    WindowObservation,
)
from runtime.stream_engine import StepOutput, StreamingSession


def _pcm_to_wav_bytes(pcm: np.ndarray, sr: int = SR_8K) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(pcm, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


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


class _ConfigurableDemoTransport:
    """In-process CRM webhook transport supporting OK, transient 503, and permanent 422 simulation."""

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.sent_requests: list[dict[str, Any]] = []

    def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
        rec = {
            "event_id": event.get("id"),
            "endpoint": event.get("endpoint"),
            "headers": dict(headers),
            "mode": self.mode,
        }
        if self.mode == "retry_503":
            rec["outcome"] = "HTTP 503 Service Unavailable (retryable)"
            self.sent_requests.append(rec)
            return RelayResult(ok=False, error="HTTP 503 Service Unavailable", permanent=False)
        if self.mode == "perm_422":
            rec["outcome"] = "HTTP 422 Unprocessable Entity (permanent)"
            self.sent_requests.append(rec)
            return RelayResult(ok=False, error="HTTP 422 Invalid CRM Payload", permanent=True)
        ext_ref = f"CRM-LIVE-{event.get('id')}"
        rec["outcome"] = f"200 OK ({ext_ref})"
        self.sent_requests.append(rec)
        return RelayResult(ok=True, external_crm_ref=ext_ref)


@dataclass
class ActiveWebSession:
    session_id: str
    ctx: GateContext
    sess: StreamingSession
    policy_cfg: CrmPolicyConfig
    retain_crm_hold: bool
    scenario: DynamicScenarioDef | None
    codec_mode: str
    use_cached_trace: bool
    trace_rows: list[dict]
    trace_cursor: int = 0
    stitched_pcm: np.ndarray | None = None
    pcm_cursor_sec: int = 0
    audio_provenance: str = ""
    history: list[dict] = field(default_factory=list)
    last_out: StepOutput | None = None
    peak_out: StepOutput | None = None
    peak_sev: int = -1
    last_confirmed_event: dict | None = None


class WebDemoApp:
    """Stateful thread-safe coordinator bridging the offline web UI and EQlizer runtime."""

    def __init__(
        self,
        root: Path | None = None,
        db_path: Path | str | None = None,
        cached_only: bool = False,
    ) -> None:
        self.root = (root or Path(__file__).resolve().parents[1]).resolve()
        self.web_dir = self.root / "demo" / "web"
        self.cached_only = bool(cached_only)
        self.db_path = Path(db_path) if db_path is not None else (self.root / "demo" / "eqlizer_web_demo.db")
        self.store = DPDPAuditStore(self.db_path)
        self.circuit_breaker = CircuitBreaker(failure_threshold=5, cooldown_sec=30.0)
        self._lock = threading.RLock()
        self._sessions: dict[str, ActiveWebSession] = {}
        self._call_seq = 0
        self._amrnb_ok = has_amrnb_encoder()

        self.base_gate_cfg = load_runtime_gate_config(
            self.root / "models",
            fallback_sweep_json=self.root / "eval" / "operating_point_sweep.json",
        )
        self.predictor = None
        self.eg_ext = None
        self.priors = None
        self.model_label = "Dynamic Real-Profile Trace Replay (0 ms CPU inference)"
        self.model_version = f"{DEFAULT_MODEL_VERSION}-cached"
        self.license_tier = "research_nc"

        if not self.cached_only:
            self._try_load_live_models()

        dyn_p = self.root / "demo" / "dynamic_cached_traces.json"
        self.dynamic_traces: dict[str, dict] = (
            json.loads(dyn_p.read_text(encoding="utf-8")) if dyn_p.exists() else {}
        )
        swp_p = self.root / "eval" / "operating_point_sweep.json"
        self.heldout_sweep_res = (
            json.loads(swp_p.read_text(encoding="utf-8")).get("held_out_test_result", {}) if swp_p.exists() else {}
        )
        c2_p = self.root / "eval" / "call_sim_v2_results.json"
        self.call_sim_v2 = json.loads(c2_p.read_text(encoding="utf-8")) if c2_p.exists() else {}

    def _try_load_live_models(self) -> None:
        mdir = self.root / "models"
        dual_file = mdir / "dual_branch_fp32.onnx"
        cfg_file = mdir / "ensemble_config.json"
        tier0_file = mdir / "tier0_egemaps_fp32.onnx"
        priors_file = mdir / "priors_egemaps_8k.npz"

        if dual_file.exists() and cfg_file.exists():
            stack = load_runtime_stack(mdir, n_threads=2)
            self.predictor = stack.predictor
            self.eg_ext = stack.egemaps_extractor
            self.priors = stack.priors
            self.base_gate_cfg = stack.gate_cfg
            self.model_label = stack.model_label
            self.model_version = stack.model_version
            self.license_tier = stack.license_tier
            return

        if priors_file.exists():
            d = np.load(priors_file)
            self.priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
        if tier0_file.exists():
            self.predictor = OnnxTier0Predictor(tier0_file, n_threads=2)
            self.eg_ext = OpenSmileEGemapsExtractor(SR_8K)
            self.model_label = "Tier-0 ONNX FP32 (eGeMAPS 93-d MLP)"
            self.model_version = DEFAULT_MODEL_VERSION

    def close(self) -> None:
        with self._lock:
            for item in self._sessions.values():
                try:
                    item.sess.close()
                except Exception:
                    pass
            self._sessions.clear()
            self.store.close()

    def _serialize_step(
        self,
        out: StepOutput,
        phase: ScenarioPhase | None,
        active_lock: dict | None,
    ) -> dict[str, Any]:
        obs = out.observation
        dec = out.decision
        d_prob = obs.distress_prob if obs.distress_prob is not None else obs.probs[4]
        probs_dict = {STATE_NAMES[i]: round(float(obs.probs[i]), 4) for i in range(5)}
        return {
            "observation": {
                "t_sec": float(obs.t_sec),
                "voiced_ratio": round(float(obs.voiced_ratio), 4),
                "pause_ratio": round(float(obs.pause_ratio), 4),
                "snr_db": round(float(obs.snr_db), 2),
                "arousal": round(float(obs.arousal), 4),
                "valence": round(float(obs.valence), 4),
                "distress_prob": round(float(d_prob), 4),
                "latency_ms": round(float(obs.latency_ms), 2),
                "probs": probs_dict,
            },
            "decision": {
                "action": dec.action,
                "display_action": out.display_action,
                "reason_codes": list(dec.reason_codes),
                "latched_in_call": bool(dec.latched_in_call),
                "account_locked_sqlite": bool(dec.account_locked_sqlite),
                "queue_tier": dec.queue_tier,
                "uncertainty_badge": bool(dec.uncertainty_badge),
                "crm_staged_action": dec.crm_staged_action,
                "clarification_cue": dec.clarification_cue,
                "policy_eligibility_check_required": bool(dec.policy_eligibility_check_required),
                "deescalation_windows_active": int(dec.deescalation_windows_active),
                "lock_transition_triggered": bool(dec.lock_transition_triggered),
                "crm_spec": dataclasses.asdict(dec.crm_spec) if dec.crm_spec is not None else None,
            },
            "handoff_packet": dataclasses.asdict(out.handoff_packet) if out.handoff_packet is not None else None,
            "phase": dataclasses.asdict(phase) if phase is not None else None,
            "active_lock": active_lock,
        }

    def get_store_snapshot(self, borrower_token: str | None = None) -> dict[str, Any]:
        with self._lock:
            self.store.flush_audit_buffer()
            logs = self.store.get_recent_logs(limit=15)
            crm_events = self.store.get_confirmed_crm_events(limit=20)
            pending = self.store.get_pending_outbox_events(limit=100)
            holds = self.store.get_active_legal_holds()
            with self.store._lock:
                lock_rows = self.store._conn.execute(
                    """
                    SELECT id, borrower_token, locked_ts_utc, expires_ts_utc, source_call_id,
                           reason_code, lock_mode, policy_version, confirmed_by,
                           resolved_by_supervisor, resolved_ts_utc
                    FROM locked_accounts
                    ORDER BY id DESC
                    LIMIT 20
                    """
                ).fetchall()
                dispute_rows = self.store._conn.execute(
                    """
                    SELECT id, ts_utc, call_id, borrower_token, dispute_reason,
                           cleared_uncertainty_hold, disputed_reason, disputed_by
                    FROM agent_disputes
                    ORDER BY id DESC
                    LIMIT 15
                    """
                ).fetchall()
            locks = [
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
                }
                for r in lock_rows
            ]
            disputes = [
                {
                    "id": int(r[0]),
                    "ts_utc": float(r[1]),
                    "call_id": r[2],
                    "borrower_token": r[3],
                    "dispute_reason": r[4],
                    "cleared_uncertainty_hold": bool(r[5]),
                    "disputed_reason": r[6],
                    "disputed_by": r[7],
                }
                for r in dispute_rows
            ]
            active_lock_for_token = self.store.get_active_lock(borrower_token) if borrower_token else None
            return {
                "audit_logs": logs,
                "confirmed_crm_events": crm_events,
                "pending_outbox_count": len(pending),
                "active_legal_holds": holds,
                "locks": locks,
                "disputes": disputes,
                "active_lock_for_token": active_lock_for_token,
                "circuit_open": self.circuit_breaker.is_open(),
            }

    def bootstrap_payload(self) -> dict[str, Any]:
        sc_list = []
        for sc in DYNAMIC_SCENARIOS:
            d = scenario_to_dict(sc)
            b = self.dynamic_traces.get(sc.scenario_id, {})
            d["provenance"] = b.get("provenance", "v7.0-measured-profile")
            sc_list.append(d)

        return {
            "engine": {
                "model_label": self.model_label,
                "model_version": self.model_version,
                "license_tier": self.license_tier,
                "live_onnx_available": self.predictor is not None,
                "cached_only": self.cached_only,
                "amrnb_available": self._amrnb_ok,
                "policy_version": POLICY_VERSION,
                "gate_cfg": {
                    "tau_distress": self.base_gate_cfg.tau_distress,
                    "tau_hi": self.base_gate_cfg.tau_hi,
                    "k_hits": self.base_gate_cfg.k_hits,
                    "n_window": self.base_gate_cfg.n_window,
                    "max_norm_entropy": self.base_gate_cfg.max_norm_entropy,
                    "entropy_abstain_floor": self.base_gate_cfg.entropy_abstain_floor,
                    "max_abstain_streak": self.base_gate_cfg.max_abstain_streak,
                    "deescalation_max_windows": self.base_gate_cfg.deescalation_max_windows,
                    "deescalation_arousal_drop": self.base_gate_cfg.deescalation_arousal_drop,
                    "min_snr_db": self.base_gate_cfg.min_snr_db,
                    "silence_decay_windows": self.base_gate_cfg.silence_decay_windows,
                },
            },
            "scenarios": sc_list,
            "roi_presets": {
                "heldout_sweep": self.heldout_sweep_res,
                "call_sim_v2": (self.call_sim_v2.get("ears_track_b_50_60s") or {}).get("deployed_gate") or {},
            },
            "store_snapshot": self.get_store_snapshot("SPK_01"),
        }

    def start_session(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._call_seq += 1
            borrower_token = str(body.get("borrower_token") or "SPK_01").strip() or "SPK_01"
            loan_type: LoanType = (
                "microfinance_loan" if body.get("loan_type") == "microfinance_loan" else "general_recovery"
            )
            ist_hour = float(body.get("ist_hour", 11.5))
            dpd_bucket = int(body.get("dpd_bucket", 45))
            hardship_eligible = bool(body.get("hardship_eligible", True))
            consent_affect = bool(body.get("consent_affect", True))
            retain_crm_hold = bool(body.get("retain_crm_hold", False))
            npa_cliff = int(body.get("npa_cliff", 80))
            npa_threshold = int(body.get("npa_threshold", 90))
            cooloff_days = int(body.get("cooloff_days", 7))

            policy_cfg = CrmPolicyConfig(
                npa_cliff=npa_cliff,
                npa_threshold=npa_threshold,
                cooloff_days=cooloff_days,
            )
            gate_cfg = dc_replace(
                self.base_gate_cfg,
                dpd_npa_cliff=policy_cfg.npa_cliff,
                dpd_npa_threshold=policy_cfg.npa_threshold,
                crm_policy=policy_cfg,
            )
            call_id = str(body.get("call_id") or f"CALL-{borrower_token}-{int(time.time()) % 100000}-{self._call_seq}")
            ctx = GateContext(
                call_id=call_id,
                borrower_token=borrower_token,
                loan_type=loan_type,
                ist_hour=ist_hour,
                dpd_bucket=dpd_bucket,
                hardship_eligible=hardship_eligible,
                consent=ConsentFlags(recording=True, affect_analysis=consent_affect),
            )

            scenario_id = body.get("scenario_id")
            scenario = get_scenario(str(scenario_id)) if scenario_id else None
            codec_mode = str(body.get("codec_mode") or (scenario.default_codec if scenario else "G.711 A-law 8 kHz"))
            force_cached = bool(body.get("force_cached", False))

            stitched_pcm = None
            audio_prov = "live_mic_or_upload"
            has_real_all = False
            trace_rows: list[dict] = []
            if scenario is not None:
                stitched_pcm, audio_prov, has_real_all = synthesize_dynamic_scenario_audio(
                    scenario, self.root, codec_mode=codec_mode
                )
                b = self.dynamic_traces.get(scenario.scenario_id, {})
                trace_rows = list(b.get("trace", []))

            use_cached_trace = True
            if scenario is not None and not self.cached_only and not force_cached and self.predictor is not None and has_real_all:
                use_cached_trace = False
            elif scenario is None and not self.cached_only and self.predictor is not None:
                use_cached_trace = False

            sess = StreamingSession(
                ctx=ctx,
                audit_store=self.store,
                predictor=None if use_cached_trace else self.predictor,
                egemaps_extractor=None if use_cached_trace else self.eg_ext,
                normaliser_priors=None if use_cached_trace else self.priors,
                gate_cfg=gate_cfg,
                apply_dsp=(codec_mode == "Clean 8 kHz PCM") if scenario is not None else True,
                skip_inference_after_terminal_latch=False,
            )
            sid = uuid.uuid4().hex[:12]
            item = ActiveWebSession(
                session_id=sid,
                ctx=ctx,
                sess=sess,
                policy_cfg=policy_cfg,
                retain_crm_hold=retain_crm_hold,
                scenario=scenario,
                codec_mode=codec_mode,
                use_cached_trace=use_cached_trace,
                trace_rows=trace_rows,
                stitched_pcm=stitched_pcm,
                audio_provenance=audio_prov,
            )
            self._sessions[sid] = item
            return {
                "session_id": sid,
                "call_id": call_id,
                "borrower_token": borrower_token,
                "policy_version": policy_cfg.policy_version_tag(),
                "use_cached_trace": use_cached_trace,
                "audio_provenance": audio_prov,
                "total_sec": len(trace_rows) if scenario is not None else 0,
                "active_lock": self.store.get_active_lock(borrower_token),
                "store_snapshot": self.get_store_snapshot(borrower_token),
            }

    def _get_session(self, sid: str) -> ActiveWebSession:
        item = self._sessions.get(sid)
        if item is None:
            raise KeyError(f"Unknown session_id={sid!r}")
        return item

    def _record_step_output(self, item: ActiveWebSession, out: StepOutput) -> dict[str, Any]:
        ph = phase_for_second(item.scenario, out.observation.t_sec) if item.scenario is not None else None
        active_lock = self.store.get_active_lock(item.ctx.borrower_token)
        ser = self._serialize_step(out, ph, active_lock)
        item.history.append(ser)
        item.last_out = out
        sev = _decision_severity(out.decision)
        if sev >= item.peak_sev:
            item.peak_sev = sev
            item.peak_out = out
        return ser

    def _replay_one_trace_row(self, item: ActiveWebSession, row: dict) -> StepOutput:
        sess = item.sess
        sess._t_sec += 1.0
        probs = tuple(float(row[s]) for s in STATE_NAMES)
        d_prob = float(row["distress_prob"]) if row.get("distress_prob") is not None else None
        if not sess.ctx.consent.affect_analysis:
            obs = WindowObservation(
                t_sec=sess._t_sec,
                voiced_ratio=0.0,
                pause_ratio=1.0,
                snr_db=0.0,
                arousal=0.0,
                valence=0.0,
                probs=(1.0, 0.0, 0.0, 0.0, 0.0),
                latency_ms=0.0,
                distress_prob=None,
            )
        else:
            obs = WindowObservation(
                t_sec=sess._t_sec,
                voiced_ratio=float(row.get("voiced_ratio", 0.85)),
                pause_ratio=float(row.get("pause_ratio", 0.10)),
                snr_db=float(row["snr_db"]),
                arousal=float(row["arousal"]),
                valence=float(row["valence"]),
                probs=probs,
                latency_ms=0.0,
                distress_prob=d_prob,
            )
        dec = sess.gate.decide(obs, sess.ctx)
        self.store.log_decision(
            sess.ctx,
            dec,
            model_version=self.model_version if item.use_cached_trace else getattr(self.predictor, "model_version", DEFAULT_MODEL_VERSION),
            legal_hold=dec.account_locked_sqlite,
        )
        if (
            dec.latched_in_call
            or dec.action in ("BLOCK_OUTSIDE_CALLING_WINDOW", "NO_INFERENCE_HUMAN_QUEUE")
            or any(rc in dec.reason_codes for rc in ("R-UNCERTAIN-AUDIO", "R-DISTRESS-CANDIDATE"))
        ):
            display_act = dec.action
            sess._last_ui_action = display_act
            sess._last_ui_change_t = sess._t_sec
        elif dec.action != sess._last_ui_action and (sess._t_sec - sess._last_ui_change_t) >= sess.ui_hold_sec:
            display_act = dec.action
            sess._last_ui_action = display_act
            sess._last_ui_change_t = sess._t_sec
        else:
            display_act = sess._last_ui_action

        pkt = (
            sess.dispatcher.build_handoff_packet(sess.ctx, obs, dec)
            if (dec.latched_in_call or dec.crm_staged_action is not None)
            else None
        )
        return StepOutput(obs, dec, pkt, display_act)

    def step_session(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            item = self._get_session(sid)
            if item.scenario is None:
                raise ValueError("Session has no bound dynamic scenario; use /chunk for live mic/WAV streaming.")

            total_len = len(item.trace_rows)
            if item.trace_cursor >= total_len:
                return self._session_progress_payload(item, [])

            if body.get("all"):
                target_end = total_len
            elif body.get("until_phase_end"):
                cur_sec = item.trace_cursor + 1
                cur_ph = phase_for_second(item.scenario, cur_sec)
                target_end = min(total_len, cur_ph.end_sec)
            else:
                count = max(1, int(body.get("count", 1)))
                target_end = min(total_len, item.trace_cursor + count)

            new_frames: list[dict] = []
            while item.trace_cursor < target_end:
                idx = item.trace_cursor
                if not item.use_cached_trace and item.stitched_pcm is not None and (idx + 1) * SR_8K <= len(item.stitched_pcm):
                    chunk = item.stitched_pcm[idx * SR_8K : (idx + 1) * SR_8K]
                    out = item.sess.step_1s(chunk)
                    item.pcm_cursor_sec = idx + 1
                else:
                    out = self._replay_one_trace_row(item, item.trace_rows[idx])
                item.trace_cursor += 1
                new_frames.append(self._record_step_output(item, out))

            self.store.flush_audit_buffer()
            return self._session_progress_payload(item, new_frames)

    def _session_progress_payload(self, item: ActiveWebSession, new_frames: list[dict]) -> dict[str, Any]:
        chosen = (
            item.last_out
            if (item.last_out is not None and item.last_out.decision.latched_in_call)
            else (item.peak_out or item.last_out)
        )
        active_lock = self.store.get_active_lock(item.ctx.borrower_token)
        chosen_ser = (
            self._serialize_step(
                chosen,
                phase_for_second(item.scenario, chosen.observation.t_sec) if item.scenario is not None else None,
                active_lock,
            )
            if chosen is not None
            else None
        )
        latest_ser = item.history[-1] if item.history else None

        next_phase = None
        if item.scenario is not None and item.trace_cursor < len(item.trace_rows):
            next_phase = dataclasses.asdict(phase_for_second(item.scenario, item.trace_cursor + 1))

        return {
            "session_id": item.session_id,
            "frames": new_frames,
            "latest": latest_ser,
            "active_card": chosen_ser,
            "cursor": item.trace_cursor,
            "total_sec": len(item.trace_rows),
            "done": item.scenario is not None and item.trace_cursor >= len(item.trace_rows),
            "next_phase": next_phase,
            "active_lock": active_lock,
            "store_snapshot": self.get_store_snapshot(item.ctx.borrower_token),
        }

    def push_audio_chunk(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            item = self._get_session(sid)
            codec_mode = str(body.get("codec_mode") or item.codec_mode)
            if "wav_b64" in body and body["wav_b64"]:
                raw_bytes = base64.b64decode(str(body["wav_b64"]))
                x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                if x.ndim == 2:
                    x = x[:, 0]
                if int(sr) != SR_8K:
                    g = int(np.gcd(int(sr), SR_8K))
                    x = sig.resample_poly(x, SR_8K // g, int(sr) // g).astype(np.float32)
                x = sanitize_headroom_8k(np.asarray(x, dtype=np.float32))
                if codec_mode != "Clean 8 kHz PCM":
                    rng = np.random.default_rng(42)
                    bp = apply_telephony_bandpass_8k(x)
                    if codec_mode == "AMR-NB 4.75k + 10 dB Babble":
                        cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if self._amrnb_ok else g711_alaw_codec(bp)
                        x = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)
                    else:
                        x = g711_alaw_codec(bp)
            elif "pcm_f32" in body:
                x = np.asarray(body["pcm_f32"], dtype=np.float32).reshape(-1)
            else:
                raise ValueError("Expected 'pcm_f32' or 'wav_b64' in /chunk payload")

            if len(x) < SR_8K:
                x = np.pad(x, (0, SR_8K - len(x)))
            n_sec = max(1, len(x) // SR_8K)
            new_frames: list[dict] = []
            for s in range(n_sec):
                out = item.sess.step_1s(x[s * SR_8K : (s + 1) * SR_8K])
                new_frames.append(self._record_step_output(item, out))

            self.store.flush_audit_buffer()
            return self._session_progress_payload(item, new_frames)

    def confirm_session_crm(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            item = self._get_session(sid)
            target_out = (
                item.last_out
                if (item.last_out is not None and item.last_out.decision.latched_in_call)
                else (item.peak_out or item.last_out)
            )
            if target_out is None:
                raise ValueError("No call telemetry streamed yet for this session.")

            confirm_ctx = item.ctx
            if body.get("override_dpd") is not None:
                confirm_ctx = dc_replace(confirm_ctx, dpd_bucket=int(body["override_dpd"]))
            if body.get("override_hardship_eligible") is not None:
                confirm_ctx = dc_replace(confirm_ctx, hardship_eligible=bool(body["override_hardship_eligible"]))

            agent_id = str(body.get("agent_id") or "AGT-COPILOT-01")
            place_hold = True if item.retain_crm_hold else None
            ev = item.sess.dispatcher.confirm_crm_action(
                confirm_ctx,
                target_out.decision,
                agent_id=agent_id,
                place_legal_hold=place_hold,
            )
            item.last_confirmed_event = ev
            return {
                "event": ev,
                "active_lock": self.store.get_active_lock(item.ctx.borrower_token),
                "store_snapshot": self.get_store_snapshot(item.ctx.borrower_token),
            }

    def dispute_session_latch(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            item = self._get_session(sid)
            target_out = item.last_out or item.peak_out
            if target_out is None:
                raise ValueError("No decision available to dispute.")
            reason = str(body.get("dispute_reason") or "Agent verified borrower calm")
            agent_id = str(body.get("agent_id") or "AGT-COPILOT-01")
            res = item.sess.dispatcher.dismiss_false_latch(
                item.ctx,
                target_out.decision,
                dispute_reason=reason,
                agent_id=agent_id,
            )
            return {
                "dispute": res,
                "store_snapshot": self.get_store_snapshot(item.ctx.borrower_token),
            }

    def withdraw_session_consent(self, sid: str) -> dict[str, Any]:
        with self._lock:
            item = self._get_session(sid)
            item.sess.withdraw_consent_now()
            item.ctx = item.sess.ctx
            out_w = item.sess.step_1s(np.zeros(SR_8K, dtype=np.float32))
            frame = self._record_step_output(item, out_w)
            self.store.flush_audit_buffer()
            ram_flush = {
                "ring_filled": int(item.sess.ring._filled),
                "normaliser_voiced_steps": int(item.sess.normaliser._voiced_steps),
                "cb_count": int(item.sess._cb_cnt),
                "ema_cleared": item.sess._ema_a is None and item.sess._ema_d is None,
            }
            payload = self._session_progress_payload(item, [frame])
            payload["ram_flush"] = ram_flush
            return payload

    def supervisor_resolve(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            token = str(body.get("borrower_token") or "").strip()
            sup_id = str(body.get("supervisor_id") or "SUP-COPILOT-01").strip()
            resolved = self.store.supervisor_resolve_lock(token, supervisor_id=sup_id)
            return {
                "resolved": resolved,
                "borrower_token": token,
                "store_snapshot": self.get_store_snapshot(token),
            }

    def dispatch_outbox(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            mode = str(body.get("transport_mode") or "ok")
            tr = _ConfigurableDemoTransport(mode=mode)
            worker = OutboxRelayWorker(
                self.store,
                tr,
                batch_size=25,
                lease_sec=60.0,
                max_attempts=5,
                base_backoff_sec=2.0,
                max_backoff_sec=30.0,
                circuit_breaker=self.circuit_breaker,
            )
            stats = worker.poll_once()
            return {
                "relay_stats": stats,
                "dispatched_requests": tr.sent_requests,
                "circuit_open": self.circuit_breaker.is_open(),
                "store_snapshot": self.get_store_snapshot(body.get("borrower_token")),
            }

    def release_hold(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            call_id = str(body.get("call_id") or "").strip()
            rel_by = str(body.get("released_by") or "DPO-DEMO-01").strip()
            rel_reason = str(body.get("release_reason") or "DPO retention clearance").strip()
            cnt = self.store.release_legal_hold(call_id, released_by=rel_by, release_reason=rel_reason)
            return {
                "released_count": cnt,
                "call_id": call_id,
                "store_snapshot": self.get_store_snapshot(body.get("borrower_token")),
            }

    def erase_dpdp(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if body.get("borrower_token") and not body.get("call_id"):
                res = self.store.erase_borrower(str(body["borrower_token"]).strip())
            else:
                res = self.store.erase_call(str(body.get("call_id") or "").strip())
            return {
                "erase_result": res,
                "store_snapshot": self.get_store_snapshot(body.get("borrower_token")),
            }


def make_handler(app: WebDemoApp):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, path: Path) -> None:
            raw = path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            raw = self.rfile.read(n).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/" or path == "/index.html":
                    return self._send_file(app.web_dir / "index.html")
                if path.startswith("/static/"):
                    rel = path[len("/static/") :]
                    cand = (app.web_dir / rel).resolve()
                    if not cand.is_relative_to(app.web_dir.resolve()) or not cand.is_file():
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found"})
                    return self._send_file(cand)
                if path == "/api/bootstrap":
                    return self._send_json(HTTPStatus.OK, app.bootstrap_payload())
                if path == "/api/store/snapshot":
                    qs = parse_qs(parsed.query)
                    tok = qs.get("borrower_token", [None])[0]
                    return self._send_json(HTTPStatus.OK, app.get_store_snapshot(tok))
                if path.startswith("/api/scenarios/") and path.endswith("/audio"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid scenario audio path"})
                    sc_id = parts[2]
                    qs = parse_qs(parsed.query)
                    codec = qs.get("codec", [None])[0]
                    ph_raw = qs.get("phase_idx", [None])[0]
                    sc = get_scenario(sc_id)
                    ph_list = [int(ph_raw)] if ph_raw is not None else None
                    pcm, prov, has_real = synthesize_dynamic_scenario_audio(
                        sc,
                        app.root,
                        codec_mode=codec or sc.default_codec,
                        phase_indices=ph_list,
                    )
                    wav_bytes = _pcm_to_wav_bytes(pcm, sr=SR_8K)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.send_header("X-Audio-Provenance", prov)
                    self.send_header("X-Has-Real-Audio", "1" if has_real else "0")
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                    return
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except KeyError as exc:
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:
                return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/sessions/start":
                    return self._send_json(HTTPStatus.OK, app.start_session(body))
                if path.startswith("/api/sessions/"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid session route"})
                    sid, action = parts[2], parts[3]
                    if action == "step":
                        return self._send_json(HTTPStatus.OK, app.step_session(sid, body))
                    if action == "chunk":
                        return self._send_json(HTTPStatus.OK, app.push_audio_chunk(sid, body))
                    if action == "confirm":
                        return self._send_json(HTTPStatus.OK, app.confirm_session_crm(sid, body))
                    if action == "dispute":
                        return self._send_json(HTTPStatus.OK, app.dispute_session_latch(sid, body))
                    if action == "withdraw_consent":
                        return self._send_json(HTTPStatus.OK, app.withdraw_session_consent(sid))
                if path == "/api/locks/resolve":
                    return self._send_json(HTTPStatus.OK, app.supervisor_resolve(body))
                if path == "/api/outbox/dispatch":
                    return self._send_json(HTTPStatus.OK, app.dispatch_outbox(body))
                if path == "/api/dpdp/release_hold":
                    return self._send_json(HTTPStatus.OK, app.release_hold(body))
                if path == "/api/dpdp/erase":
                    return self._send_json(HTTPStatus.OK, app.erase_dpdp(body))
                if path == "/api/roi/compute":
                    roi = compute_bfsi_roi_economics(
                        recall=float(body.get("recall", 0.52)),
                        call_far=float(body.get("call_far", 0.03)),
                        r_prevent=float(body.get("r_prevent", 0.10)),
                        false_freeze_slippage_cost_inr=float(body.get("slippage_inr", 0.0)),
                    )
                    return self._send_json(HTTPStatus.OK, roi)
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except (IdempotencyConflictError, LockStateConflictError) as exc:
                return self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error_type": type(exc).__name__, "error": str(exc)},
                )
            except KeyError as exc:
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                return self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_type": type(exc).__name__, "error": str(exc)},
                )
            except Exception as exc:
                return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return _Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: Path | str | None = None,
    cached_only: bool = False,
) -> tuple[ThreadingHTTPServer, WebDemoApp]:
    app = WebDemoApp(db_path=db_path, cached_only=cached_only)
    srv = ThreadingHTTPServer((host, int(port)), make_handler(app))
    return srv, app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EQlizer v7.0 Dynamic Animated Web Cockpit")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--db-path", type=Path, default=None)
    ap.add_argument("--cached", action="store_true", help="Zero-CPU cached dynamic trace replay mode")
    args = ap.parse_args()
    server, web_app = create_server(host=args.host, port=args.port, db_path=args.db_path, cached_only=args.cached)
    print(
        f"EQlizer v7.0 Dynamic Web Cockpit listening at http://{args.host}:{server.server_address[1]} "
        f"(cached={args.cached}, engine={web_app.model_label})"
    )
    if not args.cached and web_app.predictor is None:
        print(
            "[EQlizer] Pretrained ONNX models not found in 'models/' — using cached trace replay. "
            "Download & verify models with: python scripts/fetch_models.py"
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        web_app.close()
