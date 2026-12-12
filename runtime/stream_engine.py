"""End-to-End 1 Hz Offline Streaming Engine for EQlizer v3.1.

Wires RingBuffer8k -> SobbingSafeVADTracker -> PriorClampedNormaliser ->
pluggable Acoustic Backend (Stub / ONNX FP32) -> 3-Window Causal EMA (reset on call_id) ->
SafetyGate v3.1 -> DPDPAuditStore & ActionDispatcher.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from runtime.audio_dsp import (
    CausalTelephonyBandpass8k,
    RingBuffer8k,
    SR_8K,
    SobbingSafeVADTracker,
    WIN_SAMPLES_8K,
)
from runtime.audit_store import DPDPAuditStore
from runtime.dispatcher import ActionDispatcher, HandoffPacket
from runtime.normaliser import PriorClampedNormaliser
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, GateDecision, WindowObservation


class StubAcousticPredictor:
    """Deterministic acoustic-only Day-1 walking-skeleton predictor (replaced by ONNX on Day 3).

    Uses pure pitch/energy/spectral cues (zero ASR) so the walking skeleton responds
    meaningfully to quiet calm speech vs loud stressed/tremor speech on Day 1.
    """

    def predict(
        self,
        win_8k: np.ndarray,
        win_16k: np.ndarray,
        norm_feat_93: np.ndarray,
    ) -> tuple[float, float, tuple[float, float, float, float, float]]:
        rms = float(np.sqrt(np.mean(win_8k * win_8k) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(win_8k)))))
        # Short-term amplitude modulation proxy for vocal tremor/sob burstiness
        frames = win_8k.reshape(25, -1)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        mod_cv = float(np.std(f_rms) / max(np.mean(f_rms), 1e-5))

        arousal = float(np.clip((rms - 0.06) * 5.0 + (zcr - 0.12) * 2.0, -0.95, 0.95))
        valence = float(np.clip(0.35 - 0.9 * max(mod_cv - 0.55, 0.0) - 0.6 * max(arousal - 0.35, 0.0), -0.95, 0.85))

        # Construct smooth 5-class logits from acoustic energy + tremor modulation
        logits = np.array(
            [
                1.8 - 2.0 * max(arousal, 0.0) - 1.5 * max(mod_cv - 0.6, 0.0),
                0.6 + 1.6 * max(arousal, 0.0) - 0.8 * max(mod_cv - 0.9, 0.0),
                0.2 + 2.2 * max(arousal - 0.35, 0.0),
                0.3 + 1.5 * max(-arousal - 0.25, 0.0),
                0.1 + 2.8 * max(mod_cv - 0.65, 0.0) + 1.2 * max(-valence - 0.3, 0.0),
            ],
            dtype=np.float64,
        )
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l)
        return arousal, valence, tuple(float(p) for p in probs)


@dataclass
class StepOutput:
    observation: WindowObservation
    decision: GateDecision
    handoff_packet: HandoffPacket | None
    display_action: str


class StreamingSession:
    """Per-call stateful 1 Hz streaming session with 5 s UI anti-flicker hold."""

    def __init__(
        self,
        ctx: GateContext,
        audit_store: DPDPAuditStore,
        predictor=None,
        egemaps_extractor=None,
        normaliser_priors=None,
        gate_cfg: GateConfig | None = None,
        ema_alpha: float = 0.45,
        ui_hold_sec: float = 5.0,
        apply_dsp: bool = True,
    ) -> None:
        self.ctx = ctx
        self.audit_store = audit_store
        self.dispatcher = ActionDispatcher(audit_store)
        self.ring = RingBuffer8k()
        self.vad = SobbingSafeVADTracker(sr=SR_8K)
        self._bp_filter = CausalTelephonyBandpass8k()
        self.apply_dsp = apply_dsp
        self.normaliser = PriorClampedNormaliser(priors=normaliser_priors)
        self.predictor = predictor or StubAcousticPredictor()
        self.egemaps_extractor = egemaps_extractor
        active_lock = audit_store.get_active_lock(ctx.borrower_token)
        self.gate = SafetyGate(
            cfg=gate_cfg,
            account_locked=(active_lock is not None),
            prior_lock_reason=(active_lock["reason_code"] if active_lock else None),
            prior_lock_id=(active_lock["id"] if active_lock else None),
        )
        self.ema_alpha = ema_alpha
        self.ui_hold_sec = ui_hold_sec
        self._ema_a: float | None = None
        self._ema_v: float | None = None
        self._ema_p: np.ndarray | None = None
        self._ema_d: float | None = None
        self._t_sec: float = 0.0
        self._last_ui_action: str = "continue"
        self._last_ui_change_t: float = -999.0

    def withdraw_consent_now(self) -> None:
        """DPDP §6(4) live mid-call consent kill-switch: zeros RAM & disables inference."""
        from dataclasses import replace

        self.ring.flush()
        self._bp_filter.reset()
        self.ctx = replace(
            self.ctx,
            consent=replace(self.ctx.consent, affect_analysis=False),
        )

    def step_1s(self, chunk_8k: np.ndarray, mono_bleed_warning: bool = False) -> StepOutput:
        t0 = time.perf_counter()
        self._t_sec += 1.0
        if not self.ctx.consent.affect_analysis:
            self.ring.flush()
            obs = WindowObservation(
                t_sec=self._t_sec,
                voiced_ratio=0.0,
                pause_ratio=1.0,
                snr_db=0.0,
                arousal=0.0,
                valence=0.0,
                probs=(1.0, 0.0, 0.0, 0.0, 0.0),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mono_bleed_warning=mono_bleed_warning,
            )
            dec = self.gate.decide(obs, self.ctx)
            self.audit_store.log_decision(self.ctx, dec, legal_hold=dec.account_locked_sqlite)
            pkt = (
                self.dispatcher.build_handoff_packet(self.ctx, obs, dec)
                if (dec.latched_in_call or dec.crm_staged_action is not None)
                else None
            )
            return StepOutput(obs, dec, pkt, dec.action)

        if self.apply_dsp:
            # Causal narrowband bandpass + peak clip guard only (never per-1s-chunk RMS boost,
            # which pumps quiet breathing/pause chunks by +12 dB and corrupts 2.5 s effort dynamics).
            chunk_clean = np.clip(np.asarray(chunk_8k, dtype=np.float32).reshape(-1), -0.98, 0.98)
            chunk_8k = self._bp_filter.process(chunk_clean)
        self.ring.push(chunk_8k)
        needs_16k = hasattr(self.predictor, "wavlm_sess")
        if needs_16k:
            win_8k, win_16k = self.ring.get_window()
        else:
            win_8k = self.ring.get_window_8k()
            win_16k = np.empty(0, dtype=np.float32)
        vad_m = self.vad.analyze_window(win_8k)
        is_voiced = vad_m.voiced_ratio >= self.gate.cfg.min_voiced_ratio

        if self.egemaps_extractor is not None:
            # Avoid 1.5 s / 0.5 s cold-start digital zero-padding distorting openSMILE loudness/voiced stats
            eg_win = (
                self.ring.get_active_filled_8k()
                if (SR_8K // 2 <= self.ring._filled < WIN_SAMPLES_8K)
                else win_8k
            )
            raw_88 = self.egemaps_extractor.extract(eg_win)
        else:
            raw_88 = np.zeros(88, dtype=np.float32)
        norm_93 = self.normaliser.transform(raw_88, is_voiced=is_voiced)

        pred_out = self.predictor.predict(win_8k, win_16k, norm_93)
        if len(pred_out) >= 4:
            a_raw, v_raw, p_raw, d_raw = pred_out[0], pred_out[1], pred_out[2], float(pred_out[3])
        else:
            a_raw, v_raw, p_raw = pred_out[0], pred_out[1], pred_out[2]
            d_raw = None

        p_arr = np.asarray(p_raw, dtype=np.float64)
        raw_finite = (
            math.isfinite(a_raw)
            and math.isfinite(v_raw)
            and p_arr.shape == (5,)
            and bool(np.all(np.isfinite(p_arr)))
            and (d_raw is None or math.isfinite(d_raw))
        )

        if not raw_finite:
            # Propagate corrupt/NaN predictor outputs immediately so SafetyGate fails closed (R-CORRUPT-STATE)
            out_a, out_v, out_p, out_d = a_raw, v_raw, p_arr, d_raw
        elif not is_voiced:
            # Do NOT fold unvoiced/silence windows into the causal speech EMA (prevents 1-2 s breathing
            # pauses mid-sobbing from washing out p_distressed).
            if self._ema_a is not None and self._ema_v is not None and self._ema_p is not None:
                out_a, out_v, out_p, out_d = self._ema_a, self._ema_v, self._ema_p, self._ema_d
            else:
                out_a, out_v, out_p, out_d = a_raw, v_raw, p_arr, d_raw
        elif (
            self._ema_a is None
            or self._ema_v is None
            or self._ema_p is None
            or not math.isfinite(self._ema_a)
            or not math.isfinite(self._ema_v)
            or not bool(np.all(np.isfinite(self._ema_p)))
            or (d_raw is not None and (self._ema_d is None or not math.isfinite(self._ema_d)))
        ):
            self._ema_a, self._ema_v, self._ema_p = a_raw, v_raw, p_arr
            self._ema_d = d_raw
            out_a, out_v, out_p, out_d = self._ema_a, self._ema_v, self._ema_p, self._ema_d
        else:
            al = self.ema_alpha
            self._ema_a = al * a_raw + (1.0 - al) * self._ema_a
            self._ema_v = al * v_raw + (1.0 - al) * self._ema_v
            self._ema_p = al * p_arr + (1.0 - al) * self._ema_p
            self._ema_p = self._ema_p / max(float(np.sum(self._ema_p)), 1e-9)
            if d_raw is not None and self._ema_d is not None:
                self._ema_d = al * d_raw + (1.0 - al) * self._ema_d
            else:
                self._ema_d = d_raw
            out_a, out_v, out_p, out_d = self._ema_a, self._ema_v, self._ema_p, self._ema_d

        obs = WindowObservation(
            t_sec=self._t_sec,
            voiced_ratio=vad_m.voiced_ratio,
            pause_ratio=vad_m.pause_ratio,
            snr_db=vad_m.snr_db,
            arousal=float(np.clip(out_a, -1.0, 1.0)) if math.isfinite(out_a) else float("nan"),
            valence=float(np.clip(out_v, -1.0, 1.0)) if math.isfinite(out_v) else float("nan"),
            probs=tuple(float(x) for x in out_p),
            latency_ms=0.0,
            mono_bleed_warning=mono_bleed_warning,
            distress_prob=(
                float(np.clip(out_d, 0.0, 1.0))
                if (out_d is not None and math.isfinite(out_d))
                else out_d
            ),
        )
        dec = self.gate.decide(obs, self.ctx)
        self.audit_store.log_decision(self.ctx, dec, legal_hold=dec.account_locked_sqlite)

        # 5 s anti-flicker hold for non-latched UI actions (latches & caution alerts bypass hold immediately!)
        if (
            dec.latched_in_call
            or dec.action in ("BLOCK_OUTSIDE_CALLING_WINDOW", "NO_INFERENCE_HUMAN_QUEUE")
            or any(rc in dec.reason_codes for rc in ("R-UNCERTAIN-AUDIO", "R-DISTRESS-CANDIDATE"))
        ):
            display_act = dec.action
            self._last_ui_action = display_act
            self._last_ui_change_t = self._t_sec
        elif dec.action != self._last_ui_action and (self._t_sec - self._last_ui_change_t) >= self.ui_hold_sec:
            display_act = dec.action
            self._last_ui_action = display_act
            self._last_ui_change_t = self._t_sec
        else:
            display_act = self._last_ui_action

        pkt = (
            self.dispatcher.build_handoff_packet(self.ctx, obs, dec)
            if (dec.latched_in_call or dec.crm_staged_action is not None)
            else None
        )
        # Measure full end-to-end 1 Hz latency INCLUDING SafetyGate + SQLite WAL commit + packet dispatch
        from dataclasses import replace as _dc_replace

        lat_ms = (time.perf_counter() - t0) * 1000.0
        obs = _dc_replace(obs, latency_ms=lat_ms)
        return StepOutput(obs, dec, pkt, display_act)
