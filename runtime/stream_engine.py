"""End-to-End 1 Hz Offline Streaming Engine for EQlizer v7.0.

Wires RingBuffer8k -> SobbingSafeVADTracker -> PriorClampedNormaliser ->
Zero-ASR ONNX Ensemble (Stub / ONNX FP32) -> Gated EB Causal Baseline & Causal EMA ->
SafetyGate v3.3 -> DPDPAuditStore & ActionDispatcher.
"""
from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
from runtime.schemas import DEFAULT_MODEL_VERSION, GateContext, GateDecision, WindowObservation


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
class FrameAcousticResult:
    corrupt_pcm: bool
    voiced_ratio: float
    pause_ratio: float
    snr_db: float
    is_voiced: bool
    ran_inference: bool
    raw_finite: bool
    a_raw: float
    v_raw: float
    p_arr: np.ndarray
    d_raw: float | None
    full_window_ready: bool


_PROMOTABLE_LATCH_REASONS: frozenset[str] = frozenset(
    {"R-PERSISTENT-UNCERTAINTY", "R-DEESCALATION-FAILED"}
)


class AcousticFrameProcessor:
    """Shared 8 kHz acoustic framing, VAD, openSMILE, and zero-ASR ONNX inference pipeline."""

    def __init__(
        self,
        predictor=None,
        egemaps_extractor=None,
        normaliser_priors=None,
        apply_dsp: bool = True,
    ) -> None:
        self.ring = RingBuffer8k()
        self.vad = SobbingSafeVADTracker(sr=SR_8K)
        self.bp_filter = CausalTelephonyBandpass8k()
        self.apply_dsp = bool(apply_dsp)
        self.normaliser = PriorClampedNormaliser(priors=normaliser_priors)
        self.predictor = predictor or StubAcousticPredictor()
        self.egemaps_extractor = egemaps_extractor
        self.owns_ssl_pool: bool = False
        self.ssl_pool: ThreadPoolExecutor | None = None
        if getattr(self.predictor, "has_ssl_specialist", False):
            if hasattr(self.predictor, "get_ssl_executor"):
                self.ssl_pool = self.predictor.get_ssl_executor()
                self.owns_ssl_pool = False
            else:
                self.ssl_pool = ThreadPoolExecutor(max_workers=1)
                self.owns_ssl_pool = True

    def flush_ram(self) -> None:
        self.ring.flush()
        self.bp_filter.reset()
        self.normaliser.reset()

    def close(self) -> None:
        pool = getattr(self, "ssl_pool", None)
        owns = getattr(self, "owns_ssl_pool", False)
        self.ssl_pool = None
        self.owns_ssl_pool = False
        if pool is not None and owns:
            pool.shutdown(wait=True)

    def analyze_chunk(
        self,
        chunk_8k: np.ndarray,
        min_voiced_ratio: float,
        *,
        skip_inference_on_silence: bool = True,
        force_skip_inference: bool = False,
    ) -> FrameAcousticResult:
        raw_chunk = np.asarray(chunk_8k, dtype=np.float32)
        if raw_chunk.ndim == 2:
            raw_chunk = raw_chunk[:, 0]
        raw_chunk = raw_chunk.reshape(-1)
        if not np.all(np.isfinite(raw_chunk)):
            self.ring.flush()
            self.bp_filter.reset()
            return FrameAcousticResult(
                corrupt_pcm=True,
                voiced_ratio=float("nan"),
                pause_ratio=0.0,
                snr_db=float("nan"),
                is_voiced=False,
                ran_inference=False,
                raw_finite=False,
                a_raw=float("nan"),
                v_raw=float("nan"),
                p_arr=np.full(5, float("nan"), dtype=np.float64),
                d_raw=None,
                full_window_ready=False,
            )

        if self.apply_dsp:
            chunk_clean = np.clip(raw_chunk, -0.98, 0.98)
            chunk_proc = np.clip(self.bp_filter.process(chunk_clean), -0.9999, 0.9999)
        else:
            chunk_proc = raw_chunk

        self.ring.push(chunk_proc)
        win_8k = self.ring.get_window_8k()
        vad_m = self.vad.analyze_window(win_8k)
        is_voiced = vad_m.voiced_ratio >= min_voiced_ratio
        full_ready = self.ring._filled >= WIN_SAMPLES_8K

        if force_skip_inference or (skip_inference_on_silence and not is_voiced):
            return FrameAcousticResult(
                corrupt_pcm=False,
                voiced_ratio=vad_m.voiced_ratio,
                pause_ratio=vad_m.pause_ratio,
                snr_db=vad_m.snr_db,
                is_voiced=is_voiced,
                ran_inference=False,
                raw_finite=True,
                a_raw=0.0,
                v_raw=0.0,
                p_arr=np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
                d_raw=None,
                full_window_ready=full_ready,
            )

        needs_16k = hasattr(self.predictor, "wavlm_sess") or getattr(self.predictor, "uses_wav16k", False)
        if needs_16k:
            win_8k, win_16k = self.ring.get_window()
        else:
            win_16k = np.empty(0, dtype=np.float32)

        ssl_fut = (
            self.ssl_pool.submit(self.predictor.run_ssl_only, win_16k, win_8k)
            if (self.ssl_pool is not None and hasattr(self.predictor, "run_ssl_only"))
            else None
        )

        if self.egemaps_extractor is not None:
            eg_win = (
                self.ring.get_active_filled_8k()
                if (SR_8K // 2 <= self.ring._filled < WIN_SAMPLES_8K)
                else win_8k
            )
            raw_88 = self.egemaps_extractor.extract(eg_win)
        else:
            raw_88 = np.zeros(88, dtype=np.float32)
        norm_93 = self.normaliser.transform(raw_88, is_voiced=is_voiced)

        if ssl_fut is not None:
            pre_ssl = ssl_fut.result()
            pred_out = self.predictor.predict(win_8k, win_16k, norm_93, precomputed_ssl=pre_ssl)
        else:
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
        return FrameAcousticResult(
            corrupt_pcm=False,
            voiced_ratio=vad_m.voiced_ratio,
            pause_ratio=vad_m.pause_ratio,
            snr_db=vad_m.snr_db,
            is_voiced=is_voiced,
            ran_inference=True,
            raw_finite=raw_finite,
            a_raw=float(a_raw),
            v_raw=float(v_raw),
            p_arr=p_arr,
            d_raw=d_raw,
            full_window_ready=full_ready,
        )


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
        ema_alpha_distress: float | None = None,
        ui_hold_sec: float = 5.0,
        apply_dsp: bool = True,
        skip_inference_on_silence: bool = True,
        skip_inference_after_terminal_latch: bool = True,
    ) -> None:
        self.ctx = ctx
        self.audit_store = audit_store
        self.dispatcher = ActionDispatcher(audit_store)
        self._processor = AcousticFrameProcessor(
            predictor=predictor,
            egemaps_extractor=egemaps_extractor,
            normaliser_priors=normaliser_priors,
            apply_dsp=apply_dsp,
        )
        self.ring = self._processor.ring
        self.vad = self._processor.vad
        self._bp_filter = self._processor.bp_filter
        self.apply_dsp = self._processor.apply_dsp
        self.skip_inference_on_silence = bool(skip_inference_on_silence)
        self.skip_inference_after_terminal_latch = bool(skip_inference_after_terminal_latch)
        self.normaliser = self._processor.normaliser
        self.predictor = self._processor.predictor
        self.egemaps_extractor = self._processor.egemaps_extractor
        active_lock = audit_store.get_active_lock(ctx.borrower_token)
        self.gate = SafetyGate(
            cfg=gate_cfg,
            account_locked=(active_lock is not None),
            prior_lock_reason=(active_lock["reason_code"] if active_lock else None),
            prior_lock_id=(active_lock["id"] if active_lock else None),
        )
        self.ema_alpha = ema_alpha
        self.ema_alpha_distress = ema_alpha_distress
        self.ui_hold_sec = ui_hold_sec
        self._ema_a: float | None = None
        self._ema_v: float | None = None
        self._ema_p: np.ndarray | None = None
        self._ema_d: float | None = None
        cb_max_win = max(int(getattr(self.predictor, "causal_baseline_max_window", 30)), 1)
        self._cb_window: deque[float] = deque(maxlen=cb_max_win)
        self._t_sec: float = 0.0
        self._last_ui_action: str = "continue"
        self._last_ui_change_t: float = -999.0
        self._last_logged_state: tuple[str, tuple[str, ...]] | None = None

    @property
    def _cb_cnt(self) -> int:
        return len(self._cb_window)

    @property
    def _cb_sum(self) -> float:
        return float(sum(self._cb_window))

    @property
    def _ssl_pool(self) -> ThreadPoolExecutor | None:
        return self._processor.ssl_pool

    @_ssl_pool.setter
    def _ssl_pool(self, value: ThreadPoolExecutor | None) -> None:
        self._processor.ssl_pool = value

    @property
    def _owns_ssl_pool(self) -> bool:
        return self._processor.owns_ssl_pool

    @_owns_ssl_pool.setter
    def _owns_ssl_pool(self, value: bool) -> None:
        self._processor.owns_ssl_pool = value

    def close(self) -> None:
        """Release owned SSL pool (if any) and flush buffered audit rows cleanly."""
        proc = getattr(self, "_processor", None)
        if proc is not None:
            proc.close()
        store = getattr(self, "audit_store", None)
        if store is not None and hasattr(store, "flush_audit_buffer"):
            try:
                store.flush_audit_buffer()
            except Exception:
                pass

    def __enter__(self) -> StreamingSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def withdraw_consent_now(self) -> None:
        """DPDP §6(4) live mid-call consent kill-switch: zeros RAM & disables inference."""
        from dataclasses import replace

        if hasattr(self.audit_store, "flush_audit_buffer"):
            self.audit_store.flush_audit_buffer()
        self._processor.flush_ram()
        self._ema_a = None
        self._ema_v = None
        self._ema_p = None
        self._ema_d = None
        self._cb_window.clear()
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
            self.audit_store.log_decision(
                self.ctx,
                dec,
                model_version=getattr(self.predictor, "model_version", DEFAULT_MODEL_VERSION),
                legal_hold=dec.account_locked_sqlite,
            )
            pkt = (
                self.dispatcher.build_handoff_packet(self.ctx, obs, dec)
                if (dec.latched_in_call or dec.crm_staged_action is not None)
                else None
            )
            return StepOutput(obs, dec, pkt, dec.action)

        is_terminal_latched = bool(
            self.gate.latched and self.gate.latch_reason not in _PROMOTABLE_LATCH_REASONS
        )
        frame = self._processor.analyze_chunk(
            chunk_8k,
            min_voiced_ratio=self.gate.cfg.min_voiced_ratio,
            skip_inference_on_silence=self.skip_inference_on_silence,
            force_skip_inference=bool(self.skip_inference_after_terminal_latch and is_terminal_latched),
        )
        if frame.corrupt_pcm:
            obs = WindowObservation(
                t_sec=self._t_sec,
                voiced_ratio=float("nan"),
                pause_ratio=0.0,
                snr_db=float("nan"),
                arousal=float("nan"),
                valence=float("nan"),
                probs=(float("nan"),) * 5,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mono_bleed_warning=mono_bleed_warning,
            )
            dec = self.gate.decide(obs, self.ctx)
            self.audit_store.log_decision(
                self.ctx,
                dec,
                model_version=getattr(self.predictor, "model_version", DEFAULT_MODEL_VERSION),
                legal_hold=dec.account_locked_sqlite,
            )
            self._last_ui_action = dec.action
            self._last_ui_change_t = self._t_sec
            pkt = (
                self.dispatcher.build_handoff_packet(self.ctx, obs, dec)
                if (dec.latched_in_call or dec.crm_staged_action is not None)
                else None
            )
            return StepOutput(obs, dec, pkt, dec.action)

        is_voiced = frame.is_voiced
        if not frame.ran_inference:
            if self._ema_a is not None and self._ema_v is not None and self._ema_p is not None:
                out_a, out_v, out_p, out_d = self._ema_a, self._ema_v, self._ema_p, self._ema_d
            else:
                out_a = 0.0
                out_v = 0.0
                out_p = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                out_d = None
        else:
            a_raw = frame.a_raw
            v_raw = frame.v_raw
            p_arr = frame.p_arr
            d_raw = frame.d_raw
            raw_finite = frame.raw_finite

            if raw_finite and is_voiced and d_raw is not None:
                cb_rho = float(getattr(self.predictor, "causal_baseline_rho", 0.0))
                if cb_rho > 0.0:
                    d_orig = float(d_raw)
                    c_p = min(max(d_orig, 1e-6), 1.0 - 1e-6)
                    lg_d = math.log(c_p / (1.0 - c_p))
                    cb_cnt = len(self._cb_window)
                    if cb_cnt > 0:
                        mean_c = sum(self._cb_window) / float(cb_cnt)
                        w_eb = (cb_rho * cb_cnt) / (1.0 + cb_rho * (cb_cnt - 1.0))
                        mu_pop = float(getattr(self.predictor, "causal_baseline_mu_pop", -3.5))
                        clip_lim = float(getattr(self.predictor, "causal_baseline_clip", 0.80))
                        one_sided = bool(getattr(self.predictor, "causal_baseline_one_sided", True))
                        low_lim = 0.0 if one_sided else -clip_lim
                        delta = max(low_lim, min(clip_lim, mean_c - mu_pop))
                        lg_adj = max(-20.0, min(20.0, lg_d - w_eb * delta))
                        d_raw = 1.0 / (1.0 + math.exp(-lg_adj))
                    gate_p = float(getattr(self.predictor, "causal_baseline_gate_p", 0.25))
                    require_full = bool(getattr(self.predictor, "causal_baseline_warmup_full_window", True))
                    if d_orig < gate_p and (frame.full_window_ready or not require_full):
                        self._cb_window.append(lg_d)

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
                    if self.ema_alpha_distress is not None:
                        al_d = float(self.ema_alpha_distress)
                    elif getattr(self.predictor, "ema_alpha_distress", None) is not None:
                        al_d = float(self.predictor.ema_alpha_distress)
                    else:
                        al_d = al
                    self._ema_d = al_d * d_raw + (1.0 - al_d) * self._ema_d
                else:
                    self._ema_d = d_raw
                out_a, out_v, out_p, out_d = self._ema_a, self._ema_v, self._ema_p, self._ema_d

        obs = WindowObservation(
            t_sec=self._t_sec,
            voiced_ratio=frame.voiced_ratio,
            pause_ratio=frame.pause_ratio,
            snr_db=frame.snr_db,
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
        cur_state = (dec.action, dec.reason_codes)
        is_repeat_routine = bool(
            cur_state == self._last_logged_state
            and dec.reason_codes in (("R-NORMAL",), ("R-SILENCE-WAIT",))
            and not dec.latched_in_call
            and not dec.account_locked_sqlite
            and not dec.lock_transition_triggered
            and dec.crm_staged_action is None
        )
        self.audit_store.log_decision(
            self.ctx,
            dec,
            model_version=getattr(self.predictor, "model_version", DEFAULT_MODEL_VERSION),
            legal_hold=dec.account_locked_sqlite,
            defer_sync=is_repeat_routine,
        )
        self._last_logged_state = cur_state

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
