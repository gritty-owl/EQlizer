"""Deterministic SafetyGate v3.3 for EQlizer.

Model scores never pick actions directly. SafetyGate enforces:
1. Granular DPDP affect-analysis consent (recording != affect analysis), preserving
   latched urgency tier, latch reason provenance, and staged CRM spec if consent is
   withdrawn post-latch.
2. Loan-type RBI calling windows (general_recovery 08:00-19:00, microfinance_loan 09:00-18:00 IST).
3. Irreversible in-call latch (no reset() or unlatch() method exists). Cross-call SQLite
   account locks persist STRICTLY for R-DISTRESS (never for noisy lines, anger/hostility,
   or software telemetry faults).
4. Strict dpd_bucket and active-speech finiteness/bounds validation BEFORE any threshold check;
   corrupt telemetry fails closed in-call (`TIER2_TECH_FALLBACK`, no cross-call borrower lock).
5. Acute distress evaluation BEFORE uncertainty abstention (so breathy sobbing never fails
   open), emitting cautious `slow down and empathise` (`R-DISTRESS-CANDIDATE`) on pre-latch
   hits rather than `continue` (`R-NORMAL`).
6. Bounded uncertainty abstention with val-calibrated `entropy_abstain_floor` (softens for
   1..7 windows; fails closed in-call at window 8 as `TIER2_LOW_SNR_QA` without persisting a
   cross-call account lock) + narrow one-time `R-PERSISTENT-UNCERTAINTY -> R-DISTRESS`
   promotion on subsequent clear acute distress.
7. M=25 voiced-window de-escalation loop escalating in-call to `TIER1_SUPERVISOR_ESCALATION`
   (no automatic 7-day collection freeze moral hazard).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from runtime.crm_policy import (
    CrmPolicyConfig,
    build_crm_policy_config,
    is_valid_dpd_days,
    resolve_crm_spec,
)
from runtime.schemas import GateContext, GateDecision, LoanType, QueueTier, StagedCrmSpec, WindowObservation

CALLING_WINDOWS_IST: dict[LoanType, tuple[float, float]] = {
    "general_recovery": (8.0, 19.0),
    "microfinance_loan": (9.0, 18.0),
}


@dataclass(frozen=True)
class GateConfig:
    tau_distress: float = 0.55
    tau_hi: float = 0.85
    k_hits: int = 3
    n_window: int = 5
    hi_streak_req: int = 2
    quad_streak_req: int = 2
    valence_hi_arousal_thr: float = -0.65
    arousal_hi_thr: float = 0.40
    quiet_distress_valence_thr: float = -0.75
    quad_min_p_distress: float = 0.30
    min_voiced_ratio: float = 0.15
    min_snr_db: float = 5.0
    max_norm_entropy: float = 0.90
    entropy_abstain_floor: float = 0.03
    max_abstain_streak: int = 8
    t_angry: float = 0.45
    t_stressed: float = 0.45
    t_resigned: float = 0.45
    deescalation_max_windows: int = 25
    deescalation_arousal_drop: float = 0.10
    pause_clarify_thr: float = 0.45
    dpd_npa_cliff: int = 80
    dpd_npa_threshold: int = 90
    crm_policy: CrmPolicyConfig | None = None


def is_within_calling_window(loan_type: LoanType, ist_hour: float) -> bool:
    """Validate Indian calling window keyed by loan type (not lender type)."""
    if not math.isfinite(ist_hour) or loan_type not in CALLING_WINDOWS_IST:
        return False
    start_h, end_h = CALLING_WINDOWS_IST[loan_type]
    return start_h <= ist_hour < end_h


def _normalized_entropy(probs: tuple[float, float, float, float, float]) -> float:
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(p)
    return h / math.log(5.0)


def _queue_tier_for_reason(reason: str) -> QueueTier:
    if reason == "R-PERSISTENT-UNCERTAINTY":
        return "TIER2_LOW_SNR_QA"
    if reason == "R-CORRUPT-STATE":
        return "TIER2_TECH_FALLBACK"
    if reason == "R-DEESCALATION-FAILED":
        return "TIER1_SUPERVISOR_ESCALATION"
    return "TIER1_URGENT_DISTRESS"


class SafetyGate:
    """Pure deterministic state machine with an irreversible protection latch.

    By design, NO reset() or unlatch() method exists on this class.
    """

    def __init__(
        self,
        cfg: GateConfig | None = None,
        account_locked: bool = False,
        prior_lock_reason: str | None = None,
        prior_lock_id: int | None = None,
    ) -> None:
        self.cfg: GateConfig = cfg or GateConfig()
        self._crm_cfg: CrmPolicyConfig = build_crm_policy_config(
            self.cfg.dpd_npa_cliff,
            self.cfg.dpd_npa_threshold,
            self.cfg.crm_policy,
        )
        self.latched: bool = bool(account_locked)
        self.account_locked: bool = bool(account_locked)
        self.latch_reason: str | None = "R-ACCOUNT-LOCK" if self.latched else None
        self.prior_lock_reason: str | None = (
            prior_lock_reason
            if (self.latched and prior_lock_reason and prior_lock_reason != "R-ACCOUNT-LOCK")
            else None
        )
        self.prior_lock_id: int | None = prior_lock_id if self.latched else None
        self._latched_spec: StagedCrmSpec | None = None
        self._promoted: bool = False
        self._promoted_from: str | None = None
        self._hist: deque[float] = deque(maxlen=self.cfg.n_window)
        self._hi_streak: int = 0
        self._quad_streak: int = 0
        self._promo_hist: deque[float] = deque(maxlen=self.cfg.n_window)
        self._promo_hi_streak: int = 0
        self._promo_quad_streak: int = 0
        self._abstain_streak: int = 0
        self._deesc_windows: int = 0
        self._deesc_start_arousal: float | None = None

    def _latch(self, reason: str, persist_account_lock: bool) -> None:
        if not self.latched:
            self.latched = True
            self.latch_reason = reason
            self._latched_spec = None
        if persist_account_lock:
            self.account_locked = True

    def _latch_reason_codes(self) -> tuple[str, ...]:
        reason = self.latch_reason or "R-DISTRESS"
        if self._promoted_from:
            return (reason, self._promoted_from)
        if self.prior_lock_reason:
            return (reason, self.prior_lock_reason)
        return (reason,)

    def _resolve_latched_spec(self, ctx: GateContext) -> StagedCrmSpec:
        if self._latched_spec is not None:
            return self._latched_spec
        reason = self.latch_reason or "R-DISTRESS"
        if not is_valid_dpd_days(ctx.dpd_bucket):
            reason = "R-CORRUPT-STATE"
        spec = resolve_crm_spec(reason, ctx, self._crm_cfg, prior_lock_id=self.prior_lock_id)
        self._latched_spec = spec
        return spec

    def _latched_decision(
        self,
        ctx: GateContext,
        lock_transition_triggered: bool = False,
    ) -> GateDecision:
        reason = self.latch_reason or "R-DISTRESS"
        spec = self._resolve_latched_spec(ctx)
        return GateDecision(
            action="hand off to a human agent",
            reason_codes=self._latch_reason_codes(),
            latched_in_call=True,
            account_locked_sqlite=self.account_locked,
            queue_tier=_queue_tier_for_reason(reason),
            uncertainty_badge=(reason == "R-PERSISTENT-UNCERTAINTY"),
            crm_staged_action=spec.code,
            policy_eligibility_check_required=spec.policy_eligibility_check_required,
            deescalation_windows_active=self._deesc_windows,
            crm_spec=spec,
            lock_transition_triggered=lock_transition_triggered,
        )

    def _fail_closed_corrupt(self, ctx: GateContext) -> GateDecision:
        # Telemetry/NaN/DPD faults fail closed IN-CALL (TIER2_TECH_FALLBACK) without cross-call lock
        self._latch("R-CORRUPT-STATE", persist_account_lock=False)
        return self._latched_decision(ctx)

    def _is_valid_active_obs(self, obs: WindowObservation) -> bool:
        if (
            len(obs.probs) != 5
            or not math.isfinite(obs.snr_db)
            or not math.isfinite(obs.arousal)
            or not math.isfinite(obs.valence)
            or not math.isfinite(obs.pause_ratio)
            or obs.arousal < -1.0
            or obs.arousal > 1.0
            or obs.valence < -1.0
            or obs.valence > 1.0
            or obs.pause_ratio < 0.0
            or obs.pause_ratio > 1.0
        ):
            return False

        prob_sum = 0.0
        for p in obs.probs:
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                return False
            prob_sum += p
        if abs(prob_sum - 1.0) > 0.02:
            return False
        if obs.distress_prob is not None and (
            not math.isfinite(obs.distress_prob) or obs.distress_prob < 0.0 or obs.distress_prob > 1.0
        ):
            return False
        return True

    def _is_quad_distress(self, obs: WindowObservation, p_distressed: float) -> bool:
        return (p_distressed >= self.cfg.quad_min_p_distress) and (
            (
                obs.valence <= self.cfg.valence_hi_arousal_thr
                and obs.arousal >= self.cfg.arousal_hi_thr
            )
            or (obs.valence <= self.cfg.quiet_distress_valence_thr)
        )

    def _try_promote_uncertainty_to_distress(self, obs: WindowObservation, ctx: GateContext) -> GateDecision:
        """Narrow one-time promotion from R-PERSISTENT-UNCERTAINTY to R-DISTRESS on clear acute speech."""
        if (
            not is_valid_dpd_days(ctx.dpd_bucket)
            or not math.isfinite(obs.voiced_ratio)
            or obs.voiced_ratio < self.cfg.min_voiced_ratio
            or obs.voiced_ratio > 1.0
            or not self._is_valid_active_obs(obs)
        ):
            return self._latched_decision(ctx)

        if obs.snr_db < self.cfg.min_snr_db:
            self._promo_hi_streak = 0
            self._promo_quad_streak = 0
            return self._latched_decision(ctx)

        p_distressed = obs.distress_prob if obs.distress_prob is not None else obs.probs[4]
        is_quad = self._is_quad_distress(obs, p_distressed)
        if p_distressed >= self.cfg.tau_distress or is_quad:
            self._promo_hist.append(p_distressed)
            if p_distressed >= self.cfg.tau_hi:
                self._promo_hi_streak += 1
            else:
                self._promo_hi_streak = 0
            if is_quad:
                self._promo_quad_streak += 1
            else:
                self._promo_quad_streak = 0

            hits = sum(1 for p in self._promo_hist if p >= self.cfg.tau_distress)
            if (
                hits >= self.cfg.k_hits
                or self._promo_hi_streak >= self.cfg.hi_streak_req
                or self._promo_quad_streak >= self.cfg.quad_streak_req
            ):
                self.latch_reason = "R-DISTRESS"
                self._promoted = True
                self._promoted_from = "R-PERSISTENT-UNCERTAINTY"
                self.account_locked = True
                self._latched_spec = None
                return self._latched_decision(ctx, lock_transition_triggered=True)
        else:
            self._promo_hist.append(p_distressed)
            self._promo_hi_streak = 0
            self._promo_quad_streak = 0
        return self._latched_decision(ctx)

    def _post_latch_wrapper_decision(
        self,
        wrapper_code: str,
        action: str,
        ctx: GateContext,
    ) -> GateDecision:
        if not self.latched:
            return GateDecision(
                action=action,  # type: ignore[arg-type]
                reason_codes=(wrapper_code,),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
            )
        reason = self.latch_reason or "R-DISTRESS"
        spec = self._resolve_latched_spec(ctx)
        return GateDecision(
            action=action,  # type: ignore[arg-type]
            reason_codes=(wrapper_code,) + self._latch_reason_codes(),
            latched_in_call=True,
            account_locked_sqlite=self.account_locked,
            queue_tier=_queue_tier_for_reason(reason),
            uncertainty_badge=False,
            crm_staged_action=spec.code,
            policy_eligibility_check_required=spec.policy_eligibility_check_required,
            deescalation_windows_active=self._deesc_windows,
            crm_spec=spec,
        )

    def decide(self, obs: WindowObservation, ctx: GateContext) -> GateDecision:
        # 1. Granular DPDP affect-analysis consent check (preserves post-latch urgency/reason/CRM spec)
        if not ctx.consent.affect_analysis:
            return self._post_latch_wrapper_decision("R-CONSENT", "NO_INFERENCE_HUMAN_QUEUE", ctx)

        # 2. Loan-type RBI calling window check (preserves post-latch urgency/reason/CRM spec)
        if not is_within_calling_window(ctx.loan_type, ctx.ist_hour):
            return self._post_latch_wrapper_decision("R-HOURS", "BLOCK_OUTSIDE_CALLING_WINDOW", ctx)

        # 3. Irreversible post-latch guard MUST precede silence & uncertainty checks
        if self.latched:
            if self.latch_reason == "R-PERSISTENT-UNCERTAINTY" and not self._promoted:
                return self._try_promote_uncertainty_to_distress(obs, ctx)
            return self._latched_decision(ctx)

        # 4. Validate dpd_bucket and voiced_ratio finiteness/bounds BEFORE silence comparison
        if not is_valid_dpd_days(ctx.dpd_bucket):
            return self._fail_closed_corrupt(ctx)

        if (
            not math.isfinite(obs.voiced_ratio)
            or obs.voiced_ratio < 0.0
            or obs.voiced_ratio > 1.0
        ):
            return self._fail_closed_corrupt(ctx)

        if obs.voiced_ratio < self.cfg.min_voiced_ratio:
            return GateDecision(
                action="continue",
                reason_codes=("R-SILENCE-WAIT",),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
                deescalation_windows_active=self._deesc_windows,
            )

        # 5. Active-speech strict finiteness, bounds & simplex validation
        if not self._is_valid_active_obs(obs):
            return self._fail_closed_corrupt(ctx)

        _, p_stressed, p_angry, p_resigned, p_distressed_cls = obs.probs
        p_distressed = obs.distress_prob if obs.distress_prob is not None else p_distressed_cls

        # 6. Acute distress evaluation BEFORE uncertainty abstention (sobbing-safe!)
        is_quad_distress = self._is_quad_distress(obs, p_distressed)

        if p_distressed >= self.cfg.tau_distress or is_quad_distress:
            self._abstain_streak = 0
            self._hist.append(p_distressed)
            if p_distressed >= self.cfg.tau_hi:
                self._hi_streak += 1
            else:
                self._hi_streak = 0
            if is_quad_distress:
                self._quad_streak += 1
            else:
                self._quad_streak = 0

            hits = sum(1 for p in self._hist if p >= self.cfg.tau_distress)
            if (
                hits >= self.cfg.k_hits
                or self._hi_streak >= self.cfg.hi_streak_req
                or self._quad_streak >= self.cfg.quad_streak_req
            ):
                self._latch("R-DISTRESS", persist_account_lock=True)
                return self._latched_decision(ctx, lock_transition_triggered=True)
            # Pre-latch high-distress hit: NEVER fall through to R-NORMAL ("continue")!
            return GateDecision(
                action="slow down and empathise",
                reason_codes=("R-DISTRESS-CANDIDATE",),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
                clarification_cue="Elevated vocal distress detected — slow pace & verify borrower comfort",
                deescalation_windows_active=self._deesc_windows,
            )
        else:
            # 7. Bounded uncertainty abstention with val-calibrated entropy_abstain_floor
            norm_ent = _normalized_entropy(obs.probs)
            abstain_entropy = norm_ent > self.cfg.max_norm_entropy and (
                obs.distress_prob is None or p_distressed >= self.cfg.entropy_abstain_floor
            )
            if obs.snr_db < self.cfg.min_snr_db or abstain_entropy:
                self._hi_streak = 0
                self._quad_streak = 0
                self._abstain_streak += 1
                if self._abstain_streak >= self.cfg.max_abstain_streak:
                    self._latch("R-PERSISTENT-UNCERTAINTY", persist_account_lock=False)
                    return self._latched_decision(ctx)
                return GateDecision(
                    action="slow down and empathise",
                    reason_codes=("R-UNCERTAIN-AUDIO",),
                    latched_in_call=False,
                    account_locked_sqlite=False,
                    queue_tier="TIER2_LOW_SNR_QA",
                    uncertainty_badge=True,
                    clarification_cue="Low Audio Clarity — Verify With Borrower",
                    deescalation_windows_active=self._deesc_windows,
                )

            self._abstain_streak = 0
            self._hist.append(p_distressed)
            self._hi_streak = 0
            self._quad_streak = 0

        # 8. Angry / Stressed routing BEFORE Resigned + M=25 voiced-window de-escalation loop
        if p_angry >= self.cfg.t_angry or p_stressed >= self.cfg.t_stressed:
            if self._deesc_start_arousal is None:
                self._deesc_start_arousal = obs.arousal
                self._deesc_windows = 1
            else:
                if (
                    self._deesc_start_arousal - obs.arousal
                    >= self.cfg.deescalation_arousal_drop - 1e-9
                ):
                    self._deesc_start_arousal = obs.arousal
                    self._deesc_windows = 1
                else:
                    self._deesc_windows += 1
                    if self._deesc_windows >= self.cfg.deescalation_max_windows:
                        self._latch("R-DEESCALATION-FAILED", persist_account_lock=False)
                        return self._latched_decision(ctx)

            return GateDecision(
                action="slow down and empathise",
                reason_codes=("R-ELEVATED",),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
                deescalation_windows_active=self._deesc_windows,
            )

        # Reset de-escalation tracker when borrower leaves angry/stressed state
        self._deesc_windows = 0
        self._deesc_start_arousal = None

        # 9. Resigned routing with explicit policy-eligibility & DPD>threshold review guard
        if p_resigned >= self.cfg.t_resigned:
            spec = resolve_crm_spec("R-HARDSHIP", ctx, self._crm_cfg)
            return GateDecision(
                action="offer a restructuring option",
                reason_codes=("R-HARDSHIP",),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
                crm_staged_action=spec.code,
                policy_eligibility_check_required=spec.policy_eligibility_check_required,
                crm_spec=spec,
            )

        # 10. Normal continue with non-punitive clarity hint on high pause ratio
        clarify = (
            "Line/answer unclear — rephrase simply"
            if obs.pause_ratio > self.cfg.pause_clarify_thr
            else None
        )
        return GateDecision(
            action="continue",
            reason_codes=("R-NORMAL",),
            latched_in_call=False,
            account_locked_sqlite=False,
            queue_tier="NONE",
            uncertainty_badge=False,
            clarification_cue=clarify,
        )
