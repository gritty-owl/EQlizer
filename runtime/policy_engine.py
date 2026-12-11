"""Deterministic SafetyGate v3.1 for EQlizer.

Model scores never pick actions directly. SafetyGate enforces:
1. Granular DPDP affect-analysis consent (recording != affect analysis), preserving
   latched urgency tier & staged CRM metadata if consent is withdrawn post-latch.
2. Loan-type RBI calling windows (general_recovery 08:00-19:00, microfinance_loan 09:00-18:00 IST).
3. Irreversible in-call latch (no reset() or unlatch() method exists). Cross-call SQLite
   account locks persist STRICTLY for R-DISTRESS (never for noisy lines, anger/hostility,
   or software telemetry faults).
4. Strict active-speech finiteness/bounds validation BEFORE any threshold check; corrupt
   telemetry fails closed in-call (`TIER2_TECH_FALLBACK`, no cross-call borrower lock).
5. Acute distress evaluation BEFORE uncertainty abstention (so breathy sobbing never fails
   open), emitting cautious `slow down and empathise` (`R-DISTRESS-CANDIDATE`) on pre-latch
   hits rather than `continue` (`R-NORMAL`).
6. Bounded uncertainty abstention (softens for 1..7 windows; fails closed in-call at window 8
   as `TIER2_LOW_SNR_QA` without persisting a cross-call account lock).
7. M=25 voiced-window de-escalation loop escalating in-call to `TIER1_SUPERVISOR_ESCALATION`
   (no automatic 7-day collection freeze moral hazard).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from runtime.schemas import GateContext, GateDecision, LoanType, QueueTier, WindowObservation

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
    max_norm_entropy: float = 0.88
    max_abstain_streak: int = 8
    t_angry: float = 0.45
    t_stressed: float = 0.45
    t_resigned: float = 0.45
    deescalation_max_windows: int = 25
    deescalation_arousal_drop: float = 0.10
    pause_clarify_thr: float = 0.45
    dpd_npa_cliff: int = 80
    dpd_npa_threshold: int = 90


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


def _stage_dpd_crm_action(
    dpd_bucket: int,
    reason: str,
    dpd_npa_cliff: int = 80,
    dpd_npa_threshold: int = 90,
) -> str:
    if reason == "R-PERSISTENT-UNCERTAINTY":
        return "STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE (No cross-call lock)"
    if reason == "R-CORRUPT-STATE":
        return "STAGE_TECH_FALLBACK_HUMAN_HANDOFF (No cross-call lock; log telemetry incident)"
    if reason == "R-DEESCALATION-FAILED":
        return "STAGE_SUPERVISOR_WARM_TRANSFER (In-call escalation; no 7d freeze)"
    if dpd_bucket > dpd_npa_threshold:
        return "STAGE_NPA_HARDSHIP_SPECIALIST_REVIEW (DPD>90 post-NPA governance)"
    if dpd_bucket >= dpd_npa_cliff:
        return "STAGE_24H_SENIOR_SPECIALIST_CALLBACK (DPD>=80 NPA-cliff protection)"
    return "STAGE_7D_COOLING_OFF_AND_HARDSHIP_TICKET (1-click Agent Confirm)"


class SafetyGate:
    """Pure deterministic state machine with an irreversible protection latch.

    By design, NO reset() or unlatch() method exists on this class.
    """

    def __init__(
        self,
        cfg: GateConfig | None = None,
        account_locked: bool = False,
        prior_lock_reason: str | None = None,
    ) -> None:
        self.cfg: GateConfig = cfg or GateConfig()
        self.latched: bool = bool(account_locked)
        self.account_locked: bool = bool(account_locked)
        self.latch_reason: str | None = "R-ACCOUNT-LOCK" if self.latched else None
        self.prior_lock_reason: str | None = prior_lock_reason if self.latched else None
        self._hist: deque[float] = deque(maxlen=self.cfg.n_window)
        self._hi_streak: int = 0
        self._quad_streak: int = 0
        self._abstain_streak: int = 0
        self._deesc_windows: int = 0
        self._deesc_start_arousal: float | None = None

    def _latch(self, reason: str, persist_account_lock: bool) -> None:
        if not self.latched:
            self.latched = True
            self.latch_reason = reason
        if persist_account_lock:
            self.account_locked = True

    def _latched_decision(self, ctx: GateContext) -> GateDecision:
        reason = self.latch_reason or "R-DISTRESS"
        tier = _queue_tier_for_reason(reason)
        codes: tuple[str, ...] = (
            (reason, self.prior_lock_reason)
            if self.prior_lock_reason
            else (reason,)
        )
        return GateDecision(
            action="hand off to a human agent",
            reason_codes=codes,
            latched_in_call=True,
            account_locked_sqlite=self.account_locked,
            queue_tier=tier,
            uncertainty_badge=(reason == "R-PERSISTENT-UNCERTAINTY"),
            crm_staged_action=_stage_dpd_crm_action(
                ctx.dpd_bucket,
                reason,
                self.cfg.dpd_npa_cliff,
                self.cfg.dpd_npa_threshold,
            ),
            deescalation_windows_active=self._deesc_windows,
        )

    def _fail_closed_corrupt(self, ctx: GateContext) -> GateDecision:
        # Telemetry/NaN faults fail closed IN-CALL (TIER2_TECH_FALLBACK) without locking the borrower cross-call
        self._latch("R-CORRUPT-STATE", persist_account_lock=False)
        return self._latched_decision(ctx)

    def decide(self, obs: WindowObservation, ctx: GateContext) -> GateDecision:
        # 1. Granular DPDP affect-analysis consent check (preserves post-latch urgency/CRM context)
        if not ctx.consent.affect_analysis:
            latched_tier: QueueTier = _queue_tier_for_reason(self.latch_reason or "R-DISTRESS") if self.latched else "NONE"
            latched_crm = (
                _stage_dpd_crm_action(
                    ctx.dpd_bucket,
                    self.latch_reason or "R-DISTRESS",
                    self.cfg.dpd_npa_cliff,
                    self.cfg.dpd_npa_threshold,
                )
                if self.latched
                else None
            )
            return GateDecision(
                action="NO_INFERENCE_HUMAN_QUEUE",
                reason_codes=("R-CONSENT",),
                latched_in_call=self.latched,
                account_locked_sqlite=self.account_locked,
                queue_tier=latched_tier,
                uncertainty_badge=False,
                crm_staged_action=latched_crm,
            )

        # 2. Loan-type RBI calling window check (preserves post-latch urgency/CRM context)
        if not is_within_calling_window(ctx.loan_type, ctx.ist_hour):
            latched_tier_h: QueueTier = _queue_tier_for_reason(self.latch_reason or "R-DISTRESS") if self.latched else "NONE"
            latched_crm_h = (
                _stage_dpd_crm_action(
                    ctx.dpd_bucket,
                    self.latch_reason or "R-DISTRESS",
                    self.cfg.dpd_npa_cliff,
                    self.cfg.dpd_npa_threshold,
                )
                if self.latched
                else None
            )
            return GateDecision(
                action="BLOCK_OUTSIDE_CALLING_WINDOW",
                reason_codes=("R-HOURS",),
                latched_in_call=self.latched,
                account_locked_sqlite=self.account_locked,
                queue_tier=latched_tier_h,
                uncertainty_badge=False,
                crm_staged_action=latched_crm_h,
            )

        # 3. Irreversible post-latch guard MUST precede silence & uncertainty checks
        if self.latched:
            return self._latched_decision(ctx)

        # 4. Validate voiced_ratio finiteness & bounds BEFORE silence comparison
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
            return self._fail_closed_corrupt(ctx)

        prob_sum = 0.0
        for p in obs.probs:
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                return self._fail_closed_corrupt(ctx)
            prob_sum += p
        if abs(prob_sum - 1.0) > 0.02:
            return self._fail_closed_corrupt(ctx)
        if obs.distress_prob is not None and (
            not math.isfinite(obs.distress_prob) or obs.distress_prob < 0.0 or obs.distress_prob > 1.0
        ):
            return self._fail_closed_corrupt(ctx)

        _, p_stressed, p_angry, p_resigned, p_distressed_cls = obs.probs
        p_distressed = obs.distress_prob if obs.distress_prob is not None else p_distressed_cls

        # 6. Acute distress evaluation BEFORE uncertainty abstention (sobbing-safe!)
        # Require p_distressed >= quad_min_p_distress (0.30) alongside extreme A/V quadrant
        # so pure angry callers (high A, negative V, low p_distressed) route to de-escalation!
        is_quad_distress = (p_distressed >= self.cfg.quad_min_p_distress) and (
            (
                obs.valence <= self.cfg.valence_hi_arousal_thr
                and obs.arousal >= self.cfg.arousal_hi_thr
            )
            or (obs.valence <= self.cfg.quiet_distress_valence_thr)
        )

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
                return self._latched_decision(ctx)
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
            # 7. Bounded uncertainty abstention (never emits 'continue'; call-scoped latch at N=8)
            norm_ent = _normalized_entropy(obs.probs)
            if obs.snr_db < self.cfg.min_snr_db or norm_ent > self.cfg.max_norm_entropy:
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
                    # Borrower arousal measurably dropped -> reset baseline and keep empathising
                    self._deesc_start_arousal = obs.arousal
                    self._deesc_windows = 1
                else:
                    self._deesc_windows += 1
                    if self._deesc_windows >= self.cfg.deescalation_max_windows:
                        # Escalate in-call to supervisor warm transfer WITHOUT automatic 7-day collection freeze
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

        # 9. Resigned routing with explicit policy-eligibility check
        if p_resigned >= self.cfg.t_resigned:
            staged = (
                "SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS"
                if ctx.hardship_eligible
                else "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW"
            )
            return GateDecision(
                action="offer a restructuring option",
                reason_codes=("R-HARDSHIP",),
                latched_in_call=False,
                account_locked_sqlite=False,
                queue_tier="NONE",
                uncertainty_badge=False,
                crm_staged_action=staged,
                policy_eligibility_check_required=True,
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
