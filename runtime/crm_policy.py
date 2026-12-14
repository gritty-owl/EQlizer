"""Pure, configurable NBFC CRM routing policy resolver for EQlizer.

Separates parameterized CRM policy resolution, operational SLAs, endpoints, and
agent openers from the SafetyGate kernel so PolicyVersion and StagedCrmSpec remain
audit-reproducible and SafetyGate AST mutation stays focused on safety invariants.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from runtime.schemas import GateContext, StagedCrmSpec

POLICY_VERSION: str = "eqlizer-crm-policy-v1.0"
WRAPPER_REASON_CODES: frozenset[str] = frozenset({"R-CONSENT", "R-HOURS"})


@dataclass(frozen=True)
class CrmPolicyConfig:
    """Configurable internal NBFC collection-risk policy bands & operational SLAs."""

    npa_cliff: int = 80
    npa_threshold: int = 90
    cooloff_days: int = 7
    priority_callback_hours: float = 24.0
    same_day_hours: float = 4.0
    post_threshold_hours: float = 72.0
    soft_bot_suppression_hours: float = 24.0

    def __post_init__(self) -> None:
        for name, val in (
            ("cooloff_days", self.cooloff_days),
            ("npa_cliff", self.npa_cliff),
            ("npa_threshold", self.npa_threshold),
        ):
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"{name} must be an int (got {val!r})")
        if self.cooloff_days < 1:
            raise ValueError(f"cooloff_days must be >= 1 (got {self.cooloff_days})")
        if self.cooloff_days >= self.npa_threshold:
            raise ValueError(
                f"Require cooloff_days ({self.cooloff_days}) < npa_threshold ({self.npa_threshold})"
            )
        if not (0 < self.npa_cliff <= self.npa_threshold - 2):
            raise ValueError(
                f"Require 0 < npa_cliff ({self.npa_cliff}) <= npa_threshold - 2 ({self.npa_threshold - 2})"
            )
        if (
            not math.isfinite(self.same_day_hours)
            or not math.isfinite(self.priority_callback_hours)
            or not (0.0 < self.same_day_hours <= self.priority_callback_hours <= 48.0)
        ):
            raise ValueError(
                "Require finite 0 < same_day_hours <= priority_callback_hours <= 48.0 "
                f"(got same_day={self.same_day_hours}, priority={self.priority_callback_hours})"
            )
        if not math.isfinite(self.post_threshold_hours) or self.post_threshold_hours <= 0.0:
            raise ValueError(f"post_threshold_hours must be finite > 0 (got {self.post_threshold_hours})")
        if not math.isfinite(self.soft_bot_suppression_hours) or self.soft_bot_suppression_hours <= 0.0:
            raise ValueError(
                f"soft_bot_suppression_hours must be finite > 0 (got {self.soft_bot_suppression_hours})"
            )

    def config_hash(self) -> str:
        """Deterministic 8-hex-char SHA-256 fingerprint of this CrmPolicyConfig."""
        payload = json.dumps(
            {
                "npa_cliff": int(self.npa_cliff),
                "npa_threshold": int(self.npa_threshold),
                "cooloff_days": int(self.cooloff_days),
                "priority_callback_hours": float(self.priority_callback_hours),
                "same_day_hours": float(self.same_day_hours),
                "post_threshold_hours": float(self.post_threshold_hours),
                "soft_bot_suppression_hours": float(self.soft_bot_suppression_hours),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]

    def policy_version_tag(self) -> str:
        """Return canonical POLICY_VERSION for defaults, or POLICY_VERSION+<hash> for custom configs."""
        if self == _DEFAULT_CRM_POLICY:
            return POLICY_VERSION
        return f"{POLICY_VERSION}+{self.config_hash()}"


_DEFAULT_CRM_POLICY: CrmPolicyConfig = CrmPolicyConfig()


def is_valid_dpd_days(dpd_bucket: object) -> bool:
    """Validate exact non-negative integer DPD day count (rejects bool/float/negative)."""
    return isinstance(dpd_bucket, int) and not isinstance(dpd_bucket, bool) and dpd_bucket >= 0


def build_crm_policy_config(
    dpd_npa_cliff: int,
    dpd_npa_threshold: int,
    override: CrmPolicyConfig | None = None,
) -> CrmPolicyConfig:
    """Return explicit CrmPolicyConfig override or build one from SafetyGate thresholds."""
    if override is not None:
        return override
    return CrmPolicyConfig(npa_cliff=dpd_npa_cliff, npa_threshold=dpd_npa_threshold)


def extract_trigger_reason(reason_codes: tuple[str, ...]) -> str:
    """Return the underlying acoustic/lock trigger code, stripping outer R-CONSENT/R-HOURS wrappers."""
    for code in reason_codes:
        if code not in WRAPPER_REASON_CODES:
            return code
    return reason_codes[0] if reason_codes else ""


def select_handoff_opener(trigger_reason: str) -> str:
    """Return a plain-language, non-judgmental opener aligned to the true trigger reason."""
    if trigger_reason == "R-PERSISTENT-UNCERTAINTY":
        return (
            "Hello, the phone line has heavy background noise. I want to make sure "
            "I hear you clearly—would you prefer a quick callback on a clearer line?"
        )
    if trigger_reason == "R-CORRUPT-STATE":
        return (
            "Thank you for holding—let me connect you directly with a human representative "
            "so we can assist you cleanly without automated audio checks."
        )
    if trigger_reason == "R-DEESCALATION-FAILED":
        return (
            "I hear your frustration and want to resolve your concern properly. "
            "Let me bring my senior supervisor onto the line right away."
        )
    if trigger_reason == "R-HARDSHIP":
        return (
            "It sounds like managing this installment has been tough. Let's review "
            "policy-approved restructuring or repayment support options together."
        )
    if trigger_reason == "R-ACCOUNT-LOCK":
        return (
            "Thank you for speaking with us. Your account is already routed for priority "
            "human support—let me connect you directly with a customer care specialist."
        )
    return (
        "I can hear this is a difficult moment. There is no rush to discuss payment "
        "today—let me connect you to our customer support specialist."
    )


def resolve_crm_spec(
    trigger_reason: str,
    ctx: GateContext,
    cfg: CrmPolicyConfig | None = None,
    prior_lock_id: int | None = None,
) -> StagedCrmSpec:
    """Resolve an immutable StagedCrmSpec once for a SafetyGate trigger reason and context."""
    policy_cfg = cfg or _DEFAULT_CRM_POLICY
    policy_ver = policy_cfg.policy_version_tag()

    if trigger_reason == "R-CORRUPT-STATE":
        dpd_days = ctx.dpd_bucket if is_valid_dpd_days(ctx.dpd_bucket) else -1
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="STAGE_TECH_FALLBACK_HUMAN_HANDOFF",
            endpoint="POST /ops/telemetry-fallback-incident",
            queue_tier="TIER2_TECH_FALLBACK",
            trigger_reason=trigger_reason,
            dpd_days=dpd_days,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=None,
            confirmed_lock_ttl_sec=None,
            confirmed_lock_mode=None,
            cool_off_days=None,
            callback_sla_hours=None,
            policy_eligibility_check_required=False,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    if not is_valid_dpd_days(ctx.dpd_bucket):
        raise ValueError(f"Invalid dpd_bucket={ctx.dpd_bucket!r}; expected non-negative int")
    dpd = ctx.dpd_bucket

    if trigger_reason == "R-PERSISTENT-UNCERTAINTY":
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE",
            endpoint="POST /callbacks/retry-clearer-line",
            queue_tier="TIER2_LOW_SNR_QA",
            trigger_reason=trigger_reason,
            dpd_days=dpd,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=None,
            confirmed_lock_ttl_sec=None,
            confirmed_lock_mode=None,
            cool_off_days=None,
            callback_sla_hours=None,
            policy_eligibility_check_required=False,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    if trigger_reason == "R-DEESCALATION-FAILED":
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="STAGE_SUPERVISOR_WARM_TRANSFER",
            endpoint="POST /supervisors/warm-transfer-escalation",
            queue_tier="TIER1_SUPERVISOR_ESCALATION",
            trigger_reason=trigger_reason,
            dpd_days=dpd,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=None,
            confirmed_lock_ttl_sec=None,
            confirmed_lock_mode=None,
            cool_off_days=None,
            callback_sla_hours=None,
            policy_eligibility_check_required=False,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    if trigger_reason == "R-ACCOUNT-LOCK":
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="STAGE_EXISTING_LOCK_SPECIALIST_ROUTING",
            endpoint="POST /specialists/route-existing-protected-account",
            queue_tier="TIER1_URGENT_DISTRESS",
            trigger_reason=trigger_reason,
            dpd_days=dpd,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=None,
            confirmed_lock_ttl_sec=None,
            confirmed_lock_mode=None,
            cool_off_days=None,
            callback_sla_hours=None,
            policy_eligibility_check_required=False,
            prior_lock_id=prior_lock_id,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    if trigger_reason == "R-HARDSHIP":
        if dpd > policy_cfg.npa_threshold or not ctx.hardship_eligible:
            return StagedCrmSpec(
                policy_version=policy_ver,
                code="LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW",
                endpoint="POST /crm/log-hardship-credit-review",
                queue_tier="NONE",
                trigger_reason=trigger_reason,
                dpd_days=dpd,
                hardship_eligible=ctx.hardship_eligible,
                soft_lock_ttl_sec=None,
                confirmed_lock_ttl_sec=None,
                confirmed_lock_mode=None,
                cool_off_days=None,
                callback_sla_hours=None,
                policy_eligibility_check_required=True,
                call_id=ctx.call_id,
                borrower_token=ctx.borrower_token,
            )
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS",
            endpoint="POST /crm/surface-approved-restructuring-options",
            queue_tier="NONE",
            trigger_reason=trigger_reason,
            dpd_days=dpd,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=None,
            confirmed_lock_ttl_sec=None,
            confirmed_lock_mode=None,
            cool_off_days=None,
            callback_sla_hours=None,
            policy_eligibility_check_required=True,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    if trigger_reason == "R-DISTRESS":
        soft_default_sec = policy_cfg.soft_bot_suppression_hours * 3600.0
        effective_cliff = max(0, min(policy_cfg.npa_cliff, policy_cfg.npa_threshold - policy_cfg.cooloff_days))

        if dpd > policy_cfg.npa_threshold:
            confirmed_ttl = policy_cfg.post_threshold_hours * 3600.0
            return StagedCrmSpec(
                policy_version=policy_ver,
                code="STAGE_POST_THRESHOLD_HARDSHIP_REVIEW",
                endpoint="POST /specialists/post-threshold-hardship-review",
                queue_tier="TIER1_URGENT_DISTRESS",
                trigger_reason=trigger_reason,
                dpd_days=dpd,
                hardship_eligible=ctx.hardship_eligible,
                soft_lock_ttl_sec=min(soft_default_sec, confirmed_ttl),
                confirmed_lock_ttl_sec=confirmed_ttl,
                confirmed_lock_mode="CONFIRMED_POST_THRESHOLD_REVIEW",
                cool_off_days=None,
                callback_sla_hours=policy_cfg.post_threshold_hours,
                policy_eligibility_check_required=True,
                call_id=ctx.call_id,
                borrower_token=ctx.borrower_token,
            )

        if dpd >= policy_cfg.npa_threshold - 1:
            confirmed_ttl = policy_cfg.same_day_hours * 3600.0
            return StagedCrmSpec(
                policy_version=policy_ver,
                code="STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW",
                endpoint="POST /specialists/same-day-hardship-review",
                queue_tier="TIER1_URGENT_DISTRESS",
                trigger_reason=trigger_reason,
                dpd_days=dpd,
                hardship_eligible=ctx.hardship_eligible,
                soft_lock_ttl_sec=min(soft_default_sec, confirmed_ttl),
                confirmed_lock_ttl_sec=confirmed_ttl,
                confirmed_lock_mode="CONFIRMED_SAME_DAY_REVIEW",
                cool_off_days=None,
                callback_sla_hours=policy_cfg.same_day_hours,
                policy_eligibility_check_required=True,
                call_id=ctx.call_id,
                borrower_token=ctx.borrower_token,
            )

        if dpd >= effective_cliff:
            confirmed_ttl = policy_cfg.priority_callback_hours * 3600.0
            return StagedCrmSpec(
                policy_version=policy_ver,
                code="STAGE_PRIORITY_HARDSHIP_CALLBACK",
                endpoint="POST /specialists/priority-hardship-callback",
                queue_tier="TIER1_URGENT_DISTRESS",
                trigger_reason=trigger_reason,
                dpd_days=dpd,
                hardship_eligible=ctx.hardship_eligible,
                soft_lock_ttl_sec=min(soft_default_sec, confirmed_ttl),
                confirmed_lock_ttl_sec=confirmed_ttl,
                confirmed_lock_mode="CONFIRMED_PRIORITY_CALLBACK",
                cool_off_days=None,
                callback_sla_hours=policy_cfg.priority_callback_hours,
                policy_eligibility_check_required=True,
                call_id=ctx.call_id,
                borrower_token=ctx.borrower_token,
            )

        confirmed_ttl = policy_cfg.cooloff_days * 86400.0
        return StagedCrmSpec(
            policy_version=policy_ver,
            code="STAGE_COOLING_OFF_AND_HARDSHIP_TICKET",
            endpoint="POST /dialer/suppress-and-hardship-ticket",
            queue_tier="TIER1_URGENT_DISTRESS",
            trigger_reason=trigger_reason,
            dpd_days=dpd,
            hardship_eligible=ctx.hardship_eligible,
            soft_lock_ttl_sec=min(soft_default_sec, confirmed_ttl),
            confirmed_lock_ttl_sec=confirmed_ttl,
            confirmed_lock_mode="CONFIRMED_HARD_COOLOFF",
            cool_off_days=policy_cfg.cooloff_days,
            callback_sla_hours=None,
            policy_eligibility_check_required=True,
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
        )

    raise ValueError(f"Unsupported CRM trigger_reason={trigger_reason!r}")
