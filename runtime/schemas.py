"""Shared immutable interface contracts for EQlizer v3.1.

Frozen on Day 1 Hour 1 so all four parallel lanes (ML, Audio/Streaming, Data/Eval,
Safety/UI) can develop and test independently without integration drift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ActionType = Literal[
    "continue",
    "slow down and empathise",
    "offer a restructuring option",
    "hand off to a human agent",
    "BLOCK_OUTSIDE_CALLING_WINDOW",
    "NO_INFERENCE_HUMAN_QUEUE",
]

QueueTier = Literal[
    "NONE",
    "TIER1_URGENT_DISTRESS",
    "TIER1_SUPERVISOR_ESCALATION",
    "TIER2_LOW_SNR_QA",
    "TIER2_TECH_FALLBACK",
]
LoanType = Literal["general_recovery", "microfinance_loan"]
CrmStageCode = Literal[
    "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET",
    "STAGE_PRIORITY_HARDSHIP_CALLBACK",
    "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW",
    "STAGE_POST_THRESHOLD_HARDSHIP_REVIEW",
    "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING",
    "SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS",
    "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW",
    "STAGE_SUPERVISOR_WARM_TRANSFER",
    "STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE",
    "STAGE_TECH_FALLBACK_HUMAN_HANDOFF",
]
LockMode = Literal[
    "SOFT_BOT_SUPPRESSION",
    "CONFIRMED_HARD_COOLOFF",
    "CONFIRMED_PRIORITY_CALLBACK",
    "CONFIRMED_SAME_DAY_REVIEW",
    "CONFIRMED_POST_THRESHOLD_REVIEW",
]
DeliveryState = Literal[
    "CONFIRMED_LOCAL",
    "PENDING_OUTBOX",
    "DISPATCHING",
    "DELIVERED",
    "DEAD_LETTER",
]
LicenseTier = Literal["research_nc", "commercial_clean"]

DEFAULT_MODEL_VERSION: str = "eqlizer-v7.0"


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is replayed with a mismatched business-intent hash."""


class LockStateConflictError(ValueError):
    """Raised when confirming a CRM lock upgrade whose underlying lock was already supervisor-resolved or expired."""

STATE_NAMES: tuple[str, ...] = (
    "calm_cooperative",
    "stressed",
    "angry",
    "resigned",
    "distressed",
)

SAFE_AFTER_LATCH: frozenset[str] = frozenset(
    {
        "hand off to a human agent",
        "BLOCK_OUTSIDE_CALLING_WINDOW",
        "NO_INFERENCE_HUMAN_QUEUE",
    }
)


@dataclass(frozen=True)
class ConsentFlags:
    """Granular DPDP-aligned itemised consent flags (recording != affect analysis)."""

    recording: bool = True
    affect_analysis: bool = True
    training: bool = False
    notice_version_id: str = "IVR-EN-HI-v1.0"


@dataclass(frozen=True)
class GateContext:
    """Per-turn call & regulatory context passed into SafetyGate."""

    call_id: str
    borrower_token: str
    loan_type: LoanType = "general_recovery"
    ist_hour: float = 11.0
    dpd_bucket: int = 45
    hardship_eligible: bool = True
    consent: ConsentFlags = field(default_factory=ConsentFlags)


@dataclass(frozen=True)
class WindowObservation:
    """1 Hz acoustic perception output emitted by the inference pipeline."""

    t_sec: float
    voiced_ratio: float
    pause_ratio: float
    snr_db: float
    arousal: float
    valence: float
    probs: tuple[float, float, float, float, float]
    latency_ms: float = 0.0
    mono_bleed_warning: bool = False
    distress_prob: float | None = None


@dataclass(frozen=True)
class StagedCrmSpec:
    """Immutable CRM routing & lock-lifecycle contract resolved once at stage time."""

    policy_version: str
    code: CrmStageCode
    endpoint: str
    queue_tier: QueueTier
    trigger_reason: str
    dpd_days: int
    hardship_eligible: bool
    soft_lock_ttl_sec: float | None
    confirmed_lock_ttl_sec: float | None
    confirmed_lock_mode: LockMode | None
    cool_off_days: int | None
    callback_sla_hours: float | None
    policy_eligibility_check_required: bool
    prior_lock_id: int | None = None
    call_id: str = ""
    borrower_token: str = ""


@dataclass(frozen=True)
class GateDecision:
    """Deterministic action & audit record emitted by SafetyGate."""

    action: ActionType
    reason_codes: tuple[str, ...]
    latched_in_call: bool
    account_locked_sqlite: bool
    queue_tier: QueueTier
    uncertainty_badge: bool
    crm_staged_action: str | None = None
    clarification_cue: str | None = None
    policy_eligibility_check_required: bool = False
    deescalation_windows_active: int = 0
    crm_spec: StagedCrmSpec | None = None
    lock_transition_triggered: bool = False
