"""Closed-Loop DPD-Aware CRM Staging & Handoff Packet Dispatcher for EQlizer v3.3."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import POLICY_VERSION, extract_trigger_reason, select_handoff_opener
from runtime.schemas import DeliveryState, GateContext, GateDecision, WindowObservation


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string (got {value!r})")
    return value.strip()


@dataclass(frozen=True)
class HandoffPacket:
    call_id: str
    borrower_token: str
    queue_tier: str
    reason_codes: tuple[str, ...]
    dpd_bucket: int
    staged_crm_action: str
    suggested_opener: str
    recent_arousal: float
    recent_valence: float
    cross_call_locked: bool
    policy_version: str = POLICY_VERSION
    crm_stage_code: str | None = None
    endpoint: str | None = None


class ActionDispatcher:
    """Stages human-confirmed CRM actions from frozen specs with hash-checked idempotency."""

    def __init__(
        self,
        audit_store: DPDPAuditStore,
        retain_confirmed_crm_events: bool = False,
        default_crm_legal_hold_ttl_sec: float | None = None,
    ) -> None:
        self.audit_store = audit_store
        self.retain_confirmed_crm_events = bool(retain_confirmed_crm_events)
        self.default_crm_legal_hold_ttl_sec = default_crm_legal_hold_ttl_sec

    @property
    def confirmed_crm_events(self) -> list[dict]:
        """Read persisted CRM events directly from audit_store (avoids unbounded RAM / DPDP leaks)."""
        return self.audit_store.get_confirmed_crm_events(limit=100)

    def build_handoff_packet(
        self,
        ctx: GateContext,
        obs: WindowObservation,
        dec: GateDecision,
    ) -> HandoffPacket:
        spec = dec.crm_spec
        trigger = spec.trigger_reason if spec is not None else extract_trigger_reason(dec.reason_codes)
        opener = select_handoff_opener(trigger)
        staged_code = spec.code if spec is not None else (dec.crm_staged_action or "HUMAN_SPECIALIST_REVIEW")
        return HandoffPacket(
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
            queue_tier=dec.queue_tier,
            reason_codes=dec.reason_codes,
            dpd_bucket=ctx.dpd_bucket,
            staged_crm_action=staged_code,
            suggested_opener=opener,
            recent_arousal=round(obs.arousal, 3),
            recent_valence=round(obs.valence, 3),
            cross_call_locked=dec.account_locked_sqlite,
            policy_version=spec.policy_version if spec is not None else POLICY_VERSION,
            crm_stage_code=spec.code if spec is not None else None,
            endpoint=spec.endpoint if spec is not None else None,
        )

    def confirm_crm_action(
        self,
        ctx: GateContext,
        dec: GateDecision,
        agent_id: str,
        dpd_npa_cliff: int | None = None,
        dpd_npa_threshold: int | None = None,
        place_legal_hold: bool | None = None,
        legal_hold_ttl_sec: float | None = None,
    ) -> dict:
        """Executes & persists 1-click Agent/Supervisor confirmed CRM write from frozen StagedCrmSpec."""
        if dpd_npa_cliff is not None or dpd_npa_threshold is not None:
            raise ValueError(
                "dpd_npa_cliff/dpd_npa_threshold are frozen at SafetyGate stage time and cannot be overridden at confirmation"
            )
        clean_agent = _require_non_empty(agent_id, "agent_id")
        clean_call = _require_non_empty(ctx.call_id, "ctx.call_id")
        clean_token = _require_non_empty(ctx.borrower_token, "ctx.borrower_token")

        spec = dec.crm_spec
        if spec is None:
            raise ValueError(
                f"No frozen GateDecision.crm_spec staged for action={dec.action!r}, reason={dec.reason_codes!r}"
            )

        spec_call = spec.call_id.strip() if isinstance(spec.call_id, str) else ""
        spec_token = spec.borrower_token.strip() if isinstance(spec.borrower_token, str) else ""
        if not spec_call or not spec_token:
            raise ValueError("StagedCrmSpec must bind non-empty call_id and borrower_token before confirmation")

        if clean_call != spec_call or clean_token != spec_token:
            raise ValueError(
                "Context drift detected between staged spec and confirmation context: "
                f"staged=(call_id={spec.call_id!r}, borrower_token={spec.borrower_token!r}) vs "
                f"confirm=(call_id={clean_call!r}, borrower_token={clean_token!r})"
            )

        if spec.trigger_reason != "R-CORRUPT-STATE" and (
            ctx.dpd_bucket != spec.dpd_days or ctx.hardship_eligible != spec.hardship_eligible
        ):
            raise ValueError(
                "Context drift detected between staged spec and confirmation context: "
                f"staged=(dpd={spec.dpd_days}, eligible={spec.hardship_eligible}) vs "
                f"confirm=(dpd={ctx.dpd_bucket}, eligible={ctx.hardship_eligible})"
            )

        if spec.code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING" and spec.prior_lock_id is not None:
            idempotency_key = f"{clean_call}:LOCK-{spec.prior_lock_id}:{spec.code}"
        else:
            idempotency_key = f"{clean_call}:{spec.code}"

        # Business-intent hash excludes actor (confirmed_by) and timestamps so second-agent retries replay cleanly.
        intent_obj = {
            "call_id": clean_call,
            "borrower_token": clean_token,
            "crm_stage_code": spec.code,
            "endpoint": spec.endpoint,
            "queue_tier": spec.queue_tier,
            "trigger_reason": spec.trigger_reason,
            "dpd_days": spec.dpd_days,
            "hardship_eligible": spec.hardship_eligible,
            "policy_eligibility_check_required": spec.policy_eligibility_check_required,
            "confirmed_lock_mode": spec.confirmed_lock_mode,
            "confirmed_lock_ttl_sec": spec.confirmed_lock_ttl_sec,
            "cool_off_days": spec.cool_off_days,
            "callback_sla_hours": spec.callback_sla_hours,
            "policy_version": spec.policy_version,
            "prior_lock_id": spec.prior_lock_id,
        }
        request_hash = hashlib.sha256(
            json.dumps(intent_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        payload = {
            "call_id": clean_call,
            "borrower_token": clean_token,
            "policy_version": spec.policy_version,
            "crm_stage_code": spec.code,
            "trigger_reason": spec.trigger_reason,
            "dpd_days": spec.dpd_days,
            "hardship_eligible": spec.hardship_eligible,
            "policy_eligibility_check_required": spec.policy_eligibility_check_required,
            "cool_off_days": spec.cool_off_days,
            "callback_sla_hours": spec.callback_sla_hours,
            "lock_mode": spec.confirmed_lock_mode,
            "prior_lock_id": spec.prior_lock_id,
            "lock_account": dec.account_locked_sqlite,
            "confirmed_by": clean_agent,
        }

        delivery_state: DeliveryState = "CONFIRMED_LOCAL"
        eff_hold = self.retain_confirmed_crm_events if place_legal_hold is None else bool(place_legal_hold)
        eff_hold_ttl = self.default_crm_legal_hold_ttl_sec if legal_hold_ttl_sec is None else legal_hold_ttl_sec
        stored_rec, replayed = self.audit_store.record_confirmed_crm_action(
            call_id=clean_call,
            borrower_token=clean_token,
            endpoint=spec.endpoint,
            payload=payload,
            queue_tier=spec.queue_tier,
            staged_action=spec.code,
            confirmed_by=clean_agent,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            policy_version=spec.policy_version,
            delivery_state=delivery_state,
            crm_stage_code=spec.code,
            trigger_reason=spec.trigger_reason,
            upgrade_lock_mode=spec.confirmed_lock_mode,
            upgrade_lock_ttl_sec=spec.confirmed_lock_ttl_sec,
            place_legal_hold=eff_hold,
            legal_hold_ttl_sec=eff_hold_ttl,
        )

        event = {
            "id": stored_rec.get("id"),
            "endpoint": stored_rec["endpoint"],
            "headers": {"Idempotency-Key": idempotency_key},
            "payload": stored_rec["payload"],
            "queue_tier": stored_rec["queue_tier"],
            "staged_action": stored_rec["staged_action"],
            "crm_stage_code": stored_rec["crm_stage_code"],
            "policy_version": stored_rec["policy_version"],
            "idempotency_key": idempotency_key,
            "request_hash": request_hash,
            "delivery_state": stored_rec["delivery_state"],
            "supersedes_event_id": stored_rec.get("supersedes_event_id"),
            "replayed": replayed,
        }
        return event

    def dismiss_false_latch(
        self,
        ctx: GateContext,
        dec: GateDecision,
        dispute_reason: str,
        agent_id: str | None = None,
    ) -> dict:
        """Logs R-AGENT-DISPUTE truthfully; in-call latch remains immutable."""
        clean_call = _require_non_empty(ctx.call_id, "ctx.call_id")
        clean_token = _require_non_empty(ctx.borrower_token, "ctx.borrower_token")
        clean_reason = _require_non_empty(dispute_reason, "dispute_reason")
        clean_agent = _require_non_empty(agent_id, "agent_id") if agent_id is not None else None
        trigger = dec.crm_spec.trigger_reason if dec.crm_spec is not None else extract_trigger_reason(dec.reason_codes)
        self.audit_store.record_agent_dispute(
            call_id=clean_call,
            borrower_token=clean_token,
            dispute_reason=clean_reason,
            cleared_uncertainty_hold=False,
            disputed_reason=trigger,
            disputed_by=clean_agent,
        )
        lock_intact = bool(dec.account_locked_sqlite and self.audit_store.is_account_locked(clean_token))
        return {
            "logged_code": "R-AGENT-DISPUTE",
            "disputed_reason": trigger,
            "disputed_by": clean_agent,
            "cleared_uncertainty_hold": False,
            "in_call_latch_immutable": True,
            "uncertainty_qa_flagged": trigger == "R-PERSISTENT-UNCERTAINTY",
            "automated_bot_lock_intact": lock_intact,
            "requires_supervisor_to_clear_cross_call": dec.account_locked_sqlite,
        }
