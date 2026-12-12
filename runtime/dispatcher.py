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

    def __init__(self, audit_store: DPDPAuditStore) -> None:
        self.audit_store = audit_store
        self.confirmed_crm_events: list[dict] = []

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
        dpd_npa_cliff: int = 80,
        dpd_npa_threshold: int = 90,
    ) -> dict:
        """Executes & persists 1-click Agent/Supervisor confirmed CRM write from frozen StagedCrmSpec."""
        del dpd_npa_cliff, dpd_npa_threshold  # Spec is frozen at SafetyGate stage time; never re-derived here.
        clean_agent = _require_non_empty(agent_id, "agent_id")
        clean_call = _require_non_empty(ctx.call_id, "ctx.call_id")
        clean_token = _require_non_empty(ctx.borrower_token, "ctx.borrower_token")

        spec = dec.crm_spec
        if spec is None:
            raise ValueError(
                f"No frozen GateDecision.crm_spec staged for action={dec.action!r}, reason={dec.reason_codes!r}"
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
            "dpd_days": spec.dpd_days,
            "hardship_eligible": spec.hardship_eligible,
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
        )

        event = {
            "endpoint": stored_rec["endpoint"],
            "headers": {"Idempotency-Key": idempotency_key},
            "payload": stored_rec["payload"],
            "queue_tier": stored_rec["queue_tier"],
            "staged_action": stored_rec["staged_action"],
            "crm_stage_code": stored_rec["crm_stage_code"],
            "policy_version": stored_rec["policy_version"],
            "idempotency_key": idempotency_key,
            "request_hash": request_hash,
            "delivery_state": delivery_state,
            "replayed": replayed,
        }
        if not replayed:
            self.confirmed_crm_events.append(event)
        return event

    def dismiss_false_latch(
        self,
        ctx: GateContext,
        dec: GateDecision,
        dispute_reason: str,
    ) -> dict:
        """Logs R-AGENT-DISPUTE truthfully; in-call latch remains immutable."""
        trigger = dec.crm_spec.trigger_reason if dec.crm_spec is not None else extract_trigger_reason(dec.reason_codes)
        self.audit_store.record_agent_dispute(
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
            dispute_reason=dispute_reason,
            cleared_uncertainty_hold=False,
            disputed_reason=trigger,
        )
        return {
            "logged_code": "R-AGENT-DISPUTE",
            "disputed_reason": trigger,
            "cleared_uncertainty_hold": False,
            "in_call_latch_immutable": True,
            "uncertainty_qa_flagged": trigger == "R-PERSISTENT-UNCERTAINTY",
            "automated_bot_lock_intact": True,
            "requires_supervisor_to_clear_cross_call": dec.account_locked_sqlite,
        }
