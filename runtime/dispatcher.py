"""Closed-Loop DPD-Aware CRM Staging & Handoff Packet Dispatcher for EQlizer v3.1."""
from __future__ import annotations

from dataclasses import dataclass

from runtime.audit_store import DPDPAuditStore
from runtime.schemas import GateContext, GateDecision, WindowObservation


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


class ActionDispatcher:
    """Stages human-confirmed CRM actions and emits plain-language supervisor handoff cards."""

    def __init__(self, audit_store: DPDPAuditStore) -> None:
        self.audit_store = audit_store
        self.confirmed_crm_events: list[dict] = []

    def build_handoff_packet(
        self,
        ctx: GateContext,
        obs: WindowObservation,
        dec: GateDecision,
    ) -> HandoffPacket:
        if dec.reason_codes and dec.reason_codes[0] == "R-PERSISTENT-UNCERTAINTY":
            opener = (
                "Hello, the phone line has heavy background noise. I want to make sure "
                "I hear you clearly—would you prefer a quick callback on a clearer line?"
            )
        else:
            opener = (
                "I can hear this is a difficult moment. There is no rush to discuss payment "
                "today—let me connect you to our customer support specialist."
            )
        return HandoffPacket(
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
            queue_tier=dec.queue_tier,
            reason_codes=dec.reason_codes,
            dpd_bucket=ctx.dpd_bucket,
            staged_crm_action=dec.crm_staged_action or "HUMAN_SPECIALIST_REVIEW",
            suggested_opener=opener,
            recent_arousal=round(obs.arousal, 3),
            recent_valence=round(obs.valence, 3),
            cross_call_locked=dec.account_locked_sqlite,
        )

    def confirm_crm_action(self, ctx: GateContext, dec: GateDecision, agent_id: str) -> dict:
        """Executes the 1-click Agent/Supervisor confirmed mock CRM write."""
        if not dec.account_locked_sqlite:
            endpoint = "POST /callbacks/retry-clearer-line"
            payload = {"borrower_token": ctx.borrower_token, "call_id": ctx.call_id, "lock_account": False}
        elif ctx.dpd_bucket >= 80:
            endpoint = "POST /specialists/24h-hardship-callback"
            payload = {
                "borrower_token": ctx.borrower_token,
                "dpd_bucket": ctx.dpd_bucket,
                "npa_cliff_protected": True,
                "confirmed_by": agent_id,
            }
        else:
            endpoint = "POST /dialer/suppress-7d-and-hardship-ticket"
            payload = {
                "borrower_token": ctx.borrower_token,
                "cool_off_days": 7,
                "dpd_bucket": ctx.dpd_bucket,
                "confirmed_by": agent_id,
            }
        event = {"endpoint": endpoint, "payload": payload, "queue_tier": dec.queue_tier}
        self.confirmed_crm_events.append(event)
        return event

    def dismiss_false_latch(
        self,
        ctx: GateContext,
        dec: GateDecision,
        dispute_reason: str,
    ) -> dict:
        """Logs R-AGENT-DISPUTE for QA; clears call-scoped uncertainty holds without breaking distress locks."""
        cleared_uncertainty = not dec.account_locked_sqlite
        self.audit_store.record_agent_dispute(
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
            dispute_reason=dispute_reason,
            cleared_uncertainty_hold=cleared_uncertainty,
        )
        return {
            "logged_code": "R-AGENT-DISPUTE",
            "cleared_uncertainty_hold": cleared_uncertainty,
            "automated_bot_lock_intact": True,
            "requires_supervisor_to_clear_cross_call": dec.account_locked_sqlite,
        }
