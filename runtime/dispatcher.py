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
        primary_reason = dec.reason_codes[0] if dec.reason_codes else ""
        if primary_reason == "R-PERSISTENT-UNCERTAINTY":
            opener = (
                "Hello, the phone line has heavy background noise. I want to make sure "
                "I hear you clearly—would you prefer a quick callback on a clearer line?"
            )
        elif primary_reason == "R-CORRUPT-STATE":
            opener = (
                "Thank you for holding—let me connect you directly with a human representative "
                "so we can assist you cleanly without automated audio checks."
            )
        elif primary_reason == "R-DEESCALATION-FAILED":
            opener = (
                "I hear your frustration and want to resolve your concern properly. "
                "Let me bring my senior supervisor onto the line right away."
            )
        elif primary_reason == "R-HARDSHIP":
            opener = (
                "It sounds like managing this installment has been tough. Let's review "
                "policy-approved restructuring or repayment support options together."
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

    def confirm_crm_action(
        self,
        ctx: GateContext,
        dec: GateDecision,
        agent_id: str,
        dpd_npa_cliff: int = 80,
        dpd_npa_threshold: int = 90,
    ) -> dict:
        """Executes & persists the 1-click Agent/Supervisor confirmed CRM write routed by staged action."""
        staged = dec.crm_staged_action or ""
        primary_reason = dec.reason_codes[0] if dec.reason_codes else ""
        if not staged:
            raise ValueError(f"No CRM action staged for decision action={dec.action!r}, reason={dec.reason_codes!r}")

        if primary_reason == "R-HARDSHIP" or "HARDSHIP_OPTIONS" in staged or "CREDIT_REVIEW" in staged:
            if ctx.hardship_eligible and "CREDIT_REVIEW" not in staged:
                endpoint = "POST /crm/surface-approved-restructuring-options"
            else:
                endpoint = "POST /crm/log-hardship-credit-review"
            payload = {
                "borrower_token": ctx.borrower_token,
                "call_id": ctx.call_id,
                "dpd_bucket": ctx.dpd_bucket,
                "hardship_eligible": ctx.hardship_eligible,
                "policy_eligibility_check_required": dec.policy_eligibility_check_required,
                "confirmed_by": agent_id,
            }
        elif primary_reason == "R-PERSISTENT-UNCERTAINTY" or "RETRY_CLEARER_LINE" in staged:
            endpoint = "POST /callbacks/retry-clearer-line"
            payload = {
                "borrower_token": ctx.borrower_token,
                "call_id": ctx.call_id,
                "lock_account": False,
                "confirmed_by": agent_id,
            }
        elif primary_reason == "R-CORRUPT-STATE" or "TECH_FALLBACK" in staged:
            endpoint = "POST /ops/telemetry-fallback-incident"
            payload = {
                "borrower_token": ctx.borrower_token,
                "call_id": ctx.call_id,
                "lock_account": False,
                "confirmed_by": agent_id,
            }
        elif primary_reason == "R-DEESCALATION-FAILED" or "SUPERVISOR_WARM_TRANSFER" in staged:
            endpoint = "POST /supervisors/warm-transfer-escalation"
            payload = {
                "borrower_token": ctx.borrower_token,
                "call_id": ctx.call_id,
                "dpd_bucket": ctx.dpd_bucket,
                "lock_account": False,
                "confirmed_by": agent_id,
            }
        elif dec.account_locked_sqlite:
            if ctx.dpd_bucket > dpd_npa_threshold or "NPA_HARDSHIP_SPECIALIST_REVIEW" in staged:
                endpoint = "POST /specialists/npa-hardship-review"
                payload = {
                    "borrower_token": ctx.borrower_token,
                    "dpd_bucket": ctx.dpd_bucket,
                    "post_npa_governance": True,
                    "confirmed_by": agent_id,
                }
            elif ctx.dpd_bucket >= dpd_npa_cliff or "24H_SENIOR_SPECIALIST_CALLBACK" in staged:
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
        else:
            raise ValueError(f"Unrecognized staged CRM action {staged!r} for reason={dec.reason_codes!r}")

        event = {
            "endpoint": endpoint,
            "payload": payload,
            "queue_tier": dec.queue_tier,
            "staged_action": staged,
        }
        self.confirmed_crm_events.append(event)
        self.audit_store.record_confirmed_crm_action(
            call_id=ctx.call_id,
            borrower_token=ctx.borrower_token,
            endpoint=endpoint,
            payload=payload,
            queue_tier=dec.queue_tier,
            staged_action=staged,
            confirmed_by=agent_id,
        )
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
