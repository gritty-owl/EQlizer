"""Separate transactional outbox relay package for downstream CRM webhook dispatch.

Kept strictly outside `runtime/` to preserve the offline ML perception firewall.
"""
from outbox_relay.worker import (
    CircuitBreaker,
    CrmTransport,
    HttpWebhookTransport,
    OutboxRelayWorker,
    RelayResult,
)

__all__ = [
    "CircuitBreaker",
    "CrmTransport",
    "HttpWebhookTransport",
    "OutboxRelayWorker",
    "RelayResult",
]
