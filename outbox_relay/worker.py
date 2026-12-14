"""Transactional Outbox Relay Worker for EQlizer confirmed CRM events."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from runtime.audit_store import DPDPAuditStore


@dataclass(frozen=True)
class RelayResult:
    """Outcome of a single downstream CRM transport attempt."""

    ok: bool
    external_crm_ref: str | None = None
    error: str | None = None
    permanent: bool = False


class CrmTransport(Protocol):
    """Pluggable CRM webhook/API transport boundary."""

    def send(self, event: dict, headers: dict[str, str]) -> RelayResult: ...


class HttpWebhookTransport:
    """Stdlib urllib HTTP JSON transport for confirmed CRM events."""

    def __init__(
        self,
        base_url: str,
        timeout_sec: float = 5.0,
        bearer_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_sec = max(float(timeout_sec), 0.1)
        self.bearer_token = bearer_token
        self.extra_headers = dict(extra_headers or {})

    def _resolve_method_and_url(self, endpoint: str) -> tuple[str, str]:
        raw = str(endpoint or "").strip()
        if " " in raw:
            method, path = raw.split(" ", 1)
            method = method.strip().upper() or "POST"
            path = path.strip()
        else:
            method, path = "POST", raw
        if path.startswith(("http://", "https://")):
            return method, path
        if not path.startswith("/"):
            path = f"/{path}"
        return method, f"{self.base_url}{path}"

    def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
        method, url = self._resolve_method_and_url(str(event.get("endpoint", "/crm/events")))
        body = json.dumps(event.get("payload", {}), sort_keys=True).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
            **headers,
        }
        if self.bearer_token:
            req_headers["Authorization"] = f"Bearer {self.bearer_token}"

        req = urllib.request.Request(url=url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                raw_resp = resp.read().decode("utf-8", errors="replace").strip()
                ext_ref = f"HTTP-{status}-{event.get('id')}"
                if raw_resp:
                    try:
                        parsed = json.loads(raw_resp)
                        if isinstance(parsed, dict):
                            cand = parsed.get("external_crm_ref") or parsed.get("ticket_id") or parsed.get("id")
                            if cand:
                                ext_ref = str(cand)
                    except json.JSONDecodeError:
                        pass
                return RelayResult(ok=True, external_crm_ref=ext_ref)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            retryable = status in (408, 429) or status >= 500
            return RelayResult(
                ok=False,
                error=f"HTTP {status}: {err_body or exc.reason}",
                permanent=(not retryable),
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return RelayResult(ok=False, error=str(exc), permanent=False)


class CircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker with half-open cooldown recovery."""

    def __init__(self, failure_threshold: int = 5, cooldown_sec: float = 30.0) -> None:
        if int(failure_threshold) < 1:
            raise ValueError("failure_threshold must be >= 1")
        if float(cooldown_sec) < 0.0:
            raise ValueError("cooldown_sec must be >= 0.0")
        self.failure_threshold = int(failure_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until: float | None = None

    def is_open(self, now_ts: float | None = None) -> bool:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            return self._open_until is not None and now < self._open_until

    def allow_request(self, now_ts: float | None = None) -> bool:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            if self._open_until is None:
                return True
            return now >= self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._open_until = None

    def record_retryable_failure(self, now_ts: float | None = None) -> bool:
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold or self._open_until is not None:
                self._open_until = now + self.cooldown_sec
                return True
            return False


class OutboxRelayWorker:
    """Polls confirmed_crm_events using lease claims and dispatches to downstream CRM."""

    def __init__(
        self,
        store: DPDPAuditStore,
        transport: CrmTransport,
        batch_size: int = 25,
        lease_sec: float = 60.0,
        max_attempts: int = 5,
        base_backoff_sec: float = 5.0,
        max_backoff_sec: float = 300.0,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.store = store
        self.transport = transport
        self.batch_size = max(int(batch_size), 1)
        self.lease_sec = max(float(lease_sec), 1.0)
        self.max_attempts = max(int(max_attempts), 1)
        self.base_backoff_sec = max(float(base_backoff_sec), 0.0)
        self.max_backoff_sec = max(float(max_backoff_sec), self.base_backoff_sec)
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._stop_event = threading.Event()

    def _build_headers(self, event: dict) -> dict[str, str]:
        headers = {
            "Idempotency-Key": str(event.get("idempotency_key") or f"outbox-{event['id']}"),
            "X-Request-Hash": str(event.get("request_hash") or ""),
            "X-Policy-Version": str(event.get("policy_version") or ""),
        }
        if event.get("supersedes_event_id") is not None:
            headers["X-Supersedes-Event-Id"] = str(event["supersedes_event_id"])
        return headers

    def poll_once(self, now_ts: float | None = None) -> dict[str, int]:
        now = time.time() if now_ts is None else float(now_ts)
        if not self.circuit_breaker.allow_request(now_ts=now):
            return {
                "claimed": 0,
                "delivered": 0,
                "retried": 0,
                "dead_lettered": 0,
                "circuit_open": 1,
            }

        claimed = self.store.claim_pending_outbox_events(
            limit=self.batch_size,
            lease_sec=self.lease_sec,
            now_ts=now,
        )
        delivered = 0
        retried = 0
        dead_lettered = 0

        for idx, ev in enumerate(claimed):
            if idx > 0 and not self.circuit_breaker.allow_request(now_ts=now):
                # Circuit opened earlier in this batch; reschedule remaining claimed items cleanly
                self.store.mark_outbox_failed(
                    ev["id"],
                    "Circuit breaker opened mid-batch",
                    retry_delay_sec=self.circuit_breaker.cooldown_sec,
                    max_attempts=self.max_attempts + int(ev.get("attempt_count", 0)) + 1,
                    now_ts=now,
                    permanent=False,
                )
                retried += 1
                continue

            headers = self._build_headers(ev)
            try:
                res = self.transport.send(ev, headers)
            except Exception as exc:
                res = RelayResult(ok=False, error=str(exc), permanent=False)

            if res.ok:
                ref = res.external_crm_ref or f"CRM-{ev['id']}"
                self.store.mark_outbox_delivered(ev["id"], ref)
                self.circuit_breaker.record_success()
                delivered += 1
            else:
                attempts_so_far = int(ev.get("attempt_count", 0))
                delay = min(self.max_backoff_sec, self.base_backoff_sec * (2.0 ** attempts_so_far))
                new_state = self.store.mark_outbox_failed(
                    ev["id"],
                    res.error or "Relay delivery failed",
                    retry_delay_sec=delay,
                    max_attempts=self.max_attempts,
                    now_ts=now,
                    permanent=res.permanent,
                )
                if not res.permanent:
                    self.circuit_breaker.record_retryable_failure(now_ts=now)
                if new_state == "DEAD_LETTER":
                    dead_lettered += 1
                else:
                    retried += 1

        return {
            "claimed": len(claimed),
            "delivered": delivered,
            "retried": retried,
            "dead_lettered": dead_lettered,
            "circuit_open": int(self.circuit_breaker.is_open(now_ts=now)),
        }

    def stop(self) -> None:
        self._stop_event.set()

    def run_forever(self, poll_interval_sec: float = 1.0) -> None:
        self._stop_event.clear()
        interval = max(float(poll_interval_sec), 0.05)
        while not self._stop_event.is_set():
            self.poll_once()
            self._stop_event.wait(interval)
