"""Unit and concurrency tests for outbox_relay.worker (separate transactional CRM relay)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from outbox_relay import CircuitBreaker, HttpWebhookTransport, OutboxRelayWorker, RelayResult
from runtime.audit_store import DPDPAuditStore
from runtime.dispatcher import ActionDispatcher
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import ConsentFlags, GateContext, WindowObservation


def _ctx(call_id: str, token: str, dpd: int = 45) -> GateContext:
    return GateContext(
        call_id=call_id,
        borrower_token=token,
        loan_type="general_recovery",
        ist_hour=11.0,
        dpd_bucket=dpd,
        hardship_eligible=True,
        consent=ConsentFlags(recording=True, affect_analysis=True),
    )


def _distress_obs(t: float = 1.0) -> WindowObservation:
    return WindowObservation(t, 0.8, 0.1, 16.0, 0.75, -0.85, (0.01, 0.02, 0.01, 0.01, 0.95), distress_prob=0.95)


def test_outbox_relay_end_to_end_retries_dlq_circuit_breaker_and_lease(tmp_path: Path) -> None:
    store = DPDPAuditStore(tmp_path / "relay.db")
    disp = ActionDispatcher(store)

    # 1. Stage R-PERSISTENT-UNCERTAINTY -> confirm -> promote to R-DISTRESS -> confirm (links X-Supersedes-Event-Id)
    ctx = _ctx("REL-CALL-1", "REL-BOR-1")
    g = SafetyGate(cfg=GateConfig(max_abstain_streak=2))
    for _ in range(2):
        dec_u = g.decide(WindowObservation(1.0, 0.7, 0.1, 2.0, 0.0, 0.0, (0.7, 0.1, 0.1, 0.05, 0.05)), ctx)
    store.log_decision(ctx, dec_u, legal_hold=False)
    ev_u = disp.confirm_crm_action(ctx, dec_u, agent_id="AGT-1")

    g.decide(_distress_obs(3.0), ctx)
    dec_d = g.decide(_distress_obs(4.0), ctx)
    store.log_decision(ctx, dec_d, legal_hold=True)
    ev_d = disp.confirm_crm_action(ctx, dec_d, agent_id="AGT-1")

    sent_headers: list[dict[str, str]] = []

    class _ScriptedTransport:
        def __init__(self) -> None:
            self.fail_next_transient = 0

        def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
            sent_headers.append(headers)
            if self.fail_next_transient > 0:
                self.fail_next_transient -= 1
                return RelayResult(ok=False, error="HTTP 503 Unavailable", permanent=False)
            return RelayResult(ok=True, external_crm_ref=f"EXT-{event['id']}")

    tr = _ScriptedTransport()
    cb = CircuitBreaker(failure_threshold=2, cooldown_sec=20.0)
    worker = OutboxRelayWorker(
        store, tr, batch_size=10, lease_sec=30.0, max_attempts=3, base_backoff_sec=5.0, circuit_breaker=cb
    )
    stats_ok = worker.poll_once(now_ts=100.0)
    assert stats_ok == {"claimed": 2, "delivered": 2, "retried": 0, "dead_lettered": 0, "circuit_open": 0}
    assert sent_headers[1].get("X-Supersedes-Event-Id") == str(ev_u["id"])
    evts = {e["id"]: e for e in store.get_confirmed_crm_events(limit=10)}
    assert evts[ev_u["id"]]["delivery_state"] == "DELIVERED"
    assert evts[ev_d["id"]]["delivery_state"] == "DELIVERED"
    assert evts[ev_d["id"]]["external_crm_ref"] == f"EXT-{ev_d['id']}"

    # 2. Transient 503 backoff -> subsequent recovery -> DELIVERED
    ctx2 = _ctx("REL-CALL-2", "REL-BOR-2")
    g2 = SafetyGate()
    g2.decide(_distress_obs(1.0), ctx2)
    dec2 = g2.decide(_distress_obs(2.0), ctx2)
    store.log_decision(ctx2, dec2, legal_hold=True)
    ev2 = disp.confirm_crm_action(ctx2, dec2, agent_id="AGT-2")

    tr.fail_next_transient = 1
    s_ret = worker.poll_once(now_ts=200.0)
    assert s_ret["retried"] == 1 and s_ret["delivered"] == 0
    assert store.poll_pending if hasattr(store, "poll_pending") else True
    # Too early for backoff (5s)
    assert worker.poll_once(now_ts=202.0)["claimed"] == 0
    # After 5s backoff -> delivered
    s_rec = worker.poll_once(now_ts=206.0)
    assert s_rec["delivered"] == 1
    assert [e for e in store.get_confirmed_crm_events(limit=10) if e["id"] == ev2["id"]][0]["delivery_state"] == "DELIVERED"

    # 3. Permanent 4xx immediately transitions to DEAD_LETTER without tripping circuit breaker
    ctx3 = _ctx("REL-CALL-3", "REL-BOR-3")
    g3 = SafetyGate()
    g3.decide(_distress_obs(1.0), ctx3)
    dec3 = g3.decide(_distress_obs(2.0), ctx3)
    store.log_decision(ctx3, dec3, legal_hold=True)
    ev3 = disp.confirm_crm_action(ctx3, dec3, agent_id="AGT-3")

    class _PermFailTransport:
        def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
            return RelayResult(ok=False, error="HTTP 422 Invalid Schema", permanent=True)

    worker_perm = OutboxRelayWorker(store, _PermFailTransport(), max_attempts=5, circuit_breaker=cb)
    s_perm = worker_perm.poll_once(now_ts=300.0)
    assert s_perm["dead_lettered"] == 1 and s_perm["circuit_open"] == 0
    assert [e for e in store.get_confirmed_crm_events(limit=10) if e["id"] == ev3["id"]][0]["delivery_state"] == "DEAD_LETTER"

    # 4. Circuit breaker opens after failure_threshold=2 transient failures and recovers after cooldown
    ctx4 = _ctx("REL-CALL-4", "REL-BOR-4")
    g4 = SafetyGate()
    g4.decide(_distress_obs(1.0), ctx4)
    dec4 = g4.decide(_distress_obs(2.0), ctx4)
    store.log_decision(ctx4, dec4, legal_hold=True)
    disp.confirm_crm_action(ctx4, dec4, agent_id="AGT-4")

    tr.fail_next_transient = 2
    worker.poll_once(now_ts=400.0)  # attempt 1 -> failure 1
    worker.poll_once(now_ts=410.0)  # attempt 2 -> failure 2 -> circuit opens until 430.0
    assert cb.is_open(now_ts=420.0) is True
    s_open = worker.poll_once(now_ts=420.0)
    assert s_open["circuit_open"] == 1 and s_open["claimed"] == 0
    # After cooldown (431.0), half-open probe succeeds and closes circuit
    s_half = worker.poll_once(now_ts=431.0)
    assert s_half["delivered"] == 1 and cb.is_open(now_ts=431.0) is False

    # 5. Stale DISPATCHING lease recovery (crashed worker simulation)
    ctx5 = _ctx("REL-CALL-5", "REL-BOR-5")
    g5 = SafetyGate()
    g5.decide(_distress_obs(1.0), ctx5)
    dec5 = g5.decide(_distress_obs(2.0), ctx5)
    store.log_decision(ctx5, dec5, legal_hold=True)
    disp.confirm_crm_action(ctx5, dec5, agent_id="AGT-5")
    leased = store.claim_pending_outbox_events(limit=5, lease_sec=30.0, now_ts=500.0)
    assert len(leased) == 1 and leased[0]["delivery_state"] == "DISPATCHING"
    assert worker.poll_once(now_ts=510.0)["claimed"] == 0  # lease still active
    s_stale = worker.poll_once(now_ts=535.0)
    assert s_stale["delivered"] == 1

    store.close()


def test_outbox_relay_concurrent_workers_and_real_http_server(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_relay.db"
    store = DPDPAuditStore(db_path)
    disp = ActionDispatcher(store)

    n_events = 12
    for i in range(n_events):
        ctx = _ctx(f"CONC-{i}", f"BOR-CONC-{i}")
        g = SafetyGate()
        g.decide(_distress_obs(1.0), ctx)
        dec = g.decide(_distress_obs(2.0), ctx)
        store.log_decision(ctx, dec, legal_hold=True)
        disp.confirm_crm_action(ctx, dec, agent_id="AGT-C")

    delivered_keys: list[str] = []
    lock = threading.Lock()

    class _ConcurrentTransport:
        def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
            with lock:
                delivered_keys.append(headers["Idempotency-Key"])
            return RelayResult(ok=True, external_crm_ref=f"CRM-{event['id']}")

    store_w1 = DPDPAuditStore(db_path)
    store_w2 = DPDPAuditStore(db_path)
    w1 = OutboxRelayWorker(store_w1, _ConcurrentTransport(), batch_size=3)
    w2 = OutboxRelayWorker(store_w2, _ConcurrentTransport(), batch_size=3)

    def _drain(worker: OutboxRelayWorker) -> None:
        while True:
            st = worker.poll_once()
            if st["claimed"] == 0:
                break

    t1 = threading.Thread(target=_drain, args=(w1,))
    t2 = threading.Thread(target=_drain, args=(w2,))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert len(delivered_keys) == n_events
    assert len(set(delivered_keys)) == n_events
    store_w1.close()
    store_w2.close()

    # Real local HTTP webhook smoke test
    received_reqs: list[tuple[str, dict, dict]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n_bytes = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n_bytes).decode("utf-8")
            received_reqs.append(
                (
                    self.path,
                    {k.lower(): v for k, v in self.headers.items()},
                    json.loads(raw),
                )
            )
            resp_bytes = json.dumps({"ticket_id": "REAL-HTTP-9001"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        ctx_h = _ctx("HTTP-CALL-1", "BOR-HTTP-1")
        g_h = SafetyGate()
        g_h.decide(_distress_obs(1.0), ctx_h)
        dec_h = g_h.decide(_distress_obs(2.0), ctx_h)
        store.log_decision(ctx_h, dec_h, legal_hold=True)
        ev_h = disp.confirm_crm_action(ctx_h, dec_h, agent_id="AGT-HTTP")

        http_tr = HttpWebhookTransport(f"http://127.0.0.1:{port}", timeout_sec=3.0, bearer_token="tok-123")
        http_worker = OutboxRelayWorker(store, http_tr)
        st_h = http_worker.poll_once()
        assert st_h["delivered"] == 1
        assert len(received_reqs) == 1
        req_path, req_hdrs, req_body = received_reqs[0]
        assert req_path == "/dialer/suppress-and-hardship-ticket"
        assert req_hdrs["idempotency-key"] == ev_h["idempotency_key"]
        assert req_hdrs["x-request-hash"] == ev_h["request_hash"]
        assert req_hdrs["authorization"] == "Bearer tok-123"
        assert req_body["call_id"] == "HTTP-CALL-1"
        ev_db = [e for e in store.get_confirmed_crm_events(limit=10) if e["id"] == ev_h["id"]][0]
        assert ev_db["delivery_state"] == "DELIVERED"
        assert ev_db["external_crm_ref"] == "REAL-HTTP-9001"
    finally:
        srv.shutdown()
        srv.server_close()
        store.close()
