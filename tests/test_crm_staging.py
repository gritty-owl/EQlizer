"""Regression, Property-Based, Migration, and Probe A-O Verification Tests for CRM Staging Pipeline."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import POLICY_VERSION, CrmPolicyConfig, resolve_crm_spec
from runtime.dispatcher import ActionDispatcher
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import (
    ConsentFlags,
    GateContext,
    IdempotencyConflictError,
    WindowObservation,
)
from runtime.stream_engine import StreamingSession


def _ctx(**overrides) -> GateContext:
    base = dict(
        call_id="CRM-CALL-01",
        borrower_token="CRM_SPK_01",
        loan_type="general_recovery",
        ist_hour=11.0,
        dpd_bucket=45,
        hardship_eligible=True,
        consent=ConsentFlags(recording=True, affect_analysis=True, training=False),
    )
    base.update(overrides)
    return GateContext(**base)


def _distress_obs(t_sec: float = 1.0) -> WindowObservation:
    return WindowObservation(
        t_sec=t_sec,
        voiced_ratio=0.80,
        pause_ratio=0.10,
        snr_db=16.0,
        arousal=0.75,
        valence=-0.85,
        probs=(0.01, 0.02, 0.01, 0.01, 0.95),
        distress_prob=0.95,
    )


def _calm_obs(t_sec: float = 1.0) -> WindowObservation:
    return WindowObservation(
        t_sec=t_sec,
        voiced_ratio=0.80,
        pause_ratio=0.10,
        snr_db=16.0,
        arousal=0.0,
        valence=0.20,
        probs=(0.80, 0.05, 0.05, 0.05, 0.05),
        distress_prob=0.05,
    )


def _latch_distress(ctx: GateContext, cfg: GateConfig | None = None):
    g = SafetyGate(cfg=cfg)
    g.decide(_distress_obs(1.0), ctx)
    dec = g.decide(_distress_obs(2.0), ctx)
    assert dec.reason_codes == ("R-DISTRESS",)
    return g, dec


def test_crm_policy_config_invariants() -> None:
    with pytest.raises(ValueError):
        CrmPolicyConfig(cooloff_days=0)
    with pytest.raises(ValueError):
        CrmPolicyConfig(npa_cliff=0, npa_threshold=90)
    with pytest.raises(ValueError):
        CrmPolicyConfig(npa_cliff=89, npa_threshold=90)
    with pytest.raises(ValueError):
        CrmPolicyConfig(priority_callback_hours=72.0)
    with pytest.raises(ValueError):
        CrmPolicyConfig(same_day_hours=12.0, priority_callback_hours=8.0)
    with pytest.raises(ValueError):
        CrmPolicyConfig(post_threshold_hours=0.0)
    with pytest.raises(ValueError):
        CrmPolicyConfig(soft_bot_suppression_hours=-1.0)
    with pytest.raises(ValueError):
        CrmPolicyConfig(cooloff_days=True)  # type: ignore[arg-type]


@settings(max_examples=120, deadline=None)
@given(
    dpd_days=st.integers(min_value=0, max_value=200),
    npa_cliff=st.integers(min_value=30, max_value=82),
    cooloff_days=st.integers(min_value=1, max_value=14),
    priority_hours=st.floats(min_value=6.0, max_value=48.0, allow_nan=False, allow_infinity=False),
    same_day_hours=st.floats(min_value=1.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    post_hours=st.floats(min_value=24.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    ist_hour=st.floats(min_value=0.0, max_value=23.99, allow_nan=False, allow_infinity=False),
    eligible=st.booleans(),
)
def test_property_resolve_and_confirm_consistency(
    dpd_days: int,
    npa_cliff: int,
    cooloff_days: int,
    priority_hours: float,
    same_day_hours: float,
    post_hours: float,
    ist_hour: float,
    eligible: bool,
) -> None:
    policy = CrmPolicyConfig(
        npa_cliff=npa_cliff,
        npa_threshold=90,
        cooloff_days=cooloff_days,
        priority_callback_hours=priority_hours,
        same_day_hours=same_day_hours,
        post_threshold_hours=post_hours,
    )
    cfg = GateConfig(dpd_npa_cliff=npa_cliff, dpd_npa_threshold=90, crm_policy=policy)
    ctx = _ctx(call_id=f"PROP-{dpd_days}", dpd_bucket=dpd_days, ist_hour=ist_hour, hardship_eligible=eligible)

    # First check direct resolver output aligns with confirmed execution when within calling hours
    g = SafetyGate(cfg=cfg)
    g.decide(_distress_obs(1.0), ctx)
    dec = g.decide(_distress_obs(2.0), ctx)
    if not dec.latched_in_call:
        # Outside calling hours before latch -> no CRM spec staged
        assert dec.reason_codes == ("R-HOURS",)
        assert dec.crm_spec is None
        return

    expected = resolve_crm_spec("R-DISTRESS", ctx, policy)
    assert dec.crm_spec == expected
    assert dec.crm_staged_action == expected.code
    assert dec.policy_eligibility_check_required is True

    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store)
    store.log_decision(ctx, dec, legal_hold=True)
    active = store.get_active_lock(ctx.borrower_token)
    assert active is not None
    assert active["lock_mode"] == "SOFT_BOT_SUPPRESSION"
    assert active["expires_ts_utc"] is not None
    ev = disp.confirm_crm_action(ctx, dec, agent_id="AGT-PROP")
    assert ev["endpoint"] == expected.endpoint
    assert ev["crm_stage_code"] == expected.code
    assert ev["payload"]["call_id"] == ctx.call_id
    assert ev["payload"]["policy_version"] == POLICY_VERSION
    assert ev["headers"]["Idempotency-Key"] == f"{ctx.call_id}:{expected.code}"
    store.close()


def test_probe_a_b_c_same_day_custom_cliff_and_drift_guard() -> None:
    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store)

    # Probe A: DPD=89..90 same-day review; DPD=105 post-threshold; distress payload has call_id
    ctx90 = _ctx(call_id="P-A-90", borrower_token="B-A90", dpd_bucket=90)
    _, d90 = _latch_distress(ctx90)
    store.log_decision(ctx90, d90, legal_hold=True)
    lock90 = store.get_active_lock("B-A90")
    assert lock90 is not None
    assert (lock90["expires_ts_utc"] - lock90["locked_ts_utc"]) == pytest.approx(4.0 * 3600.0, abs=1.0)
    ev90 = disp.confirm_crm_action(ctx90, d90, agent_id="AGT-1")
    assert ev90["endpoint"] == "POST /specialists/same-day-hardship-review"
    assert ev90["payload"]["call_id"] == "P-A-90"
    assert store.get_active_lock("B-A90")["lock_mode"] == "CONFIRMED_SAME_DAY_REVIEW"  # type: ignore[index]

    ctx105 = _ctx(call_id="P-A-105", borrower_token="B-A105", dpd_bucket=105)
    _, d105 = _latch_distress(ctx105)
    store.log_decision(ctx105, d105, legal_hold=True)
    ev105 = disp.confirm_crm_action(ctx105, d105, agent_id="AGT-1")
    assert ev105["endpoint"] == "POST /specialists/post-threshold-hardship-review"
    assert ev105["payload"]["call_id"] == "P-A-105"
    lock105 = store.get_active_lock("B-A105")
    assert lock105 is not None and lock105["lock_mode"] == "CONFIRMED_POST_THRESHOLD_REVIEW"
    assert (lock105["expires_ts_utc"] - lock105["locked_ts_utc"]) == pytest.approx(72.0 * 3600.0, abs=2.0)

    # Probe B: custom GateConfig(dpd_npa_cliff=85) at DPD=82 agrees across Gate -> Store -> Dispatcher
    custom_cfg = GateConfig(dpd_npa_cliff=85, dpd_npa_threshold=90)
    ctx82 = _ctx(call_id="P-B-82", borrower_token="B-B82", dpd_bucket=82)
    _, d82 = _latch_distress(ctx82, cfg=custom_cfg)
    store.log_decision(ctx82, d82, legal_hold=True)
    lock82 = store.get_active_lock("B-B82")
    assert lock82 is not None and (lock82["expires_ts_utc"] - lock82["locked_ts_utc"]) == pytest.approx(
        24.0 * 3600.0, abs=2.0
    )
    ev82 = disp.confirm_crm_action(ctx82, d82, agent_id="AGT-1")
    assert ev82["endpoint"] == "POST /dialer/suppress-and-hardship-ticket"
    assert ev82["payload"]["cool_off_days"] == 7

    # Probe C: drifted ctx at confirm time is rejected
    ctx_staged = _ctx(call_id="P-C-45", borrower_token="B-C45", dpd_bucket=45, hardship_eligible=True)
    _, d45 = _latch_distress(ctx_staged)
    with pytest.raises(ValueError, match="Context drift detected"):
        disp.confirm_crm_action(_ctx(call_id="P-C-45", borrower_token="B-C45", dpd_bucket=105), d45, agent_id="AGT-1")
    with pytest.raises(ValueError, match="Context drift detected"):
        disp.confirm_crm_action(
            _ctx(call_id="P-C-45", borrower_token="B-C45", dpd_bucket=45, hardship_eligible=False),
            d45,
            agent_id="AGT-1",
        )
    store.close()


def test_probe_g_h_i_no_resurrection_no_chaining_and_hash_idempotency() -> None:
    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store)
    ctx = _ctx(call_id="P-G-01", borrower_token="B-G1", dpd_bucket=45)
    g, dec1 = _latch_distress(ctx)
    store.log_decision(ctx, dec1, legal_hold=True)
    assert store.is_account_locked("B-G1") is True

    # Probe G: supervisor soft-resolves lock mid-call (row stays via UPDATE); subsequent 1 Hz ticks NEVER resurrect!
    assert store.supervisor_resolve_lock("B-G1", supervisor_id="SUP-10") is True
    assert store.is_account_locked("B-G1") is False
    dec2 = g.decide(_distress_obs(3.0), ctx)
    assert dec2.lock_transition_triggered is False
    store.log_decision(ctx, dec2, legal_hold=True)
    assert store.is_account_locked("B-G1") is False
    with pytest.raises(ValueError):
        store.supervisor_resolve_lock("B-G1", supervisor_id="   ")

    # Probe I: idempotent replay across different agent_ids + conflict detection + empty actor validation
    ev1 = disp.confirm_crm_action(ctx, dec1, agent_id="AGT-1")
    ev2 = disp.confirm_crm_action(ctx, dec1, agent_id="AGT-2")
    assert ev1["replayed"] is False
    assert ev2["replayed"] is True
    assert ev2["payload"]["confirmed_by"] == "AGT-1"
    assert len(store.get_confirmed_crm_events(limit=20)) == 1
    assert len(disp.confirmed_crm_events) == 1
    with pytest.raises(ValueError):
        disp.confirm_crm_action(ctx, dec1, agent_id="")

    # Same idempotency_key with changed business intent MUST raise IdempotencyConflictError
    tampered_spec = resolve_crm_spec("R-DISTRESS", _ctx(call_id="P-G-01", borrower_token="B-G1", dpd_bucket=85))
    with pytest.raises(IdempotencyConflictError):
        store.record_confirmed_crm_action(
            call_id="P-G-01",
            borrower_token="B-G1",
            endpoint=ev1["endpoint"],
            payload=ev1["payload"],
            queue_tier=ev1["queue_tier"],
            staged_action=ev1["staged_action"],
            confirmed_by="AGT-3",
            idempotency_key=ev1["idempotency_key"],
            request_hash="0" * 64,
            crm_stage_code=tampered_spec.code,
        )

    # Probe H: R-ACCOUNT-LOCK on active lock never renews/duplicates lock or chains ('R-ACCOUNT-LOCK', 'R-ACCOUNT-LOCK')
    ctx_redial = _ctx(call_id="P-H-REDIAL", borrower_token="B-H1", dpd_bucket=45)
    g_h, dec_h = _latch_distress(ctx_redial)
    store.log_decision(ctx_redial, dec_h, legal_hold=True)
    lock_before = store.get_active_lock("B-H1")
    assert lock_before is not None
    g_redial = SafetyGate(
        account_locked=True,
        prior_lock_reason=lock_before["reason_code"],
        prior_lock_id=lock_before["id"],
    )
    d_redial = g_redial.decide(_calm_obs(1.0), _ctx(call_id="P-H-2", borrower_token="B-H1", dpd_bucket=45))
    assert d_redial.reason_codes == ("R-ACCOUNT-LOCK", "R-DISTRESS")
    assert d_redial.lock_transition_triggered is False
    store.log_decision(_ctx(call_id="P-H-2", borrower_token="B-H1", dpd_bucket=45), d_redial, legal_hold=True)
    ev_redial = disp.confirm_crm_action(
        _ctx(call_id="P-H-2", borrower_token="B-H1", dpd_bucket=45),
        d_redial,
        agent_id="AGT-1",
    )
    assert ev_redial["headers"]["Idempotency-Key"] == f"P-H-2:LOCK-{lock_before['id']}:STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"
    lock_after = store.get_active_lock("B-H1")
    assert lock_after is not None and lock_after["id"] == lock_before["id"]
    store.close()


def test_probe_j_and_m_symmetric_retention_and_stream_consent_withdrawal() -> None:
    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store)

    # Call 1 held under legal_hold=True; Call 2 unheld
    ctx_held = _ctx(call_id="CALL-HELD", borrower_token="B-JM", dpd_bucket=45)
    _, d_held = _latch_distress(ctx_held)
    store.log_decision(ctx_held, d_held, legal_hold=True)
    disp.confirm_crm_action(ctx_held, d_held, agent_id="AGT-1")
    disp.dismiss_false_latch(ctx_held, d_held, "Dispute on held call")

    ctx_open = _ctx(call_id="CALL-OPEN", borrower_token="B-JM", dpd_bucket=45)
    d_open = SafetyGate().decide(_calm_obs(1.0), ctx_open)
    store.log_decision(ctx_open, d_open, legal_hold=False)
    d_hard = SafetyGate().decide(
        WindowObservation(1.0, 0.8, 0.1, 15.0, -0.2, -0.3, (0.2, 0.05, 0.05, 0.65, 0.05)),
        ctx_open,
    )
    disp.confirm_crm_action(ctx_open, d_hard, agent_id="AGT-1")
    disp.dismiss_false_latch(ctx_open, d_open, "Dispute on unheld call")

    # Probe J: erase_borrower wipes CALL-OPEN records symmetrically while retaining CALL-HELD records!
    erase_stats = store.erase_borrower("B-JM")
    assert erase_stats["retained_legal_hold"] == 1
    assert erase_stats["deleted_audit_rows"] == 1
    assert erase_stats["deleted_crm_rows"] == 1
    assert erase_stats["deleted_dispute_rows"] == 1
    rem_crm = [e for e in store.get_confirmed_crm_events(limit=10) if e["borrower_token"] == "B-JM"]
    assert len(rem_crm) == 1 and rem_crm[0]["call_id"] == "CALL-HELD"
    assert store.is_account_locked("B-JM") is True

    # Probe M: StreamingSession post-latch consent withdrawal keeps legal_hold & handoff_packet
    ctx_m = _ctx(call_id="CALL-M", borrower_token="B-M1", dpd_bucket=45)
    sess = StreamingSession(ctx=ctx_m, audit_store=store, apply_dsp=False)
    # Drive internal gate directly to distress latch then withdraw consent and call step_1s
    sess.gate.decide(_distress_obs(1.0), sess.ctx)
    dec_lat = sess.gate.decide(_distress_obs(2.0), sess.ctx)
    store.log_decision(sess.ctx, dec_lat, legal_hold=dec_lat.account_locked_sqlite)
    sess.withdraw_consent_now()
    out_m = sess.step_1s(np.zeros(8000, dtype=np.float32))
    assert out_m.decision.action == "NO_INFERENCE_HUMAN_QUEUE"
    assert out_m.decision.reason_codes == ("R-CONSENT", "R-DISTRESS")
    assert out_m.handoff_packet is not None
    assert out_m.handoff_packet.crm_stage_code == "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"
    er_m = store.erase_call("CALL-M")
    assert er_m["deleted_rows"] == 0
    assert er_m["retained_legal_hold"] >= 2
    store.close()


def test_probe_o_calm_ptp_amrnb_babble_no_false_uncertainty_latch() -> None:
    cached_p = Path(__file__).resolve().parents[1] / "demo" / "cached_traces.json"
    if not cached_p.exists():
        pytest.skip("demo/cached_traces.json not present")
    data = json.loads(cached_p.read_text(encoding="utf-8"))
    key = "calm_ptp_amrnb_babble"
    if key not in data:
        pytest.skip(f"{key} missing from cached_traces.json")

    gcfg_d = data[key].get("gate_cfg", {})
    cfg = GateConfig(
        tau_distress=float(gcfg_d.get("tau_distress", 0.25)),
        tau_hi=float(gcfg_d.get("tau_hi", 0.55)),
        k_hits=int(gcfg_d.get("k_hits", 5)),
        n_window=int(gcfg_d.get("n_window", 7)),
        quad_min_p_distress=float(gcfg_d.get("quad_min_p_distress", 0.25)),
    )
    assert cfg.max_norm_entropy == pytest.approx(0.90)
    assert cfg.entropy_abstain_floor == pytest.approx(0.03)

    gate = SafetyGate(cfg=cfg)
    ctx = _ctx(call_id="PROBE-O", borrower_token="B-O")
    reasons = []
    for r in data[key]["trace"]:
        probs = tuple(float(r[s]) for s in ("calm_cooperative", "stressed", "angry", "resigned", "distressed"))
        d_prob = float(r["distress_prob"]) if r.get("distress_prob") is not None else None
        obs = WindowObservation(
            t_sec=float(r["t_sec"]),
            voiced_ratio=float(r.get("voiced_ratio", 0.85)),
            pause_ratio=float(r.get("pause_ratio", 0.10)),
            snr_db=float(r["snr_db"]),
            arousal=float(r["arousal"]),
            valence=float(r["valence"]),
            probs=probs,
            distress_prob=d_prob,
        )
        dec = gate.decide(obs, ctx)
        reasons.append(dec.reason_codes)
        assert dec.latched_in_call is False, f"Unexpected false latch on Probe O trace: {dec.reason_codes}"
    assert ("R-PERSISTENT-UNCERTAINTY",) not in reasons


def test_archive_safe_duplicate_migration_and_demo_db_smoke(tmp_path: Path) -> None:
    # 1. Synthetic dirty legacy DB containing duplicate (borrower_token, source_call_id) AND NULL source_call_id rows
    dirty_db = tmp_path / "dirty_legacy.db"
    conn = sqlite3.connect(dirty_db)
    conn.executescript(
        """
        CREATE TABLE locked_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            borrower_token TEXT NOT NULL,
            locked_ts_utc REAL NOT NULL,
            expires_ts_utc REAL DEFAULT NULL,
            source_call_id TEXT,
            reason_code TEXT NOT NULL,
            resolved_by_supervisor TEXT DEFAULT NULL,
            resolved_ts_utc REAL DEFAULT NULL
        );
        INSERT INTO locked_accounts (borrower_token, locked_ts_utc, source_call_id, reason_code)
        VALUES ('B1', 100.0, 'CALL-1', 'R-DISTRESS'),
               ('B1', 105.0, 'CALL-1', 'R-DISTRESS'),
               ('B2', 110.0, NULL, 'R-DISTRESS'),
               ('B2', 115.0, NULL, 'R-DISTRESS');
        """
    )
    conn.commit()
    conn.close()

    store = DPDPAuditStore(dirty_db)
    check = sqlite3.connect(dirty_db)
    rem_b1 = check.execute("SELECT id FROM locked_accounts WHERE borrower_token='B1'").fetchall()
    rem_b2 = check.execute("SELECT id FROM locked_accounts WHERE borrower_token='B2'").fetchall()
    archived = check.execute("SELECT orig_id, borrower_token, source_call_id FROM locked_accounts_migration_archive").fetchall()
    assert len(rem_b1) == 1 and rem_b1[0][0] == 2
    assert len(rem_b2) == 2  # NULL source_call_id rows are NEVER deleted by dedupe!
    assert archived == [(1, "B1", "CALL-1")]
    check.close()
    store.close()

    # 2. Non-destructive smoke check against an online SQLite backup (incl. WAL) of demo/eqlizer_demo.db
    demo_db = Path(__file__).resolve().parents[1] / "demo" / "eqlizer_demo.db"
    if demo_db.exists():
        tmp_copy = tmp_path / "demo_copy.db"
        before_conn = sqlite3.connect(f"file:{demo_db}?mode=ro", uri=True)
        before_count = before_conn.execute("SELECT COUNT(*) FROM locked_accounts").fetchone()[0]
        dst_conn = sqlite3.connect(tmp_copy)
        before_conn.backup(dst_conn)
        dst_conn.close()
        before_conn.close()

        migrated = DPDPAuditStore(tmp_copy)
        after_conn = sqlite3.connect(tmp_copy)
        after_count = after_conn.execute("SELECT COUNT(*) FROM locked_accounts").fetchone()[0]
        arch_count = after_conn.execute("SELECT COUNT(*) FROM locked_accounts_migration_archive").fetchone()[0]
        idx_names = {
            r[0]
            for r in after_conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert after_count + arch_count == before_count
        assert "idx_locked_accounts_call" in idx_names
        assert "idx_crm_idempotency" in idx_names
        after_conn.close()
        migrated.close()
