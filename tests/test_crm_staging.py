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
    LockStateConflictError,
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
    with pytest.raises(ValueError):
        CrmPolicyConfig(npa_threshold=90, cooloff_days=90)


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
    assert ev["payload"]["policy_version"] == expected.policy_version
    assert expected.policy_version == policy.policy_version_tag()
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

    # Probe G + AB: supervisor soft-resolves lock mid-call (row stays via UPDATE); subsequent 1 Hz ticks NEVER resurrect,
    # AND confirming a supervisor-resolved lock raises LockStateConflictError without writing split-brain CRM events!
    assert store.supervisor_resolve_lock("B-G1", supervisor_id="SUP-10") is True
    assert store.is_account_locked("B-G1") is False
    dec2 = g.decide(_distress_obs(3.0), ctx)
    assert dec2.lock_transition_triggered is False
    store.log_decision(ctx, dec2, legal_hold=True)
    assert store.is_account_locked("B-G1") is False
    with pytest.raises(LockStateConflictError, match="supervisor"):
        disp.confirm_crm_action(ctx, dec1, agent_id="AGT-1")
    assert len(store.get_confirmed_crm_events(limit=20)) == 0
    with pytest.raises(ValueError):
        store.supervisor_resolve_lock("B-G1", supervisor_id="   ")

    # Probe I: idempotent replay across different agent_ids + conflict detection + empty actor validation
    ctx_i = _ctx(call_id="P-I-01", borrower_token="B-I1", dpd_bucket=45)
    _, dec_i = _latch_distress(ctx_i)
    store.log_decision(ctx_i, dec_i, legal_hold=True)
    ev1 = disp.confirm_crm_action(ctx_i, dec_i, agent_id="AGT-1")
    ev2 = disp.confirm_crm_action(ctx_i, dec_i, agent_id="AGT-2")
    assert ev1["replayed"] is False
    assert ev2["replayed"] is True
    assert ev2["payload"]["confirmed_by"] == "AGT-1"
    assert len(store.get_confirmed_crm_events(limit=20)) == 1
    assert len(disp.confirmed_crm_events) == 1
    with pytest.raises(ValueError):
        disp.confirm_crm_action(ctx_i, dec_i, agent_id="")

    # Same idempotency_key with changed business intent MUST raise IdempotencyConflictError
    tampered_spec = resolve_crm_spec("R-DISTRESS", _ctx(call_id="P-I-01", borrower_token="B-I1", dpd_bucket=85))
    with pytest.raises(IdempotencyConflictError):
        store.record_confirmed_crm_action(
            call_id="P-I-01",
            borrower_token="B-I1",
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

    default_cfg = GateConfig()
    assert default_cfg.max_norm_entropy == pytest.approx(0.90)
    assert default_cfg.entropy_abstain_floor == pytest.approx(0.03)

    gcfg_d = data[key].get("gate_cfg", {})
    cfg = GateConfig(
        tau_distress=float(gcfg_d.get("tau_distress", 0.25)),
        tau_hi=float(gcfg_d.get("tau_hi", 0.55)),
        k_hits=int(gcfg_d.get("k_hits", 5)),
        n_window=int(gcfg_d.get("n_window", 7)),
        quad_min_p_distress=float(gcfg_d.get("quad_min_p_distress", 0.25)),
        max_norm_entropy=float(gcfg_d.get("max_norm_entropy", 0.90)),
        entropy_abstain_floor=float(gcfg_d.get("entropy_abstain_floor", 0.03)),
    )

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


def test_probes_aa_ac_ae_af_ag_hardening(tmp_path: Path) -> None:
    import time

    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store)

    # Probe AA: Cross-call and cross-borrower spec replay MUST be blocked
    ctx_a = _ctx(call_id="AA-CALL-A", borrower_token="AA-BOR-A", dpd_bucket=45)
    _, dec_a = _latch_distress(ctx_a)
    with pytest.raises(ValueError, match="Context drift detected"):
        disp.confirm_crm_action(_ctx(call_id="AA-CALL-B", borrower_token="AA-BOR-A", dpd_bucket=45), dec_a, agent_id="AGT-1")
    with pytest.raises(ValueError, match="Context drift detected"):
        disp.confirm_crm_action(_ctx(call_id="AA-CALL-A", borrower_token="AA-BOR-B", dpd_bucket=45), dec_a, agent_id="AGT-1")
    assert store.is_account_locked("AA-BOR-B") is False

    # Probe AC: Confirming an expired soft lock MUST raise LockStateConflictError and NOT resurrect it
    ctx_ac = _ctx(call_id="AC-CALL", borrower_token="AC-BOR", dpd_bucket=45)
    _, dec_ac = _latch_distress(ctx_ac)
    store.log_decision(ctx_ac, dec_ac, legal_hold=True, lock_ttl_sec=0.005)
    time.sleep(0.025)
    assert store.is_account_locked("AC-BOR") is False
    with pytest.raises(LockStateConflictError, match="expired"):
        disp.confirm_crm_action(ctx_ac, dec_ac, agent_id="AGT-1")
    assert store.is_account_locked("AC-BOR") is False
    assert len([e for e in store.get_confirmed_crm_events(limit=20) if e["borrower_token"] == "AC-BOR"]) == 0

    # Probe AE: erase_call retains pre-latch causal audit rows of a held call & erases migration archive on unheld calls
    ctx_ae = _ctx(call_id="AE-HELD", borrower_token="AE-BOR", dpd_bucket=45)
    g_ae = SafetyGate()
    d_cand = g_ae.decide(_distress_obs(1.0), ctx_ae)
    store.log_decision(ctx_ae, d_cand, legal_hold=d_cand.account_locked_sqlite)
    d_lat = g_ae.decide(_distress_obs(2.0), ctx_ae)
    store.log_decision(ctx_ae, d_lat, legal_hold=d_lat.account_locked_sqlite)
    er_held = store.erase_call("AE-HELD")
    assert er_held == {"deleted_rows": 0, "retained_legal_hold": 2}
    ae_logs = [r for r in store.get_recent_logs(limit=20) if r["call_id"] == "AE-HELD"]
    assert len(ae_logs) == 2

    ctx_ae_open = _ctx(call_id="AE-OPEN", borrower_token="AE-BOR-OPEN", dpd_bucket=45)
    d_open = SafetyGate().decide(_calm_obs(1.0), ctx_ae_open)
    store.log_decision(ctx_ae_open, d_open, legal_hold=False)
    store._conn.execute(
        "INSERT INTO locked_accounts_migration_archive (archived_ts_utc, orig_id, borrower_token, source_call_id, reason_code) "
        "VALUES (1.0, 99, 'AE-BOR-OPEN', 'AE-OPEN', 'R-DISTRESS')"
    )
    er_open = store.erase_call("AE-OPEN")
    assert er_open == {"deleted_rows": 1, "retained_legal_hold": 0}
    assert (
        store._conn.execute(
            "SELECT COUNT(*) FROM locked_accounts_migration_archive WHERE source_call_id='AE-OPEN'"
        ).fetchone()[0]
        == 0
    )

    # Probe AF: erase_borrower preserves active unresolved locks (including NULL source_call_id in legacy DBs) & erases archive
    af_db = tmp_path / "af_legacy.db"
    af_conn = sqlite3.connect(af_db)
    af_conn.executescript(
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
        VALUES ('AF-BOR', 100.0, NULL, 'R-DISTRESS');
        """
    )
    af_conn.commit()
    af_conn.close()
    af_store = DPDPAuditStore(af_db)
    ctx_af = _ctx(call_id="AF-NOHOLD", borrower_token="AF-BOR", dpd_bucket=45)
    _, dec_af = _latch_distress(ctx_af)
    af_store.log_decision(ctx_af, dec_af, legal_hold=False)
    af_store._conn.execute(
        "INSERT INTO locked_accounts_migration_archive (archived_ts_utc, orig_id, borrower_token, source_call_id, reason_code) "
        "VALUES (1.0, 100, 'AF-BOR', 'AF-OLD', 'R-DISTRESS')"
    )
    er_af1 = af_store.erase_borrower("AF-BOR")
    assert er_af1["deleted_archive_rows"] == 1
    assert er_af1["deleted_lock_rows"] == 0
    assert af_store.is_account_locked("AF-BOR") is True
    assert af_store.supervisor_resolve_lock("AF-BOR", supervisor_id="SUP-AF") is True
    # Add a held call for AF-BOR to verify NOT IN with NULL source_call_id still deletes resolved NULL lock
    ctx_af_held = _ctx(call_id="AF-HELD", borrower_token="AF-BOR", dpd_bucket=45)
    _, dec_af_h = _latch_distress(ctx_af_held)
    af_store.log_decision(ctx_af_held, dec_af_h, legal_hold=True)
    er_af2 = af_store.erase_borrower("AF-BOR")
    assert er_af2["deleted_lock_rows"] == 1
    assert af_store.is_account_locked("AF-BOR") is True  # AF-HELD lock remains active
    af_store.close()

    # Probe AG: StreamingSession.withdraw_consent_now() zeroes normaliser EWMA & affect EMA in RAM
    ctx_ag = _ctx(call_id="AG-RAM", borrower_token="AG-BOR", dpd_bucket=45)
    sess = StreamingSession(ctx=ctx_ag, audit_store=store, apply_dsp=False)
    t = np.linspace(0.0, 1.0, 8000, dtype=np.float32)
    sess.step_1s(0.25 * np.sin(2.0 * np.pi * 450.0 * t).astype(np.float32))
    assert sess.normaliser._voiced_steps >= 1
    assert sess._ema_a is not None
    sess.withdraw_consent_now()
    assert sess.ring._filled == 0
    assert sess.normaliser._voiced_steps == 0
    assert np.allclose(sess.normaliser._mu_ewma, sess.normaliser.priors.mu_pop[sess.normaliser._anat_idx])
    assert sess._ema_a is None and sess._ema_v is None and sess._ema_p is None and sess._ema_d is None

    # P0-4: Expired unresolved non-held locks MUST be erased by erase_borrower() and erase_call()
    ctx_exp = _ctx(call_id="EXP-CALL-1", borrower_token="EXP-BOR", dpd_bucket=45)
    _, dec_exp = _latch_distress(ctx_exp)
    store.log_decision(ctx_exp, dec_exp, legal_hold=False, lock_ttl_sec=0.005)
    time.sleep(0.025)
    assert store.is_account_locked("EXP-BOR") is False
    er_exp_c = store.erase_call("EXP-CALL-1")
    assert er_exp_c == {"deleted_rows": 1, "retained_legal_hold": 0}
    assert store._conn.execute("SELECT COUNT(*) FROM locked_accounts WHERE borrower_token='EXP-BOR'").fetchone()[0] == 0

    ctx_exp2 = _ctx(call_id="EXP-CALL-2", borrower_token="EXP-BOR-2", dpd_bucket=45)
    _, dec_exp2 = _latch_distress(ctx_exp2)
    store.log_decision(ctx_exp2, dec_exp2, legal_hold=False, lock_ttl_sec=0.005)
    time.sleep(0.025)
    er_exp_b = store.erase_borrower("EXP-BOR-2")
    assert er_exp_b["deleted_lock_rows"] == 1
    assert er_exp_b["retained_legal_hold"] == 0
    assert store._conn.execute("SELECT COUNT(*) FROM locked_accounts WHERE borrower_token='EXP-BOR-2'").fetchone()[0] == 0
    store.close()


def test_v70_real_onnx_to_crm_staging_e2e_pipeline(tmp_path: Path) -> None:
    """Real v7.0 ONNX ensemble -> StreamingSession -> SafetyGate -> CRM Staging -> SQLite WAL E2E test."""
    import soundfile as sf
    from runtime.audio_dsp import SR_8K
    from runtime.loader import load_runtime_gate_config, load_runtime_stack

    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    calm_wav = root / "demo" / "wavs" / "calm_ptp_g711_alaw.wav"
    dis_g711_wav = root / "demo" / "wavs" / "distressed_ptp_g711_alaw.wav"
    dis_amr_wav = root / "demo" / "wavs" / "distressed_ptp_amrnb_babble.wav"
    if not (models_dir / "ssl_pstn_6l_v7_fp32.onnx").exists() or not dis_g711_wav.exists() or not calm_wav.exists():
        pytest.skip("Real v7.0 ONNX ensemble or demo/wavs not present")

    stack = load_runtime_stack(models_dir, n_threads=2)
    assert stack.model_version == "eqlizer-v7.0"
    assert stack.predictor.ssl_onnx_name == "ssl_pstn_6l_v7_fp32.onnx"
    assert stack.predictor.causal_baseline_rho == pytest.approx(0.28)
    assert stack.predictor.ema_alpha_distress == pytest.approx(0.65)
    assert stack.gate_cfg.k_hits == 5
    assert stack.gate_cfg.n_window == 7
    assert stack.gate_cfg.tau_distress == pytest.approx(0.55)
    assert stack.gate_cfg.cusum_threshold == pytest.approx(0.0)

    db_path = tmp_path / "v70_crm_e2e.db"
    store = DPDPAuditStore(db_path)
    jmode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(jmode).lower() == "wal"

    calm_pcm, sr_c = sf.read(calm_wav, dtype="float32")
    dis_g711_pcm, sr_dg = sf.read(dis_g711_wav, dtype="float32")
    assert sr_c == SR_8K and sr_dg == SR_8K

    def _stream_real(ctx: GateContext, pcm: np.ndarray, gate_cfg=None):
        outs = []
        with StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=stack.predictor,
            egemaps_extractor=stack.egemaps_extractor,
            normaliser_priors=stack.priors,
            gate_cfg=gate_cfg or stack.gate_cfg,
            apply_dsp=False,
        ) as sess:
            for s in range(len(pcm) // SR_8K):
                outs.append(sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]))
        return outs, sess

    # Scenario A: Calm G.711 WAV stays unlatched, zero CRM spec staged, zero locks written, model_version logged
    ctx_calm = _ctx(call_id="V7-CALM-01", borrower_token="V7-BOR-CALM", dpd_bucket=45)
    calm_outs, calm_sess = _stream_real(ctx_calm, calm_pcm)
    assert calm_sess._ssl_pool is None
    assert all(not o.decision.latched_in_call for o in calm_outs)
    assert all(o.decision.crm_spec is None for o in calm_outs)
    assert store.is_account_locked("V7-BOR-CALM") is False
    calm_logs = [r for r in store.get_recent_logs(limit=30) if r["call_id"] == "V7-CALM-01"]
    assert len(calm_logs) == len(calm_outs)
    assert all(r["model_version"] == "eqlizer-v7.0" for r in calm_logs)
    er_calm = store.erase_call("V7-CALM-01")
    assert er_calm["deleted_rows"] == len(calm_outs) and er_calm["retained_legal_hold"] == 0

    # Scenario B: Distressed G.711 WAV across all 4 DPD bands (0..79, 80..88, 89..90, >=91)
    dpd_matrix = [
        (45, "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET", "POST /dialer/suppress-and-hardship-ticket", "CONFIRMED_HARD_COOLOFF", 7 * 86400.0),
        (85, "STAGE_PRIORITY_HARDSHIP_CALLBACK", "POST /specialists/priority-hardship-callback", "CONFIRMED_PRIORITY_CALLBACK", 24 * 3600.0),
        (90, "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW", "POST /specialists/same-day-hardship-review", "CONFIRMED_SAME_DAY_REVIEW", 4 * 3600.0),
        (105, "STAGE_POST_THRESHOLD_HARDSHIP_REVIEW", "POST /specialists/post-threshold-hardship-review", "CONFIRMED_POST_THRESHOLD_REVIEW", 72 * 3600.0),
    ]
    for dpd, exp_code, exp_endpoint, exp_mode, exp_ttl in dpd_matrix:
        tok = f"V7-BOR-{dpd}"
        cid = f"V7-DIS-{dpd}"
        ctx_d = _ctx(call_id=cid, borrower_token=tok, dpd_bucket=dpd)
        outs_d, sess_d = _stream_real(ctx_d, dis_g711_pcm)
        assert sess_d._ssl_pool is None
        transitions = [o for o in outs_d if o.decision.lock_transition_triggered]
        assert len(transitions) == 1, f"Expected single lock transition on dpd={dpd}"
        latch_out = transitions[0]
        assert latch_out.decision.reason_codes == ("R-DISTRESS",)
        assert latch_out.handoff_packet is not None
        assert latch_out.handoff_packet.crm_stage_code == exp_code
        assert latch_out.handoff_packet.endpoint == exp_endpoint

        soft_lock = store.get_active_lock(tok)
        assert soft_lock is not None and soft_lock["lock_mode"] == "SOFT_BOT_SUPPRESSION"

        ev1 = sess_d.dispatcher.confirm_crm_action(ctx_d, latch_out.decision, agent_id="AGT-V7-1")
        assert ev1["delivery_state"] == "CONFIRMED_LOCAL"
        assert ev1["replayed"] is False
        assert ev1["endpoint"] == exp_endpoint
        assert ev1["crm_stage_code"] == exp_code

        hard_lock = store.get_active_lock(tok)
        assert hard_lock is not None and hard_lock["lock_mode"] == exp_mode
        assert (hard_lock["expires_ts_utc"] - hard_lock["locked_ts_utc"]) == pytest.approx(exp_ttl, abs=5.0)

        ev2 = sess_d.dispatcher.confirm_crm_action(ctx_d, latch_out.decision, agent_id="AGT-V7-2")
        assert ev2["replayed"] is True and ev2["payload"]["confirmed_by"] == "AGT-V7-1"
        with pytest.raises(ValueError, match="Context drift detected"):
            sess_d.dispatcher.confirm_crm_action(_ctx(call_id=cid, borrower_token=tok, dpd_bucket=dpd + 1), latch_out.decision, agent_id="AGT-V7-2")

    # Scenario C: Cross-call re-dial R-ACCOUNT-LOCK on locked dpd=45 borrower routes without renewing lock
    prior_lock = store.get_active_lock("V7-BOR-45")
    assert prior_lock is not None
    ctx_redial = _ctx(call_id="V7-REDIAL-45", borrower_token="V7-BOR-45", dpd_bucket=45)
    redial_outs, redial_sess = _stream_real(ctx_redial, calm_pcm[:SR_8K])
    d_redial = redial_outs[0].decision
    assert d_redial.reason_codes == ("R-ACCOUNT-LOCK", "R-DISTRESS")
    assert d_redial.lock_transition_triggered is False
    assert d_redial.crm_spec is not None and d_redial.crm_spec.code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"
    ev_redial = redial_sess.dispatcher.confirm_crm_action(ctx_redial, d_redial, agent_id="AGT-V7-R")
    assert ev_redial["endpoint"] == "POST /specialists/route-existing-protected-account"
    assert ev_redial["headers"]["Idempotency-Key"] == f"V7-REDIAL-45:LOCK-{prior_lock['id']}:STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"
    lock_after_redial = store.get_active_lock("V7-BOR-45")
    assert lock_after_redial is not None and lock_after_redial["id"] == prior_lock["id"]
    assert lock_after_redial["lock_mode"] == "CONFIRMED_HARD_COOLOFF"

    # Scenario D: AMR-NB + babble distressed WAV + supervisor resolve + no resurrection & LockStateConflictError
    if dis_amr_wav.exists():
        dis_amr_pcm, sr_da = sf.read(dis_amr_wav, dtype="float32")
        assert sr_da == SR_8K
        ctx_d_amr = _ctx(call_id="V7-AMR-SUP", borrower_token="V7-BOR-AMR", dpd_bucket=45)
        with StreamingSession(
            ctx=ctx_d_amr,
            audit_store=store,
            predictor=stack.predictor,
            egemaps_extractor=stack.egemaps_extractor,
            normaliser_priors=stack.priors,
            gate_cfg=stack.gate_cfg,
            apply_dsp=False,
        ) as sess_amr:
            latch_amr = None
            for s in range(len(dis_amr_pcm) // SR_8K):
                o_a = sess_amr.step_1s(dis_amr_pcm[s * SR_8K : (s + 1) * SR_8K])
                if o_a.decision.latched_in_call and latch_amr is None:
                    latch_amr = o_a.decision
                    assert store.supervisor_resolve_lock("V7-BOR-AMR", supervisor_id="SUP-V7") is True
                    assert store.is_account_locked("V7-BOR-AMR") is False
            assert latch_amr is not None and latch_amr.reason_codes == ("R-DISTRESS",)
            sess_amr.step_1s(np.zeros(SR_8K, dtype=np.float32))
            assert store.is_account_locked("V7-BOR-AMR") is False
            with pytest.raises(LockStateConflictError, match="supervisor"):
                sess_amr.dispatcher.confirm_crm_action(ctx_d_amr, latch_amr, agent_id="AGT-V7-AMR")
            assert [e for e in store.get_confirmed_crm_events(limit=20) if e["borrower_token"] == "V7-BOR-AMR"] == []

    # Scenario E: DPDP s6(4) live mid-call consent withdrawal post-latch flushes causal baseline + ring buffer
    ctx_e = _ctx(call_id="V7-DPDP-WITHDRAW", borrower_token="V7-BOR-DPDP", dpd_bucket=45)
    with StreamingSession(
        ctx=ctx_e,
        audit_store=store,
        predictor=stack.predictor,
        egemaps_extractor=stack.egemaps_extractor,
        normaliser_priors=stack.priors,
        gate_cfg=stack.gate_cfg,
        apply_dsp=False,
    ) as sess_e:
        latch_e = None
        for s in range(len(dis_g711_pcm) // SR_8K):
            o_e = sess_e.step_1s(dis_g711_pcm[s * SR_8K : (s + 1) * SR_8K])
            if o_e.decision.latched_in_call:
                latch_e = o_e.decision
                break
        assert latch_e is not None
        sess_e.withdraw_consent_now()
        assert sess_e.ring._filled == 0
        assert sess_e._cb_sum == 0.0 and sess_e._cb_cnt == 0
        assert sess_e._ema_a is None
        out_w = sess_e.step_1s(np.zeros(SR_8K, dtype=np.float32))
        assert out_w.decision.action == "NO_INFERENCE_HUMAN_QUEUE"
        assert out_w.decision.reason_codes == ("R-CONSENT", "R-DISTRESS")
        assert out_w.handoff_packet is not None
        ev_e = sess_e.dispatcher.confirm_crm_action(ctx_e, latch_e, agent_id="AGT-V7-E")
        assert ev_e["delivery_state"] == "CONFIRMED_LOCAL"
        er_e = store.erase_call("V7-DPDP-WITHDRAW")
        assert er_e["deleted_rows"] == 0 and er_e["retained_legal_hold"] >= 1

    # Scenario F: Custom CrmPolicyConfig remains decoupled from ensemble_config.json
    custom_crm = CrmPolicyConfig(npa_cliff=85, npa_threshold=90, cooloff_days=5)
    custom_gate_cfg = load_runtime_gate_config(models_dir, crm_policy=custom_crm)
    ctx_f = _ctx(call_id="V7-CUSTOM-POLICY", borrower_token="V7-BOR-82", dpd_bucket=82)
    outs_f, sess_f = _stream_real(ctx_f, dis_g711_pcm, gate_cfg=custom_gate_cfg)
    latch_f = next((o.decision for o in outs_f if o.decision.lock_transition_triggered), None)
    assert latch_f is not None and latch_f.crm_spec is not None
    assert latch_f.crm_spec.code == "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"
    assert latch_f.crm_spec.cool_off_days == 5
    ev_f = sess_f.dispatcher.confirm_crm_action(ctx_f, latch_f, agent_id="AGT-V7-F")
    assert ev_f["payload"]["cool_off_days"] == 5

    store.close()


def test_p0_crm_lock_integrity_outbox_legacy_migration_and_buffered_audit(tmp_path: Path) -> None:
    """Verify P0-1/P0-2/P0-3 fixes: no orphan/multi-lock race, outbox lifecycle, schema v2, and buffered routine logs."""
    import time
    from dataclasses import replace as _dc_replace

    store = DPDPAuditStore(":memory:", audit_flush_batch_size=3)
    disp = ActionDispatcher(store)

    # 1. Orphan confirmation without prior soft lock MUST raise LockStateConflictError (0 CRM rows, 0 locks)
    ctx_orphan = _ctx(call_id="P0-ORPHAN", borrower_token="P0-BOR-ORPHAN", dpd_bucket=45)
    _, dec_orphan = _latch_distress(ctx_orphan)
    with pytest.raises(LockStateConflictError, match="no active soft lock"):
        disp.confirm_crm_action(ctx_orphan, dec_orphan, agent_id="AGT-1")
    assert store.is_account_locked("P0-BOR-ORPHAN") is False
    assert [e for e in store.get_confirmed_crm_events(limit=20) if e["call_id"] == "P0-ORPHAN"] == []

    # 2. Concurrent-call multi-lock race: CALL-1 locks borrower; CALL-2 cannot fabricate a second lock on confirm
    ctx_c1 = _ctx(call_id="P0-RACE-1", borrower_token="P0-BOR-RACE", dpd_bucket=45)
    _, dec_c1 = _latch_distress(ctx_c1)
    store.log_decision(ctx_c1, dec_c1, legal_hold=True)
    ctx_c2 = _ctx(call_id="P0-RACE-2", borrower_token="P0-BOR-RACE", dpd_bucket=45)
    _, dec_c2 = _latch_distress(ctx_c2)
    store.log_decision(ctx_c2, dec_c2, legal_hold=True)  # skipped soft lock since already locked by CALL-1
    with pytest.raises(LockStateConflictError, match="no active soft lock"):
        disp.confirm_crm_action(ctx_c2, dec_c2, agent_id="AGT-2")
    assert (
        store._conn.execute("SELECT COUNT(*) FROM locked_accounts WHERE borrower_token='P0-BOR-RACE'").fetchone()[0]
        == 1
    )

    # 3. Expired + erased soft lock cannot be resurrected via confirm_crm_action()
    ctx_exp = _ctx(call_id="P0-EXP-ERASE", borrower_token="P0-BOR-EXP", dpd_bucket=45)
    _, dec_exp = _latch_distress(ctx_exp)
    store.log_decision(ctx_exp, dec_exp, legal_hold=False, lock_ttl_sec=0.005)
    time.sleep(0.025)
    er_exp = store.erase_call("P0-EXP-ERASE")
    assert er_exp["deleted_rows"] == 1
    with pytest.raises(LockStateConflictError, match="no active soft lock"):
        disp.confirm_crm_action(ctx_exp, dec_exp, agent_id="AGT-1")
    assert store.is_account_locked("P0-BOR-EXP") is False

    # 4. Falsy StagedCrmSpec(call_id="", borrower_token="") and non-None dpd_npa_cliff/threshold MUST be rejected
    bad_spec = _dc_replace(dec_c1.crm_spec, call_id="", borrower_token="")  # type: ignore[arg-type]
    bad_dec = _dc_replace(dec_c1, crm_spec=bad_spec)
    with pytest.raises(ValueError, match="must bind non-empty"):
        disp.confirm_crm_action(ctx_c1, bad_dec, agent_id="AGT-1")
    with pytest.raises(ValueError, match="frozen at SafetyGate stage time"):
        disp.confirm_crm_action(ctx_c1, dec_c1, agent_id="AGT-1", dpd_npa_cliff=70)

    # 5. request_hash covers confirmed_lock_mode / queue_tier / trigger_reason
    ev_c1 = disp.confirm_crm_action(ctx_c1, dec_c1, agent_id="AGT-1")
    mutated_spec = _dc_replace(
        dec_c1.crm_spec,  # type: ignore[arg-type]
        confirmed_lock_mode="CONFIRMED_SAME_DAY_REVIEW",
    )
    with pytest.raises(IdempotencyConflictError):
        disp.confirm_crm_action(ctx_c1, _dc_replace(dec_c1, crm_spec=mutated_spec), agent_id="AGT-2")

    # 6. ActionDispatcher.confirmed_crm_events reflects erase_call() (zero RAM DPDP leak)
    ctx_open_crm = _ctx(call_id="P0-ERASE-CRM", borrower_token="P0-BOR-OPEN", dpd_bucket=45)
    d_hard = SafetyGate().decide(
        WindowObservation(1.0, 0.8, 0.1, 15.0, -0.2, -0.3, (0.2, 0.05, 0.05, 0.65, 0.05)),
        ctx_open_crm,
    )
    store.log_decision(ctx_open_crm, d_hard, legal_hold=False)
    disp.confirm_crm_action(ctx_open_crm, d_hard, agent_id="AGT-1")
    assert any(e["call_id"] == "P0-ERASE-CRM" for e in disp.confirmed_crm_events)
    store.erase_call("P0-ERASE-CRM")
    assert all(e["call_id"] != "P0-ERASE-CRM" for e in disp.confirmed_crm_events)

    # 7. dismiss_false_latch validates agent_id/dispute_reason, records disputed_by, & truthful automated_bot_lock_intact
    with pytest.raises(ValueError):
        disp.dismiss_false_latch(ctx_c1, dec_c1, dispute_reason="   ", agent_id="AGT-1")
    with pytest.raises(ValueError):
        disp.dismiss_false_latch(ctx_c1, dec_c1, dispute_reason="Calm caller", agent_id="  ")
    res_locked = disp.dismiss_false_latch(ctx_c1, dec_c1, dispute_reason="Calm caller", agent_id="AGT-9")
    assert res_locked["disputed_by"] == "AGT-9"
    assert res_locked["automated_bot_lock_intact"] is True
    g_unc = SafetyGate()
    for _ in range(8):
        dec_unc = g_unc.decide(WindowObservation(1.0, 0.7, 0.1, 2.0, 0.0, 0.0, (0.7, 0.1, 0.1, 0.05, 0.05)), ctx_open_crm)
    res_unc = disp.dismiss_false_latch(ctx_open_crm, dec_unc, dispute_reason="Background TV", agent_id="AGT-9")
    assert res_unc["automated_bot_lock_intact"] is False
    row_disp = store._conn.execute(
        "SELECT disputed_by FROM agent_disputes WHERE call_id='P0-RACE-1' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row_disp == ("AGT-9",)

    # 8. Issue-2 promotion links supersedes_event_id & outbox lifecycle works end-to-end
    ctx_i2 = _ctx(call_id="P0-ISSUE2", borrower_token="P0-BOR-I2", dpd_bucket=45)
    g_i2 = SafetyGate()
    for _ in range(8):
        dec_i2_unc = g_i2.decide(WindowObservation(1.0, 0.7, 0.1, 2.0, 0.0, 0.0, (0.7, 0.1, 0.1, 0.05, 0.05)), ctx_i2)
    store.log_decision(ctx_i2, dec_i2_unc, legal_hold=False)
    ev_unc = disp.confirm_crm_action(ctx_i2, dec_i2_unc, agent_id="AGT-I2")
    g_i2.decide(_distress_obs(9.0), ctx_i2)
    dec_i2_dis = g_i2.decide(_distress_obs(10.0), ctx_i2)
    assert dec_i2_dis.lock_transition_triggered is True
    store.log_decision(ctx_i2, dec_i2_dis, legal_hold=True)
    ev_dis = disp.confirm_crm_action(ctx_i2, dec_i2_dis, agent_id="AGT-I2")
    assert ev_dis["supersedes_event_id"] == ev_unc["id"]

    pending = store.get_pending_outbox_events(limit=20)
    assert any(p["id"] == ev_dis["id"] for p in pending)
    st_retry = store.mark_outbox_failed(ev_dis["id"], "HTTP 503", retry_delay_sec=60.0, max_attempts=2, now_ts=1000.0)
    assert st_retry == "PENDING_OUTBOX"
    assert all(p["id"] != ev_dis["id"] for p in store.get_pending_outbox_events(now_ts=1010.0))
    assert any(p["id"] == ev_dis["id"] for p in store.get_pending_outbox_events(now_ts=1065.0))
    st_dlq = store.mark_outbox_failed(ev_dis["id"], "HTTP 503", retry_delay_sec=60.0, max_attempts=2, now_ts=1065.0)
    assert st_dlq == "DEAD_LETTER"
    assert store.mark_outbox_delivered(ev_c1["id"], "CRM-TKT-991") is True
    assert all(p["id"] != ev_c1["id"] for p in store.get_pending_outbox_events(now_ts=2000.0))

    # 9. Buffered routine log_decision(defer_sync=True) flushes on get_recent_logs() and batch threshold
    ctx_buf = _ctx(call_id="P0-BUF", borrower_token="P0-BOR-BUF", dpd_bucket=45)
    dec_norm = SafetyGate().decide(_calm_obs(1.0), ctx_buf)
    store.log_decision(ctx_buf, dec_norm, defer_sync=True)
    assert len(store._pending_audit_rows) == 1
    logs_buf = store.get_recent_logs(limit=50)
    assert len(store._pending_audit_rows) == 0
    assert any(r["call_id"] == "P0-BUF" for r in logs_buf)
    store.close()

    # 10. Legacy DB without `id` and with NULL `source_call_id` migrates atomically to schema v2 + indexes
    leg_db = tmp_path / "legacy_noid_null.db"
    lconn = sqlite3.connect(leg_db)
    lconn.executescript(
        """
        CREATE TABLE locked_accounts (
            borrower_token TEXT NOT NULL,
            locked_ts_utc REAL NOT NULL,
            source_call_id TEXT,
            reason_code TEXT NOT NULL,
            resolved_by_supervisor TEXT DEFAULT NULL,
            resolved_ts_utc REAL DEFAULT NULL
        );
        INSERT INTO locked_accounts (borrower_token, locked_ts_utc, source_call_id, reason_code)
        VALUES ('LEG-NULL', 100.0, NULL, 'R-DISTRESS');
        """
    )
    lconn.commit()
    lconn.close()
    leg_store = DPDPAuditStore(leg_db)
    assert int(leg_store._conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
    idx_names = {
        r[0]
        for r in leg_store._conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    }
    for req_idx in (
        "idx_audit_logs_call_id",
        "idx_audit_logs_token_hold",
        "idx_confirmed_crm_call_id",
        "idx_confirmed_crm_token",
        "idx_confirmed_crm_outbox",
        "idx_agent_disputes_call_id",
        "idx_agent_disputes_token",
        "idx_archive_call_id",
        "idx_archive_token",
        "idx_call_legal_holds_call",
        "idx_call_legal_holds_token",
    ):
        assert req_idx in idx_names
    assert leg_store.is_account_locked("LEG-NULL") is True
    leg_store.close()


def test_p1_policy_version_hash_priority_callback_legal_hold_lifecycle_and_v3_migration(tmp_path: Path) -> None:
    """Verify P1-2 CRM fixes: policy_version_tag, CONFIRMED_PRIORITY_CALLBACK, call_legal_holds TTL/release, and v3 backfill."""
    import time

    # 1. Default CrmPolicyConfig uses canonical POLICY_VERSION; custom config uses POLICY_VERSION+<sha256[:8]>
    def_pol = CrmPolicyConfig()
    cust_pol = CrmPolicyConfig(npa_cliff=75, npa_threshold=90, cooloff_days=5)
    assert def_pol.policy_version_tag() == POLICY_VERSION
    assert cust_pol.policy_version_tag() == f"{POLICY_VERSION}+{cust_pol.config_hash()}"
    assert len(cust_pol.config_hash()) == 8

    # 2. Band 2 (DPD 80..88) stages CONFIRMED_PRIORITY_CALLBACK (not CONFIRMED_HARD_COOLOFF)
    store = DPDPAuditStore(":memory:")
    disp = ActionDispatcher(store, retain_confirmed_crm_events=True)
    ctx_b2 = _ctx(call_id="P1-B2", borrower_token="P1-BOR-B2", dpd_bucket=84)
    _, d_b2 = _latch_distress(ctx_b2)
    assert d_b2.crm_spec is not None and d_b2.crm_spec.confirmed_lock_mode == "CONFIRMED_PRIORITY_CALLBACK"
    store.log_decision(ctx_b2, d_b2, legal_hold=True)
    ev_b2 = disp.confirm_crm_action(ctx_b2, d_b2, agent_id="AGT-P1")
    assert ev_b2["payload"]["lock_mode"] == "CONFIRMED_PRIORITY_CALLBACK"
    assert store.get_active_lock("P1-BOR-B2")["lock_mode"] == "CONFIRMED_PRIORITY_CALLBACK"  # type: ignore[index]

    # 3. DPO release_legal_hold() + supervisor resolve enables DPDP s8(7) erasure on held false-positive call
    assert store.erase_call("P1-B2")["deleted_rows"] == 0
    assert len(store.get_active_legal_holds(call_id="P1-B2")) == 1
    assert store.release_legal_hold("P1-B2", released_by="DPO-1", release_reason="Cleared false positive") == 1
    assert store.get_active_legal_holds(call_id="P1-B2") == []
    assert store.supervisor_resolve_lock("P1-BOR-B2", supervisor_id="SUP-P1") is True
    er_released = store.erase_call("P1-B2")
    assert er_released["deleted_rows"] == 1 and er_released["retained_legal_hold"] == 0

    # 4. TTL-bounded legal hold expires naturally and permits erasure
    ctx_ttl = _ctx(call_id="P1-LH-TTL", borrower_token="P1-BOR-TTL", dpd_bucket=45)
    d_calm = SafetyGate().decide(_calm_obs(1.0), ctx_ttl)
    store.log_decision(ctx_ttl, d_calm, legal_hold=True, legal_hold_ttl_sec=0.01, legal_hold_reason="TEMP_QA_HOLD")
    assert store.erase_call("P1-LH-TTL")["deleted_rows"] == 0
    time.sleep(0.03)
    er_ttl = store.erase_call("P1-LH-TTL")
    assert er_ttl["deleted_rows"] == 1 and er_ttl["retained_legal_hold"] == 0

    # 5. retain_confirmed_crm_events=True protects non-lock R-HARDSHIP CRM tickets under call_legal_holds
    ctx_hr = _ctx(call_id="P1-CRM-HOLD", borrower_token="P1-BOR-CRM-H", dpd_bucket=45)
    d_hr = SafetyGate().decide(
        WindowObservation(1.0, 0.8, 0.1, 15.0, -0.2, -0.3, (0.2, 0.05, 0.05, 0.65, 0.05)),
        ctx_hr,
    )
    store.log_decision(ctx_hr, d_hr, legal_hold=False)
    disp.confirm_crm_action(ctx_hr, d_hr, agent_id="AGT-P1")
    er_hr = store.erase_borrower("P1-BOR-CRM-H")
    assert er_hr["retained_legal_hold"] >= 1
    assert len([e for e in store.get_confirmed_crm_events(limit=20) if e["call_id"] == "P1-CRM-HOLD"]) == 1

    # 6. supersedes_event_id links promoted R-DISTRESS over R-DEESCALATION-FAILED & outbox claim/lease works
    ctx_de = _ctx(call_id="P1-DE-PROMO", borrower_token="P1-BOR-DE", dpd_bucket=45)
    g_de = SafetyGate(cfg=GateConfig(deescalation_max_windows=2))
    ang = WindowObservation(1.0, 0.8, 0.1, 15.0, 0.6, -0.2, (0.1, 0.1, 0.65, 0.05, 0.1))
    g_de.decide(ang, ctx_de)
    dec_de = g_de.decide(ang, ctx_de)
    assert dec_de.reason_codes == ("R-DEESCALATION-FAILED",)
    store.log_decision(ctx_de, dec_de, legal_hold=False)
    ev_de = disp.confirm_crm_action(ctx_de, dec_de, agent_id="AGT-DE", place_legal_hold=False)
    # Emulate promotion confirmation record by checking supersedes_event_id query for R-DISTRESS
    ctx_de2 = _ctx(call_id="P1-DE-PROMO", borrower_token="P1-BOR-DE", dpd_bucket=45)
    _, d_dis = _latch_distress(ctx_de2)
    store.log_decision(ctx_de2, d_dis, legal_hold=True)
    ev_dis = disp.confirm_crm_action(ctx_de2, d_dis, agent_id="AGT-DE")
    assert ev_dis["supersedes_event_id"] == ev_de["id"]

    # Outbox claim leases item as DISPATCHING so second claim does not double-pick until lease expires
    claimed1 = store.claim_pending_outbox_events(limit=10, lease_sec=30.0, now_ts=1000.0)
    assert any(c["id"] == ev_dis["id"] and c["delivery_state"] == "DISPATCHING" for c in claimed1)
    assert store.claim_pending_outbox_events(limit=10, lease_sec=30.0, now_ts=1010.0) == []
    claimed_recovered = store.claim_pending_outbox_events(limit=10, lease_sec=30.0, now_ts=1035.0)
    assert any(c["id"] == ev_dis["id"] for c in claimed_recovered)
    assert store.mark_outbox_failed(ev_dis["id"], "HTTP 422 Permanent", permanent=True, max_attempts=5) == "DEAD_LETTER"
    store.close()

    # 7. Schema v2 -> v3 migration backfills audit_logs(legal_hold=1) into call_legal_holds
    v2_db = tmp_path / "v2_legal_hold.db"
    c2 = sqlite3.connect(v2_db)
    c2.executescript(
        """
        CREATE TABLE audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_utc REAL NOT NULL,
            call_id TEXT NOT NULL,
            borrower_token TEXT NOT NULL,
            loan_type TEXT NOT NULL,
            notice_version_id TEXT NOT NULL,
            consent_affect INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            action TEXT NOT NULL,
            reason_codes TEXT NOT NULL,
            queue_tier TEXT NOT NULL,
            latched_in_call INTEGER NOT NULL,
            account_locked INTEGER NOT NULL,
            legal_hold INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO audit_logs VALUES (
            1, 500.0, 'V2-HELD-CALL', 'V2-BOR', 'general_recovery', 'IVR-1', 1,
            'eqlizer-v7.0', 'hand off to a human agent', '["R-DISTRESS"]',
            'TIER1_URGENT_DISTRESS', 1, 1, 1
        );
        PRAGMA user_version = 2;
        """
    )
    c2.commit()
    c2.close()
    s3 = DPDPAuditStore(v2_db)
    assert int(s3._conn.execute("PRAGMA user_version;").fetchone()[0]) == 3
    holds = s3.get_active_legal_holds(call_id="V2-HELD-CALL")
    assert len(holds) == 1 and holds[0]["hold_reason"] == "LEGACY_AUDIT_LEGAL_HOLD"
    assert s3.erase_call("V2-HELD-CALL")["deleted_rows"] == 0
    assert s3.release_legal_hold("V2-HELD-CALL", released_by="DPO-V3", release_reason="Backfill release test") == 1
    assert s3.erase_call("V2-HELD-CALL")["deleted_rows"] == 1
    s3.close()
