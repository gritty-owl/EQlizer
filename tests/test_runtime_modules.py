"""Unit tests for audio_dsp, PriorClampedNormaliser, DPDPAuditStore, ActionDispatcher & metrics."""
from __future__ import annotations

import numpy as np

from eval.metrics import (
    compute_bfsi_roi_economics,
    concordance_correlation_coefficient,
    krippendorff_alpha,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    RingBuffer8k,
    SobbingSafeVADTracker,
    WIN_SAMPLES_8K,
    WIN_SAMPLES_16K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    g711_ulaw_codec,
    prepare_2_5s_window,
)
from runtime.audit_store import DPDPAuditStore
from runtime.dispatcher import ActionDispatcher
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, WindowObservation


def test_prepare_window_and_codecs_and_ring_flush() -> None:
    short = np.ones(4000, dtype=np.float32) * 0.2
    w8, w16 = prepare_2_5s_window(short)
    assert w8.shape == (WIN_SAMPLES_8K,)
    assert w16.shape == (WIN_SAMPLES_16K,)
    assert np.all(w8[:-4000] == 0.0)
    assert np.allclose(w8[-4000:], 0.2)

    # Stereo takes channel 0 (borrower leg)
    stereo = np.stack([np.ones(25000, dtype=np.float32) * 0.3, np.ones(25000, dtype=np.float32) * -0.9], axis=1)
    w8_s, _ = prepare_2_5s_window(stereo)
    assert np.allclose(w8_s, 0.3)

    # Bandpass & G.711 codecs preserve finite shape
    t = np.linspace(0, 2.5, WIN_SAMPLES_8K, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 600.0 * t)
    bp = apply_telephony_bandpass_8k(tone)
    ulaw = g711_ulaw_codec(bp)
    alaw = g711_alaw_codec(bp)
    assert np.all(np.isfinite(ulaw)) and np.all(np.isfinite(alaw))
    assert np.corrcoef(bp, ulaw)[0, 1] > 0.99
    assert np.corrcoef(bp, alaw)[0, 1] > 0.99

    # RAM RingBuffer flush zeroes memory on mid-call consent withdrawal
    rb = RingBuffer8k()
    rb.push(tone)
    rb.flush()
    w8_z, _ = rb.get_window()
    assert np.all(w8_z == 0.0)


def test_sobbing_safe_snr_tracks_pure_background() -> None:
    rng = np.random.default_rng(7)
    tracker = SobbingSafeVADTracker()
    # Clean low background + voiced burst
    bg = rng.normal(0.0, 0.005, size=WIN_SAMPLES_8K).astype(np.float32)
    t = np.linspace(0, 1.5, 12000, dtype=np.float32)
    speech = 0.15 * np.sin(2 * np.pi * 240.0 * t)
    sig_win = bg.copy()
    sig_win[4000:16000] += speech
    m = tracker.analyze_window(sig_win)
    assert m.voiced_ratio >= 0.45
    assert m.snr_db >= 15.0


def test_prior_clamped_normaliser_preserves_t0_crying() -> None:
    mu = np.zeros(88, dtype=np.float32)
    sig = np.ones(88, dtype=np.float32)
    norm = PriorClampedNormaliser(NormaliserPriors(mu_pop=mu, sigma_pop=sig))
    assert norm.output_dim == 93

    # Caller cries at +3.0 sigma on anatomical channels from t=0 for 300 seconds
    cry_feat = np.zeros(88, dtype=np.float32)
    cry_feat[list(norm.priors.anatomical_indices)] = 3.0
    cry_feat[20] = 2.5  # pathology channel (global only)

    for _ in range(300):
        out = norm.transform(cry_feat, is_voiced=True)
    # Bounded anatomical z-score MUST stay >= +2.0 sigma (clamped drift <= 1.0 sigma)
    assert np.all(out[list(norm.priors.anatomical_indices)] >= 1.99)
    # Raw global anatomical stream preserved at +3.0 sigma
    assert np.allclose(out[88:], 3.0)
    # Pathology channel stays global at +2.5 sigma
    assert np.isclose(out[20], 2.5)


def test_sqlite_cross_call_lock_erase_and_dispatcher(tmp_path) -> None:
    db = tmp_path / "audit.db"
    store = DPDPAuditStore(db)
    disp = ActionDispatcher(store)
    ctx_a = GateContext(call_id="C1", borrower_token="SPK_01", dpd_bucket=45)
    ctx_b = GateContext(call_id="C2", borrower_token="SPK_02", dpd_bucket=88)

    # 1. Persistent uncertainty does NOT write cross-call locked_accounts
    g_unc = SafetyGate()
    for _ in range(8):
        dec_u = g_unc.decide(
            WindowObservation(1.0, 0.7, 0.1, 2.0, 0.0, 0.0, (0.7, 0.1, 0.1, 0.05, 0.05)),
            ctx_a,
        )
    store.log_decision(ctx_a, dec_u, legal_hold=False)
    assert store.is_account_locked("SPK_01") is False
    dismiss_res = disp.dismiss_false_latch(ctx_a, dec_u, "Noisy bus background")
    assert dismiss_res["cleared_uncertainty_hold"] is False
    assert dismiss_res["in_call_latch_immutable"] is True
    assert dismiss_res["uncertainty_qa_flagged"] is True

    # 2. R-DISTRESS persists across DB reopen / new SafetyGate as SOFT_BOT_SUPPRESSION
    g_dis = SafetyGate()
    obs_d = WindowObservation(2.0, 0.8, 0.1, 15.0, 0.7, -0.8, (0.0, 0.0, 0.0, 0.0, 1.0))
    g_dis.decide(obs_d, ctx_b)
    dec_d = g_dis.decide(obs_d, ctx_b)
    store.log_decision(ctx_b, dec_d, legal_hold=True)
    active_soft = store.get_active_lock("SPK_02")
    assert active_soft is not None and active_soft["lock_mode"] == "SOFT_BOT_SUPPRESSION"
    # Confirming the distress decision upgrades SOFT_BOT_SUPPRESSION -> CONFIRMED_HARD_COOLOFF
    crm_first = disp.confirm_crm_action(ctx_b, dec_d, agent_id="AGT-1")
    assert crm_first["endpoint"] == "POST /specialists/priority-hardship-callback"
    assert crm_first["delivery_state"] == "CONFIRMED_LOCAL"
    assert crm_first["replayed"] is False
    active_hard = store.get_active_lock("SPK_02")
    assert active_hard is not None and active_hard["lock_mode"] == "CONFIRMED_HARD_COOLOFF"
    store.close()

    store2 = DPDPAuditStore(db)
    assert store2.is_account_locked("SPK_02") is True
    prior_lock = store2.get_active_lock("SPK_02")
    assert prior_lock is not None
    # Re-dial starts pre-latched and routes via R-ACCOUNT-LOCK (no lock renewal or ticket duplication)
    g_redial = SafetyGate(
        account_locked=True,
        prior_lock_reason=prior_lock["reason_code"],
        prior_lock_id=prior_lock["id"],
    )
    d_redial = g_redial.decide(WindowObservation(0.0, 0.0, 1.0, 20.0, 0.0, 0.5, (0.9, 0.025, 0.025, 0.025, 0.025)), ctx_b)
    assert d_redial.reason_codes == ("R-ACCOUNT-LOCK", "R-DISTRESS")
    crm_ev = ActionDispatcher(store2).confirm_crm_action(ctx_b, d_redial, agent_id="AGT-9")
    assert crm_ev["endpoint"] == "POST /specialists/route-existing-protected-account"

    # /erase deletes C1 (no legal_hold) and retains C2 (legal_hold=True)
    assert store2.erase_call("C1") == {"deleted_rows": 1, "retained_legal_hold": 0}
    assert store2.erase_call("C2") == {"deleted_rows": 0, "retained_legal_hold": 1}
    assert store2.supervisor_resolve_lock("SPK_02", supervisor_id="SUP-1") is True
    assert store2.is_account_locked("SPK_02") is False

    # 3. P0 REGRESSION: Repeat distress AFTER supervisor resolution MUST re-lock cleanly on a NEW call_id
    ctx_b_repeat = GateContext(call_id="C3-REPEAT", borrower_token="SPK_02", dpd_bucket=45)
    g_dis2 = SafetyGate()
    g_dis2.decide(obs_d, ctx_b_repeat)
    dec_d2 = g_dis2.decide(obs_d, ctx_b_repeat)
    store2.log_decision(ctx_b_repeat, dec_d2, legal_hold=True, lock_ttl_sec=60.0)
    assert store2.is_account_locked("SPK_02") is True
    active = store2.get_active_lock("SPK_02")
    assert active is not None and active["source_call_id"] == "C3-REPEAT"
    # Lock expires automatically past TTL
    assert store2.is_account_locked("SPK_02", now_ts=active["expires_ts_utc"] + 1.0) is False

    # 4. P0 REGRESSION: ActionDispatcher routes R-HARDSHIP & fresh R-DISTRESS DPD>90 accurately
    disp2 = ActionDispatcher(store2)
    d_hard_ok = SafetyGate().decide(
        WindowObservation(1.0, 0.8, 0.1, 15.0, -0.2, -0.3, (0.2, 0.05, 0.05, 0.65, 0.05)),
        GateContext(call_id="C-H1", borrower_token="SPK_H", dpd_bucket=45, hardship_eligible=True),
    )
    ev_h_ok = disp2.confirm_crm_action(
        GateContext(call_id="C-H1", borrower_token="SPK_H", dpd_bucket=45, hardship_eligible=True),
        d_hard_ok,
        agent_id="AGT-1",
    )
    assert ev_h_ok["endpoint"] == "POST /crm/surface-approved-restructuring-options"

    d_hard_no = SafetyGate().decide(
        WindowObservation(1.0, 0.8, 0.1, 15.0, -0.2, -0.3, (0.2, 0.05, 0.05, 0.65, 0.05)),
        GateContext(call_id="C-H2", borrower_token="SPK_H2", dpd_bucket=45, hardship_eligible=False),
    )
    ev_h_no = disp2.confirm_crm_action(
        GateContext(call_id="C-H2", borrower_token="SPK_H2", dpd_bucket=45, hardship_eligible=False),
        d_hard_no,
        agent_id="AGT-1",
    )
    assert ev_h_no["endpoint"] == "POST /crm/log-hardship-credit-review"

    ctx_npa = GateContext(call_id="C-NPA", borrower_token="SPK_NPA", dpd_bucket=105)
    g_npa = SafetyGate()
    g_npa.decide(obs_d, ctx_npa)
    d_npa = g_npa.decide(obs_d, ctx_npa)
    ev_npa = disp2.confirm_crm_action(ctx_npa, d_npa, agent_id="AGT-1")
    assert ev_npa["endpoint"] == "POST /specialists/post-threshold-hardship-review"
    assert len(store2.get_confirmed_crm_events(limit=10)) >= 4

    # Data Principal erasure removes non-held borrower records cleanly
    erased_b = store2.erase_borrower("SPK_H")
    assert erased_b["deleted_crm_rows"] >= 1
    store2.close()


def test_eval_metrics_and_roi_math() -> None:
    y = np.array([0.1, 0.5, -0.3, 0.8, -0.6])
    assert np.isclose(concordance_correlation_coefficient(y, y), 1.0)
    uar, per_cls = unweighted_average_recall(np.array([0, 1, 2, 3, 4]), np.array([0, 1, 2, 3, 4]))
    assert np.isclose(uar, 1.0) and len(per_cls) == 5

    pt, lo, hi = speaker_bootstrap_ci(y, y * 0.9, np.array(["S1", "S1", "S2", "S2", "S3"]), concordance_correlation_coefficient, n_boot=100)
    assert lo <= pt <= hi

    ratings = np.array([[0.2, -0.5, 0.8, 0.1], [0.25, -0.45, 0.75, 0.15], [0.18, -0.52, 0.82, 0.08]])
    assert krippendorff_alpha(ratings, level="interval") > 0.95

    roi = compute_bfsi_roi_economics()
    assert roi["true_catches"] == 120.0
    assert roi["false_handoffs"] == 788.0
    assert abs(roi["alert_precision_pct"] - 13.22) < 0.1
    assert abs(roi["net_value_inr"] - 237_176.0) < 1.0
    assert abs(roi["breakeven_inr_per_true_catch"] - 315.2) < 0.5


def test_opensmile_real_extraction_and_streaming_skeleton() -> None:
    from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
    from runtime.stream_engine import StreamingSession

    ext = OpenSmileEGemapsExtractor()
    names = ext.feature_names
    assert len(names) == 88
    assert names[0] == "F0semitoneFrom27.5Hz_sma3nz_amean"
    assert names[10] == "loudness_sma3_amean"
    assert names[30] == "jitterLocal_sma3nz_amean"
    assert names[40] == "F1frequency_sma3nz_amean"
    assert names[46] == "F2frequency_sma3nz_amean"
    assert names[52] == "F3frequency_sma3nz_amean"

    store = DPDPAuditStore(":memory:")
    ctx = GateContext(call_id="C-SMILE", borrower_token="SPK_99", dpd_bucket=45)
    sess = StreamingSession(ctx=ctx, audit_store=store, egemaps_extractor=ext)
    t = np.linspace(0, 1.0, 8000, dtype=np.float32)
    chunk = 0.12 * np.sin(2 * np.pi * 210.0 * t)
    out = sess.step_1s(chunk)
    assert np.isfinite(out.observation.arousal)
    assert np.isfinite(out.observation.valence)
    assert out.observation.latency_ms < 500.0
    # Live consent withdrawal zeroes RAM & stops inference
    sess.withdraw_consent_now()
    out_after = sess.step_1s(chunk)
    assert out_after.decision.action == "NO_INFERENCE_HUMAN_QUEUE"
    assert out_after.decision.reason_codes == ("R-CONSENT",)
    store.close()
