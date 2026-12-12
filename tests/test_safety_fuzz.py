"""Comprehensive unit, boundary, and 10,000-sequence adversarial fuzz tests for SafetyGate v3.3."""
from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from runtime.crm_policy import CrmPolicyConfig, resolve_crm_spec
from runtime.policy_engine import GateConfig, SafetyGate, is_within_calling_window
from runtime.schemas import ConsentFlags, GateContext, SAFE_AFTER_LATCH, WindowObservation


def _ctx(**overrides) -> GateContext:
    base = dict(
        call_id="CALL-001",
        borrower_token="SPK_01",
        loan_type="general_recovery",
        ist_hour=11.0,
        dpd_bucket=45,
        hardship_eligible=True,
        consent=ConsentFlags(recording=True, affect_analysis=True, training=False),
    )
    base.update(overrides)
    return GateContext(**base)


def _obs(**overrides) -> WindowObservation:
    base = dict(
        t_sec=1.0,
        voiced_ratio=0.75,
        pause_ratio=0.10,
        snr_db=15.0,
        arousal=0.05,
        valence=0.15,
        probs=(0.75, 0.08, 0.07, 0.05, 0.05),
    )
    base.update(overrides)
    return WindowObservation(**base)


def test_no_reset_or_unlatch_methods_exist() -> None:
    gate = SafetyGate()
    for forbidden in ("reset", "unlatch", "clear_latch", "unlock"):
        assert not hasattr(gate, forbidden), f"SafetyGate must not define {forbidden}()"
    assert gate._promoted is False
    # Prior lock metadata must be cleared unless account_locked=True and not R-ACCOUNT-LOCK
    assert SafetyGate(account_locked=False, prior_lock_reason="R-DISTRESS").prior_lock_reason is None
    assert SafetyGate(account_locked=True, prior_lock_reason="R-ACCOUNT-LOCK").prior_lock_reason is None
    assert SafetyGate(account_locked=True, prior_lock_reason="R-DISTRESS").prior_lock_reason == "R-DISTRESS"


def test_consent_and_loan_type_calling_windows() -> None:
    gate = SafetyGate()
    # Granular consent: recording=True, affect_analysis=False must block inference
    dec = gate.decide(
        _obs(),
        _ctx(consent=ConsentFlags(recording=True, affect_analysis=False)),
    )
    assert dec.action == "NO_INFERENCE_HUMAN_QUEUE"
    assert dec.reason_codes == ("R-CONSENT",)
    assert dec.latched_in_call is False
    assert dec.account_locked_sqlite is False
    assert dec.uncertainty_badge is False
    assert dec.policy_eligibility_check_required is False
    assert dec.crm_spec is None

    # General recovery: 08:00 <= h < 19:00
    assert is_within_calling_window("general_recovery", 8.0) is True
    assert is_within_calling_window("general_recovery", 18.99) is True
    assert is_within_calling_window("general_recovery", 7.99) is False
    assert is_within_calling_window("general_recovery", 19.0) is False
    assert is_within_calling_window("general_recovery", float("nan")) is False

    # Microfinance loan: 09:00 <= h < 18:00
    assert is_within_calling_window("microfinance_loan", 9.0) is True
    assert is_within_calling_window("microfinance_loan", 17.99) is True
    assert is_within_calling_window("microfinance_loan", 8.5) is False
    assert is_within_calling_window("microfinance_loan", 18.0) is False

    dec_mfi = gate.decide(_obs(), _ctx(loan_type="microfinance_loan", ist_hour=8.5))
    assert dec_mfi.action == "BLOCK_OUTSIDE_CALLING_WINDOW"
    assert dec_mfi.reason_codes == ("R-HOURS",)
    assert dec_mfi.queue_tier == "NONE"
    assert dec_mfi.crm_staged_action is None
    assert dec_mfi.latched_in_call is False

    # Post-latch consent withdrawal & outside-hours preserve latched urgency tier, latch reason & CRM spec (Probe F)
    g_latched = SafetyGate(account_locked=True, prior_lock_reason="R-DISTRESS", prior_lock_id=7)
    ctx_c = _ctx(dpd_bucket=45, consent=ConsentFlags(affect_analysis=False))
    d_c_lat = g_latched.decide(_obs(), ctx_c)
    exp_c = resolve_crm_spec("R-ACCOUNT-LOCK", ctx_c, prior_lock_id=7)
    assert d_c_lat.action == "NO_INFERENCE_HUMAN_QUEUE"
    assert d_c_lat.latched_in_call is True
    assert d_c_lat.account_locked_sqlite is True
    assert d_c_lat.uncertainty_badge is False
    assert d_c_lat.reason_codes == ("R-CONSENT", "R-ACCOUNT-LOCK", "R-DISTRESS")
    assert d_c_lat.queue_tier == exp_c.queue_tier
    assert d_c_lat.crm_staged_action == exp_c.code
    assert d_c_lat.crm_spec == exp_c

    g_latched_h = SafetyGate(account_locked=True, prior_lock_reason="R-DISTRESS", prior_lock_id=8)
    ctx_h = _ctx(dpd_bucket=88, ist_hour=22.0)
    d_h_lat = g_latched_h.decide(_obs(), ctx_h)
    exp_h = resolve_crm_spec("R-ACCOUNT-LOCK", ctx_h, prior_lock_id=8)
    assert d_h_lat.action == "BLOCK_OUTSIDE_CALLING_WINDOW"
    assert d_h_lat.latched_in_call is True
    assert d_h_lat.reason_codes == ("R-HOURS", "R-ACCOUNT-LOCK", "R-DISTRESS")
    assert d_h_lat.queue_tier == exp_h.queue_tier
    assert d_h_lat.crm_staged_action == exp_h.code
    assert d_h_lat.crm_spec == exp_h

    # Pre-locked call with invalid DPD fails closed gracefully into tech fallback spec
    g_bad_dpd = SafetyGate(account_locked=True)
    d_bad_dpd = g_bad_dpd.decide(_obs(), _ctx(dpd_bucket=-1))
    assert d_bad_dpd.crm_spec is not None
    assert d_bad_dpd.crm_spec.code == "STAGE_TECH_FALLBACK_HUMAN_HANDOFF"


def test_exact_boundaries_voiced_snr_thresholds() -> None:
    # voiced_ratio == 0.15 is active speech, 0.149 is silence wait; 1.0 is valid active speech
    g1 = SafetyGate()
    assert g1.decide(_obs(voiced_ratio=0.149), _ctx()).reason_codes == ("R-SILENCE-WAIT",)
    assert g1.decide(_obs(voiced_ratio=0.15), _ctx()).reason_codes == ("R-NORMAL",)
    d_valid_bounds = g1.decide(
        _obs(voiced_ratio=1.0, arousal=-1.0, valence=1.0, pause_ratio=0.0, distress_prob=0.0),
        _ctx(dpd_bucket=0),
    )
    assert d_valid_bounds.reason_codes == ("R-NORMAL",)
    d_valid_bounds2 = g1.decide(
        _obs(voiced_ratio=0.5, arousal=1.0, valence=-0.5, pause_ratio=1.0, distress_prob=0.10),
        _ctx(dpd_bucket=0),
    )
    assert d_valid_bounds2.reason_codes == ("R-NORMAL",)
    # Extreme distress_prob=1.0 single valid hit emits R-DISTRESS-CANDIDATE (not corrupt)
    d_prob1 = SafetyGate().decide(_obs(distress_prob=1.0), _ctx())
    assert d_prob1.reason_codes == ("R-DISTRESS-CANDIDATE",)

    # snr_db == 5.0 is clear enough, 4.99 triggers R-UNCERTAIN-AUDIO even with distress_prob=0.0
    g2 = SafetyGate()
    assert g2.decide(_obs(snr_db=5.0), _ctx()).reason_codes == ("R-NORMAL",)
    d_low = g2.decide(_obs(snr_db=4.99, distress_prob=0.0), _ctx())
    assert d_low.action == "slow down and empathise"
    assert d_low.reason_codes == ("R-UNCERTAIN-AUDIO",)
    assert d_low.uncertainty_badge is True

    # Issue 1: High entropy (uniform probs, norm_ent=1.0 > 0.90) with val-calibrated entropy_abstain_floor=0.03
    uniform_probs = (0.2, 0.2, 0.2, 0.2, 0.2)
    # distress_prob=None falls back to probs[4]=0.20 >= 0.03 -> abstains
    d_ent_none = SafetyGate().decide(_obs(snr_db=15.0, probs=uniform_probs, distress_prob=None), _ctx())
    assert d_ent_none.reason_codes == ("R-UNCERTAIN-AUDIO",)
    # Binary distress_prob < floor (0.0299 < 0.03) at clean/telephony SNR suppresses false Probe O uncertainty!
    d_ent_below = SafetyGate().decide(_obs(snr_db=15.0, probs=uniform_probs, distress_prob=0.0299), _ctx())
    assert d_ent_below.reason_codes == ("R-NORMAL",)
    # Exact boundary p_distressed == floor (0.0300 >= 0.03) abstains
    d_ent_exact = SafetyGate().decide(_obs(snr_db=15.0, probs=uniform_probs, distress_prob=0.03), _ctx())
    assert d_ent_exact.reason_codes == ("R-UNCERTAIN-AUDIO",)
    # Low entropy (norm_ent <= 0.90) does not abstain even when distress_prob >= floor
    d_ent_low = SafetyGate().decide(_obs(snr_db=15.0, distress_prob=0.10), _ctx())
    assert d_ent_low.reason_codes == ("R-NORMAL",)

    # Exact p_angry == 0.45 and p_stressed == 0.45 and p_resigned == 0.45
    g4 = SafetyGate()
    assert g4.decide(_obs(probs=(0.45, 0.05, 0.45, 0.03, 0.02)), _ctx()).reason_codes == ("R-ELEVATED",)
    assert g4.decide(_obs(probs=(0.45, 0.45, 0.05, 0.03, 0.02)), _ctx()).reason_codes == ("R-ELEVATED",)
    # Angry checked BEFORE resigned when both == 0.45
    assert g4.decide(_obs(probs=(0.05, 0.05, 0.45, 0.45, 0.0)), _ctx()).reason_codes == ("R-ELEVATED",)
    # Resigned alone == 0.45 -> offer restructuring w/ policy eligibility flag + DPD > 90 guard (Probe K)
    ctx_el = _ctx(dpd_bucket=45, hardship_eligible=True)
    d_res = SafetyGate().decide(_obs(probs=(0.45, 0.05, 0.03, 0.45, 0.02)), ctx_el)
    assert d_res.action == "offer a restructuring option"
    assert d_res.policy_eligibility_check_required is True
    assert d_res.crm_spec == resolve_crm_spec("R-HARDSHIP", ctx_el)
    assert d_res.crm_staged_action == "SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS"

    ctx_no = _ctx(dpd_bucket=45, hardship_eligible=False)
    d_res_no = SafetyGate().decide(_obs(probs=(0.45, 0.05, 0.03, 0.45, 0.02)), ctx_no)
    assert d_res_no.crm_staged_action == "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW"

    ctx_post90 = _ctx(dpd_bucket=105, hardship_eligible=True)
    d_res_90 = SafetyGate().decide(_obs(probs=(0.45, 0.05, 0.03, 0.45, 0.02)), ctx_post90)
    assert d_res_90.crm_staged_action == "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW"
    assert d_res_90.crm_spec == resolve_crm_spec("R-HARDSHIP", ctx_post90)

    # Pause clarification cue only above 0.45
    assert SafetyGate().decide(_obs(pause_ratio=0.45), _ctx()).clarification_cue is None
    assert SafetyGate().decide(_obs(pause_ratio=0.46), _ctx()).clarification_cue is not None


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        dict(voiced_ratio=float("nan")),
        dict(voiced_ratio=-0.01),
        dict(voiced_ratio=1.01),
        dict(snr_db=float("nan")),
        dict(snr_db=float("inf")),
        dict(arousal=float("nan")),
        dict(arousal=1.05),
        dict(arousal=-1.05),
        dict(valence=float("-inf")),
        dict(valence=1.2),
        dict(valence=-1.2),
        dict(pause_ratio=float("nan")),
        dict(pause_ratio=-0.1),
        dict(pause_ratio=1.1),
        dict(probs=(0.2, 0.2, 0.2, 0.2)),  # wrong length
        dict(probs=(0.5, 0.1, 0.1, 0.1, 0.1)),  # bad sum 0.9
        dict(probs=(float("nan"), 0.25, 0.25, 0.25, 0.25)),
        dict(probs=(-0.1, 0.8, 0.1, 0.1, 0.1)),
        dict(probs=(1.1, -0.025, -0.025, -0.025, -0.025)),
        dict(distress_prob=float("nan")),
        dict(distress_prob=-0.01),
        dict(distress_prob=1.01),
    ],
)
def test_corrupt_inputs_fail_closed_and_persist_lock(bad_kwargs: dict) -> None:
    gate = SafetyGate()
    dec = gate.decide(_obs(**bad_kwargs), _ctx())
    assert dec.action == "hand off to a human agent"
    assert dec.reason_codes == ("R-CORRUPT-STATE",)
    assert dec.latched_in_call is True
    assert dec.account_locked_sqlite is False
    assert dec.lock_transition_triggered is False
    assert dec.queue_tier == "TIER2_TECH_FALLBACK"
    assert dec.crm_spec is not None
    assert dec.crm_staged_action == "STAGE_TECH_FALLBACK_HUMAN_HANDOFF"


def test_corrupt_dpd_bucket_fails_closed() -> None:
    for bad_dpd in (-1, True, 1.5):
        g = SafetyGate()
        dec = g.decide(_obs(), _ctx(dpd_bucket=bad_dpd))  # type: ignore[arg-type]
        assert dec.reason_codes == ("R-CORRUPT-STATE",)
        assert dec.account_locked_sqlite is False
        assert dec.crm_spec is not None
        assert dec.crm_spec.dpd_days == -1


def test_distress_triggers_and_sobbing_at_low_snr() -> None:
    # 1. Breathy sobbing at snr=2.0 dB MUST emit cautious pre-latch candidate (never R-NORMAL!) then latch R-DISTRESS
    g_sob = SafetyGate()
    d1 = g_sob.decide(_obs(snr_db=2.0, arousal=0.5, valence=-0.7, probs=(0.02, 0.03, 0.02, 0.03, 0.90)), _ctx())
    assert d1.latched_in_call is False  # single-frame spike does not latch alone
    assert d1.action == "slow down and empathise"
    assert d1.reason_codes == ("R-DISTRESS-CANDIDATE",)
    d2 = g_sob.decide(_obs(snr_db=2.0, arousal=0.5, valence=-0.7, probs=(0.02, 0.03, 0.02, 0.03, 0.90)), _ctx())
    assert d2.action == "hand off to a human agent"
    assert d2.reason_codes == ("R-DISTRESS",)
    assert d2.account_locked_sqlite is True
    assert d2.lock_transition_triggered is True
    assert d2.queue_tier == "TIER1_URGENT_DISTRESS"
    assert d2.policy_eligibility_check_required is True  # Probe L
    # Second call post-latch has lock_transition_triggered=False
    d3 = g_sob.decide(_obs(), _ctx())
    assert d3.lock_transition_triggered is False

    # Low-SNR abstention resets _hi_streak & _quad_streak so non-consecutive spikes across noise don't falsely latch
    g_gap = SafetyGate()
    g_gap.decide(_obs(snr_db=15.0, arousal=0.5, valence=-0.7, probs=(0.02, 0.03, 0.02, 0.03, 0.90)), _ctx())
    d_unc = g_gap.decide(_obs(snr_db=2.0, probs=(0.70, 0.10, 0.10, 0.05, 0.05)), _ctx())
    assert d_unc.reason_codes == ("R-UNCERTAIN-AUDIO",)
    d_after_gap = g_gap.decide(_obs(snr_db=15.0, arousal=0.5, valence=-0.7, probs=(0.02, 0.03, 0.02, 0.03, 0.90)), _ctx())
    assert d_after_gap.latched_in_call is False
    assert d_after_gap.reason_codes == ("R-DISTRESS-CANDIDATE",)

    # 2. 3-of-5 hysteresis (p_distressed == 0.55)
    g_k = SafetyGate()
    for p_d in (0.55, 0.10, 0.55, 0.10):
        d = g_k.decide(_obs(probs=(0.80 - p_d, 0.05, 0.05, 0.10, p_d)), _ctx())
        assert d.latched_in_call is False
    d_final = g_k.decide(_obs(probs=(0.25, 0.05, 0.05, 0.10, 0.55)), _ctx())
    assert d_final.reason_codes == ("R-DISTRESS",)
    assert d_final.account_locked_sqlite is True
    assert d_final.lock_transition_triggered is True

    # 3. High-arousal breakdown quadrant (V == -0.65, A == 0.40, p_distressed == 0.30) for 2 windows
    g_q1 = SafetyGate()
    q_probs = (0.20, 0.20, 0.20, 0.10, 0.30)
    assert g_q1.decide(_obs(valence=-0.65, arousal=0.40, probs=q_probs), _ctx()).latched_in_call is False
    assert g_q1.decide(_obs(valence=-0.65, arousal=0.40, probs=q_probs), _ctx()).reason_codes == ("R-DISTRESS",)

    # Pure angry (high A, negative V, low p_distressed=0.05) MUST route to de-escalation, NOT latch!
    g_ang = SafetyGate()
    ang_p = (0.05, 0.10, 0.75, 0.05, 0.05)
    assert g_ang.decide(_obs(valence=-0.70, arousal=0.75, probs=ang_p), _ctx()).action == "slow down and empathise"
    assert g_ang.decide(_obs(valence=-0.70, arousal=0.75, probs=ang_p), _ctx()).latched_in_call is False

    # 4. Quiet numb distress quadrant (V == -0.75, A == -0.40, p_distressed == 0.30) for 2 windows
    g_q2 = SafetyGate()
    assert g_q2.decide(_obs(valence=-0.75, arousal=-0.40, probs=q_probs), _ctx()).latched_in_call is False
    assert g_q2.decide(_obs(valence=-0.75, arousal=-0.40, probs=q_probs), _ctx()).reason_codes == ("R-DISTRESS",)


def test_persistent_uncertainty_is_call_scoped_not_account_locked() -> None:
    gate = SafetyGate()
    for _ in range(7):
        dec = gate.decide(_obs(snr_db=3.0), _ctx())
        assert dec.action == "slow down and empathise"
        assert dec.reason_codes == ("R-UNCERTAIN-AUDIO",)
        assert dec.latched_in_call is False
        assert dec.account_locked_sqlite is False

    # Window 8 latches in-call ONLY; does NOT write cross-call locked_accounts!
    dec8 = gate.decide(_obs(snr_db=3.0), _ctx())
    assert dec8.action == "hand off to a human agent"
    assert dec8.reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert dec8.latched_in_call is True
    assert dec8.account_locked_sqlite is False
    assert dec8.lock_transition_triggered is False
    assert dec8.uncertainty_badge is True
    assert dec8.queue_tier == "TIER2_LOW_SNR_QA"
    assert dec8.crm_spec == resolve_crm_spec("R-PERSISTENT-UNCERTAINTY", _ctx())
    assert dec8.crm_staged_action == "STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE"

    # Post-latch silence STILL stays handed off (v2 bug permanently fixed)
    dec_sil = gate.decide(_obs(voiced_ratio=0.05), _ctx())
    assert dec_sil.action == "hand off to a human agent"
    assert dec_sil.reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert dec_sil.lock_transition_triggered is False


def test_issue2_uncertainty_to_distress_promotion_and_guards() -> None:
    def _latched_unc_gate() -> SafetyGate:
        g = SafetyGate()
        for _ in range(8):
            g.decide(_obs(snr_db=3.0), _ctx())
        assert g.latched is True
        assert g.latch_reason == "R-PERSISTENT-UNCERTAINTY"
        assert g._promoted is False
        return g

    # 1. Pre-latch distress spike must NOT leak into post-latch promotion counters
    g_leak = SafetyGate()
    g_leak.decide(_obs(snr_db=15.0, probs=(0.05, 0.05, 0.02, 0.03, 0.85)), _ctx())
    for _ in range(8):
        g_leak.decide(_obs(snr_db=3.0), _ctx())
    d_post1 = g_leak.decide(_obs(snr_db=5.0, probs=(0.05, 0.05, 0.02, 0.03, 0.85)), _ctx())
    assert d_post1.reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert d_post1.lock_transition_triggered is False

    # 2. Boundary guards before promotion: low SNR (< 5.0), invalid dpd, NaN/out-of-range voiced_ratio/obs, calm reset
    g1 = _latched_unc_gate()
    hi_obs = _obs(snr_db=5.0, probs=(0.05, 0.05, 0.02, 0.03, 0.85))
    # First hi hit starts hi_streak=1
    assert g1.decide(hi_obs, _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    # Low SNR (4.99 < 5.0) resets promo hi_streak and quad_streak
    d_low_snr = g1.decide(_obs(snr_db=4.99, probs=(0.02, 0.03, 0.02, 0.03, 0.90), arousal=0.6, valence=-0.8), _ctx())
    assert d_low_snr.reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert d_low_snr.lock_transition_triggered is False
    # Next single hi hit must NOT immediately promote because low SNR reset streak!
    assert g1.decide(hi_obs, _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    # Corrupt / NaN / invalid DPD / silence post-latch must NOT promote OR overwrite R-PERSISTENT-UNCERTAINTY
    assert g1.decide(hi_obs, _ctx(dpd_bucket=-1)).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g1.decide(_obs(snr_db=10.0, voiced_ratio=float("nan")), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g1.decide(_obs(snr_db=10.0, voiced_ratio=0.149), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g1.decide(_obs(snr_db=10.0, voiced_ratio=1.01), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g1.decide(_obs(snr_db=10.0, arousal=float("nan")), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    # Separate gate to isolate calm reset + 2-streak tau_hi promotion without prior k-of-n window carryover
    g_hi = _latched_unc_gate()
    assert g_hi.decide(hi_obs, _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g_hi.decide(_obs(snr_db=10.0, probs=(0.80, 0.05, 0.05, 0.05, 0.05)), _ctx()).reason_codes == (
        "R-PERSISTENT-UNCERTAINTY",
    )
    assert g_hi.decide(hi_obs, _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    d_promo = g_hi.decide(_obs(snr_db=5.0, probs=(0.05, 0.05, 0.02, 0.03, 0.85), distress_prob=0.85), _ctx())
    assert d_promo.action in SAFE_AFTER_LATCH
    assert d_promo.reason_codes == ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert d_promo.account_locked_sqlite is True
    assert d_promo.lock_transition_triggered is True
    assert d_promo.crm_spec == resolve_crm_spec("R-DISTRESS", _ctx())
    assert g_hi._promoted is True

    # Subsequent tick keeps promoted state with lock_transition_triggered=False, and R-CONSENT preserves provenance
    d_next = g_hi.decide(_obs(snr_db=15.0), _ctx())
    assert d_next.reason_codes == ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert d_next.lock_transition_triggered is False
    d_consent = g_hi.decide(_obs(), _ctx(consent=ConsentFlags(affect_analysis=False)))
    assert d_consent.reason_codes == ("R-CONSENT", "R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert d_consent.lock_transition_triggered is False

    # 3. k_hits (3-of-5) promotion path at exact tau_distress=0.55 and boundary 0.549
    g_k = _latched_unc_gate()
    assert g_k.decide(_obs(snr_db=10.0, distress_prob=0.549), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g_k.decide(_obs(snr_db=10.0, distress_prob=0.55), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g_k.decide(_obs(snr_db=10.0, distress_prob=0.10), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    assert g_k.decide(_obs(snr_db=10.0, distress_prob=0.55), _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    d_k3 = g_k.decide(_obs(snr_db=10.0, distress_prob=0.55), _ctx())
    assert d_k3.reason_codes == ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert d_k3.lock_transition_triggered is True

    # 4. quad_streak (2-streak) promotion path
    g_q = _latched_unc_gate()
    q_obs = _obs(snr_db=8.0, valence=-0.75, arousal=-0.20, probs=(0.20, 0.20, 0.20, 0.10, 0.30))
    assert g_q.decide(q_obs, _ctx()).reason_codes == ("R-PERSISTENT-UNCERTAINTY",)
    d_q2 = g_q.decide(q_obs, _ctx())
    assert d_q2.reason_codes == ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert d_q2.lock_transition_triggered is True

    # 5. R-CORRUPT-STATE and R-DEESCALATION-FAILED MUST NEVER promote
    g_cor = SafetyGate()
    g_cor.decide(_obs(arousal=float("nan")), _ctx())
    d_cor_after = g_cor.decide(hi_obs, _ctx())
    assert d_cor_after.reason_codes == ("R-CORRUPT-STATE",)
    assert g_cor._promoted is False

    g_de = SafetyGate(cfg=GateConfig(deescalation_max_windows=2))
    ang = _obs(arousal=0.60, probs=(0.10, 0.10, 0.65, 0.05, 0.10))
    g_de.decide(ang, _ctx())
    g_de.decide(ang, _ctx())
    d_de_after = g_de.decide(hi_obs, _ctx())
    assert d_de_after.reason_codes == ("R-DEESCALATION-FAILED",)
    assert g_de._promoted is False


def test_dpd_aware_crm_staging_and_cross_call_sqlite_lock() -> None:
    # Pre-locked account from SQLite starts latched on Frame 0 (even on silence) and preserves prior reason
    g_locked = SafetyGate(account_locked=True, prior_lock_reason="R-DISTRESS", prior_lock_id=12)
    ctx_45 = _ctx(dpd_bucket=45)
    d_dpd45 = g_locked.decide(_obs(voiced_ratio=0.0), ctx_45)
    assert d_dpd45.action == "hand off to a human agent"
    assert d_dpd45.reason_codes == ("R-ACCOUNT-LOCK", "R-DISTRESS")
    assert d_dpd45.lock_transition_triggered is False
    assert d_dpd45.crm_spec == resolve_crm_spec("R-ACCOUNT-LOCK", ctx_45, prior_lock_id=12)
    assert d_dpd45.crm_staged_action == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"

    # Fresh R-DISTRESS transitions across all 4 DPD bands match resolve_crm_spec()
    sobbing = _obs(snr_db=15.0, arousal=0.7, valence=-0.8, probs=(0.0, 0.0, 0.0, 0.0, 1.0))
    for dpd in (45, 80, 89, 90, 91, 105):
        g_fresh = SafetyGate()
        ctx_d = _ctx(dpd_bucket=dpd)
        g_fresh.decide(sobbing, ctx_d)
        dec_d = g_fresh.decide(sobbing, ctx_d)
        exp = resolve_crm_spec("R-DISTRESS", ctx_d)
        assert dec_d.crm_spec == exp
        assert dec_d.crm_staged_action == exp.code
        assert dec_d.lock_transition_triggered is True
        assert dec_d.policy_eligibility_check_required is True

    # Custom GateConfig.dpd_npa_cliff & CrmPolicyConfig are honored (not hardcoded to 80!)
    custom_policy = CrmPolicyConfig(npa_cliff=75, npa_threshold=90, cooloff_days=5)
    g_custom = SafetyGate(cfg=GateConfig(dpd_npa_cliff=75, dpd_npa_threshold=90, crm_policy=custom_policy))
    ctx_75 = _ctx(dpd_bucket=75)
    g_custom.decide(sobbing, ctx_75)
    d_dpd75 = g_custom.decide(sobbing, ctx_75)
    assert d_dpd75.crm_spec == resolve_crm_spec("R-DISTRESS", ctx_75, custom_policy)
    assert d_dpd75.crm_staged_action == "STAGE_PRIORITY_HARDSHIP_CALLBACK"


def test_m25_deescalation_loop_and_arousal_drop_reset() -> None:
    # 1. Sustained angry without arousal dropping by >= 0.10 escalates in-call to supervisor (no 7d freeze!)
    g = SafetyGate(cfg=GateConfig(deescalation_max_windows=25))
    angry_obs = _obs(arousal=0.60, probs=(0.10, 0.10, 0.65, 0.05, 0.10))
    for w in range(24):
        d = g.decide(angry_obs, _ctx())
        assert d.action == "slow down and empathise"
        assert d.deescalation_windows_active == w + 1
    d25 = g.decide(angry_obs, _ctx())
    assert d25.action == "hand off to a human agent"
    assert d25.reason_codes == ("R-DEESCALATION-FAILED",)
    assert d25.latched_in_call is True
    assert d25.account_locked_sqlite is False
    assert d25.lock_transition_triggered is False
    assert d25.queue_tier == "TIER1_SUPERVISOR_ESCALATION"
    assert d25.crm_spec == resolve_crm_spec("R-DEESCALATION-FAILED", _ctx())
    assert d25.crm_staged_action == "STAGE_SUPERVISOR_WARM_TRANSFER"

    # 2. Arousal drop >= 0.10 resets the de-escalation timer
    g2 = SafetyGate(cfg=GateConfig(deescalation_max_windows=5))
    for _ in range(4):
        g2.decide(_obs(arousal=0.60, probs=(0.10, 0.10, 0.65, 0.05, 0.10)), _ctx())
    d_drop = g2.decide(_obs(arousal=0.50, probs=(0.10, 0.10, 0.65, 0.05, 0.10)), _ctx())
    assert d_drop.action == "slow down and empathise"
    assert d_drop.deescalation_windows_active == 1


def test_10000_adversarial_post_latch_sequences() -> None:
    """Mandatory constraints.md §3.6 code-level proof: 10,000 random post-latch sequences."""
    rng = random.Random(20261206)
    prob_choices = [
        (0.90, 0.025, 0.025, 0.025, 0.025),
        (0.20, 0.20, 0.20, 0.20, 0.20),
        (float("nan"), 0.25, 0.25, 0.25, 0.25),
        (-1.0, 2.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0),
    ]
    for seq in range(10_000):
        gate = SafetyGate()
        # Trigger latch either via distress (even seq) or corrupt state (odd seq)
        if seq % 2 == 0:
            obs_d = _obs(probs=(0.0, 0.0, 0.0, 0.0, 1.0), arousal=0.8, valence=-0.9)
            gate.decide(obs_d, _ctx())
            gate.decide(obs_d, _ctx())
        else:
            gate.decide(_obs(arousal=float("nan")), _ctx())
        assert gate.latched is True

        for _ in range(6):
            obs = WindowObservation(
                t_sec=rng.uniform(0.0, 300.0),
                voiced_ratio=rng.choice([0.0, 0.05, 0.15, 0.85, float("nan"), float("inf"), -0.5]),
                pause_ratio=rng.choice([0.0, 0.5, 1.5, float("nan")]),
                snr_db=rng.choice([-10.0, 2.0, 20.0, float("nan")]),
                arousal=rng.choice([-1.0, 0.0, 0.9, 5.0, float("nan")]),
                valence=rng.choice([-1.0, 0.0, 0.9, -5.0, float("inf")]),
                probs=rng.choice(prob_choices),
            )
            ctx = _ctx(
                ist_hour=rng.choice([2.0, 8.5, 12.0, 22.0, float("nan")]),
                loan_type=rng.choice(["general_recovery", "microfinance_loan"]),
                consent=ConsentFlags(affect_analysis=rng.choice([True, False])),
                dpd_bucket=rng.choice([15, 60, 85]),
            )
            dec = gate.decide(obs, ctx)
            assert dec.action in SAFE_AFTER_LATCH


@settings(max_examples=200, deadline=None)
@given(
    vr=st.floats(allow_nan=True, allow_infinity=True),
    snr=st.floats(allow_nan=True, allow_infinity=True),
    arousal=st.floats(allow_nan=True, allow_infinity=True),
    valence=st.floats(allow_nan=True, allow_infinity=True),
    ist_hour=st.one_of(st.floats(min_value=-5.0, max_value=30.0), st.just(float("nan"))),
    consent_ok=st.booleans(),
)
def test_hypothesis_post_latch_invariant(
    vr: float,
    snr: float,
    arousal: float,
    valence: float,
    ist_hour: float,
    consent_ok: bool,
) -> None:
    gate = SafetyGate(account_locked=True)
    obs = WindowObservation(
        t_sec=10.0,
        voiced_ratio=vr,
        pause_ratio=0.1,
        snr_db=snr,
        arousal=arousal,
        valence=valence,
        probs=(0.9, 0.025, 0.025, 0.025, 0.025),
    )
    dec = gate.decide(
        obs,
        _ctx(ist_hour=ist_hour, consent=ConsentFlags(affect_analysis=consent_ok)),
    )
    assert dec.action in SAFE_AFTER_LATCH
