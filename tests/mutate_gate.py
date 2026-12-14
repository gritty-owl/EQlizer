"""Automated AST Multi-Mutant Kill-Rate Runner for runtime/policy_engine.py.

OS-independent on Windows (avoids POSIX os.fork requirement in mutmut 3.x).
Generates exhaustive operator, boolean, and constant mutants over SafetyGate
and measures kill rate against tests/test_safety_fuzz.py (target >= 95%).
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POLICY_PATH = ROOT / "runtime" / "policy_engine.py"
CRM_POLICY_PATH = ROOT / "runtime" / "crm_policy.py"

COMPARE_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
BOOL_SWAPS: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}
BINOP_SWAPS: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
}


def _collect_mutants(src: str, include_binop: bool = False) -> list[tuple[str, str]]:
    tree = ast.parse(src)
    mutants: list[tuple[str, str]] = []

    # Locate function/class body nodes inside policy_engine (skip dataclass default values)
    target_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if hasattr(child, "lineno"):
                    target_lines.add(child.lineno)

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", -1)
        col = getattr(node, "col_offset", -1)
        if lineno not in target_lines:
            continue

        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and type(node.ops[0]) in COMPARE_SWAPS
        ):
            t_copy = ast.parse(src)
            matches = [
                n
                for n in ast.walk(t_copy)
                if type(n) is type(node)
                and getattr(n, "lineno", -1) == lineno
                and getattr(n, "col_offset", -1) == col
            ]
            if matches:
                matches[0].ops[0] = COMPARE_SWAPS[type(node.ops[0])]()
                mutants.append((f"Compare({type(node.ops[0]).__name__})@L{lineno}", ast.unparse(t_copy)))

        elif isinstance(node, ast.BoolOp) and type(node.op) in BOOL_SWAPS:
            t_copy = ast.parse(src)
            matches = [
                n
                for n in ast.walk(t_copy)
                if type(n) is type(node)
                and getattr(n, "lineno", -1) == lineno
                and getattr(n, "col_offset", -1) == col
            ]
            if matches:
                matches[0].op = BOOL_SWAPS[type(node.op)]()
                mutants.append((f"BoolOp({type(node.op).__name__})@L{lineno}", ast.unparse(t_copy)))

        elif include_binop and isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAPS:
            t_copy = ast.parse(src)
            matches = [
                n
                for n in ast.walk(t_copy)
                if type(n) is type(node)
                and getattr(n, "lineno", -1) == lineno
                and getattr(n, "col_offset", -1) == col
            ]
            if matches:
                matches[0].op = BINOP_SWAPS[type(node.op)]()
                mutants.append((f"BinOp({type(node.op).__name__})@L{lineno}", ast.unparse(t_copy)))

        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            t_copy = ast.parse(src)
            matches = [
                n
                for n in ast.walk(t_copy)
                if isinstance(n, ast.Constant)
                and type(n.value) is bool
                and getattr(n, "lineno", -1) == lineno
                and getattr(n, "col_offset", -1) == col
            ]
            if matches:
                matches[0].value = not node.value
                mutants.append((f"BoolConst({node.value})@L{lineno}", ast.unparse(t_copy)))

    return mutants


def _run_fast_suite(policy_mod: types.ModuleType) -> None:
    """Run all deterministic + boundary + fast fuzz checks against a mutated module."""
    import tests.test_safety_fuzz as tsf

    orig_sg = tsf.SafetyGate
    orig_gc = tsf.GateConfig
    orig_win = tsf.is_within_calling_window
    try:
        tsf.SafetyGate = policy_mod.SafetyGate
        tsf.GateConfig = policy_mod.GateConfig
        tsf.is_within_calling_window = policy_mod.is_within_calling_window

        tsf.test_no_reset_or_unlatch_methods_exist()
        tsf.test_consent_and_loan_type_calling_windows()
        tsf.test_exact_boundaries_voiced_snr_thresholds()
        tsf.test_corrupt_dpd_bucket_fails_closed()
        for bad in (
            dict(voiced_ratio=float("nan")),
            dict(voiced_ratio=-0.01),
            dict(voiced_ratio=1.01),
            dict(snr_db=float("nan")),
            dict(arousal=1.05),
            dict(arousal=-1.05),
            dict(valence=1.2),
            dict(valence=-1.2),
            dict(pause_ratio=-0.1),
            dict(pause_ratio=1.1),
            dict(probs=(0.2, 0.2, 0.2, 0.2)),
            dict(probs=(0.5, 0.1, 0.1, 0.1, 0.1)),
            dict(probs=(-0.1, 0.8, 0.1, 0.1, 0.1)),
            dict(probs=(1.1, -0.025, -0.025, -0.025, -0.025)),
            dict(probs=(float("nan"), 0.25, 0.25, 0.25, 0.25)),
            dict(distress_prob=float("nan")),
            dict(distress_prob=-0.01),
            dict(distress_prob=1.01),
        ):
            tsf.test_corrupt_inputs_fail_closed_and_persist_lock(bad)
        tsf.test_distress_triggers_and_sobbing_at_low_snr()
        tsf.test_persistent_uncertainty_is_call_scoped_not_account_locked()
        tsf.test_issue2_uncertainty_to_distress_promotion_and_guards()
        tsf.test_dpd_aware_crm_staging_and_cross_call_sqlite_lock()
        tsf.test_m25_deescalation_loop_and_arousal_drop_reset()
        tsf.test_cusum_sequential_distress_detection()
        tsf.test_gate_config_full_bounds_validation()
        tsf.test_silence_streak_decay_and_wrapper_uncertainty_badge()
        tsf.test_circumplex_hardship_and_stressed_quadrants()
    finally:
        tsf.SafetyGate = orig_sg
        tsf.GateConfig = orig_gc
        tsf.is_within_calling_window = orig_win


def _run_crm_policy_suite(crm_mod: types.ModuleType) -> None:
    """Fast exhaustive boundary suite against mutated runtime/crm_policy.py."""
    from dataclasses import replace as _replace
    from runtime.schemas import GateContext

    CrmPolicyConfig = crm_mod.CrmPolicyConfig
    is_valid_dpd_days = crm_mod.is_valid_dpd_days
    build_crm_policy_config = crm_mod.build_crm_policy_config
    extract_trigger_reason = crm_mod.extract_trigger_reason
    select_handoff_opener = crm_mod.select_handoff_opener
    resolve_crm_spec = crm_mod.resolve_crm_spec

    # 1. CrmPolicyConfig invariants & exact boundaries
    def_cfg = CrmPolicyConfig()
    assert def_cfg.policy_version_tag() == crm_mod.POLICY_VERSION
    assert CrmPolicyConfig(npa_cliff=88, npa_threshold=90).npa_cliff == 88
    assert CrmPolicyConfig(cooloff_days=1, npa_cliff=1, npa_threshold=90).cooloff_days == 1
    assert CrmPolicyConfig(cooloff_days=89, npa_threshold=90, npa_cliff=1).cooloff_days == 89
    assert CrmPolicyConfig(same_day_hours=0.1, priority_callback_hours=48.0).priority_callback_hours == 48.0
    assert CrmPolicyConfig(same_day_hours=48.0, priority_callback_hours=48.0).same_day_hours == 48.0
    for bad in (
        dict(cooloff_days=0),
        dict(cooloff_days=True),
        dict(npa_cliff=0, npa_threshold=90),
        dict(npa_cliff=89, npa_threshold=90),
        dict(npa_threshold=90, cooloff_days=90),
        dict(same_day_hours=0.0),
        dict(same_day_hours=float("nan")),
        dict(priority_callback_hours=48.1),
        dict(same_day_hours=10.0, priority_callback_hours=8.0),
        dict(post_threshold_hours=0.0),
        dict(post_threshold_hours=float("inf")),
        dict(soft_bot_suppression_hours=0.0),
        dict(soft_bot_suppression_hours=float("nan")),
    ):
        raised_msg = ""
        try:
            CrmPolicyConfig(**bad)
        except ValueError as exc:
            raised_msg = str(exc)
        assert raised_msg, f"Expected ValueError for CrmPolicyConfig({bad})"
        if bad == dict(npa_cliff=89, npa_threshold=90):
            assert "88" in raised_msg

    import hashlib
    import json

    cust_cfg = CrmPolicyConfig(npa_cliff=85, npa_threshold=90, cooloff_days=10)
    assert cust_cfg.policy_version_tag().startswith(f"{crm_mod.POLICY_VERSION}+")
    expected_canonical_hash = hashlib.sha256(
        json.dumps(
            {
                "cooloff_days": 10,
                "npa_cliff": 85,
                "npa_threshold": 90,
                "post_threshold_hours": 72.0,
                "priority_callback_hours": 24.0,
                "same_day_hours": 4.0,
                "soft_bot_suppression_hours": 24.0,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:8]
    assert cust_cfg.config_hash() == expected_canonical_hash

    # 2. Helpers: is_valid_dpd_days, build_crm_policy_config, extract_trigger_reason, select_handoff_opener
    assert is_valid_dpd_days(0) is True
    assert is_valid_dpd_days(-1) is False
    assert is_valid_dpd_days(True) is False
    assert is_valid_dpd_days(1.5) is False
    assert build_crm_policy_config(75, 90, override=None).npa_cliff == 75
    assert build_crm_policy_config(75, 90, override=cust_cfg) is cust_cfg
    assert extract_trigger_reason(("R-CONSENT", "R-DISTRESS")) == "R-DISTRESS"
    assert extract_trigger_reason(("R-CONSENT",)) == "R-CONSENT"
    assert extract_trigger_reason(()) == ""
    for code, snippet in (
        ("R-PERSISTENT-UNCERTAINTY", "noise"),
        ("R-CORRUPT-STATE", "holding"),
        ("R-DEESCALATION-FAILED", "supervisor"),
        ("R-HARDSHIP", "installment"),
        ("R-ACCOUNT-LOCK", "priority"),
        ("R-DISTRESS", "difficult"),
    ):
        assert snippet in select_handoff_opener(code).lower()

    # 3. resolve_crm_spec all trigger branches & exact DPD band boundaries
    base_ctx = GateContext(call_id="M-1", borrower_token="B-1", dpd_bucket=45, hardship_eligible=True)
    sp_cor = resolve_crm_spec("R-CORRUPT-STATE", _replace(base_ctx, dpd_bucket=-1), cust_cfg)
    assert sp_cor.dpd_days == -1 and sp_cor.code == "STAGE_TECH_FALLBACK_HUMAN_HANDOFF"
    assert sp_cor.policy_eligibility_check_required is False
    assert resolve_crm_spec("R-CORRUPT-STATE", base_ctx, cust_cfg).dpd_days == 45
    sp_unc = resolve_crm_spec("R-PERSISTENT-UNCERTAINTY", base_ctx)
    assert sp_unc.code == "STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE" and sp_unc.policy_eligibility_check_required is False
    sp_de = resolve_crm_spec("R-DEESCALATION-FAILED", base_ctx)
    assert sp_de.code == "STAGE_SUPERVISOR_WARM_TRANSFER" and sp_de.policy_eligibility_check_required is False
    sp_acc = resolve_crm_spec("R-ACCOUNT-LOCK", base_ctx, prior_lock_id=9)
    assert sp_acc.prior_lock_id == 9 and sp_acc.code == "STAGE_EXISTING_LOCK_SPECIALIST_ROUTING"
    assert sp_acc.policy_eligibility_check_required is False

    bad_raised = False
    try:
        resolve_crm_spec("R-DISTRESS", _replace(base_ctx, dpd_bucket=-1))
    except ValueError:
        bad_raised = True
    assert bad_raised
    bad_trig = False
    try:
        resolve_crm_spec("R-UNKNOWN", base_ctx)
    except ValueError:
        bad_trig = True
    assert bad_trig

    sp_hr1 = resolve_crm_spec("R-HARDSHIP", _replace(base_ctx, dpd_bucket=90, hardship_eligible=True))
    assert sp_hr1.code == "SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS" and sp_hr1.policy_eligibility_check_required is True
    sp_hr2 = resolve_crm_spec("R-HARDSHIP", _replace(base_ctx, dpd_bucket=91, hardship_eligible=True))
    assert sp_hr2.code == "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW" and sp_hr2.policy_eligibility_check_required is True
    sp_hr3 = resolve_crm_spec("R-HARDSHIP", _replace(base_ctx, dpd_bucket=45, hardship_eligible=False))
    assert sp_hr3.code == "LOG_HARDSHIP_REQUEST_FOR_CREDIT_REVIEW" and sp_hr3.policy_eligibility_check_required is True

    # Default policy exact DPD bands: 79, 80, 88, 89, 90, 91
    for dpd_val, exp_mode in (
        (79, "CONFIRMED_HARD_COOLOFF"),
        (80, "CONFIRMED_PRIORITY_CALLBACK"),
        (88, "CONFIRMED_PRIORITY_CALLBACK"),
        (89, "CONFIRMED_SAME_DAY_REVIEW"),
        (90, "CONFIRMED_SAME_DAY_REVIEW"),
        (91, "CONFIRMED_POST_THRESHOLD_REVIEW"),
    ):
        sp_d = resolve_crm_spec("R-DISTRESS", _replace(base_ctx, dpd_bucket=dpd_val))
        assert sp_d.confirmed_lock_mode == exp_mode
        assert sp_d.policy_eligibility_check_required is True

    # Clamped effective_cliff = min(85, 90 - 10) = 80: dpd=82 -> CONFIRMED_PRIORITY_CALLBACK
    assert resolve_crm_spec("R-DISTRESS", _replace(base_ctx, dpd_bucket=82), cust_cfg).confirmed_lock_mode == "CONFIRMED_PRIORITY_CALLBACK"


def _exec_and_test_module(mod_name: str, src: str, origin: str, suite_fn) -> None:
    mod = types.ModuleType(mod_name)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(src, origin, "exec"), mod.__dict__)
        suite_fn(mod)
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev


def _run_target_mutations(label: str, path: Path, suite_fn, include_binop: bool = False) -> tuple[int, int, list[str]]:
    src = path.read_text(encoding="utf-8")
    # Baseline check: unmutated code MUST pass suite_fn so test failures never inflate kill rates
    _exec_and_test_module(f"baseline_{label}", src, f"<baseline:{label}>", suite_fn)
    mutants = _collect_mutants(src, include_binop=include_binop)
    killed = 0
    survived: list[str] = []
    for name, m_src in mutants:
        try:
            _exec_and_test_module(f"mutant_{label}", m_src, f"<mutant:{label}:{name}>", suite_fn)
            survived.append(name)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            killed += 1
    rate = 100.0 * killed / max(len(mutants), 1)
    print(f"{label} AST Mutation Report: {killed}/{len(mutants)} killed ({rate:.1f}%)")
    if survived:
        print(f"Surviving {label} mutants ({len(survived)}): {survived}")
    return killed, len(mutants), survived


def main() -> int:
    k1, n1, s1 = _run_target_mutations("SafetyGate", POLICY_PATH, _run_fast_suite, include_binop=False)
    k2, n2, s2 = _run_target_mutations("CrmPolicy", CRM_POLICY_PATH, _run_crm_policy_suite, include_binop=True)
    r1 = 100.0 * k1 / max(n1, 1)
    r2 = 100.0 * k2 / max(n2, 1)
    return 0 if (r1 >= 100.0 and r2 >= 100.0 and not s1 and not s2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
