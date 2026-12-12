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


def _collect_mutants(src: str) -> list[tuple[str, str]]:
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
    finally:
        tsf.SafetyGate = orig_sg
        tsf.GateConfig = orig_gc
        tsf.is_within_calling_window = orig_win


def main() -> int:
    src = POLICY_PATH.read_text(encoding="utf-8")
    mutants = _collect_mutants(src)
    killed = 0
    survived: list[str] = []

    for name, m_src in mutants:
        mod = types.ModuleType("runtime.policy_engine_mutant")
        try:
            exec(compile(m_src, f"<mutant:{name}>", "exec"), mod.__dict__)
            _run_fast_suite(mod)
            survived.append(name)
        except Exception:
            killed += 1

    rate = 100.0 * killed / max(len(mutants), 1)
    print(f"SafetyGate AST Mutation Report: {killed}/{len(mutants)} killed ({rate:.1f}%)")
    if survived:
        print(f"Surviving mutants ({len(survived)}): {survived}")
    return 0 if rate >= 95.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
