"""Tests for Lane R3: crossfade_concat, invariance results schema, and Results Summary Table."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.call_sim import crossfade_concat


def test_crossfade_concat_smooth_length_and_finite() -> None:
    c1 = np.ones(8000, dtype=np.float32) * 0.2
    c2 = np.ones(8000, dtype=np.float32) * -0.2
    out = crossfade_concat([c1, c2], fade_ms=150.0, sr=8000)
    # Overlap is 1200 samples -> 16000 - 1200 = 14800
    assert len(out) == 14_800
    assert np.all(np.isfinite(out))
    # Verify no hard step discontinuity at boundary
    max_step = float(np.max(np.abs(np.diff(out))))
    assert max_step < 0.01


def test_results_summary_table_contains_all_7_official_metrics() -> None:
    table_path = Path(__file__).resolve().parents[1] / "report" / "results_summary_table.md"
    if not table_path.exists():
        return
    txt = table_path.read_text(encoding="utf-8")
    for required in (
        "Arousal CCC",
        "Valence CCC",
        "Discrete 5-Class UAR",
        "Content-Invariance Ablation",
        "PTP Commitment Credibility",
        "Distress Recall",
        "Demographic Fairness Gaps",
        "Streaming CPU Latency",
    ):
        assert required in txt, f"Missing mandatory metric row: {required}"


def test_p2_invariance_stratified_speaker_sampling_covers_all_speakers_and_sentences() -> None:
    from eval.invariance import _stratified_speaker_sample

    # ActorID-sorted rows grouped by sentence_id (mimicking CREMA-D summaryTable.csv ordering)
    rows = [
        {"speaker_id": f"SPK_{s:02d}", "sentence_id": str(sent)}
        for s in range(10)
        for sent in range(12)
    ]
    sample = _stratified_speaker_sample(rows, limit=40, seed=42)
    assert len(sample) == 40
    assert len({r["speaker_id"] for r in sample}) == 10
    assert len({r["sentence_id"] for r in sample}) >= 8


def test_iitkgp_curated_split_speaker_disjoint_and_gender_balanced() -> None:
    """Verify IITKGP-SEHSC curation (when mounted) is strictly speaker-disjoint and 2F+2M train / 1F+1M val / 2F+2M test."""
    from data.splits import build_iitkgp_records

    iit_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "iitkgp_sehsc"
    if not iit_dir.exists():
        return
    recs = build_iitkgp_records(iit_dir)
    assert len(recs) == 3240
    tr_spks = {r.speaker_id for r in recs if r.split == "train"}
    va_spks = {r.speaker_id for r in recs if r.split == "val"}
    te_spks = {r.speaker_id for r in recs if r.split == "test"}
    assert tr_spks.isdisjoint(va_spks)
    assert tr_spks.isdisjoint(te_spks)
    assert va_spks.isdisjoint(te_spks)
    assert len(tr_spks) == 4 and len(va_spks) == 2 and len(te_spks) == 4
    va_f_spks = {r.speaker_id for r in recs if r.split == "val" and r.gender == "female"}
    va_m_spks = {r.speaker_id for r in recs if r.split == "val" and r.gender == "male"}
    te_f_spks = {r.speaker_id for r in recs if r.split == "test" and r.gender == "female"}
    te_m_spks = {r.speaker_id for r in recs if r.split == "test" and r.gender == "male"}
    assert len(va_f_spks) == 1 and len(va_m_spks) == 1
    assert len(te_f_spks) == 2 and len(te_m_spks) == 2
    assert all(r.speaker_id.startswith("IITKGP_") for r in recs)


def test_p0_stage1_calibration_no_unreachable_code_and_aligned_degrade() -> None:
    import ast
    from eval.degrade import degrade_g711_alaw_50_50

    cal_path = Path(__file__).resolve().parents[1] / "eval" / "stage1_calibration.py"
    tree = ast.parse(cal_path.read_text(encoding="utf-8"), filename=str(cal_path))
    target_fns = {"run_part_b_val_ensemble_sweep", "run_v52_paired_bootstrap"}
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_fns:
            found.add(node.name)
            for idx, stmt in enumerate(node.body[:-1]):
                assert not isinstance(stmt, ast.Return), f"Unreachable code after return in {node.name} at L{stmt.lineno}"
    assert found == target_fns

    t = np.linspace(0, 3.0, 24_000, dtype=np.float32)
    pcm = (0.18 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    w8_a, w16_a = degrade_g711_alaw_50_50(pcm, is_clean=False, rng=np.random.default_rng(99))
    w8_b, w16_b = degrade_g711_alaw_50_50(pcm, is_clean=False, rng=np.random.default_rng(99))
    assert w8_a.shape == (20_000,) and w16_a.shape == (40_000,)
    assert np.array_equal(w8_a, w8_b) and np.array_equal(w16_a, w16_b)


def test_reproduce_all_wires_dual_branch_n100_v2_and_clear_ccc_distinction(tmp_path: Path) -> None:
    """Verify full reproduction wiring, live ensemble_config sync, and clear Proxy vs Human CCC labeling."""
    import json
    from eval.call_sim_v2 import run_call_sim_v2
    from eval.eval_dual_branch import _hi_4class_uar
    from eval.reproduce_all import generate_results_summary_table

    root = Path(__file__).resolve().parents[1]
    repro_src = (root / "eval" / "reproduce_all.py").read_text(encoding="utf-8")
    assert "evaluate_dual_branch_results" in repro_src
    assert "call_sim_results_100.json" in repro_src
    assert "run_call_sim_v2" in repro_src

    # Main results table must explicitly distinguish formulaic EN proxy vs human-rated Indian GT inside rows 1a/1b
    table_txt = (root / "report" / "results_summary_table.md").read_text(encoding="utf-8")
    row_1a = next(ln for ln in table_txt.splitlines() if ln.startswith("| 1a |"))
    row_1b = next(ln for ln in table_txt.splitlines() if ln.startswith("| 1b |"))
    for row in (row_1a, row_1b):
        assert "proxy" in row.lower() and "indian" in row.lower() and "human" in row.lower()

    # Check dual_branch_results.json ensemble_config agrees with live models/ensemble_config.json when present
    db_p = root / "eval" / "dual_branch_results.json"
    cfg_p = root / "models" / "ensemble_config.json"
    if db_p.exists() and cfg_p.exists():
        db_c = json.loads(db_p.read_text(encoding="utf-8"))["ensemble_config"]
        live_c = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert db_c["causal_baseline_rho"] == live_c["causal_baseline_rho"]
        assert db_c["gate_operating_point"]["tau_distress"] == live_c["gate_operating_point"]["tau_distress"]

    # run_call_sim_v2 returns None gracefully on a clean root without external manifests
    assert run_call_sim_v2(tmp_path) is None
    # Verify _hi_4class_uar merges resigned+distressed into distress slot cleanly
    p5 = np.array([[0.9, 0.0, 0.0, 0.0, 0.1], [0.0, 0.0, 0.9, 0.0, 0.1], [0.0, 0.9, 0.0, 0.0, 0.1], [0.0, 0.0, 0.0, 0.8, 0.1]], dtype=np.float32)
    y_gt = np.array([0, 2, 1, 4], dtype=np.int64)
    assert _hi_4class_uar(p5, y_gt) == 1.0

    # generate_results_summary_table helper executes cleanly via current repo eval JSONs
    out_md = generate_results_summary_table(root)
    assert out_md.exists()


def test_call_sim_v2_results_matches_current_schema() -> None:
    """Ensure call_sim_v2_results.json reflects runtime causal-baseline flags and per-role latch breakdowns."""
    import json

    root = Path(__file__).resolve().parents[1]
    v2_p = root / "eval" / "call_sim_v2_results.json"
    cfg_p = root / "models" / "ensemble_config.json"
    if not v2_p.exists():
        return
    v2 = json.loads(v2_p.read_text(encoding="utf-8"))
    diag = (v2.get("ears_track_b_50_60s") or {}).get("diagnostic_offline_only") or {}
    assert "causal_baseline_already_applied_in_runtime" in diag
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        expected_cb = bool(float(cfg.get("causal_baseline_rho", 0.0)) > 0.0)
        assert diag["causal_baseline_already_applied_in_runtime"] is expected_cb
    if diag["causal_baseline_already_applied_in_runtime"]:
        assert not any(k.startswith("stateless_") for k in diag)
        assert "gated_eb_causal_baseline_classic_far_le_4_5pct" in diag
        assert "gated_eb_causal_baseline_classic_far_le_10pct" in diag

    by_role = (v2.get("simsamu_track_c_native_8k") or {}).get("by_role") or {}
    assert by_role
    req_keys = (
        "latched_distress_rate",
        "latched_any_rate",
        "latched_uncertainty_rate",
        "latched_deescalation_rate",
        "latched_corrupt_rate",
    )
    for role_name, role_stats in by_role.items():
        for k in req_keys:
            assert k in role_stats, (role_name, k)
        assert 0.0 <= role_stats["latched_distress_rate"] <= role_stats["latched_any_rate"] <= 1.0
        assert 0.0 <= role_stats["latched_uncertainty_rate"] <= role_stats["latched_any_rate"] <= 1.0
