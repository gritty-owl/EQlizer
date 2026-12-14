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
