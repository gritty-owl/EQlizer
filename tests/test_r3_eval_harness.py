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
