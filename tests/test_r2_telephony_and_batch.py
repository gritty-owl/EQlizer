"""Tests for Lane R2: disjoint telephony degradations, AMR-NB encoder, and DPDP-clean Batch QA CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from eval.degrade import (
    add_modulated_babble_noise,
    apply_amrnb_codec_8k,
    apply_burst_packet_loss,
    has_amrnb_encoder,
)
from runtime.audio_dsp import SR_8K
from runtime.batch_qa import format_markdown_table, run_batch_qa


def test_babble_and_packet_loss_preserve_shape_and_finiteness() -> None:
    rng = np.random.default_rng(11)
    t = np.linspace(0, 2.5, 20_000, dtype=np.float32)
    x = 0.2 * np.sin(2 * np.pi * 300.0 * t)
    bab = add_modulated_babble_noise(x, snr_db=10.0, rng=rng)
    plc = apply_burst_packet_loss(bab, loss_rate=0.05, rng=rng)
    assert bab.shape == x.shape and np.all(np.isfinite(bab))
    assert plc.shape == x.shape and np.all(np.isfinite(plc))


def test_amrnb_codec_when_ffmpeg_installed() -> None:
    if not has_amrnb_encoder():
        return
    t = np.linspace(0, 1.5, 12_000, dtype=np.float32)
    x = (0.25 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
    y = apply_amrnb_codec_8k(x, bitrate="4.75k")
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    assert float(np.std(y)) > 0.01


def test_batch_qa_cli_runs_and_formats_markdown(tmp_path: Path) -> None:
    # Create 2 synthetic 3s WAVs
    t = np.linspace(0, 3.0, 3 * SR_8K, dtype=np.float32)
    sf.write(tmp_path / "call_01.wav", 0.12 * np.sin(2 * np.pi * 200.0 * t), SR_8K)
    sf.write(tmp_path / "call_02.wav", 0.15 * np.sin(2 * np.pi * 260.0 * t), SR_8K)
    rows, speedup = run_batch_qa(tmp_path, mode="ivr_consented_borrower", limit=2)
    assert len(rows) == 2
    assert speedup > 1.0
    md = format_markdown_table(rows, speedup)
    assert "EQlizer Batch QA Compliance Report" in md
    assert "call_01.wav" in md
