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
    import pytest

    # Create 2 synthetic 3s mono WAVs and 1 stereo WAV
    t = np.linspace(0, 3.0, 3 * SR_8K, dtype=np.float32)
    sf.write(tmp_path / "call_01.wav", 0.12 * np.sin(2 * np.pi * 200.0 * t), SR_8K)
    sf.write(tmp_path / "call_02.wav", 0.15 * np.sin(2 * np.pi * 260.0 * t), SR_8K)
    rows, speedup = run_batch_qa(tmp_path, mode="ivr_consented_borrower", limit=2, allow_stub=True)
    assert len(rows) == 2
    assert speedup > 1.0
    md = format_markdown_table(rows, speedup)
    assert "EQlizer Batch QA Compliance Report" in md
    assert "call_01.wav" in md

    # P0 DPDP Guard: agent_conduct_only MUST reject mono WAVs (never score unconsented borrower audio!)
    with pytest.raises(ValueError, match="DPDP compliance guard"):
        run_batch_qa(tmp_path, mode="agent_conduct_only", limit=1, allow_stub=True)

    # P0 Guard: missing ONNX model MUST raise FileNotFoundError unless allow_stub=True
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    with pytest.raises(FileNotFoundError):
        run_batch_qa(tmp_path, mode="ivr_consented_borrower", models_dir=empty_models, limit=1, allow_stub=False)

    # Stereo WAV succeeds cleanly in agent_conduct_only mode with zero borrower cross-call lock
    stereo_dir = tmp_path / "stereo"
    stereo_dir.mkdir()
    stereo = np.stack([0.10 * np.sin(2 * np.pi * 180.0 * t), 0.12 * np.sin(2 * np.pi * 240.0 * t)], axis=1)
    sf.write(stereo_dir / "stereo_01.wav", stereo, SR_8K)
    s_rows, _ = run_batch_qa(stereo_dir, mode="agent_conduct_only", limit=1, allow_stub=True)
    assert len(s_rows) == 1
    assert s_rows[0]["cross_call_lock"] is False

    # P2 Consent Manifest Guard: affect_analysis=false & missing WAVs MUST fail closed (NO_INFERENCE_HUMAN_QUEUE)
    manifest_csv = tmp_path / "consent_manifest.csv"
    manifest_csv.write_text(
        "file,borrower_token,affect_analysis,dpd_bucket,loan_type,notice_version_id\n"
        "call_01.wav,BOR_01,false,45,general_recovery,IVR-EN-HI-v1.0\n",
        encoding="utf-8",
    )
    m_rows, _ = run_batch_qa(
        tmp_path,
        mode="ivr_consented_borrower",
        limit=2,
        allow_stub=True,
        consent_manifest=manifest_csv,
    )
    by_file = {r["file"]: r for r in m_rows}
    assert by_file["call_01.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_file["call_01.wav"]["reason"] == "R-CONSENT"
    assert by_file["call_02.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_file["call_02.wav"]["reason"] == "R-CONSENT"
