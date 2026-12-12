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

    # Create 2 synthetic 3s mono WAVs and stereo WAVs
    t = np.linspace(0, 4.0, 4 * SR_8K, dtype=np.float32)
    sf.write(tmp_path / "call_01.wav", 0.12 * np.sin(2 * np.pi * 450.0 * t), SR_8K)
    sf.write(tmp_path / "call_02.wav", 0.15 * np.sin(2 * np.pi * 520.0 * t), SR_8K)

    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()

    # P4 Fail-Closed DPDP Guard: ivr_consented_borrower MUST reject missing --consent-manifest by default
    with pytest.raises(ValueError, match="DPDP compliance guard"):
        run_batch_qa(tmp_path, mode="ivr_consented_borrower", models_dir=empty_models, limit=2, allow_stub=True)

    # Missing consent manifest file path MUST raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        run_batch_qa(
            tmp_path,
            mode="ivr_consented_borrower",
            models_dir=empty_models,
            limit=2,
            allow_stub=True,
            consent_manifest=tmp_path / "missing.csv",
        )

    # Unsupported mode MUST raise ValueError
    with pytest.raises(ValueError, match="Unsupported mode"):
        run_batch_qa(tmp_path, mode="unconsented_all", models_dir=empty_models, allow_stub=True)

    # Explicit opt-in allow_demo_unmanifested=True works for synthetic dry-runs
    rows, speedup = run_batch_qa(
        tmp_path,
        mode="ivr_consented_borrower",
        models_dir=empty_models,
        limit=2,
        allow_stub=True,
        allow_demo_unmanifested=True,
    )
    assert len(rows) == 2
    assert speedup > 1.0
    md = format_markdown_table(rows, speedup)
    assert "EQlizer Batch QA Compliance Report" in md
    assert "call_01.wav" in md

    # P0 DPDP Guard: agent_conduct_only MUST reject mono WAVs (never score unconsented borrower audio!)
    with pytest.raises(ValueError, match="DPDP compliance guard"):
        run_batch_qa(tmp_path, mode="agent_conduct_only", models_dir=empty_models, limit=1, allow_stub=True)

    # P0 Guard: missing ONNX model MUST raise FileNotFoundError unless allow_stub=True
    with pytest.raises(FileNotFoundError):
        run_batch_qa(
            tmp_path,
            mode="ivr_consented_borrower",
            models_dir=empty_models,
            limit=1,
            allow_stub=False,
            allow_demo_unmanifested=True,
        )

    # P4 Dedicated Agent Conduct QA on Stereo WAVs (ch1): never invokes borrower SafetyGate or cross-call locks
    stereo_dir = tmp_path / "stereo"
    stereo_dir.mkdir()
    calm_agent = 0.04 * np.sin(2 * np.pi * 420.0 * t)
    loud_hostile_agent = 0.50 * np.sin(2 * np.pi * 1400.0 * t)
    stereo_ok = np.stack([0.10 * np.sin(2 * np.pi * 400.0 * t), calm_agent], axis=1)
    stereo_hostile = np.stack([0.10 * np.sin(2 * np.pi * 400.0 * t), loud_hostile_agent], axis=1)
    sf.write(stereo_dir / "stereo_01_ok.wav", stereo_ok, SR_8K)
    sf.write(stereo_dir / "stereo_02_hostile.wav", stereo_hostile, SR_8K)
    s_rows, _ = run_batch_qa(
        stereo_dir, mode="agent_conduct_only", models_dir=empty_models, limit=4, allow_stub=True
    )
    by_s = {r["file"]: r for r in s_rows}
    assert by_s["stereo_01_ok.wav"]["cross_call_lock"] is False
    assert by_s["stereo_01_ok.wav"]["reason"] == "R-AGENT-NORMAL"
    assert by_s["stereo_01_ok.wav"]["final_action"] == "AGENT_CONDUCT_OK"
    assert by_s["stereo_02_hostile.wav"]["cross_call_lock"] is False
    assert by_s["stereo_02_hostile.wav"]["reason"] in ("R-AGENT-HOSTILITY", "R-AGENT-ELEVATED")
    assert by_s["stereo_02_hostile.wav"]["final_action"] in (
        "AGENT_CONDUCT_SUPERVISOR_REVIEW",
        "AGENT_CONDUCT_COACHING_FLAG",
    )

    # Also verify agent_conduct_only against default runtime models emits R-AGENT-* and cross_call_lock=False
    real_rows, _ = run_batch_qa(stereo_dir, mode="agent_conduct_only", limit=1, allow_stub=True)
    assert len(real_rows) == 1
    assert real_rows[0]["reason"].startswith("R-AGENT-")
    assert real_rows[0]["cross_call_lock"] is False

    # P2/P4 Consent Manifest Guard: affect_analysis=true runs inference, false & unlisted MUST fail closed
    manifest_csv = tmp_path / "consent_manifest.csv"
    manifest_csv.write_text(
        "file,borrower_token,affect_analysis,dpd_bucket,loan_type,notice_version_id\n"
        "call_01.wav,BOR_01,false,45,general_recovery,IVR-EN-HI-v1.0\n",
        encoding="utf-8",
    )
    m_rows, _ = run_batch_qa(
        tmp_path,
        mode="ivr_consented_borrower",
        models_dir=empty_models,
        limit=2,
        allow_stub=True,
        consent_manifest=manifest_csv,
    )
    by_file = {r["file"]: r for r in m_rows}
    assert by_file["call_01.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_file["call_01.wav"]["reason"] == "R-CONSENT"
    assert by_file["call_02.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_file["call_02.wav"]["reason"] == "R-CONSENT"

    manifest_csv.write_text(
        "file,borrower_token,affect_analysis,dpd_bucket,loan_type,notice_version_id\n"
        "call_01.wav,BOR_01,true,45,general_recovery,IVR-EN-HI-v1.0\n"
        "call_02.wav,BOR_02,false,45,general_recovery,IVR-EN-HI-v1.0\n",
        encoding="utf-8",
    )
    m_rows_mixed, _ = run_batch_qa(
        tmp_path,
        mode="ivr_consented_borrower",
        models_dir=empty_models,
        limit=2,
        allow_stub=True,
        consent_manifest=manifest_csv,
    )
    by_mixed = {r["file"]: r for r in m_rows_mixed}
    assert by_mixed["call_01.wav"]["reason"] != "R-CONSENT"
    assert by_mixed["call_02.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_mixed["call_02.wav"]["reason"] == "R-CONSENT"
