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


def test_amrnb_codec_when_ffmpeg_installed(monkeypatch) -> None:
    if not has_amrnb_encoder():
        return
    import tempfile as _tf

    def _forbid_tmpdir(*args, **kwargs):
        raise AssertionError("apply_amrnb_codec_8k must operate purely in RAM without TemporaryDirectory")

    monkeypatch.setattr(_tf, "TemporaryDirectory", _forbid_tmpdir)
    t = np.linspace(0, 1.5, 12_000, dtype=np.float32)
    x = (0.25 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
    y = apply_amrnb_codec_8k(x, bitrate="4.75k")
    assert y.shape == x.shape
    assert np.all(np.isfinite(y)) and float(np.max(np.abs(y))) <= 0.9999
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

    # P0-5 Guard: dual_branch_fp32.onnx present WITHOUT ensemble_config.json MUST fail fast when allow_stub=False
    broken_models = tmp_path / "broken_models"
    broken_models.mkdir()
    (broken_models / "dual_branch_fp32.onnx").write_bytes(b"not-a-valid-onnx")
    import pytest

    with pytest.raises(FileNotFoundError):
        run_batch_qa(
            tmp_path,
            mode="ivr_consented_borrower",
            models_dir=broken_models,
            limit=1,
            allow_stub=False,
            allow_demo_unmanifested=True,
        )


def test_batch_qa_real_v70_consented_and_agent_conduct(tmp_path: Path) -> None:
    """Verify Batch QA CLI end-to-end against real v7.0 ONNX ensemble for both consented & conduct modes."""
    import shutil
    import pytest

    root = Path(__file__).resolve().parents[1]
    calm_wav = root / "demo" / "wavs" / "calm_ptp_g711_alaw.wav"
    dis_wav = root / "demo" / "wavs" / "distressed_ptp_g711_alaw.wav"
    if not (root / "models" / "ssl_pstn_6l_v7_fp32.onnx").exists() or not calm_wav.exists() or not dis_wav.exists():
        pytest.skip("Real v7.0 ONNX ensemble or demo/wavs not present")

    b_dir = tmp_path / "borrower_wavs"
    b_dir.mkdir()
    shutil.copy(calm_wav, b_dir / "calm_ptp_g711_alaw.wav")
    shutil.copy(dis_wav, b_dir / "distressed_ptp_g711_alaw.wav")
    manifest_p = tmp_path / "consent_v70.csv"
    manifest_p.write_text(
        "file,borrower_token,affect_analysis,dpd_bucket,loan_type,hardship_eligible,notice_version_id\n"
        "calm_ptp_g711_alaw.wav,B_CALM,true,45,general_recovery,true,IVR-EN-HI-v1.0\n"
        "distressed_ptp_g711_alaw.wav,B_DIS,true,89,general_recovery,true,IVR-EN-HI-v1.0\n",
        encoding="utf-8",
    )

    rows, speedup = run_batch_qa(
        b_dir,
        mode="ivr_consented_borrower",
        models_dir=root / "models",
        limit=4,
        consent_manifest=manifest_p,
    )
    assert speedup > 0.5
    by_f = {r["file"]: r for r in rows}
    assert by_f["calm_ptp_g711_alaw.wav"]["cross_call_lock"] is False
    assert by_f["calm_ptp_g711_alaw.wav"]["crm_stage_code"] == "NONE"
    assert by_f["calm_ptp_g711_alaw.wav"]["model_version"] == "eqlizer-v7.0"
    assert by_f["distressed_ptp_g711_alaw.wav"]["cross_call_lock"] is True
    assert by_f["distressed_ptp_g711_alaw.wav"]["crm_stage_code"] == "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW"
    assert by_f["distressed_ptp_g711_alaw.wav"]["model_version"] == "eqlizer-v7.0"
    md = format_markdown_table(rows, speedup)
    assert "CRM Stage" in md
    assert "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW" in md

    stereo_dir = tmp_path / "stereo_v70"
    stereo_dir.mkdir()
    t = np.linspace(0, 3.0, 3 * SR_8K, dtype=np.float32)
    stereo_x = np.stack([0.08 * np.sin(2 * np.pi * 400.0 * t), 0.05 * np.sin(2 * np.pi * 420.0 * t)], axis=1)
    sf.write(stereo_dir / "agent_ok.wav", stereo_x, SR_8K)
    a_rows, _ = run_batch_qa(stereo_dir, mode="agent_conduct_only", models_dir=root / "models", limit=2)
    assert len(a_rows) == 1
    assert a_rows[0]["reason"].startswith("R-AGENT-")
    assert a_rows[0]["cross_call_lock"] is False
    assert a_rows[0]["crm_stage_code"] == "NONE"
    assert a_rows[0]["model_version"] == "eqlizer-v7.0"


def test_p1_batch_qa_persistence_jsonl_manifest_validation_and_corrupt_agent(tmp_path: Path) -> None:
    """Verify P1 Batch QA persistence (--db-path, --jsonl-out), per-row fail-closed manifest parsing, and R-AGENT-CORRUPT-AUDIO."""
    import json
    from runtime.audit_store import DPDPAuditStore
    from runtime.batch_qa import _evaluate_agent_conduct_stream
    from runtime.policy_engine import GateConfig

    wav_dir = tmp_path / "batch_wavs"
    wav_dir.mkdir()
    t = np.linspace(0, 3.0, 3 * SR_8K, dtype=np.float32)
    sf.write(wav_dir / "call_ok.wav", 0.15 * np.sin(2 * np.pi * 400.0 * t), SR_8K)
    sf.write(wav_dir / "call_bad_row.wav", 0.15 * np.sin(2 * np.pi * 400.0 * t), SR_8K)

    man_p = tmp_path / "manifest_p1.csv"
    man_p.write_text(
        "file,call_id,borrower_token,affect_analysis,dpd_bucket,ist_hour,loan_type,hardship_eligible,notice_version_id\n"
        "call_ok.wav,CALL-CUSTOM-01,BOR-CUSTOM-01,true,45,22.0,general_recovery,true,IVR-v2\n"
        "call_bad_row.wav,CALL-BAD-02,BOR-BAD-02,true,not_an_int,11.0,general_recovery,true,IVR-v2\n",
        encoding="utf-8",
    )

    db_out = tmp_path / "batch_audit.db"
    jsonl_p = tmp_path / "batch_results.jsonl"
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()

    rows, _ = run_batch_qa(
        wav_dir,
        mode="ivr_consented_borrower",
        models_dir=empty_models,
        limit=5,
        allow_stub=True,
        consent_manifest=man_p,
        db_path=db_out,
        jsonl_out=jsonl_p,
    )
    by_f = {r["file"]: r for r in rows}
    assert by_f["call_bad_row.wav"]["final_action"] == "NO_INFERENCE_HUMAN_QUEUE"
    assert by_f["call_bad_row.wav"]["reason"] == "R-MANIFEST-INVALID"
    assert "Invalid dpd_bucket" in by_f["call_bad_row.wav"]["manifest_error"]
    assert by_f["call_ok.wav"]["call_id"] == "CALL-CUSTOM-01"
    assert by_f["call_ok.wav"]["final_action"] == "BLOCK_OUTSIDE_CALLING_WINDOW"
    assert by_f["call_ok.wav"]["reason"] == "R-HOURS"

    assert db_out.exists() and jsonl_p.exists()
    store = DPDPAuditStore(db_out)
    logs = store.get_recent_logs(limit=20)
    assert any(l["call_id"] == "CALL-CUSTOM-01" and l["action"] == "BLOCK_OUTSIDE_CALLING_WINDOW" for l in logs)
    store.close()

    jsonl_rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl_rows) == 2
    assert any(r["call_id"] == "CALL-BAD-02" and r["reason"] == "R-MANIFEST-INVALID" for r in jsonl_rows)

    # Agent-conduct NaN PCM fails closed with R-AGENT-CORRUPT-AUDIO instead of silently continuing
    nan_pcm = np.full(2 * SR_8K, float("nan"), dtype=np.float32)
    res_cor = _evaluate_agent_conduct_stream(
        pcm=nan_pcm,
        wav_name="corrupt_agent.wav",
        n_sec=2,
        predictor=None,
        eg_ext=None,
        priors=None,
        gate_cfg=GateConfig(),
    )
    assert res_cor["reason"] == "R-AGENT-CORRUPT-AUDIO"
    assert res_cor["final_action"] == "AGENT_AUDIO_CORRUPT_QA"
    assert res_cor["queue_tier"] == "TIER2_TECH_FALLBACK"
    assert res_cor["cross_call_lock"] is False
