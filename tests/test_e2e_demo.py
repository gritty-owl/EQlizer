"""End-to-End Demo Asset, Cached Fallback, and Indian Ingestion Tests."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from data.ingest_indian import ingest_and_evaluate_indian
from runtime.audio_dsp import SR_8K


def test_cached_demo_traces_and_preencoded_wavs_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    cached_json = root / "demo" / "cached_traces.json"
    assert cached_json.exists(), "Run demo/prepare_demo_assets.py"
    data = json.loads(cached_json.read_text(encoding="utf-8"))
    assert len(data) == 6
    wavs_dir = root / "demo" / "wavs"
    check_wavs = wavs_dir.exists() and any(wavs_dir.glob("*.wav"))
    for key, bundle in data.items():
        assert isinstance(bundle.get("wav"), str) and bundle["wav"].endswith(".wav")
        if check_wavs:
            wav_p = wavs_dir / bundle["wav"]
            assert wav_p.exists(), f"Missing pre-encoded WAV: {wav_p}"
        assert len(bundle["trace"]) >= 3


def test_indian_ingestion_and_2speaker_affine_calibration(tmp_path: Path) -> None:
    import torch
    from train.train_fusion import Tier0EGemapsMLP, export_tier0_onnx

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=np.zeros(88, dtype=np.float32), sigma_pop=np.ones(88, dtype=np.float32))
    torch.manual_seed(0)
    export_tier0_onnx(Tier0EGemapsMLP(in_dim=93).eval(), models_dir / "tier0_egemaps_fp32.onnx")

    # Synthetic 4-speaker Indian dry-run verifying pipeline + privacy boundary (no raw audio in output CSV)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    meta_rows = []
    rater_rows = {f"R{i}": [] for i in range(1, 4)}
    t = np.linspace(0, 2.5, int(2.5 * SR_8K), dtype=np.float32)

    for spk_i, spk in enumerate(["SPK_01", "SPK_02", "SPK_03", "SPK_04"]):
        for state_i, st_name in enumerate(["calm_cooperative", "distressed"]):
            cname = f"{spk}_{st_name}.wav"
            wav_p = audio_dir / cname
            freq = 160.0 if state_i == 0 else 250.0
            sf.write(wav_p, 0.12 * np.sin(2 * np.pi * freq * t), SR_8K)
            meta_rows.append(
                {
                    "clip_name": cname,
                    "wav_path": str(wav_p),
                    "speaker_token": spk,
                    "language": "EN" if spk_i % 2 == 0 else "HI",
                    "gender": "female" if spk_i % 2 == 0 else "male",
                    "elicited_state": st_name,
                }
            )
            for r_id in rater_rows:
                rater_rows[r_id].append(
                    {
                        "rater_id": r_id,
                        "clip_name": cname,
                        "arousal": -0.1 if state_i == 0 else 0.7,
                        "valence": 0.2 if state_i == 0 else -0.7,
                        "state_idx": 0 if state_i == 0 else 4,
                        "state_label": st_name,
                    }
                )

    meta_csv = tmp_path / "meta.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader(); w.writerows(meta_rows)

    r_paths = []
    # Deliberately name files batch_1..batch_3 (without 'R1' in filename stem) to verify
    # ingest_indian maps rater_id from CSV column values rather than brittle filename substrings!
    for idx_r, (_r_id, rows) in enumerate(rater_rows.items(), 1):
        rp = tmp_path / f"batch_{idx_r}.csv"
        with rp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        r_paths.append(rp)

    out_csv = tmp_path / "indian_eval_outputs.csv"
    out_json = tmp_path / "indian_report.json"
    rep = ingest_and_evaluate_indian(meta_csv, r_paths, models_dir, out_csv, out_json)
    assert rep["n_total_clips"] == 8
    assert rep["n_held_out_test"] == 4
    assert rep["krippendorff_alpha"]["state_5class"] >= 0.99
    assert "per_class_ovr_auroc" in rep["held_out_indian_metrics"]
    assert "domain_calibrated_5class_metrics" in rep["held_out_indian_metrics"]
    csv_txt = out_csv.read_text(encoding="utf-8")
    assert "pred_state_idx_cal" in csv_txt
    assert "wav_path" not in csv_txt  # Privacy check: zero file paths or raw audio in committed CSV!


def test_p2_cached_demo_replay_zero_cpu_and_latching() -> None:
    """Verify `--cached` replay keeps ALL calm traces unlatched & latches ALL distressed traces with 0 ms load."""
    import io
    from demo.app import _decode_audio_bytes, _replay_cached_trace, _synth_demo_call
    from runtime.audit_store import DPDPAuditStore
    from runtime.policy_engine import GateConfig
    from runtime.schemas import GateContext

    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "demo" / "cached_traces.json").read_text(encoding="utf-8"))
    assert len(data) == 6

    store = DPDPAuditStore(":memory:")
    for key, bundle in data.items():
        gcfg_d = bundle.get("gate_cfg", {})
        cfg = GateConfig(
            tau_distress=float(gcfg_d.get("tau_distress", 0.325)),
            tau_hi=float(gcfg_d.get("tau_hi", 0.55)),
            k_hits=int(gcfg_d.get("k_hits", 3)),
            n_window=int(gcfg_d.get("n_window", 5)),
            quad_min_p_distress=float(gcfg_d.get("quad_min_p_distress", 0.325)),
            max_norm_entropy=float(gcfg_d.get("max_norm_entropy", 0.90)),
            entropy_abstain_floor=float(gcfg_d.get("entropy_abstain_floor", 0.03)),
        )
        token = f"B_{key}"
        df, out, sess = _replay_cached_trace(
            bundle["trace"],
            ctx=GateContext(call_id=f"C-{key}", borrower_token=token),
            store=store,
            gate_cfg=cfg,
        )
        assert float(df["latency_ms"].max()) == 0.0
        if key.startswith("calm_ptp_"):
            assert out.decision.latched_in_call is False, f"{key} falsely latched: {out.decision.reason_codes}"
            assert store.is_account_locked(token) is False
        elif key.startswith("distressed_ptp_"):
            assert out.decision.latched_in_call is True, f"{key} failed to latch"
            assert out.decision.account_locked_sqlite is True
            assert out.decision.crm_spec is not None
            assert store.is_account_locked(token) is True

        # Verify monotonic t_sec and legal_hold retention after live consent withdrawal in --cached mode
        max_t = float(df["t_sec"].max())
        sess.withdraw_consent_now()
        out_w = sess.step_1s(np.zeros(SR_8K, dtype=np.float32))
        assert out_w.observation.t_sec == max_t + 1.0
        assert out_w.decision.action == "NO_INFERENCE_HUMAN_QUEUE"
        if key.startswith("distressed_ptp_"):
            assert out_w.handoff_packet is not None
            er = store.erase_call(f"C-{key}")
            assert er["retained_legal_hold"] >= 1
            assert store.is_account_locked(token) is True

    store.close()

    # Verify in-RAM WAV upload/mic decoding and 450/520 Hz telephony synth survival
    t = np.linspace(0, 1.5, int(1.5 * SR_8K), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, 0.2 * np.sin(2 * np.pi * 500.0 * t), SR_8K, format="WAV", subtype="PCM_16")
    pcm_clean = _decode_audio_bytes(buf.getvalue(), "Clean 8 kHz PCM", repeat_for_call=3)
    pcm_g711 = _decode_audio_bytes(buf.getvalue(), "G.711 A-law 8 kHz", repeat_for_call=1)
    assert len(pcm_clean) > len(pcm_g711) and np.all(np.isfinite(pcm_g711))
    synth_calm = _synth_demo_call("Calm Synthetic Baseline", "G.711 A-law 8 kHz", n_sec=4)
    assert float(np.sqrt(np.mean(synth_calm * synth_calm))) > 0.02


def test_ingest_indian_pass1_audit_and_binary_metrics(tmp_path: Path) -> None:
    """Verify hardened ingest_and_evaluate_indian Pass-1 audit, decoy consistency, and zero wav_path leakage."""
    import shutil

    models_dir = Path("models")
    if not (models_dir / "priors_egemaps_8k.npz").exists():
        pytest.skip("Trained models directory missing in workspace")

    audio_dir = tmp_path / "local_audio"
    audio_dir.mkdir()
    t = np.linspace(0, 2.5, int(2.5 * SR_8K), dtype=np.float32)

    meta_rows = []
    pass2_by_r: dict[str, list[dict]] = {f"R{i}": [] for i in range(1, 4)}
    pass1_by_r: dict[str, list[dict]] = {f"R{i}": [] for i in range(1, 4)}
    recheck_by_r: dict[str, list[dict]] = {f"R{i}": [] for i in range(1, 4)}

    for spk_i, spk in enumerate(["SPK_01", "SPK_02", "SPK_03", "SPK_04"]):
        for state_i, st_name in enumerate(["calm_cooperative", "distressed", "angry"]):
            cname = f"{spk}_{st_name}.wav"
            wav_p = audio_dir / cname
            freq = 160.0 if state_i == 0 else (240.0 if state_i == 1 else 320.0)
            sf.write(wav_p, 0.15 * np.sin(2 * np.pi * freq * t), SR_8K)
            meta_rows.append(
                {
                    "clip_name": cname,
                    "wav_path": str(wav_p),
                    "speaker_token": spk,
                    "language": "EN" if spk_i % 2 == 0 else "HI",
                    "gender": "F" if spk_i == 3 else "M",
                    "clip_type": "contradiction" if (spk_i == 0 and state_i < 2) else "matched_text",
                    "elicited_state": st_name,
                }
            )
            s_idx = 0 if state_i == 0 else (4 if state_i == 1 else 2)
            a_val = 0.0 if state_i == 0 else (-0.8 if state_i == 1 else 0.8)
            v_p2 = 0.4 if state_i == 0 else (-0.8 if state_i == 1 else -0.4)
            for r_id in ("R1", "R2", "R3"):
                row_p2 = {
                    "rater_id": r_id,
                    "clip_name": cname,
                    "arousal": a_val,
                    "valence": v_p2,
                    "state_idx": s_idx,
                    "state_label": st_name,
                }
                row_p1 = dict(row_p2)
                if r_id == "R1" and state_i == 2:
                    # Simulate Pass-1 sign inversion on angry fixed in Pass-2
                    row_p1["valence"] = 0.8
                pass2_by_r[r_id].append(row_p2)
                pass1_by_r[r_id].append(row_p1)
                if (r_id == "R1" and state_i == 2) or (spk_i == 0 and state_i == 0):
                    # Include both the corrected angry clips and 1 calm decoy per rater
                    recheck_by_r[r_id].append(row_p2)

    meta_csv = tmp_path / "meta.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        w.writeheader()
        w.writerows(meta_rows)

    r_paths = []
    for r_id in ("R1", "R2", "R3"):
        p2 = tmp_path / f"annotations_rater_{r_id}.csv"
        p1 = tmp_path / f"annotations_rater_{r_id}_pass1_raw.csv"
        rc = tmp_path / f"annotations_rater_{r_id}_pass2_recheck.csv"
        for p, rows in ((p2, pass2_by_r[r_id]), (p1, pass1_by_r[r_id]), (rc, recheck_by_r[r_id])):
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        r_paths.append(p2)

    # Guard against accidental overwrite checks on real repo files
    out_csv = tmp_path / "indian_human_rater_outputs.csv"
    out_json = tmp_path / "indian_human_rater_report.json"
    rep = ingest_and_evaluate_indian(meta_csv, r_paths, models_dir, out_csv, out_json, deployed_tau=0.325)

    assert rep["n_total_clips"] == 12
    assert rep["n_held_out_test"] == 6
    assert rep["krippendorff_alpha"]["binary_distressed"] >= 0.99
    assert rep["krippendorff_alpha"]["valence"] >= 0.99
    assert rep["pass1_raw_audit"]["pass1_krippendorff_alpha"]["valence"] < rep["krippendorff_alpha"]["valence"]
    assert rep["pass1_raw_audit"]["per_rater_pass2_summary"]["R1"]["n_flagged_pass1"] == 4
    assert rep["pass1_raw_audit"]["per_rater_pass2_summary"]["R1"]["n_remaining_flags"] == 0
    assert rep["pass1_raw_audit"]["per_rater_pass2_summary"]["R1"]["calm_decoy_consistency"]["state_exact_rate"] == 1.0
    assert rep["consensus_summary"]["contradiction_clips_total"] == 2
    assert rep["consensus_summary"]["contradiction_clips_unanimous_match"] == 2
    assert "binary_distress_auroc" in rep["all_clips_zero_shot_metrics"]
    assert "binary_distress_auroc" in rep["held_out_indian_metrics"]

    csv_txt = out_csv.read_text(encoding="utf-8")
    assert "wav_path" not in csv_txt
    assert "pred_distress_bin" in csv_txt
    shutil.rmtree(audio_dir)


def test_cached_demo_matched_text_pair_and_pdf_clean_links() -> None:
    import re
    from report.export_report_pdf import markdown_to_html

    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "demo" / "cached_traces.json").read_text(encoding="utf-8"))
    calm = data["calm_ptp_clean_8k"]
    dis = data["distressed_ptp_clean_8k"]
    assert calm["corpus"] == dis["corpus"]
    assert calm["sentence_id"] == dis["sentence_id"]
    assert calm["matched_text_sentence"] == dis["matched_text_sentence"]
    assert calm["clip_id"] != dis["clip_id"]

    md_path = root / "report" / "EQlizer_Report.md"
    html_out = markdown_to_html(md_path.read_text(encoding="utf-8"), md_path.parent)
    assert re.findall(r"\[[^\]]+\]\([^\)]+\)", html_out) == []


def test_demo_app_cached_v70_crm_confirmation_smoke(tmp_path: Path, monkeypatch) -> None:
    """Headless Streamlit AppTest smoke test for v7.0 UI branding and 1-click CRM staging persistence."""
    import sys
    from streamlit.testing.v1 import AppTest
    from runtime.audit_store import DPDPAuditStore

    root = Path(__file__).resolve().parents[1]
    app_path = root / "demo" / "app.py"
    db_path = tmp_path / "apptest.db"
    monkeypatch.setenv("EQLIZER_DEMO_DB", str(db_path))
    monkeypatch.setattr(sys, "argv", [str(app_path), "--cached"])

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert "v7.0" in at.title[0].value

    sb_trace = next(s for s in at.selectbox if s.label == "Cached Pre-Computed Trace")
    sb_trace.select("distressed_ptp_g711_alaw").run()
    assert not at.exception

    btn_stream = next(b for b in at.button if b.label == "Stream Call (1 Hz)")
    btn_stream.click().run()
    assert not at.exception
    assert any("R-DISTRESS" in e.value for e in at.error)

    btn_confirm = next(b for b in at.button if b.label == "Confirm Staged CRM Action")
    assert btn_confirm.disabled is False
    btn_confirm.click().run()
    assert not at.exception
    assert any("CONFIRMED_LOCAL" in s.value for s in at.success)

    store = DPDPAuditStore(db_path)
    evts = store.get_confirmed_crm_events(limit=10)
    assert len(evts) == 1
    assert evts[0]["crm_stage_code"] == "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"
    assert evts[0]["delivery_state"] == "CONFIRMED_LOCAL"
    logs = store.get_recent_logs(limit=10)
    assert any(r["model_version"] == "eqlizer-v7.0-cached" for r in logs)
    lock_rec = store.get_active_lock("SPK_01")
    assert lock_rec is not None and lock_rec["lock_mode"] == "CONFIRMED_HARD_COOLOFF"
    store.close()


def test_demo_app_p1_features_reflected_on_streamlit(tmp_path: Path, monkeypatch) -> None:
    """Verify P0/P1 features (CONFIRMED_PRIORITY_CALLBACK, outbox relay, Schema v3 legal holds/DPDP erase, policy hash) in Streamlit UI."""
    import sys
    from streamlit.testing.v1 import AppTest
    from runtime.audit_store import DPDPAuditStore
    from runtime.crm_policy import POLICY_VERSION, CrmPolicyConfig

    root = Path(__file__).resolve().parents[1]
    app_path = root / "demo" / "app.py"
    db_path = tmp_path / "apptest_p1.db"
    monkeypatch.setenv("EQLIZER_DEMO_DB", str(db_path))
    monkeypatch.setattr(sys, "argv", [str(app_path), "--cached"])

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    cap0 = at.caption[0].value
    assert "silence_decay=" in cap0 and f"Policy: `{POLICY_VERSION}`" in cap0 and "License: `research_nc`" in cap0

    # Select DPD=85 -> Band 2 CONFIRMED_PRIORITY_CALLBACK & distressed trace
    next(s for s in at.selectbox if "Exact DPD Days" in s.label).select(85).run()
    next(s for s in at.selectbox if s.label == "Cached Pre-Computed Trace").select("distressed_ptp_g711_alaw").run()
    next(b for b in at.button if b.label == "Stream Call (1 Hz)").click().run()
    assert not at.exception
    md_all = "\n".join(m.value for m in at.markdown)
    assert "STAGE_PRIORITY_HARDSHIP_CALLBACK" in md_all
    assert "CONFIRMED_PRIORITY_CALLBACK" in md_all

    next(b for b in at.button if b.label == "Confirm Staged CRM Action").click().run()
    assert not at.exception
    store = DPDPAuditStore(db_path)
    lock_rec = store.get_active_lock("SPK_01")
    assert lock_rec is not None and lock_rec["lock_mode"] == "CONFIRMED_PRIORITY_CALLBACK"
    assert len(store.get_active_legal_holds()) == 1

    # Dispatch pending outbox via Tab 2 button -> DELIVERED
    next(b for b in at.button if b.label == "Dispatch Pending Outbox (Dry-Run Relay)").click().run()
    assert not at.exception
    assert any("delivered=1" in s.value for s in at.success)
    evts = store.get_confirmed_crm_events(limit=10)
    assert len(evts) == 1 and evts[0]["delivery_state"] == "DELIVERED"
    assert evts[0]["external_crm_ref"] == f"CRM-DEMO-{evts[0]['id']}"

    # DPO Release Legal Hold + Supervisor Resolve Lock + Run DPDP /erase on Selected Call
    next(b for b in at.button if b.label == "DPO: Release Legal Hold").click().run()
    assert not at.exception
    assert store.get_active_legal_holds() == []
    next(b for b in at.button if b.label == "Supervisor Resolve Lock").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Run DPDP /erase on Selected Call").click().run()
    assert not at.exception
    assert any("retained_legal_hold=0" in i.value for i in at.info)
    assert store.get_recent_logs(limit=10) == []
    store.close()

    # Custom policy overrides update POLICY_VERSION+<hash> live in header
    next(n for n in at.number_input if n.label == "NPA Cliff DPD").set_value(75).run()
    next(n for n in at.number_input if n.label == "Cool-Off Days").set_value(5).run()
    assert not at.exception
    exp_tag = CrmPolicyConfig(npa_cliff=75, npa_threshold=90, cooloff_days=5).policy_version_tag()
    assert f"Policy: `{exp_tag}`" in at.caption[0].value
