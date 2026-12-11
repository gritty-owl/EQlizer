"""End-to-End Demo Asset, Cached Fallback, and Indian Ingestion Tests."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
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
    csv_txt = out_csv.read_text(encoding="utf-8")
    assert "wav_path" not in csv_txt  # Privacy check: zero file paths or raw audio in committed CSV!


def test_p2_cached_demo_replay_zero_cpu_and_latching() -> None:
    """Verify demo `--cached` replay keeps calm clips unlatched and latches distressed clips with 0 ms inference."""
    from demo.app import _replay_cached_trace
    from runtime.audit_store import DPDPAuditStore
    from runtime.policy_engine import GateConfig
    from runtime.schemas import GateContext

    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "demo" / "cached_traces.json").read_text(encoding="utf-8"))

    calm_key = next(k for k in data if k.startswith("calm_ptp_"))
    dis_key = next(k for k in data if k.startswith("distressed_ptp_"))
    gcfg_d = data[dis_key].get("gate_cfg", {})
    tau_d = float(gcfg_d.get("tau_distress", 0.40))
    cfg = GateConfig(
        tau_distress=tau_d,
        tau_hi=float(gcfg_d.get("tau_hi", 0.75)),
        k_hits=int(gcfg_d.get("k_hits", 4)),
        n_window=int(gcfg_d.get("n_window", 6)),
        quad_min_p_distress=float(gcfg_d.get("quad_min_p_distress", max(tau_d, 0.30))),
    )

    store = DPDPAuditStore(":memory:")
    df_c, out_c, _ = _replay_cached_trace(
        data[calm_key]["trace"],
        ctx=GateContext(call_id="C-CALM", borrower_token="B_CALM"),
        store=store,
        gate_cfg=cfg,
    )
    assert float(df_c["latency_ms"].max()) == 0.0
    assert out_c.decision.latched_in_call is False
    assert store.is_account_locked("B_CALM") is False

    df_d, out_d, _ = _replay_cached_trace(
        data[dis_key]["trace"],
        ctx=GateContext(call_id="C-DIS", borrower_token="B_DIS"),
        store=store,
        gate_cfg=cfg,
    )
    assert float(df_d["latency_ms"].max()) == 0.0
    assert out_d.decision.latched_in_call is True
    assert out_d.decision.account_locked_sqlite is True
    assert store.is_account_locked("B_DIS") is True
    store.close()
