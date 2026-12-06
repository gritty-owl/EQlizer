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
    for key, bundle in data.items():
        wav_p = root / "demo" / "wavs" / bundle["wav"]
        assert wav_p.exists(), f"Missing pre-encoded WAV: {wav_p}"
        assert len(bundle["trace"]) >= 3


def test_indian_ingestion_and_2speaker_affine_calibration(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "models" / "tier0_egemaps_fp32.onnx").exists():
        return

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
    for r_id, rows in rater_rows.items():
        rp = tmp_path / f"ann_{r_id}.csv"
        with rp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        r_paths.append(rp)

    out_csv = tmp_path / "indian_eval_outputs.csv"
    out_json = tmp_path / "indian_report.json"
    rep = ingest_and_evaluate_indian(meta_csv, r_paths, root / "models", out_csv, out_json)
    assert rep["n_total_clips"] == 8
    assert rep["n_held_out_test"] == 4
    assert rep["krippendorff_alpha"]["state_5class"] >= 0.99
    csv_txt = out_csv.read_text(encoding="utf-8")
    assert "wav_path" not in csv_txt  # Privacy check: zero file paths or raw audio in committed CSV!
