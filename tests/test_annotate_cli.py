"""Unit & HTTP smoke tests for blind rater annotation UI and Pass-2 --recheck-flagged mode."""
from __future__ import annotations

import csv
import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from eval.annotate_cli import (
    CSV_FIELDNAMES,
    _BlindSessionState,
    _render_ui_html,
    create_annotation_server,
    is_flagged_row,
)
from runtime.schemas import STATE_NAMES


def _write_dummy_dataset(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sr = 8000
    t = np.linspace(0.0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
    rows: list[dict] = []
    # 3 flagged rows + 9 clean rows (7 calm_cooperative + 2 clean angry/distressed) = 12 rows
    specs = [
        ("clip_01_flag_angry_pos_v.wav", 0.8, 0.8, 2),
        ("clip_02_calm.wav", 0.0, 0.4, 0),
        ("clip_03_calm.wav", 0.0, 0.0, 0),
        ("clip_04_flag_calm_ext_a.wav", 1.0, 0.7, 0),
        ("clip_05_calm.wav", -0.4, 0.0, 0),
        ("clip_06_clean_distressed.wav", -0.8, -0.8, 4),
        ("clip_07_calm.wav", 0.0, 0.4, 0),
        ("clip_08_calm.wav", 0.0, 0.0, 0),
        ("clip_09_flag_distressed_pos_v.wav", 0.8, 0.8, 4),
        ("clip_10_calm.wav", 0.4, 0.4, 0),
        ("clip_11_clean_angry.wav", 0.8, -0.4, 2),
        ("clip_12_calm.wav", 0.0, 0.4, 0),
    ]
    for i, (cname, a, v, sidx) in enumerate(specs):
        wav = 0.2 * np.sin(2.0 * np.pi * (300.0 + 25.0 * i) * t)
        sf.write(audio_dir / cname, wav, sr)
        rows.append(
            {
                "rater_id": "R1",
                "clip_name": cname,
                "arousal": round(a, 4),
                "valence": round(v, 4),
                "state_idx": sidx,
                "state_label": STATE_NAMES[sidx],
            }
        )

    out_csv = tmp_path / "annotations_rater_R1.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    return audio_dir, out_csv, rows


def test_is_flagged_row_rules() -> None:
    assert is_flagged_row({"state_idx": 2, "arousal": 0.8, "valence": 0.8}) == "non_calm_positive_valence"
    assert is_flagged_row({"state_idx": 1, "arousal": 0.4, "valence": 0.4}) == "non_calm_positive_valence"
    assert is_flagged_row({"state_idx": 4, "arousal": 0.8, "valence": 0.8}) == "non_calm_positive_valence"
    assert is_flagged_row({"state_idx": 0, "arousal": 1.0, "valence": 0.7}) == "calm_extreme_arousal"
    assert is_flagged_row({"state_idx": 0, "arousal": 0.8, "valence": 0.4}) == "calm_extreme_arousal"

    assert is_flagged_row({"state_idx": 2, "arousal": 0.8, "valence": -0.4}) is None
    assert is_flagged_row({"state_idx": 2, "arousal": 0.8, "valence": 0.0}) is None
    assert is_flagged_row({"state_idx": 0, "arousal": 0.0, "valence": 0.4}) is None
    assert is_flagged_row({"state_idx": 4, "arousal": -0.8, "valence": -0.8}) is None


def test_recheck_mode_backup_merge_undo_and_resume(tmp_path: Path) -> None:
    audio_dir, out_csv, orig_rows = _write_dummy_dataset(tmp_path)
    orig_bytes = out_csv.read_bytes()

    sess = _BlindSessionState(audio_dir, "R1", out_csv, seed=42, recheck_mode=True)
    backup_csv = tmp_path / "annotations_rater_R1_pass1_raw.csv"
    assert backup_csv.exists()
    assert backup_csv.read_bytes() == orig_bytes
    assert sess.n_flagged == 3
    assert sess.n_decoys == 5

    st0 = sess.get_state()
    assert st0["recheck_mode"] is True
    assert st0["total"] == 8
    assert st0["done_count"] == 0
    assert st0["can_undo"] is False
    st0_dump = json.dumps(st0)
    for r in orig_rows:
        assert r["clip_name"] not in st0_dump
    assert "flagged" not in st0_dump.lower()
    assert "decoy" not in st0_dump.lower()

    # Submit first two clips in recheck queue
    tok1 = st0["token"]
    clip1 = sess.wavs[tok1].name
    ok, _, st1 = sess.submit(tok1, 0.8, -0.4, 2)
    assert ok and st1["done_count"] == 1 and st1["can_undo"] is True

    tok2 = st1["token"]
    clip2 = sess.wavs[tok2].name
    orig_clip2 = next(r for r in orig_rows if r["clip_name"] == clip2)
    ok, _, st2 = sess.submit(tok2, -0.8, -0.8, 4)
    assert ok and st2["done_count"] == 2

    with out_csv.open("r", encoding="utf-8") as f:
        merged_rows = list(csv.DictReader(f))
    assert [r["clip_name"] for r in merged_rows] == [r["clip_name"] for r in orig_rows]
    assert len(merged_rows) == 12
    assert float(next(r for r in merged_rows if r["clip_name"] == clip1)["valence"]) == pytest.approx(-0.4)
    assert float(next(r for r in merged_rows if r["clip_name"] == clip2)["valence"]) == pytest.approx(-0.8)
    assert backup_csv.read_bytes() == orig_bytes

    # Undo 2nd submission -> must restore exact Pass-1 values for clip2, keep 12 rows
    ok_undo, st_after_undo = sess.undo()
    assert ok_undo and st_after_undo["done_count"] == 1 and st_after_undo["token"] == tok2
    with out_csv.open("r", encoding="utf-8") as f:
        after_undo_rows = list(csv.DictReader(f))
    assert len(after_undo_rows) == 12
    restored2 = next(r for r in after_undo_rows if r["clip_name"] == clip2)
    assert float(restored2["arousal"]) == pytest.approx(orig_clip2["arousal"])
    assert float(restored2["valence"]) == pytest.approx(orig_clip2["valence"])
    assert int(restored2["state_idx"]) == orig_clip2["state_idx"]

    # Simulate server restart / resume: backup must remain Pass-1 raw, order & done_count=1 preserved
    resumed = _BlindSessionState(audio_dir, "R1", out_csv, seed=42, recheck_mode=True)
    assert backup_csv.read_bytes() == orig_bytes
    assert [w.name for w in resumed.wavs] == [w.name for w in sess.wavs]
    st_res = resumed.get_state()
    assert st_res["done_count"] == 1
    assert st_res["token"] == tok2

    # Finish remaining 7 clips
    cur = st_res
    while not cur["finished"]:
        ok_step, _, cur = resumed.submit(cur["token"], 0.0, -0.4, 1)
        assert ok_step
    assert cur["done_count"] == 8 and cur["finished"] is True
    assert backup_csv.read_bytes() == orig_bytes


def test_ui_html_inline_sign_guard_and_labels() -> None:
    html_doc = _render_ui_html("R1", recheck_mode=True)
    for expected in (
        "Pass 2 Scale Check",
        "Anxious / Irritated / Angry",
        "Cheerful / Happy (never angry)",
        "inlineSignGuard",
        "confirmUnusualChk",
        "Saved ${st.done_count} / ${st.total} blind recheck clips",
    ):
        assert expected in html_doc
    assert ".wav" not in html_doc
    assert "signBanner" not in html_doc

    html_std = _render_ui_html("R2", recheck_mode=False)
    assert "Pass 2 Scale Check" not in html_std
    assert "inlineSignGuard" in html_std
    assert "Saved ${st.done_count} / ${st.total} blinded clips to CSV." in html_std


def test_recheck_http_server_smoke(tmp_path: Path) -> None:
    audio_dir, out_csv, _ = _write_dummy_dataset(tmp_path)
    server, _ = create_annotation_server(audio_dir, "R1", out_csv, host="127.0.0.1", port=0, seed=42, recheck_mode=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "inlineSignGuard" in body and "Pass 2 Scale Check" in body

        with urllib.request.urlopen(f"{base}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["recheck_mode"] is True and st["total"] == 8 and st["done_count"] == 0

        tok = st["token"]
        with urllib.request.urlopen(f"{base}{st['audio_url']}") as resp:
            assert resp.status == 200 and resp.read()[:4] == b"RIFF"

        req = urllib.request.Request(
            f"{base}/api/submit",
            data=json.dumps({"token": tok, "arousal": 0.8, "valence": -0.4, "state_idx": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["ok"] is True and res["state"]["done_count"] == 1

        req_u = urllib.request.Request(f"{base}/api/undo", data=b"{}", method="POST")
        with urllib.request.urlopen(req_u) as resp:
            res_u = json.loads(resp.read().decode("utf-8"))
        assert res_u["ok"] is True and res_u["state"]["done_count"] == 0
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)
