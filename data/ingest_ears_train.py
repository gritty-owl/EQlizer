"""Selective Speaker-Disjoint Meta EARS Train/Val Ingestion for EQlizer v7.0 (`CC BY-NC 4.0`).

Streams `philgzl/ears` `data/train-*.parquet` shards one by one (excluding eval tail shards
`train-003-000005..000010`), extracts ONLY the 7 target freeform styles for `p001..p087`
(`train`: `p001..p079`, `val`: `p080..p087`), strictly skipping ALL 20 held-out eval speakers
(`p088..p107`), caps `freeform_speech` to <= 2 clips/speaker x <= 60.0 s, writes compact 8 kHz
PCM16 WAVs to `data/raw_stage_c/ears_train_8k/`, and deletes every temp shard immediately.
"""
from __future__ import annotations

import csv
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

from data.ingest_call_sim_v2 import (
    EARS_DISTRESS_STYLES,
    SR_8K,
    _decode_bytes_to_8k_mono,
    _match_ears_style,
)

EXCLUDED_EVAL_SHARDS = {f"data/train-003-{i:06d}.parquet" for i in range(5, 11)}
MAX_FREEFORM_PER_SPK = 2
MAX_FREEFORM_SEC = 60.0


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    eval_man = root / "data" / "processed" / "manifest_ears_eval.csv"
    with eval_man.open("r", encoding="utf-8") as f:
        held_out_spks = {r["speaker_id"] for r in csv.DictReader(f)}
    assert len(held_out_spks) == 20, f"Expected 20 held-out EARS speakers, got {len(held_out_spks)}"
    print(f"Guarding against {len(held_out_spks)} held-out EARS speakers: {sorted(held_out_spks)[:5]}..")

    api = HfApi()
    all_items = list(api.list_repo_tree("philgzl/ears", repo_type="dataset", recursive=True))
    tr_shards = sorted(
        x.path
        for x in all_items
        if getattr(x, "size", None) is not None
        and x.path.startswith("data/train-")
        and x.path.endswith(".parquet")
        and x.path not in EXCLUDED_EVAL_SHARDS
    )
    print(f"Found {len(tr_shards)} train shards to stream sequentially (temp deleted after each shard).")

    out_dir = root / "data" / "raw_stage_c" / "ears_train_8k"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "data" / "raw_stage_c" / "_tmp_ears_tr_pq"

    out_rows: list[dict] = []
    seen_ids: set[str] = set()
    freeform_cnt: dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()

    for idx_sh, shard_rel in enumerate(tr_shards):
        free_gb = shutil.disk_usage(root).free / 1e9
        if free_gb < 12.0:
            raise RuntimeError(f"Aborting EARS train ingestion: C: free space dropped to {free_gb:.2f} GB (< 12 GB)")

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        pq_path = Path(
            hf_hub_download(
                repo_id="philgzl/ears",
                repo_type="dataset",
                filename=shard_rel,
                cache_dir=str(tmp_dir),
                local_dir=str(tmp_dir / "f"),
            )
        )
        tbl = pq.read_table(pq_path, columns=["name", "audio"])
        names = tbl["name"].to_pylist()
        audios = tbl["audio"].to_pylist()

        kept_here = 0
        for nm, au in zip(names, audios):
            parsed = _match_ears_style(str(nm))
            if parsed is None:
                continue
            spk, style, stem = parsed
            spk_id = f"EARS_{spk}"
            try:
                spk_num = int(spk[1:])
            except ValueError:
                continue
            if spk_id in held_out_spks or spk_num >= 88:
                continue

            clip_id = f"{spk}_{stem}"
            if clip_id in seen_ids:
                continue
            if style == "freeform_speech" and freeform_cnt[spk_id] >= MAX_FREEFORM_PER_SPK:
                continue

            if isinstance(au, (bytes, bytearray, memoryview)):
                raw_bytes = bytes(au)
            elif isinstance(au, dict):
                raw_bytes = au.get("bytes")
            else:
                raw_bytes = None
            if not raw_bytes:
                continue

            pcm8 = _decode_bytes_to_8k_mono(raw_bytes, ext_hint=str(nm))
            if style == "freeform_speech":
                max_samp = int(MAX_FREEFORM_SEC * SR_8K)
                if len(pcm8) > max_samp:
                    pcm8 = pcm8[:max_samp]
                freeform_cnt[spk_id] += 1

            dur = len(pcm8) / float(SR_8K)
            if dur < 4.0:
                continue

            seen_ids.add(clip_id)
            split = "train" if spk_num <= 79 else "val"
            wav_out = out_dir / f"{clip_id}.wav"
            sf.write(str(wav_out), pcm8, SR_8K, subtype="PCM_16")
            out_rows.append(
                {
                    "clip_id": clip_id,
                    "speaker_id": spk_id,
                    "split": split,
                    "style": style,
                    "is_distress": 1 if style in EARS_DISTRESS_STYLES else 0,
                    "duration_sec": round(dur, 2),
                    "wav_path": str(wav_out.resolve()),
                }
            )
            kept_here += 1

        del tbl, names, audios
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if kept_here > 0 or (idx_sh + 1) % 6 == 0 or idx_sh == len(tr_shards) - 1:
            print(
                f"  [{idx_sh + 1:2d}/{len(tr_shards)}] {shard_rel}: kept={kept_here:2d}, "
                f"total={len(out_rows):4d}, free={shutil.disk_usage(root).free / 1e9:.2f} GB ({time.perf_counter() - t0:.1f}s)"
            )

    assert not ({r["speaker_id"] for r in out_rows} & held_out_spks), "LEAKAGE ERROR: held-out EARS speaker found!"
    man_out = root / "data" / "processed" / "manifest_ears_train.csv"
    with man_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    tr_rows = [r for r in out_rows if r["split"] == "train"]
    va_rows = [r for r in out_rows if r["split"] == "val"]
    tr_spks = sorted({r["speaker_id"] for r in tr_rows})
    va_spks = sorted({r["speaker_id"] for r in va_rows})
    print(
        f"\nExtracted EARS train/val manifest -> {man_out}\n"
        f"  Train: {len(tr_rows)} clips across {len(tr_spks)} speakers ({tr_spks[0]}..{tr_spks[-1]})\n"
        f"  Val:   {len(va_rows)} clips across {len(va_spks)} speakers ({va_spks})\n"
        f"  C: free disk space: {shutil.disk_usage(root).free / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
