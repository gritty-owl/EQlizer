"""Selective Zero-Permission Ingestion for 20-60 s Realistic Call Benchmark (`call_sim_v2`).

Downloads ONLY:
1. `medkit/simsamu` (~56.8 MB, MIT): 61 simulated 8 kHz French emergency dispatch calls + `.rttm`
   caller diarization, isolating pure `patient` (caller) speech without the calm doctor.
2. Held-out / tail shards of `philgzl/ears` (`CC BY-NC 4.0`, `data/test-000..003`, `data/val-000..003`,
   `data/train-003-000005..000010`), streaming one parquet shard at a time, decoding ONLY the 7
   target freeform monologue styles (`emo_distress_freeform`, `emo_fear_freeform`, `emo_pain_freeform`,
   `emo_sadness_freeform`, `emo_neutral_freeform`, `freeform_speech`, `emo_anger_freeform`) into compact
   8 kHz mono PCM16 WAVs, and deleting each parquet shard + cache immediately to keep disk footprint tiny.
"""
from __future__ import annotations

import csv
import io
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.signal as sig
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download

SR_8K = 8000

EARS_DISTRESS_STYLES = {
    "emo_distress_freeform",
    "emo_fear_freeform",
    "emo_pain_freeform",
    "emo_sadness_freeform",
}
EARS_NON_DISTRESS_STYLES = {
    "emo_neutral_freeform",
    "freeform_speech",
    "emo_anger_freeform",
}
EARS_TARGET_STYLES = EARS_DISTRESS_STYLES | EARS_NON_DISTRESS_STYLES

EARS_SHARDS: list[tuple[str, str]] = (
    [(f"data/test-{i:03d}-000000.parquet", "test") for i in range(4)]
    + [(f"data/val-{i:03d}-000000.parquet", "val") for i in range(4)]
    + [(f"data/train-003-{i:06d}.parquet", "train_tail") for i in range(5, 11)]
)


def _decode_bytes_to_8k_mono(raw_bytes: bytes, ext_hint: str = "") -> np.ndarray:
    """Decode audio bytes (Opus/OGG/M4A/WAV) to float32 8 kHz mono PCM."""
    # Try soundfile first for uncompressed/OGG/FLAC, falling back cleanly to ffmpeg pipe
    if not ext_hint.lower().endswith(".m4a"):
        try:
            x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = np.mean(x, axis=1).astype(np.float32)
            else:
                x = np.asarray(x, dtype=np.float32)
            if sr != SR_8K:
                g = math.gcd(int(sr), SR_8K)
                x = sig.resample_poly(x, SR_8K // g, int(sr) // g).astype(np.float32)
            return np.clip(x, -1.0, 1.0).astype(np.float32)
        except Exception:
            pass

    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR_8K), "pipe:1"],
        input=raw_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.clip(np.frombuffer(proc.stdout, dtype=np.float32), -1.0, 1.0).astype(np.float32)


def _decode_file_to_8k_mono(path: Path) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR_8K), "pipe:1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.clip(np.frombuffer(proc.stdout, dtype=np.float32), -1.0, 1.0).astype(np.float32)


def _extract_simsamu(root: Path) -> list[dict]:
    raw_dir = root / "data" / "raw_stage_c" / "simsamu"
    out_dir = root / "data" / "raw_stage_c" / "simsamu_caller_8k"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading medkit/simsamu (~56.8 MB, audio+rttm+csv only)...")
    snapshot_download(
        repo_id="medkit/simsamu",
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=["*.m4a", "*.rttm", "metadata.csv", "simsamu_communication_modes.csv", "LICENSE", "README.md"],
    )

    roles: dict[str, str] = {}
    with (raw_dir / "simsamu_communication_modes.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            roles[str(r["dialogue"]).strip()] = str(r["role"]).strip()

    meta_spk: dict[str, str] = {}
    with (raw_dir / "metadata.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta_spk[str(r["rec_name"]).strip()] = str(r.get("patient", "unknown")).strip()

    rows_out: list[dict] = []
    fade_n = int(0.15 * SR_8K)
    gap_n = int(0.40 * SR_8K)
    m4a_files = sorted(raw_dir.rglob("*.m4a"))
    for m4a in m4a_files:
        dlg = m4a.stem
        rttm_p = m4a.with_suffix(".rttm")
        if not rttm_p.exists():
            continue

        pcm = _decode_file_to_8k_mono(m4a)
        full_dur = len(pcm) / float(SR_8K)

        # Parse RTTM for caller ("patient") segments
        raw_segs: list[tuple[float, float]] = []
        with rttm_p.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8 or parts[0] != "SPEAKER":
                    continue
                spk_lbl = parts[7].lower()
                if spk_lbl.startswith("patient") or spk_lbl == meta_spk.get(dlg, "").lower():
                    st_s = float(parts[3])
                    du_s = float(parts[4])
                    if du_s >= 0.15:
                        raw_segs.append((st_s, st_s + du_s))

        raw_segs.sort()
        # Merge intervals separated by <= 0.8 s to keep natural phrasing intact, clamp longer gaps
        merged: list[tuple[float, float]] = []
        for s0, e0 in raw_segs:
            if not merged or s0 - merged[-1][1] > 0.80:
                merged.append((s0, e0))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e0))

        pieces: list[np.ndarray] = []
        for idx_seg, (s0, e0) in enumerate(merged):
            i0 = max(0, int(round(s0 * SR_8K)))
            i1 = min(len(pcm), int(round(e0 * SR_8K)))
            if i1 <= i0:
                continue
            seg_arr = pcm[i0:i1]
            if pieces and gap_n > 0:
                # Smooth 20 ms edge taper into short 0.4 s silence gap
                taper = min(int(0.02 * SR_8K), len(seg_arr) // 2, len(pieces[-1]) // 2)
                if taper > 0:
                    w = np.linspace(0.0, 1.0, taper, dtype=np.float32)
                    pieces[-1] = pieces[-1].copy()
                    pieces[-1][-taper:] *= (1.0 - w)
                    seg_arr = seg_arr.copy()
                    seg_arr[:taper] *= w
                pieces.append(np.zeros(gap_n, dtype=np.float32))
            elif pieces and fade_n > 0:
                pass
            pieces.append(seg_arr)

        if not pieces:
            continue
        caller_pcm = np.clip(np.concatenate(pieces), -1.0, 1.0).astype(np.float32)
        wav_out = out_dir / f"{dlg}.wav"
        sf.write(str(wav_out), caller_pcm, SR_8K, subtype="PCM_16")
        caller_dur = len(caller_pcm) / float(SR_8K)
        rows_out.append(
            {
                "dialogue": dlg,
                "role": roles.get(dlg, "Unknown"),
                "caller_spk_id": meta_spk.get(dlg, "unknown"),
                "full_duration_sec": round(full_dur, 2),
                "caller_duration_sec": round(caller_dur, 2),
                "wav_path": str(wav_out.resolve()),
            }
        )

    man_p = root / "data" / "processed" / "manifest_simsamu.csv"
    man_p.parent.mkdir(parents=True, exist_ok=True)
    with man_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"SIMSAMU extracted: {len(rows_out)} caller-only 8 kHz WAVs -> {man_p}")
    return rows_out


def _match_ears_style(name: str) -> tuple[str, str, str] | None:
    """Parse `<spk>/<style>_<idx>.ogg` and filter strictly to the 7 target freeform styles."""
    parts = name.strip().split("/")
    if len(parts) != 2:
        return None
    spk, fname = parts[0], parts[1]
    stem = fname.rsplit(".", 1)[0]
    for st in sorted(EARS_TARGET_STYLES, key=len, reverse=True):
        if stem == st or stem.startswith(st + "_"):
            return spk, st, stem
    return None


def _extract_ears_heldout(root: Path) -> list[dict]:
    out_dir = root / "data" / "raw_stage_c" / "ears_eval_8k"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / "data" / "raw_stage_c" / "_tmp_ears_pq"

    rows_out: list[dict] = []
    seen_ids: set[str] = set()
    t0 = time.perf_counter()

    for shard_rel, split_tag in EARS_SHARDS:
        free_gb = shutil.disk_usage(root).free / 1e9
        if free_gb < 12.0:
            raise RuntimeError(f"Aborting EARS download: C: free space dropped to {free_gb:.2f} GB (< 12 GB guard)")

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        print(f"Fetching EARS shard {shard_rel} ({split_tag}) [free={free_gb:.2f} GB]...")
        pq_path = Path(
            hf_hub_download(
                repo_id="philgzl/ears",
                repo_type="dataset",
                filename=shard_rel,
                cache_dir=str(tmp_dir),
                local_dir=str(tmp_dir / "files"),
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
            clip_id = f"{spk}_{stem}"
            if clip_id in seen_ids:
                continue
            seen_ids.add(clip_id)

            if isinstance(au, (bytes, bytearray, memoryview)):
                raw_bytes = bytes(au)
            elif isinstance(au, dict):
                raw_bytes = au.get("bytes")
            else:
                raw_bytes = None
            if not raw_bytes:
                continue
            pcm8 = _decode_bytes_to_8k_mono(raw_bytes, ext_hint=str(nm))
            dur = len(pcm8) / float(SR_8K)
            if dur < 4.0:
                continue

            wav_out = out_dir / f"{clip_id}.wav"
            sf.write(str(wav_out), pcm8, SR_8K, subtype="PCM_16")
            is_dis = 1 if style in EARS_DISTRESS_STYLES else 0
            rows_out.append(
                {
                    "clip_id": clip_id,
                    "speaker_id": f"EARS_{spk}",
                    "ears_shard_split": split_tag,
                    "style": style,
                    "is_distress": is_dis,
                    "duration_sec": round(dur, 2),
                    "wav_path": str(wav_out.resolve()),
                }
            )
            kept_here += 1

        del tbl, names, audios
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"  -> kept {kept_here} freeform clips, deleted temp shard ({time.perf_counter() - t0:.1f}s elapsed)")

    man_p = root / "data" / "processed" / "manifest_ears_eval.csv"
    man_p.parent.mkdir(parents=True, exist_ok=True)
    with man_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    # Summarize speaker coverage
    by_spk: dict[str, dict[str, int]] = {}
    by_style: dict[str, list[float]] = {}
    for r in rows_out:
        sp = r["speaker_id"]
        d = by_spk.setdefault(sp, {"pos": 0, "neg": 0})
        if int(r["is_distress"]) == 1:
            d["pos"] += 1
        else:
            d["neg"] += 1
        by_style.setdefault(r["style"], []).append(float(r["duration_sec"]))

    valid_spks = sorted(sp for sp, d in by_spk.items() if d["pos"] > 0 and d["neg"] > 0)
    print(f"\nEARS held-out summary: {len(rows_out)} clips across {len(by_spk)} speakers ({len(valid_spks)} with both calm+distress)")
    for st, durs in sorted(by_style.items()):
        print(f"  {st:24s}: n={len(durs):3d} | mean={np.mean(durs):.1f}s | median={np.median(durs):.1f}s | total={np.sum(durs)/60:.1f}m")
    print(f"Final C: free disk space: {shutil.disk_usage(root).free / 1e9:.2f} GB")
    return rows_out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    _extract_simsamu(root)
    _extract_ears_heldout(root)


if __name__ == "__main__":
    main()
