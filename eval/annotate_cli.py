"""3-Rater Blind Audio-Only Annotation CLI for Consented Indian Set (constraints.md §3.4).

Randomizes raw clips from `local_audio/` per rater (no speaker/elicited label shown),
collects perceived Arousal [-1, +1], Valence [-1, +1], and 5-state choice, and saves
per-rater CSVs to `data/processed/annotations_rater_<id>.csv`.

Usage:
    python -m eval.annotate_cli --audio-dir local_audio --rater R1
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from runtime.schemas import STATE_NAMES


def run_annotation_session(audio_dir: Path, rater_id: str, out_csv: Path, seed: int = 42) -> None:
    wavs = sorted(audio_dir.rglob("*.wav"))
    if not wavs:
        print(f"No WAV files found in {audio_dir}. Place consented recordings there first.")
        return

    rng = random.Random(f"{seed}-{rater_id}")
    rng.shuffle(wavs)

    done_clips: set[str] = set()
    rows: list[dict] = []
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done_clips.add(r["clip_name"])
                rows.append(r)

    remaining = [w for w in wavs if w.name not in done_clips]
    print(f"Rater {rater_id}: {len(done_clips)} done, {len(remaining)} remaining.")
    print("States:", ", ".join(f"{i}={n}" for i, n in enumerate(STATE_NAMES)))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for idx, wav in enumerate(remaining, 1):
        print(f"\n[{idx}/{len(remaining)}] Playing/Ready: {wav.name} (audio-only blind)")
        try:
            import sounddevice as sd  # optional playback if installed
            import soundfile as sf
            x, sr = sf.read(wav, dtype="float32")
            sd.play(x, sr)
            sd.wait()
        except Exception:
            print(f"  -> Play file manually: {wav}")

        a_str = input("  Arousal [-1.0 to +1.0] (or 'q' to save & quit): ").strip()
        if a_str.lower() == "q":
            break
        v_str = input("  Valence [-1.0 to +1.0]: ").strip()
        s_str = input("  State index [0..4]: ").strip()
        rows.append(
            {
                "rater_id": rater_id,
                "clip_name": wav.name,
                "arousal": max(-1.0, min(1.0, float(a_str))),
                "valence": max(-1.0, min(1.0, float(v_str))),
                "state_idx": int(s_str),
                "state_label": STATE_NAMES[int(s_str)],
            }
        )
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["rater_id", "clip_name", "arousal", "valence", "state_idx", "state_label"])
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved {len(rows)} ratings to {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, default=Path("local_audio"))
    ap.add_argument("--rater", type=str, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out_p = args.out or Path(f"data/processed/annotations_rater_{args.rater}.csv")
    run_annotation_session(args.audio_dir, args.rater, out_p)
