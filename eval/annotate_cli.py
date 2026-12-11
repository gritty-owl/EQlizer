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
import shutil
from pathlib import Path

from runtime.schemas import STATE_NAMES


def _prompt_float_in_range(prompt: str, lo: float = -1.0, hi: float = 1.0, allow_quit: bool = False) -> float | None:
    while True:
        raw = input(prompt).strip()
        if allow_quit and raw.lower() == "q":
            return None
        try:
            val = float(raw)
        except ValueError:
            print(f"  Invalid number {raw!r}; enter a value in [{lo}, {hi}].")
            continue
        if not (lo <= val <= hi):
            print(f"  Out of range ({val}); enter a value in [{lo}, {hi}].")
            continue
        return val


def _prompt_state_idx(n_states: int) -> int:
    while True:
        raw = input(f"  State index [0..{n_states - 1}]: ").strip()
        try:
            idx = int(raw)
        except ValueError:
            print(f"  Invalid integer {raw!r}; enter an integer 0..{n_states - 1}.")
            continue
        if 0 <= idx < n_states:
            return idx
        print(f"  Index {idx} out of bounds; enter 0..{n_states - 1}.")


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
    blind_tmp_wav = out_csv.parent / f"_blind_preview_{rater_id}.wav"
    try:
        for idx, wav in enumerate(remaining, 1):
            # Strict blinding: NEVER print wav.name (which contains SPK_XX and elicited_state!)
            print(f"\n[{idx}/{len(remaining)}] Playing Clip #{idx:03d} (strict audio-only blind)")
            try:
                import sounddevice as sd  # optional playback if installed
                import soundfile as sf
                x, sr = sf.read(wav, dtype="float32")
                sd.play(x, sr)
                sd.wait()
            except Exception:
                shutil.copyfile(wav, blind_tmp_wav)
                print(f"  -> Play blinded audio file manually: {blind_tmp_wav}")

            a_val = _prompt_float_in_range("  Arousal [-1.0 to +1.0] (or 'q' to save & quit): ", -1.0, 1.0, allow_quit=True)
            if a_val is None:
                break
            v_val = _prompt_float_in_range("  Valence [-1.0 to +1.0]: ", -1.0, 1.0, allow_quit=False)
            assert v_val is not None
            s_idx = _prompt_state_idx(len(STATE_NAMES))
            rows.append(
                {
                    "rater_id": rater_id,
                    "clip_name": wav.name,
                    "arousal": round(a_val, 4),
                    "valence": round(v_val, 4),
                    "state_idx": s_idx,
                    "state_label": STATE_NAMES[s_idx],
                }
            )
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["rater_id", "clip_name", "arousal", "valence", "state_idx", "state_label"])
                writer.writeheader()
                writer.writerows(rows)
    finally:
        if blind_tmp_wav.exists():
            blind_tmp_wav.unlink()

    print(f"Saved {len(rows)} ratings to {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, default=Path("local_audio"))
    ap.add_argument("--rater", type=str, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out_p = args.out or Path(f"data/processed/annotations_rater_{args.rater}.csv")
    run_annotation_session(args.audio_dir, args.rater, out_p)
