"""Speaker-Independent Frozen Dataset Splits & Label Mapping (#D-01, #D-07) for EQlizer v3.1.

Supports:
- RAVDESS (24 actors, 1,440 speech clips; 2 fixed English sentences)
- CREMA-D (91 actors, 7,442 clips via processedResults/summaryTable.csv; 12 fixed English sentences)
- IITKGP-SEHSC (10 Indian Hindi actors: 5M + 5F, 15 fixed Hindi sentences, curated speaker-disjoint split:
  4 train [2F+2M, sessions 1..6] + 2 val [1F+1M, sessions 1..2] + 4 held-out test [2F+2M, sessions 1..2])

Enforces ZERO speaker overlap across train/val/test splits (`constraints.md` §6) and ZERO acoustic RMS-to-label leakage.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from runtime.schemas import STATE_NAMES

STATE_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(STATE_NAMES)}

# Intensity-graded Russell Circumplex proxy anchors (Arousal, Valence) in [-1, +1]
# Explicitly documented as proxy supervision per constraints.md §3.4 & §6.
CIRCUMPLEX_ANCHORS: dict[str, tuple[float, float]] = {
    "neutral": (0.00, 0.05),
    "calm": (-0.30, 0.30),
    "happy": (0.45, 0.70),
    "sad": (-0.38, -0.80),
    "angry": (0.75, -0.65),
    "fearful": (0.72, -0.82),
    "disgust": (0.35, -0.65),
    "surprised": (0.65, 0.25),
}

RAVDESS_EMOTION_MAP: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

CREMAD_VOTE_MAP: dict[str, str] = {
    "N": "neutral",
    "H": "happy",
    "S": "sad",
    "A": "angry",
    "F": "fearful",
    "D": "disgust",
}


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    corpus: str
    wav_path: str
    speaker_id: str
    gender: str
    age_band: str
    split: str                  # "train" | "val" | "test"
    raw_emotion: str
    intensity_0_100: float
    state_label: str            # one of STATE_NAMES
    state_idx: int              # 0..4
    arousal_proxy: float        # [-1, +1]
    valence_proxy: float        # [-1, +1]
    sentence_id: int            # 0..11 for CREMA-D, 0..1 for RAVDESS, 0..14 for IITKGP-SEHSC, -1 if none
    is_fixed_sentence: int      # 1 if masked GRL eligible
    language: str = "EN"        # "EN" | "HI"
    supervision_mode: str = "fine_5class"
    binary_distress_target: float = 0.0


def _map_to_5state(raw_emotion: str, intensity_0_100: float) -> str | None:
    """Exact #D-01 deterministic mapping documented in DECISIONS.md."""
    emo = raw_emotion.lower()
    if emo == "surprised":
        return None  # Excluded: ambiguous valence in debt-collection calls
    if emo in ("neutral", "calm"):
        return "calm_cooperative"
    if emo == "happy":
        return "calm_cooperative" if intensity_0_100 < 65.0 else None
    if emo == "sad":
        return "distressed" if intensity_0_100 >= 50.0 else "resigned"
    if emo == "fearful":
        return "distressed" if intensity_0_100 >= 60.0 else "stressed"
    if emo in ("angry", "disgust"):
        return "angry" if intensity_0_100 >= 45.0 else "stressed"
    return None


def _scale_circumplex(raw_emotion: str, intensity_0_100: float) -> tuple[float, float]:
    base_a, base_v = CIRCUMPLEX_ANCHORS.get(raw_emotion.lower(), (0.0, 0.0))
    # Continuous radial scaling in [0.55, 1.20] so high-intensity sad/fearful reach SafetyGate's
    # quiet-distress (valence <= -0.75) and high-arousal breakdown (valence <= -0.65, arousal >= 0.40) quadrants.
    scale = 0.55 + 0.65 * max(0.0, min(1.0, intensity_0_100 / 100.0))
    a = max(-1.0, min(1.0, base_a * scale))
    v = max(-1.0, min(1.0, base_v * scale))
    return round(a, 4), round(v, 4)


def build_ravdess_records(ravdess_root: str | Path) -> list[ClipRecord]:
    """Parse RAVDESS speech WAVs with deterministic speaker-independent 70/15/15 split.

    Filename format: Modality(03)-VocalChannel(01=speech)-Emotion-Intensity(01/02)-Statement(01/02)-Rep-Actor(01..24).wav
    Split by actor (balanced gender: odd=male, even=female):
      - Train: Actors 01..16 (16 speakers: 8M, 8F)
      - Val:   Actors 17..20 (4 speakers: 2M, 2F)
      - Test:  Actors 21..24 (4 speakers: 2M, 2F)
    """
    root = Path(ravdess_root)
    wavs = sorted(root.rglob("*.wav"))
    records: list[ClipRecord] = []
    seen_ids: set[str] = set()

    for wav in wavs:
        stem = wav.stem
        parts = stem.split("-")
        if len(parts) != 7:
            continue
        modality, vocal_ch, emo_code, inten_code, stmt_code, _rep, actor_str = parts
        if modality != "03" or vocal_ch != "01":
            continue
        if stem in seen_ids:
            continue
        seen_ids.add(stem)

        raw_emo = RAVDESS_EMOTION_MAP.get(emo_code)
        if raw_emo is None:
            continue

        # RAVDESS intensity: 01=normal (~40/100), 02=strong (~80/100)
        intensity = 80.0 if inten_code == "02" else 40.0
        state = _map_to_5state(raw_emo, intensity)
        if state is None:
            continue

        actor_num = int(actor_str)
        if actor_num <= 16:
            split = "train"
        elif actor_num <= 20:
            split = "val"
        else:
            split = "test"

        gender = "male" if (actor_num % 2 == 1) else "female"
        a_proxy, v_proxy = _scale_circumplex(raw_emo, intensity)
        sent_id = int(stmt_code) - 1  # 0 or 1

        records.append(
            ClipRecord(
                clip_id=f"RAVDESS_{stem}",
                corpus="RAVDESS",
                wav_path=str(wav.resolve()),
                speaker_id=f"RAV_{actor_num:02d}",
                gender=gender,
                age_band="18-30",
                split=split,
                raw_emotion=raw_emo,
                intensity_0_100=intensity,
                state_label=state,
                state_idx=STATE_TO_IDX[state],
                arousal_proxy=a_proxy,
                valence_proxy=v_proxy,
                sentence_id=sent_id,
                is_fixed_sentence=1,
                supervision_mode="fine_5class",
                binary_distress_target=1.0 if state == "distressed" else 0.0,
            )
        )
    return records


CREMAD_SENTENCES: dict[str, int] = {
    s: idx
    for idx, s in enumerate(
        ["IEO", "TIE", "IOM", "IWW", "TAI", "MTI", "IWL", "ITH", "DFA", "ITS", "TSI", "WSI"]
    )
}


def build_cremad_records(cremad_root: str | Path) -> list[ClipRecord]:
    """Parse CREMA-D using processedResults/summaryTable.csv (all 7,442 clips, continuous VoiceLevel)."""
    root = Path(cremad_root)
    summary_candidates = list(root.rglob("summaryTable.csv"))
    demo_candidates = list(root.rglob("VideoDemographics.csv"))
    if not summary_candidates:
        return []

    demographics: dict[str, tuple[str, str]] = {}
    if demo_candidates:
        with demo_candidates[0].open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                aid = str(row.get("ActorID", "")).strip()
                sex = str(row.get("Sex", "unknown")).strip().lower()
                try:
                    age = int(row.get("Age", 30))
                except ValueError:
                    age = 30
                band = "18-30" if age <= 30 else ("31-50" if age <= 50 else "50+")
                demographics[aid] = (sex, band)

    wav_index = {p.stem: p.resolve() for p in root.rglob("*.wav")}
    records: list[ClipRecord] = []

    with summary_candidates[0].open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Deterministic speaker-independent split across sorted ActorIDs (70/15/15)
    actor_ids = sorted({str(r.get("FileName", "")).split("_")[0] for r in rows if r.get("FileName")})
    n_actors = len(actor_ids)
    n_train = int(0.70 * n_actors)
    n_val = int(0.85 * n_actors)
    actor_split = {}
    for i, aid in enumerate(actor_ids):
        actor_split[aid] = "train" if i < n_train else ("val" if i < n_val else "test")

    for row in rows:
        fname = str(row.get("FileName", "")).strip()
        if fname not in wav_index:
            continue
        parts = fname.split("_")
        if len(parts) < 3:
            continue
        aid, sent_code = parts[0], parts[1]
        vote = str(row.get("VoiceVote", "")).strip().upper()
        if vote not in CREMAD_VOTE_MAP:
            continue
        try:
            voice_level = float(row.get("VoiceLevel", 50.0))
        except ValueError:
            voice_level = 50.0

        raw_emo = CREMAD_VOTE_MAP[vote]
        state = _map_to_5state(raw_emo, voice_level)
        if state is None:
            continue

        gender, age_band = demographics.get(aid, ("unknown", "unknown"))
        a_proxy, v_proxy = _scale_circumplex(raw_emo, voice_level)
        sent_id = CREMAD_SENTENCES.get(sent_code, -1)

        records.append(
            ClipRecord(
                clip_id=f"CREMAD_{fname}",
                corpus="CREMA-D",
                wav_path=str(wav_index[fname]),
                speaker_id=f"CREMA_{aid}",
                gender=gender,
                age_band=age_band,
                split=actor_split[aid],
                raw_emotion=raw_emo,
                intensity_0_100=voice_level,
                state_label=state,
                state_idx=STATE_TO_IDX[state],
                arousal_proxy=a_proxy,
                valence_proxy=v_proxy,
                sentence_id=sent_id,
                is_fixed_sentence=1 if sent_id >= 0 else 0,
                supervision_mode="fine_5class",
                binary_distress_target=1.0 if state == "distressed" else 0.0,
            )
        )
    return records


IITKGP_SPEAKER_META: dict[int, tuple[str, str, str]] = {
    # Verified from Speaker Info.txt + F0 pitch audit (Spk 1 = 215.0 Hz Female); exact 5F + 5M.
    # Curated speaker-disjoint split: 4 train (2F + 2M) + 2 val (1F + 1M) + 4 test (2F + 2M)
    # so validation checkpointing, calibration, and SafetyGate sweeps include Indian Hindi speech.
    1: ("female", "18-30", "train"),
    2: ("female", "18-30", "train"),
    6: ("male", "18-30", "train"),
    7: ("male", "31-50", "train"),
    4: ("female", "18-30", "val"),
    8: ("male", "18-30", "val"),
    5: ("female", "18-30", "test"),
    9: ("female", "18-30", "test"),
    3: ("male", "31-50", "test"),
    10: ("male", "18-30", "test"),
}

IITKGP_EMO_CANON: dict[str, tuple[str, str, str, float, float]] = {
    # folder -> (raw_emo_for_circumplex, state_label, supervision_mode, fixed_intensity, binary_distress_target)
    "neutral": ("neutral", "calm_cooperative", "fine_5class", 35.0, 0.0),
    "happy": ("happy", "calm_cooperative", "fine_5class", 45.0, 0.0),
    "anger": ("angry", "angry", "fine_5class", 70.0, 0.0),
    "disgust": ("disgust", "angry", "fine_5class", 60.0, 0.0),
    "sadness": ("sad", "distressed", "coarse_sad_resigned_distressed", 65.0, 0.70),
    "fear": ("fearful", "stressed", "coarse_fear_stressed_distressed", 60.0, 0.55),
}


def build_iitkgp_records(
    iitkgp_root: str | Path,
    train_sessions: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    val_sessions: tuple[int, ...] = (1, 2),
    test_sessions: tuple[int, ...] = (1, 2),
) -> list[ClipRecord]:
    """Parse curated, gender-balanced subset of IITKGP-SEHSC (5M + 5F Indian Hindi) with ZERO RMS leakage.

    - Excludes `surprise` and `sarcastic` (ambiguous valence, consistent with #D-01).
    - Maps emotions purely from ground-truth folder labels (zero audio reading during labeling):
      * neutral, happy -> calm_cooperative (fine_5class, binary_distress=0.0)
      * anger, disgust -> angry (fine_5class, binary_distress=0.0; aligns with #D-01)
      * sadness -> coarse_sad_resigned_distressed (marginalizes resigned+distressed during training; binary=0.70)
      * fear -> coarse_fear_stressed_distressed (marginalizes stressed+distressed during training; binary=0.55)
    - Speaker-disjoint 4 train / 2 val / 4 test split (no speaker overlap).
    """
    root = Path(iitkgp_root)
    if (root / "IITKGP-SEHSC").is_dir() and not (root / "1").is_dir():
        root = root / "IITKGP-SEHSC"
    if not root.exists():
        return []

    records: list[ClipRecord] = []
    for spk_num, (gender, age_band, split) in sorted(IITKGP_SPEAKER_META.items()):
        spk_dir = root / str(spk_num)
        if not spk_dir.exists():
            continue
        sess_ids = train_sessions if split == "train" else (val_sessions if split == "val" else test_sessions)

        for sess in sess_ids:
            sess_dir = spk_dir / f"session{sess}"
            if not sess_dir.exists():
                continue
            for emo_folder, (raw_emo, state, sup_mode, intensity, bin_target) in IITKGP_EMO_CANON.items():
                emo_dir = sess_dir / emo_folder
                if not emo_dir.exists():
                    continue
                for wav in sorted(emo_dir.glob("*.wav")):
                    # Filename: <spk>.<sess>.<emo>-<01..15>.wav
                    try:
                        sent_idx = int(wav.stem.split("-")[-1]) - 1
                    except ValueError:
                        sent_idx = -1
                    a_proxy, v_proxy = _scale_circumplex(raw_emo, intensity)
                    records.append(
                        ClipRecord(
                            clip_id=f"IITKGP_{wav.stem}",
                            corpus="IITKGP-SEHSC",
                            wav_path=str(wav.resolve()),
                            speaker_id=f"IITKGP_{spk_num:02d}",
                            gender=gender,
                            age_band=age_band,
                            split=split,
                            raw_emotion=raw_emo,
                            intensity_0_100=round(intensity, 2),
                            state_label=state,
                            state_idx=STATE_TO_IDX[state],
                            arousal_proxy=a_proxy,
                            valence_proxy=v_proxy,
                            sentence_id=sent_idx,
                            is_fixed_sentence=1 if 0 <= sent_idx < 15 else 0,
                            language="HI",
                            supervision_mode=sup_mode,
                            binary_distress_target=bin_target,
                        )
                    )
    return records


def verify_speaker_independence(records: list[ClipRecord]) -> None:
    """Hard assertion guaranteeing ZERO speaker overlap across train/val/test."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in records:
        by_split[r.split].add(r.speaker_id)
    assert not (by_split["train"] & by_split["val"]), "Speaker leakage: train & val overlap!"
    assert not (by_split["train"] & by_split["test"]), "Speaker leakage: train & test overlap!"
    assert not (by_split["val"] & by_split["test"]), "Speaker leakage: val & test overlap!"


def write_manifest_csv(records: list[ClipRecord], out_csv: str | Path) -> None:
    verify_speaker_independence(records)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ClipRecord.__dataclass_fields__.keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    recs = build_ravdess_records(root_dir / "data" / "raw" / "ravdess")
    crema_recs = build_cremad_records(root_dir / "data" / "raw" / "cremad")
    iitkgp_recs = build_iitkgp_records(root_dir / "data" / "raw" / "iitkgp_sehsc")
    all_recs = recs + crema_recs + iitkgp_recs
    verify_speaker_independence(all_recs)
    out_path = root_dir / "data" / "processed" / "manifest_frozen.csv"
    write_manifest_csv(all_recs, out_path)
    from collections import Counter

    print(f"Wrote {len(all_recs)} records to {out_path}")
    print("By corpus & split:", Counter((r.corpus, r.split) for r in all_recs))
    print("By corpus & gender:", Counter((r.corpus, r.gender, r.split) for r in all_recs))
    print("By 5-state label:", Counter(r.state_label for r in all_recs))
