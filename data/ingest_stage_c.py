"""Stage C Data Ingestion: SUBESCO + MELD Audio + URDU-Emotions -> 8 kHz Mono PCM16 WAVs.

Strict Isolation Guarantees:
- Writes ONLY under `data/raw_stage_c/` and `data/processed/manifest_stage_c_ext.csv`.
- NEVER modifies `data/raw/` (junction to D:\\EQlizer), `data/processed/manifest_frozen.csv`, or `local_audio/`.
- Deletes temporary downloaded `.tar.gz` archives immediately after extracting 8 kHz WAVs.
- Enforces speaker-disjoint splits for SUBESCO (16 train / 4 ext_test) and URDU, and MELD's
  official dialogue-disjoint train/test split (`surprise`, `<1.0s`, and near-silent clips excluded).
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import tarfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import requests
import scipy.signal as sig
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download

from data.splits import STATE_TO_IDX, ClipRecord, _scale_circumplex
from runtime.audio_dsp import SR_8K, sanitize_headroom_8k


def _download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"Using existing archive {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    print(f"Downloading {url} -> {dst}...")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got = 0
        tmp = dst.with_suffix(dst.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                got += len(chunk)
                if total > 0 and (got // (100 * 1024 * 1024)) != ((got - len(chunk)) // (100 * 1024 * 1024)):
                    print(f"  {dst.name}: {got / 1e6:.0f} / {total / 1e6:.0f} MB ({100.0 * got / total:.0f}%)", flush=True)
        tmp.replace(dst)
    print(f"Downloaded {dst.name}: {dst.stat().st_size / 1e6:.1f} MB")
    return dst


def _decode_resample_save_8k(raw_bytes: bytes, out_wav: Path, min_sec: float = 0.8) -> bool:
    try:
        x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        return False
    if x is None or len(x) == 0:
        return False
    if x.ndim == 2:
        x = np.mean(x, axis=1, dtype=np.float32)
    if sr <= 0 or (len(x) / float(sr)) < min_sec:
        return False
    if not np.all(np.isfinite(x)):
        return False
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms < 1e-4:
        return False
    if sr != SR_8K:
        g = int(np.gcd(int(sr), SR_8K))
        x = sig.resample_poly(x, SR_8K // g, int(sr) // g).astype(np.float32)
    x = sanitize_headroom_8k(x)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), x, SR_8K, subtype="PCM_16")
    return True


def _make_ext_record(
    clip_id: str,
    corpus: str,
    wav_path: Path,
    speaker_id: str,
    gender: str,
    age_band: str,
    split: str,
    raw_emo: str,
    language: str,
    sentence_id: int = -1,
) -> ClipRecord:
    if raw_emo in ("neutral", "happy"):
        state = "calm_cooperative"
        b_tgt = 0.0
        inten = 50.0
    elif raw_emo in ("angry", "disgust"):
        state = "angry"
        b_tgt = 0.0
        inten = 70.0
    elif raw_emo == "fearful":
        state = "stressed"
        b_tgt = -1.0  # Masked for clean hard binary distress eval; disambiguated on train via teacher probe
        inten = 65.0
    else:  # sad
        state = "distressed"
        b_tgt = 1.0
        inten = 70.0
    a_p, v_p = _scale_circumplex(raw_emo, inten)
    return ClipRecord(
        clip_id=clip_id,
        corpus=corpus,
        wav_path=str(wav_path.resolve()),
        speaker_id=speaker_id,
        gender=gender,
        age_band=age_band,
        split=split,
        raw_emotion=raw_emo,
        intensity_0_100=inten,
        state_label=state,
        state_idx=STATE_TO_IDX[state],
        arousal_proxy=a_p,
        valence_proxy=v_p,
        sentence_id=sentence_id,
        is_fixed_sentence=0,
        language=language,
        supervision_mode="coarse_ext_6cls",
        binary_distress_target=b_tgt,
    )


def ingest_subesco(raw_dir: Path, arch_dir: Path) -> list[ClipRecord]:
    out_wav_dir = raw_dir / "subesco_8k"
    jsonl_path = Path(hf_hub_download("sustcsenlp/bn_emotion_speech_corpus", "train.jsonl", repo_type="dataset"))
    meta_by_name: dict[str, dict] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            meta_by_name[Path(row["path"]).name] = row

    done_marker = out_wav_dir / ".done"
    emo_map = {
        "ANGRY": "angry",
        "DISGUST": "disgust",
        "FEAR": "fearful",
        "HAPPY": "happy",
        "NEUTRAL": "neutral",
        "SAD": "sad",
    }

    if not done_marker.exists():
        tgz = _download_file(
            "https://huggingface.co/datasets/sustcsenlp/bn_emotion_speech_corpus/resolve/main/subesco.tar.gz",
            arch_dir / "subesco.tar.gz",
        )
        cnt = 0
        with tarfile.open(tgz, "r:gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.lower().endswith(".wav"):
                    continue
                fname = Path(member.name).name
                parts = fname.replace(".wav", "").split("_")
                # Expected: F_02_MONIKA_S_1_NEUTRAL_5 -> emo is parts[-2]
                raw_tag = parts[-2].upper() if len(parts) >= 2 else ""
                if fname in meta_by_name:
                    raw_tag = str(meta_by_name[fname]["emotional_state"]).upper()
                if raw_tag not in emo_map:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                out_p = out_wav_dir / fname
                if _decode_resample_save_8k(fobj.read(), out_p, min_sec=0.8):
                    cnt += 1
        done_marker.write_text(str(cnt), encoding="utf-8")
        tgz.unlink(missing_ok=True)
        print(f"SUBESCO extracted & downsampled {cnt} WAVs -> deleted {tgz.name}")

    records: list[ClipRecord] = []
    for wav in sorted(out_wav_dir.glob("*.wav")):
        fname = wav.name
        parts = wav.stem.split("_")
        if fname in meta_by_name:
            m = meta_by_name[fname]
            g_char = str(m["speaker_gender"]).upper()
            spk_num = int(m["speaker_number"])
            raw_tag = str(m["emotional_state"]).upper()
            s_raw = str(m.get("sentence_number", "0"))
            sent_id = int(s_raw.split("_")[-1]) if "_" in s_raw else -1
        else:
            g_char = parts[0].upper()
            spk_num = int(parts[1])
            raw_tag = parts[-2].upper()
            sent_id = -1

        raw_emo = emo_map.get(raw_tag)
        if raw_emo is None:
            continue
        gender = "female" if g_char == "F" else "male"
        # Strict speaker-disjoint split: 16 speakers (1..8 per gender) -> train, 4 unseen (9..10) -> ext_test
        split = "train" if spk_num <= 8 else "ext_test"
        spk_id = f"SUBESCO_{g_char}_{spk_num:02d}"
        records.append(
            _make_ext_record(
                clip_id=f"SUBESCO_{wav.stem}",
                corpus="SUBESCO",
                wav_path=wav,
                speaker_id=spk_id,
                gender=gender,
                age_band="18-30",
                split=split,
                raw_emo=raw_emo,
                language="BN",
                sentence_id=sent_id,
            )
        )
    return records


def ingest_meld(raw_dir: Path, arch_dir: Path) -> list[ClipRecord]:
    out_wav_dir = raw_dir / "meld_8k"
    emo_map = {
        "anger": "angry",
        "disgust": "disgust",
        "fear": "fearful",
        "joy": "happy",
        "neutral": "neutral",
        "sadness": "sad",
    }

    all_recs: list[ClipRecord] = []
    rng = np.random.default_rng(42)

    for meld_split, out_split in (("train", "train"), ("test", "ext_test")):
        csv_path = Path(hf_hub_download("ajyy/MELD_audio", f"{meld_split}.csv", repo_type="dataset"))
        meta: dict[str, dict] = {}
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                emo_raw = str(row.get("Emotion", "")).strip().lower()
                if emo_raw not in emo_map:
                    continue
                key = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}"
                meta[key] = row

        split_dir = out_wav_dir / meld_split
        done_marker = split_dir / ".done"
        if not done_marker.exists():
            tgz = _download_file(
                f"https://huggingface.co/datasets/ajyy/MELD_audio/resolve/main/archive/{meld_split}.tar.gz",
                arch_dir / f"meld_{meld_split}.tar.gz",
            )
            cnt = 0
            with tarfile.open(tgz, "r:gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    stem = Path(member.name).stem
                    if stem not in meta:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    if _decode_resample_save_8k(fobj.read(), split_dir / f"{stem}.wav", min_sec=1.0):
                        cnt += 1
            done_marker.write_text(str(cnt), encoding="utf-8")
            tgz.unlink(missing_ok=True)
            print(f"MELD {meld_split} extracted & downsampled {cnt} WAVs -> deleted {tgz.name}")

        split_recs: list[ClipRecord] = []
        for wav in sorted(split_dir.glob("*.wav")):
            row = meta.get(wav.stem)
            if row is None:
                continue
            raw_emo = emo_map[str(row["Emotion"]).strip().lower()]
            spk_clean = "".join(c if c.isalnum() else "_" for c in str(row.get("Speaker", "UNK")).strip())[:24]
            spk_id = f"MELD_{meld_split}_{spk_clean or 'UNK'}"
            split_recs.append(
                _make_ext_record(
                    clip_id=f"MELD_{meld_split}_{wav.stem}",
                    corpus="MELD",
                    wav_path=wav,
                    speaker_id=spk_id,
                    gender="unknown",
                    age_band="unknown",
                    split=out_split,
                    raw_emo=raw_emo,
                    language="EN",
                    sentence_id=-1,
                )
            )

        if out_split == "train":
            # Balance MELD train: cap abundant neutral (1600) & happy (800), keep all sad/fear/angry/disgust
            kept: list[ClipRecord] = []
            by_emo: dict[str, list[ClipRecord]] = {}
            for r in split_recs:
                by_emo.setdefault(r.raw_emotion, []).append(r)
            caps = {"neutral": 1600, "happy": 800}
            for emo, lst in sorted(by_emo.items()):
                cap = caps.get(emo, len(lst))
                if len(lst) > cap:
                    chosen = sorted(rng.choice(len(lst), size=cap, replace=False).tolist())
                    kept.extend([lst[i] for i in chosen])
                else:
                    kept.extend(lst)
            all_recs.extend(kept)
        else:
            all_recs.extend(split_recs)

    return all_recs


def ingest_urdu(raw_dir: Path) -> list[ClipRecord]:
    src_dir = raw_dir / "urdu_raw"
    out_wav_dir = raw_dir / "urdu_8k"
    done_marker = out_wav_dir / ".done"
    if not done_marker.exists():
        snapshot_download(
            repo_id="2DamnWav/urdu-emotions",
            repo_type="dataset",
            local_dir=str(src_dir),
        )
        cnt = 0
        for wav in sorted(src_dir.rglob("*.wav")):
            emo_dir = wav.parent.name.lower()
            if emo_dir not in ("angry", "happy", "neutral"):
                continue
            out_p = out_wav_dir / f"{emo_dir}_{wav.name}"
            if _decode_resample_save_8k(wav.read_bytes(), out_p, min_sec=0.8):
                cnt += 1
        done_marker.write_text(str(cnt), encoding="utf-8")
        shutil.rmtree(src_dir, ignore_errors=True)
        print(f"URDU extracted & downsampled {cnt} WAVs -> removed raw clone")

    items: list[tuple[Path, str, str, str]] = []
    for wav in sorted(out_wav_dir.glob("*.wav")):
        emo, rest = wav.stem.split("_", 1)
        spk_code = rest.split("_")[0]  # e.g. SM1 or SF6
        gender = "female" if spk_code.startswith("SF") else "male"
        items.append((wav, emo, spk_code, gender))

    # Speaker-disjoint 80/20 split (ensure both genders and angry + calm/happy coverage in ext_test)
    spk_emos: dict[str, set[str]] = {}
    spk_gender: dict[str, str] = {}
    for _, emo, spk_code, gender in items:
        spk_emos.setdefault(spk_code, set()).add(emo)
        spk_gender[spk_code] = gender

    def _pick_test_spks(gender_val: str, target_n: int = 2) -> list[str]:
        pool = sorted(s for s, g in spk_gender.items() if g == gender_val)
        with_angry = [s for s in pool if "angry" in spk_emos.get(s, set())]
        with_calm = [s for s in pool if any(e != "angry" for e in spk_emos.get(s, set()))]
        chosen: list[str] = []
        if with_angry:
            chosen.append(with_angry[-1])
        for s in reversed(with_calm):
            if s not in chosen and len(chosen) < target_n:
                chosen.append(s)
        for s in reversed(pool):
            if s not in chosen and len(chosen) < target_n:
                chosen.append(s)
        return chosen

    te_spks = set(_pick_test_spks("male", 2) + _pick_test_spks("female", 2))

    records: list[ClipRecord] = []
    for wav, emo, spk_code, gender in items:
        split = "ext_test" if spk_code in te_spks else "train"
        records.append(
            _make_ext_record(
                clip_id=f"URDU_{wav.stem}",
                corpus="URDU",
                wav_path=wav,
                speaker_id=f"URDU_{spk_code}",
                gender=gender,
                age_band="unknown",
                split=split,
                raw_emo=emo,
                language="UR",
                sentence_id=-1,
            )
        )
    return records


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw_stage_c"
    arch_dir = raw_dir / "_archives"
    raw_dir.mkdir(parents=True, exist_ok=True)
    arch_dir.mkdir(parents=True, exist_ok=True)

    subesco_recs = ingest_subesco(raw_dir, arch_dir)
    meld_recs = ingest_meld(raw_dir, arch_dir)
    urdu_recs = ingest_urdu(raw_dir)
    shutil.rmtree(arch_dir, ignore_errors=True)

    all_recs = subesco_recs + meld_recs + urdu_recs
    out_csv = root / "data" / "processed" / "manifest_stage_c_ext.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(all_recs[0]).keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_recs:
            w.writerow(asdict(r))

    # Strict speaker-disjoint assertion within corpora
    for corp in ("SUBESCO", "URDU"):
        tr_s = {r.speaker_id for r in all_recs if r.corpus == corp and r.split == "train"}
        te_s = {r.speaker_id for r in all_recs if r.corpus == corp and r.split == "ext_test"}
        assert tr_s.isdisjoint(te_s), f"Speaker overlap in {corp}: {tr_s & te_s}"

    print(f"\nWrote {len(all_recs)} rows to {out_csv}")
    for corp in ("SUBESCO", "MELD", "URDU"):
        for sp in ("train", "ext_test"):
            sub = [r for r in all_recs if r.corpus == corp and r.split == sp]
            emos = dict(Counter(r.raw_emotion for r in sub))
            spks = len({r.speaker_id for r in sub})
            gens = dict(Counter(r.gender for r in sub))
            print(f"  {corp:7s} [{sp:8s}]: n={len(sub):4d}, spks={spks:3d}, gender={gens}, emos={emos}")


if __name__ == "__main__":
    main()
