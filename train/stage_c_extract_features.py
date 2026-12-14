"""Stage C Multi-Codec Feature Extraction for External Corpora + Unpacked Base mmap Cache.

Reuses the exact disjoint telephony degradation & PCEN Log-Mel / eGeMAPS pipeline from
`train/cache_and_train_all.py`:
- External `train`: 1x disjoint train codecs (G.711 u-law, 4-bit u-law, 10% GSM/AMR-12.2k,
  VTLN +/-3 st, syllabic noise, 2% PLC, partial crops) -> written directly via open_memmap
  to `data/processed/stage_c_ext_X.npy` and `data/processed/stage_c_ext_M.npy` (~0 GB RAM overhead).
- External `ext_test`: 1x unseen 50/50 clean/noisy G.711 A-law -> `data/processed/stage_c_ext_eval.npz`.
- Unpacks `features_cache_8k.npz['M_all']` -> `data/processed/stage_c_base_M.npy` once so
  `train_stage_c.py` mmaps both base & external mel tensors with < 2.5 GB total RSS.
"""
from __future__ import annotations

import csv
import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

import numpy as np

from eval.degrade import find_ffmpeg_exe, has_amrnb_encoder
from runtime.audio_dsp import SR_8K, WIN_SAMPLES_8K, extract_logmel_deltas_8k, prepare_2_5s_window_8k, select_active_2_5s_window
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.cache_and_train_all import _degrade_eval_view_8k, _degrade_train_view_8k
from train.run_tier0_pipeline import _load_wav_8k

_WORKER_EXT: OpenSmileEGemapsExtractor | None = None
_WORKER_AMR: bool = False
_WORKER_FFMPEG: str | None = None


def _init_worker(use_amr: bool, ffmpeg_exe: str | None) -> None:
    global _WORKER_EXT, _WORKER_AMR, _WORKER_FFMPEG
    _WORKER_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    _WORKER_AMR = use_amr
    _WORKER_FFMPEG = ffmpeg_exe


def _extract_ext_chunk(args: tuple[int, int, list[tuple[int, dict]]]) -> tuple[int, int, np.ndarray, np.ndarray]:
    start_idx, end_idx, items = args
    assert _WORKER_EXT is not None
    rng = np.random.default_rng(7070 + start_idx * 19)
    egs = np.zeros((len(items), 88), dtype=np.float32)
    mels = np.zeros((len(items), 3, 64, 251), dtype=np.float16)
    for i, (orig_idx, r) in enumerate(items):
        x8 = _load_wav_8k(r["wav_path"], apply_peak_norm=False)
        if r["split"] == "train":
            is_hi = r["corpus"] in ("IITKGP-SEHSC", "SUBESCO", "URDU")
            view_idx = int(orig_idx % 3)
            x8_deg, partial_crop, target_n_rms = _degrade_train_view_8k(
                x8, view_idx, rng, _WORKER_AMR, _WORKER_FFMPEG, is_hi=is_hi
            )
            win_8k, _ = select_active_2_5s_window(x8_deg)
            if partial_crop:
                crop_n = int(rng.integers(int(1.2 * SR_8K), int(2.2 * SR_8K)))
                pad_n = WIN_SAMPLES_8K - crop_n
                bg_pad = rng.normal(0.0, max(target_n_rms, 1e-4), size=pad_n).astype(np.float32)
                if rng.random() < 0.50:
                    win_8k = np.concatenate([bg_pad, win_8k[-crop_n:]]).astype(np.float32)
                else:
                    win_8k = np.concatenate([win_8k[:crop_n], bg_pad]).astype(np.float32)
                win_8k = prepare_2_5s_window_8k(win_8k)
        else:
            x8_deg = _degrade_eval_view_8k(x8, orig_idx, rng)
            win_8k, _ = select_active_2_5s_window(x8_deg)
        egs[i] = np.nan_to_num(_WORKER_EXT.extract(win_8k), nan=0.0, posinf=0.0, neginf=0.0)
        mels[i] = extract_logmel_deltas_8k(win_8k).astype(np.float16)
    return start_idx, end_idx, egs, mels


def unpack_base_mel_mmap(proc_dir: Path) -> None:
    base_m_npy = proc_dir / "stage_c_base_M.npy"
    if base_m_npy.exists():
        print(f"Base mmap mel cache already exists: {base_m_npy}")
        return
    cache_npz = proc_dir / "features_cache_8k.npz"
    print(f"Unpacking M_all from {cache_npz} -> {base_m_npy} (zero-RAM mmap for training)...")
    d = np.load(cache_npz)
    m_all = d["M_all"].astype(np.float16)
    np.save(base_m_npy, m_all)
    del m_all, d
    gc.collect()
    print(f"Saved {base_m_npy} ({base_m_npy.stat().st_size / 1e9:.2f} GB)")


def extract_ext_subset(
    items: list[tuple[int, dict]],
    n_workers: int,
    use_amr: bool,
    ffmpeg_exe: str | None,
    x_out_npy: Path | None = None,
    m_out_npy: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = len(items)
    X_out = np.zeros((n, 88), dtype=np.float32)
    M_mem = (
        np.lib.format.open_memmap(m_out_npy, mode="w+", dtype=np.float16, shape=(n, 3, 64, 251))
        if m_out_npy is not None
        else np.zeros((n, 3, 64, 251), dtype=np.float16)
    )

    chunk_size = 128
    chunks = [(s, min(s + chunk_size, n), items[s : s + chunk_size]) for s in range(0, n, chunk_size)]
    t0 = time.perf_counter()
    done = 0
    max_in_flight = max(n_workers * 2, 4)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(use_amr, ffmpeg_exe)) as pool:
        it_c = iter(chunks)
        pending: dict = {}
        for ch in it_c:
            pending[pool.submit(_extract_ext_chunk, ch)] = True
            if len(pending) >= max_in_flight:
                finished, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for f in finished:
                    pending.pop(f)
                    s_i, e_i, egs, mels = f.result()
                    X_out[s_i:e_i] = egs
                    M_mem[s_i:e_i] = mels
                    done += e_i - s_i
                    if done % 1024 < chunk_size or done == n:
                        dt = time.perf_counter() - t0
                        print(f"  {done}/{n} ({dt:.1f}s, {done / max(dt, 1e-4):.1f} clips/s)", flush=True)
        while pending:
            finished, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for f in finished:
                pending.pop(f)
                s_i, e_i, egs, mels = f.result()
                X_out[s_i:e_i] = egs
                M_mem[s_i:e_i] = mels
                done += e_i - s_i

    if x_out_npy is not None:
        np.save(x_out_npy, X_out)
    if m_out_npy is not None:
        M_mem.flush()
        del M_mem
        return X_out, None
    return X_out, M_mem


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc_dir = root / "data" / "processed"
    unpack_base_mel_mmap(proc_dir)

    ext_csv = proc_dir / "manifest_stage_c_ext.csv"
    with ext_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    tr_items = [(i, r) for i, r in enumerate(rows) if r["split"] == "train"]
    te_items = [(i, r) for i, r in enumerate(rows) if r["split"] == "ext_test"]

    n_workers = min(4, max(1, (os.cpu_count() or 4) // 2))
    ffmpeg_exe = find_ffmpeg_exe()
    use_amr = has_amrnb_encoder(ffmpeg_exe)

    x_tr_p = proc_dir / "stage_c_ext_X.npy"
    m_tr_p = proc_dir / "stage_c_ext_M.npy"
    ids_tr_p = proc_dir / "stage_c_ext_train_ids.npy"
    if x_tr_p.exists() and m_tr_p.exists() and ids_tr_p.exists():
        print(f"External train cache already exists ({len(tr_items)} rows).")
    else:
        print(f"Extracting {len(tr_items)} external train rows (workers={n_workers}, amr12.2k={use_amr})...")
        extract_ext_subset(tr_items, n_workers, use_amr, ffmpeg_exe, x_out_npy=x_tr_p, m_out_npy=m_tr_p)
        np.save(ids_tr_p, np.array([r["clip_id"] for _, r in tr_items]))

    te_npz = proc_dir / "stage_c_ext_eval.npz"
    if te_npz.exists():
        print(f"External test cache already exists: {te_npz}")
    else:
        print(f"Extracting {len(te_items)} external test rows (G.711 A-law)...")
        X_te, M_te = extract_ext_subset(te_items, n_workers, False, ffmpeg_exe)
        np.savez(
            te_npz,
            clip_ids=np.array([r["clip_id"] for _, r in te_items]),
            X_raw=X_te.astype(np.float32),
            M_all=M_te.astype(np.float16),
        )
        print(f"Saved {te_npz}")


if __name__ == "__main__":
    main()
