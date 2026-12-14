"""Stage D Step 1: Sliding-Window 1 Hz Crossfaded Telephony Stream Cache (Train-Only).

Bridges the train-vs-stream distribution shift in `eval/call_sim.py` by streaming
1,000 synthetic crossfaded same-speaker `split == 'train'` calls at 1 Hz through
`RingBuffer8k` + `SobbingSafeVADTracker` + `PriorClampedNormaliser` under train-disjoint
PSTN degradations (`G.711 u-law`, white/pink noise, 8-36 dB SNR, unnormalized gain).

Outputs (all strict `split == 'train'`):
- `data/processed/stage_d_stream_M.npy`: `[N, 3, 64, 251] float16` (`pcen_v2_8k`)
- `data/processed/stage_d_stream_w8_tmp.npy`: `[N, 20000] int16` (temporary 8 kHz windows
  for Step 2 PSTN Super-Teacher target extraction; deleted immediately after Step 2)
- `data/processed/stage_d_stream_meta.npz`: aligned `X_93`, `X_raw`, `y_bin`, `y_cls`,
  and speaker/demographic metadata.
"""
from __future__ import annotations

import csv
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from runtime.audio_dsp import (
    SR_8K,
    WIN_SAMPLES_8K,
    RingBuffer8k,
    SobbingSafeVADTracker,
    apply_telephony_bandpass_8k,
    extract_logmel_deltas_8k,
    g711_ulaw_codec,
    sanitize_headroom_8k,
)
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor


def _load_wav_8k_worker(wav_path: str, apply_peak_norm: bool = False) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = int(np.gcd(sr, SR_8K))
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    return sanitize_headroom_8k(x) if apply_peak_norm else np.nan_to_num(x.astype(np.float32), nan=0.0)


def _is_unambiguous_distress(r: dict) -> bool | None:
    if r.get("corpus") == "IITKGP-SEHSC":
        emo = str(r.get("raw_emotion", "")).lower()
        if emo == "sad":
            return True
        if emo == "fearful":
            return None
        return False
    return r.get("state_label") == "distressed"


def _crossfade_concat(clips: list[np.ndarray], fade_ms: float = 150.0, sr: int = SR_8K) -> np.ndarray:
    if not clips:
        return np.zeros(sr, dtype=np.float32)
    fade_n = int(sr * fade_ms / 1000.0)
    out = clips[0].astype(np.float32).copy()
    for nxt in clips[1:]:
        nxt_f = nxt.astype(np.float32)
        f = min(fade_n, len(out) // 2, len(nxt_f) // 2)
        if f > 0:
            t = np.linspace(0.0, np.pi, f, dtype=np.float32)
            w_out = 0.5 * (1.0 + np.cos(t))
            w_in = 1.0 - w_out
            out[-f:] = out[-f:] * w_out + nxt_f[:f] * w_in
            out = np.concatenate([out, nxt_f[f:]])
        else:
            out = np.concatenate([out, nxt_f])
    return out


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float32)
    a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float32)
    pink = sig.lfilter(b, a, white).astype(np.float32)
    sd = float(np.std(pink))
    return (pink / max(sd, 1e-6)).astype(np.float32)

_W_EXT: OpenSmileEGemapsExtractor | None = None
_W_PRIORS: NormaliserPriors | None = None
_W_POOLS: dict[str, dict[str, list[dict]]] | None = None


def _4bit_ulaw_codec(pcm_8k: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((comp + 1.0) * 7.5) / 7.5 - 1.0
    mag = (np.expm1(np.abs(q) * np.log1p(mu))) / mu
    return (np.sign(q) * mag).astype(np.float32)


def _degrade_train_pstn_8k(x_8k: np.ndarray, is_clean: bool, rng: np.random.Generator) -> np.ndarray:
    """Strictly train-disjoint PSTN mix (`G.711 u-law` / `4-bit` + white/pink noise, no test A-law or babble)."""
    gain = float(10.0 ** (rng.uniform(-4.5, 3.0) / 20.0))
    bp = apply_telephony_bandpass_8k(sanitize_headroom_8k(x_8k * gain))
    cod = _4bit_ulaw_codec(bp) if rng.random() < 0.15 else g711_ulaw_codec(bp)
    snr_db = float(rng.uniform(28.0, 36.0)) if is_clean else float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    if rng.random() < 0.50:
        noise = rng.normal(0.0, target_n_rms, size=len(cod)).astype(np.float32)
    else:
        noise = apply_telephony_bandpass_8k(_pink_noise(len(cod), rng) * target_n_rms)
    return np.clip(cod + noise, -1.0, 1.0).astype(np.float32)


def _init_worker(priors_npz_path: str, pools: dict[str, dict[str, list[dict]]]) -> None:
    global _W_EXT, _W_PRIORS, _W_POOLS
    _W_EXT = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    d = np.load(priors_npz_path)
    _W_PRIORS = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])
    _W_POOLS = pools


def _process_call_batch(specs: list[tuple[int, str, str, bool]]) -> list[dict]:
    assert _W_EXT is not None and _W_PRIORS is not None and _W_POOLS is not None
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)
    out_rows: list[dict] = []

    for call_id, spk, call_type, is_clean in specs:
        rng = np.random.default_rng(90900 + call_id * 37)
        nd_pool = _W_POOLS[spk]["non_distress"]
        d_pool = _W_POOLS[spk]["distress"]
        nd_angry_pool = [r for r in nd_pool if int(r["state_idx"]) in (1, 2)]
        nd_calm_pool = [r for r in nd_pool if int(r["state_idx"]) == 0]

        clips_pcm: list[np.ndarray] = []
        clip_spans: list[tuple[int, int, dict]] = []
        cur_samples = 0
        onset_samples: int | None = None
        clips_per_call = 8

        # On half of non-distress calls, force angry/stressed -> calm transitions to kill EWMA false positives
        force_hard_transition = (call_type == "non_distress") and bool(nd_angry_pool) and bool(nd_calm_pool) and (rng.random() < 0.55)

        for k in range(clips_per_call):
            use_d = (call_type == "distress") and (k >= clips_per_call // 2)
            if use_d:
                row = d_pool[int(rng.integers(0, len(d_pool)))]
            elif force_hard_transition:
                sub_pool = nd_angry_pool if k < clips_per_call // 2 else nd_calm_pool
                row = sub_pool[int(rng.integers(0, len(sub_pool)))]
            else:
                row = nd_pool[int(rng.integers(0, len(nd_pool)))]

            wav = _degrade_train_pstn_8k(_load_wav_8k_worker(row["wav_path"], apply_peak_norm=False), is_clean=is_clean, rng=rng)
            if k == 0:
                start_s = 0
                cur_samples = len(wav)
            else:
                ov = min(fade_n, cur_samples // 2, len(wav) // 2)
                start_s = cur_samples - ov
                cur_samples = cur_samples + len(wav) - ov
            if use_d and onset_samples is None:
                onset_samples = start_s
            clip_spans.append((start_s, cur_samples, row))
            clips_pcm.append(wav)

        pcm = _crossfade_concat(clips_pcm, fade_ms=fade_ms, sr=SR_8K)
        ring = RingBuffer8k()
        vad = SobbingSafeVADTracker(sr=SR_8K)
        norm = PriorClampedNormaliser(priors=_W_PRIORS)

        pre_cands: list[dict] = []
        post_cands: list[dict] = []
        nd_cands: list[dict] = []

        n_secs = len(pcm) // SR_8K
        for s in range(n_secs):
            chunk = pcm[s * SR_8K : (s + 1) * SR_8K]
            ring.push(chunk)
            win_8k = ring.get_window_8k()
            vm = vad.analyze_window(win_8k)
            is_voiced = vm.voiced_ratio >= 0.15
            eg_win = (
                ring.get_active_filled_8k()
                if (SR_8K // 2 <= ring._filled < WIN_SAMPLES_8K)
                else win_8k
            )
            raw_88 = np.nan_to_num(_W_EXT.extract(eg_win), nan=0.0, posinf=0.0, neginf=0.0)
            norm_93 = norm.transform(raw_88, is_voiced=is_voiced)
            if not is_voiced:
                continue

            t_end = (s + 1) * SR_8K
            t_start = t_end - WIN_SAMPLES_8K

            # Dominant clip label & metadata inside [t_start, t_end)
            max_ov_clip = -1
            dom_row = clip_spans[0][2]
            state_cov: dict[int, int] = defaultdict(int)
            for cs, ce, crow in clip_spans:
                ov = max(0, min(t_end, ce) - max(t_start, cs))
                if ov > 0:
                    st_i = int(crow["state_idx"])
                    state_cov[st_i] += ov
                    if ov > max_ov_clip:
                        max_ov_clip = ov
                        dom_row = crow
            dom_state = max(state_cov.items(), key=lambda kv: kv[1])[0] if state_cov else -1
            dom_frac = (state_cov[dom_state] / float(WIN_SAMPLES_8K)) if dom_state in state_cov else 0.0
            y_cls_win = dom_state if (dom_frac >= 0.65 and dom_row["corpus"] not in ("IITKGP-SEHSC", "SUBESCO")) else -1

            if call_type == "non_distress":
                y_bin_win = 0.0
                bucket = nd_cands
            else:
                assert onset_samples is not None
                dis_ov = max(0, t_end - max(onset_samples, t_start))
                dis_frac = dis_ov / float(WIN_SAMPLES_8K)
                if dis_ov == 0:
                    y_bin_win = 0.0
                    bucket = pre_cands
                elif dis_frac >= 0.40:
                    y_bin_win = 1.0 if dis_frac >= 0.65 else float(dis_frac)
                    bucket = post_cands
                else:
                    # Skip ambiguous <1.0s onset edge windows
                    continue

            mel_fp16 = extract_logmel_deltas_8k(win_8k).astype(np.float16)
            w8_i16 = np.round(np.clip(win_8k, -1.0, 1.0) * 32767.0).astype(np.int16)
            bucket.append(
                {
                    "mel": mel_fp16,
                    "w8_i16": w8_i16,
                    "x93": norm_93.astype(np.float32),
                    "xraw": raw_88.astype(np.float32),
                    "y_bin": float(y_bin_win),
                    "y_cls": int(y_cls_win),
                    "corpus": str(dom_row["corpus"]),
                    "speaker_id": str(spk),
                    "gender": str(dom_row.get("gender", "")),
                    "age_band": str(dom_row.get("age_band", "")),
                    "raw_emotion": str(dom_row.get("raw_emotion", "")).lower(),
                    "is_hard_nd": 1.0 if call_type == "non_distress" else 0.0,
                }
            )

        if call_type == "non_distress":
            if nd_cands:
                picks = np.linspace(0, len(nd_cands) - 1, num=min(8, len(nd_cands)), dtype=int)
                for idx in picks:
                    out_rows.append(nd_cands[int(idx)])
        else:
            if pre_cands:
                picks_pre = np.linspace(0, len(pre_cands) - 1, num=min(3, len(pre_cands)), dtype=int)
                for idx in picks_pre:
                    out_rows.append(pre_cands[int(idx)])
            if post_cands:
                picks_post = np.linspace(0, len(post_cands) - 1, num=min(5, len(post_cands)), dtype=int)
                for idx in picks_post:
                    out_rows.append(post_cands[int(idx)])
    return out_rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    models = root / "models"
    priors_p = models / "priors_egemaps_8k.npz"
    assert priors_p.exists(), f"Missing {priors_p}"

    with (proc / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))

    val_test_spks = {r["speaker_id"] for r in base_rows if r["split"] in ("val", "test")}
    train_spks_all = {r["speaker_id"] for r in base_rows if r["split"] == "train"}
    assert train_spks_all.isdisjoint(val_test_spks), "LEAKAGE DETECTED between train and val/test speakers!"

    pools: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in base_rows:
        if r["split"] != "train":
            continue
        fl = _is_unambiguous_distress(r)
        if fl is None:
            continue
        pools[r["speaker_id"]]["distress" if fl else "non_distress"].append(r)

    # Also add SUBESCO South-Asian `train` speakers (kept 15% of calls, matching Stage C priors)
    sub_csv = proc / "manifest_stage_c_ext.csv"
    if sub_csv.exists():
        with sub_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == "train" and r["corpus"] == "SUBESCO":
                    emo = str(r.get("raw_emotion", "")).lower()
                    if emo == "fearful":
                        continue
                    pools[r["speaker_id"]]["distress" if emo == "sad" else "non_distress"].append(r)

    valid_pools = {
        s: d for s, d in pools.items()
        if d["non_distress"] and d["distress"] and s not in val_test_spks
    }
    base_spks = sorted(s for s in valid_pools if not s.startswith("SUBESCO"))
    ext_spks = sorted(s for s in valid_pools if s.startswith("SUBESCO"))
    print(f"Stage D stream cache pools: {len(base_spks)} base train spk + {len(ext_spks)} SUBESCO train spk (0 val/test overlap)")

    # 1,000 crossfaded calls: 500 non_distress + 500 distress (~85% base, ~15% SUBESCO)
    rng_main = np.random.default_rng(202612)
    call_specs: list[tuple[int, str, str, bool]] = []
    cid = 0
    for call_type in ("non_distress", "distress"):
        for c_i in range(500):
            use_ext = bool(ext_spks) and (rng_main.random() < 0.15)
            spk_list = ext_spks if use_ext else base_spks
            spk = spk_list[c_i % len(spk_list)]
            is_clean = (c_i % 2 == 0)
            call_specs.append((cid, spk, call_type, is_clean))
            cid += 1

    n_workers = 4
    batch_size = 10
    batches = [call_specs[i : i + batch_size] for i in range(0, len(call_specs), batch_size)]

    # Pre-allocate disk-backed memmaps up front (max 8 windows/call * 1000 = 8,000) so RAM stays <300 MB
    max_n = len(call_specs) * 8
    m_tmp = proc / "stage_d_stream_M_raw.npy"
    w8_tmp = proc / "stage_d_stream_w8_raw.npy"
    M_mem = np.lib.format.open_memmap(m_tmp, mode="w+", dtype=np.float16, shape=(max_n, 3, 64, 251))
    W_mem = np.lib.format.open_memmap(w8_tmp, mode="w+", dtype=np.int16, shape=(max_n, WIN_SAMPLES_8K))
    X_93_buf = np.zeros((max_n, 93), dtype=np.float32)
    X_raw_buf = np.zeros((max_n, 88), dtype=np.float32)
    y_bin_buf = np.zeros(max_n, dtype=np.float32)
    y_cls_buf = np.zeros(max_n, dtype=np.int64)
    is_hard_nd_buf = np.zeros(max_n, dtype=np.float32)
    corpora, speakers, genders, ages, raw_emos = [], [], [], [], []
    n = 0

    print(f"Streaming {len(call_specs)} crossfaded train calls across {n_workers} CPU workers (memmap direct write)...")
    t0 = time.perf_counter()
    max_in_flight = n_workers * 2
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(str(priors_p), valid_pools)) as pool:
        it_b = iter(batches)
        pending: dict = {}
        done_b = 0

        def _drain(done_futs) -> None:
            nonlocal n, done_b
            for f in done_futs:
                pending.pop(f)
                rows_b = f.result()
                for s in rows_b:
                    if n >= max_n:
                        break
                    M_mem[n] = s["mel"]
                    W_mem[n] = s["w8_i16"]
                    X_93_buf[n] = s["x93"]
                    X_raw_buf[n] = s["xraw"]
                    y_bin_buf[n] = s["y_bin"]
                    y_cls_buf[n] = s["y_cls"]
                    is_hard_nd_buf[n] = s["is_hard_nd"]
                    corpora.append(s["corpus"])
                    speakers.append(s["speaker_id"])
                    genders.append(s["gender"])
                    ages.append(s["age_band"])
                    raw_emos.append(s["raw_emotion"])
                    n += 1
                done_b += 1
                if done_b % 10 == 0 or done_b == len(batches):
                    dt = time.perf_counter() - t0
                    print(f"  Batch {done_b}/{len(batches)} -> {n} windows ({dt:.1f}s)", flush=True)

        for b in it_b:
            pending[pool.submit(_process_call_batch, b)] = True
            if len(pending) >= max_in_flight:
                finished, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                _drain(finished)
        while pending:
            finished, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            _drain(finished)

    M_mem.flush()
    W_mem.flush()
    del M_mem, W_mem

    m_path = proc / "stage_d_stream_M.npy"
    w8_path = proc / "stage_d_stream_w8_tmp.npy"
    print(f"Trimming memmaps cleanly to final N={n} rows...")
    if n == max_n:
        if m_path.exists():
            m_path.unlink()
        if w8_path.exists():
            w8_path.unlink()
        m_tmp.rename(m_path)
        w8_tmp.rename(w8_path)
    else:
        M_src = np.load(m_tmp, mmap_mode="r")
        M_dst = np.lib.format.open_memmap(m_path, mode="w+", dtype=np.float16, shape=(n, 3, 64, 251))
        for i in range(0, n, 512):
            e = min(i + 512, n)
            M_dst[i:e] = M_src[i:e]
        M_dst.flush()
        del M_src, M_dst
        m_tmp.unlink()

        W_src = np.load(w8_tmp, mmap_mode="r")
        W_dst = np.lib.format.open_memmap(w8_path, mode="w+", dtype=np.int16, shape=(n, WIN_SAMPLES_8K))
        for i in range(0, n, 512):
            e = min(i + 512, n)
            W_dst[i:e] = W_src[i:e]
        W_dst.flush()
        del W_src, W_dst
        w8_tmp.unlink()

    X_93 = X_93_buf[:n]
    X_raw = X_raw_buf[:n]
    y_bin = y_bin_buf[:n]
    y_cls = y_cls_buf[:n]
    is_hard_nd = is_hard_nd_buf[:n]

    assert np.all(np.isfinite(X_93)), "Non-finite X_93 in stage_d stream cache!"
    assert set(speakers).isdisjoint(val_test_spks), "LEAKAGE DETECTED in output speakers!"

    np.savez(
        proc / "stage_d_stream_meta.npz",
        X_93=X_93,
        X_raw=X_raw,
        y_bin=y_bin,
        y_cls=y_cls,
        is_hard_nd=is_hard_nd,
        corpus=np.array(corpora),
        speaker_id=np.array(speakers),
        gender=np.array(genders),
        age_band=np.array(ages),
        raw_emotion=np.array(raw_emos),
    )
    pos_frac = float((y_bin >= 0.5).mean())
    print(
        f"Saved Stage D stream cache: N={n}, pos_frac={pos_frac:.2%}, "
        f"M={m_path.stat().st_size / 1e6:.1f} MB, tmp_w8={w8_path.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
