"""Stage C Offline Telephony SSL Teacher Extraction & Probe Target Generation.

Uses `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (12-layer Wav2Vec2-Large-Robust
fine-tuned on MSP-Podcast for continuous [Arousal, Dominance, Valence] + 1024-d embeddings)
to extract clean 16 kHz active-window representations ONCE per unique clip, benchmark CPU throughput,
checkpoint every 1,000 clips, fit teacher-space probes strictly on base `train`, verify on base `val`,
and emit emotion-constrained soft pseudo-targets for knowledge distillation.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

from eval.metrics import unweighted_average_recall
from runtime.audio_dsp import select_active_2_5s_window
from train.run_tier0_pipeline import _load_wav_8k
from train.train_fusion import fit_platt_1d

MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


class RegressionHead(nn.Module):
    """Exact classification/regression head from audEERING model card."""

    def __init__(self, config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features: torch.Tensor, **kwargs) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class EmotionModel(Wav2Vec2PreTrainedModel):
    """Exact audEERING Wav2Vec2-Large-Robust-12 MSP-Dim model wrapper."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.init_weights()

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.wav2vec2(input_values)
        hidden_states = torch.mean(outputs[0], dim=1)
        logits = self.classifier(hidden_states)
        return hidden_states, logits


def _norm_16k_input(win_16k: np.ndarray) -> np.ndarray:
    x = np.asarray(win_16k, dtype=np.float32)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return ((x - mu) / max(sd, 1e-6)).astype(np.float32)


def _load_target_rows(root: Path) -> list[dict]:
    rows_out: list[dict] = []
    seen: set[str] = set()
    with (root / "data" / "processed" / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("train", "val") and r["clip_id"] not in seen:
                seen.add(r["clip_id"])
                rows_out.append(r)
    ext_csv = root / "data" / "processed" / "manifest_stage_c_ext.csv"
    if ext_csv.exists():
        with ext_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] in ("train", "ext_test") and r["clip_id"] not in seen:
                    seen.add(r["clip_id"])
                    rows_out.append(r)
    return rows_out


def _load_teacher(device: torch.device) -> EmotionModel:
    model = EmotionModel.from_pretrained(MODEL_ID)
    model.eval().to(device)
    return model


def _extract_batch(model: EmotionModel, wav_paths: list[str], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    batch = []
    for p in wav_paths:
        x8 = _load_wav_8k(p, apply_peak_norm=False)
        _, win16 = select_active_2_5s_window(x8)
        batch.append(_norm_16k_input(win16))
    arr = torch.from_numpy(np.stack(batch, axis=0)).to(device)
    with torch.inference_mode():
        emb, adv = model(arr)
    return emb.cpu().numpy().astype(np.float16), adv.cpu().numpy().astype(np.float32)


def benchmark_throughput(model: EmotionModel, wav_paths: list[str], device: torch.device) -> tuple[int, int, float]:
    sample = wav_paths[:32]
    best_cfg = (8, 8, 999.0)
    if device.type == "cuda":
        t0 = time.perf_counter()
        _extract_batch(model, sample, device)
        dt = time.perf_counter() - t0
        return 12, 16, len(sample) / max(dt, 1e-4)

    for n_thr in (8, 12):
        torch.set_num_threads(n_thr)
        for bs in (8, 16):
            t0 = time.perf_counter()
            for i in range(0, len(sample), bs):
                _extract_batch(model, sample[i : i + bs], device)
            dt = time.perf_counter() - t0
            rate = len(sample) / max(dt, 1e-4)
            print(f"  [Benchmark] threads={n_thr:2d}, bs={bs:2d} -> {dt:.2f}s for {len(sample)} clips ({rate:.2f} clips/s)", flush=True)
            if dt < best_cfg[2]:
                best_cfg = (n_thr, bs, dt)
    rate = len(sample) / max(best_cfg[2], 1e-4)
    return best_cfg[0], best_cfg[1], rate


def _l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x.astype(np.float32), axis=1, keepdims=True)
    return (x.astype(np.float32) / np.maximum(norms, 1e-6)).astype(np.float32)


def _constrain_5cls_probs(probs: np.ndarray, corpus: str, raw_emo: str) -> tuple[np.ndarray, bool]:
    """Constrain unconstrained teacher 5-class probabilities to match ground-truth coarse emotion."""
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0)
    if corpus in ("CREMA-D", "RAVDESS"):
        p = p / np.sum(p)
        return p.astype(np.float32), True
    emo = raw_emo.lower().strip()
    mask = np.zeros(5, dtype=np.float64)
    if emo in ("neutral", "calm", "happy", "joy"):
        mask[0] = 1.0
    elif emo in ("sad", "sadness"):
        mask[3] = 1.0
        mask[4] = 1.0
    elif emo in ("fear", "fearful"):
        mask[1] = 1.0
        mask[4] = 1.0
    elif emo in ("angry", "anger", "disgust"):
        mask[1] = 1.0
        mask[2] = 1.0
    else:
        return np.zeros(5, dtype=np.float32), False
    constrained = p * mask
    s = float(np.sum(constrained))
    if s <= 1e-9:
        constrained = mask / float(np.sum(mask))
    else:
        constrained = constrained / s
    return constrained.astype(np.float32), True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--fit-probes-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cache_path = root / "data" / "processed" / "stage_c_teacher_cache.npz"
    probes_path = root / "data" / "processed" / "stage_c_teacher_probes.npz"

    target_rows = _load_target_rows(root)
    clip_ids = [r["clip_id"] for r in target_rows]
    wav_paths = [r["wav_path"] for r in target_rows]
    print(f"Stage C teacher targets: {len(target_rows)} unique clips.")

    cached_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if cache_path.exists():
        cd = np.load(cache_path, allow_pickle=False)
        c_ids = cd["clip_ids"].tolist()
        c_embs = cd["embs"]
        c_adv = cd["adv"]
        for i, cid in enumerate(c_ids):
            cached_map[str(cid)] = (c_embs[i], c_adv[i])
        print(f"Loaded {len(cached_map)} cached teacher clips from {cache_path}")

    missing_indices = [i for i, cid in enumerate(clip_ids) if cid not in cached_map]
    print(f"Missing clips to extract: {len(missing_indices)}")

    if not args.fit_probes_only and missing_indices:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading teacher {MODEL_ID} on {device}...")
        model = _load_teacher(device)
        bench_paths = [wav_paths[i] for i in missing_indices[:32]]
        best_thr, best_bs, rate = benchmark_throughput(model, bench_paths, device)
        est_min = (len(missing_indices) / max(rate, 1e-4)) / 60.0
        print(f"Selected threads={best_thr}, batch_size={best_bs} -> {rate:.2f} clips/s (ETA {est_min:.1f} min for {len(missing_indices)} clips)", flush=True)
        if args.benchmark_only:
            return

        if device.type == "cpu":
            torch.set_num_threads(best_thr)

        t0 = time.perf_counter()
        done_since_save = 0
        for start in range(0, len(missing_indices), best_bs):
            sub_idx = missing_indices[start : start + best_bs]
            embs_b, adv_b = _extract_batch(model, [wav_paths[i] for i in sub_idx], device)
            for j, gi in enumerate(sub_idx):
                cached_map[clip_ids[gi]] = (embs_b[j], adv_b[j])
            done_since_save += len(sub_idx)
            if done_since_save >= 1000 or (start + best_bs) >= len(missing_indices):
                ordered_ids = [cid for cid in clip_ids if cid in cached_map]
                emb_arr = np.stack([cached_map[c][0] for c in ordered_ids], axis=0).astype(np.float16)
                adv_arr = np.stack([cached_map[c][1] for c in ordered_ids], axis=0).astype(np.float32)
                np.savez(
                    cache_path,
                    clip_ids=np.array(ordered_ids),
                    embs=emb_arr,
                    adv=adv_arr,
                )
                elapsed = time.perf_counter() - t0
                rem = (len(missing_indices) - (start + len(sub_idx))) / max((start + len(sub_idx)) / max(elapsed, 1e-4), 1e-4)
                print(f"  Checkpointed {len(ordered_ids)}/{len(clip_ids)} clips ({elapsed:.0f}s elapsed, ETA {rem / 60.0:.1f} min)", flush=True)
                done_since_save = 0

    # Assemble aligned arrays in target_rows order
    assert all(cid in cached_map for cid in clip_ids), "Teacher extraction incomplete!"
    embs_all = np.stack([cached_map[c][0] for c in clip_ids], axis=0).astype(np.float16)
    adv_raw = np.stack([cached_map[c][1] for c in clip_ids], axis=0).astype(np.float32)
    # Map [0, 1] MSP-Dim regression outputs -> [-1, 1]
    adv_scaled = np.clip(2.0 * adv_raw - 1.0, -1.0, 1.0).astype(np.float32)
    embs_norm = _l2_norm_rows(embs_all)
    feats = np.concatenate([embs_norm, adv_raw], axis=1).astype(np.float32)

    corpora = np.array([r["corpus"] for r in target_rows])
    splits = np.array([r["split"] for r in target_rows])
    raw_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in target_rows])
    y_cls = np.array([int(r["state_idx"]) for r in target_rows], dtype=np.int64)
    y_bin = np.array([
        (1.0 if raw_emos[i] == "sad" else (-1.0 if raw_emos[i] == "fearful" else 0.0))
        if corpora[i] == "IITKGP-SEHSC"
        else float(r["binary_distress_target"])
        for i, r in enumerate(target_rows)
    ], dtype=np.float32)

    is_base = np.isin(corpora, ["CREMA-D", "RAVDESS", "IITKGP-SEHSC"])
    base_tr = is_base & (splits == "train")
    base_va = is_base & (splits == "val")
    en_tr = base_tr & (corpora != "IITKGP-SEHSC")
    en_va = base_va & (corpora != "IITKGP-SEHSC")
    hi_va = base_va & (corpora == "IITKGP-SEHSC")

    # 1. Fit 5-class teacher probe strictly on EN base train
    probe_5 = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    probe_5.fit(feats[en_tr], y_cls[en_tr])
    val_p5 = probe_5.predict_proba(feats[en_va])
    val_uar5, val_per5 = unweighted_average_recall(y_cls[en_va], val_p5.argmax(-1), 5)
    print(f"\nTeacher 5-class Probe VAL EN UAR: {val_uar5:.4f} | per_class={ {k: round(v, 3) for k, v in val_per5.items()} }")

    # 2. Fit binary distress teacher probe strictly on clean base train (CREMA-D + RAVDESS + IITKGP)
    bin_tr_m = base_tr & (y_bin >= 0.0)
    probe_bin = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    probe_bin.fit(feats[bin_tr_m], (y_bin[bin_tr_m] >= 0.5).astype(np.int64))

    # Platt-calibrate binary logits strictly on base val
    raw_lo_all = probe_bin.decision_function(feats).astype(np.float64)
    bin_va_m = base_va & (y_bin >= 0.0)
    t_b, b_b, pre_br, post_br = fit_platt_1d(raw_lo_all[bin_va_m], (y_bin[bin_va_m] >= 0.5).astype(np.int64))
    p_bin_cal = 1.0 / (1.0 + np.exp(-np.clip(raw_lo_all / t_b + b_b, -20.0, 20.0)))
    en_va_auc = float(roc_auc_score((y_cls[en_va] == 4).astype(int), p_bin_cal[en_va]))
    en_va_pr = float(average_precision_score((y_cls[en_va] == 4).astype(int), p_bin_cal[en_va]))
    hi_va_v = hi_va & (y_bin >= 0.0)
    hi_va_auc = float(roc_auc_score((y_bin[hi_va_v] >= 0.5).astype(int), p_bin_cal[hi_va_v]))
    hi_va_pr = float(average_precision_score((y_bin[hi_va_v] >= 0.5).astype(int), p_bin_cal[hi_va_v]))
    print(f"Teacher Binary Probe VAL: EN_AUC={en_va_auc:.4f} EN_PR={en_va_pr:.4f} | HI_AUC={hi_va_auc:.4f} HI_PR={hi_va_pr:.4f} | Brier {pre_br:.4f}->{post_br:.4f}")

    # 3. Generate emotion-constrained soft pseudo-targets for ALL rows (indexed by clip_id)
    p5_unconstrained = probe_5.predict_proba(feats).astype(np.float32)
    p5_constrained = np.zeros((len(target_rows), 5), dtype=np.float32)
    p5_mask = np.zeros(len(target_rows), dtype=np.float32)
    pbin_constrained = np.full(len(target_rows), -1.0, dtype=np.float32)

    for i, r in enumerate(target_rows):
        corp = r["corpus"]
        emo = str(r.get("raw_emotion", "")).lower()
        c5, ok5 = _constrain_5cls_probs(p5_unconstrained[i], corp, emo)
        if ok5:
            p5_constrained[i] = c5
            p5_mask[i] = 1.0

        pb_i = float(p_bin_cal[i])
        if corp in ("CREMA-D", "RAVDESS"):
            pbin_constrained[i] = pb_i
        elif emo in ("neutral", "calm", "happy", "joy"):
            pbin_constrained[i] = 0.0
        elif emo in ("angry", "anger", "disgust"):
            pbin_constrained[i] = float(np.clip(pb_i, 0.0, 0.15))
        elif emo in ("sad", "sadness"):
            pbin_constrained[i] = float(np.clip(pb_i, 0.10, 0.98))
        elif emo in ("fear", "fearful"):
            pbin_constrained[i] = float(np.clip(pb_i, 0.05, 0.90))

    np.savez(
        probes_path,
        clip_ids=np.array(clip_ids),
        embs_norm=embs_norm.astype(np.float16),
        adv_scaled=adv_scaled.astype(np.float32),
        p5_constrained=p5_constrained.astype(np.float32),
        p5_mask=p5_mask.astype(np.float32),
        pbin_constrained=pbin_constrained.astype(np.float32),
        val_en_uar=np.float32(val_uar5),
        val_en_auroc=np.float32(en_va_auc),
        val_hi_auroc=np.float32(hi_va_auc),
    )
    print(f"Saved teacher probes & constrained soft targets to {probes_path}")


if __name__ == "__main__":
    main()
