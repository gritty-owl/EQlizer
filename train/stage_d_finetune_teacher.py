"""Stage D Step 2: Offline 8 kHz PSTN Super-Teacher Fine-Tuning & Target Extraction (RTX 3050 6GB).

Fine-tunes the top 4 transformer blocks (`layers[8..11]`) + 2-head Attentive Statistics Pooling
+ task-decoupled heads of `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` under strictly
train-disjoint 8 kHz PSTN degradations (`G.711 u-law`, white/pink noise, 8-36 dB SNR, unnormalized
gain, noise-floor-clamped input normalization) PLUS 25% sliding-window stream chunks from Step 1.

Strictly `val`-selected checkpointing (`split == 'val'`); NEVER inspects `test` or `local_audio/`.
Extracts calibrated soft targets `(emb_512_fp16, av_2, p5_probs, bin_logit)` for ALL `train`
clips and sliding-window stream rows into `data/processed/stage_d_teacher_pstn.npz`, and
deletes temporary `data/processed/stage_d_stream_w8_tmp.npy` to keep disk usage compact.
"""
from __future__ import annotations

import csv
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as sig
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model

from eval.metrics import unweighted_average_recall
from runtime.audio_dsp import (
    SR_8K,
    WIN_SAMPLES_8K,
    apply_telephony_bandpass_8k,
    g711_ulaw_codec,
    sanitize_headroom_8k,
    select_active_2_5s_window,
)
from train.cache_and_train_all import (
    AGE_TO_ID,
    GENDER_TO_ID,
    HI_RAW_EMO_TO_ID,
    _compute_conditional_demo_weights,
    _pink_noise,
)
from train.run_tier0_pipeline import _load_wav_8k
from train.stage_c_extract_teacher import _constrain_5cls_probs
from train.train_fusion import (
    binary_distress_loss,
    ccc_loss,
    equal_opportunity_logit_gap_loss,
    fit_platt_1d,
    logit_adjusted_ce_loss,
    speaker_paired_margin_loss,
    top_hard_neg_pauc_loss,
)

MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

EXT_EMO_TO_ID = {
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "disgust": 3,
    "fearful": 4,
    "sad": 5,
}


class PstnSuperTeacher(nn.Module):
    """Fine-tuned L8..L11 Wav2Vec2-Large-Robust + 2-head Attentive Stats Pooling Super-Teacher."""

    def __init__(self, base_model_id: str = MODEL_ID) -> None:
        super().__init__()
        w2v = Wav2Vec2Model.from_pretrained(base_model_id, local_files_only=True)
        # Freeze CNN feature extractor, projection, positional conv, and encoder layers 0..7 in fp16!
        self.feature_extractor = w2v.feature_extractor
        self.feature_projection = w2v.feature_projection
        self.pos_conv_embed = w2v.encoder.pos_conv_embed
        self.enc_dropout = w2v.encoder.dropout
        self.frozen_layers = nn.ModuleList(list(w2v.encoder.layers)[:8])
        for mod in (self.feature_extractor, self.feature_projection, self.pos_conv_embed, self.frozen_layers):
            mod.requires_grad_(False)
            mod.eval()
            mod.half()

        # Trainable top 4 transformer layers + final stable layer norm (fp32 weights under AMP)
        self.top_layers = nn.ModuleList(list(w2v.encoder.layers)[8:])
        self.enc_layer_norm = w2v.encoder.layer_norm

        d_h = int(w2v.config.hidden_size)  # 1024
        self.attn_pool = nn.Sequential(
            nn.Linear(d_h, 128),
            nn.Tanh(),
            nn.Linear(128, 2),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(2 * d_h * 2),
            nn.Linear(2 * d_h * 2, 512),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.av_head = nn.Linear(512, 2)
        self.cls_head = nn.Linear(512, 5)
        self.bin_head = nn.Linear(512, 1)
        self.hi_aux_head = nn.Linear(512, 6)
        self.ext_aux_head = nn.Linear(512, 6)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen lower prefix permanently eval() so feature_extractor/L0..7 never fluctuate
        for mod in (self.feature_extractor, self.feature_projection, self.pos_conv_embed, self.frozen_layers):
            mod.eval()
        return self

    def forward(self, wav_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(wav_16k.device.type == "cuda"), dtype=torch.float16):
                h = self.feature_extractor(wav_16k.half()).transpose(1, 2)
                h, _ = self.feature_projection(h)
                h = h + self.pos_conv_embed(h)
                h = self.enc_dropout(h)
                for lyr in self.frozen_layers:
                    h = lyr(h)[0]
        h = h.detach().float()
        for lyr in self.top_layers:
            h = lyr(h)[0]
        h = self.enc_layer_norm(h)  # [B, T, 1024]

        w = torch.softmax(self.attn_pool(h), dim=1)  # [B, T, 2]
        mean = torch.einsum("bth,btc->bhc", w, h)  # [B, 2, 1024]
        diff = h.unsqueeze(2) - mean.unsqueeze(1)
        var = (w.unsqueeze(-1) * (diff * diff)).sum(dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        emb = self.proj(torch.cat([mean.reshape(h.size(0), -1), std.reshape(h.size(0), -1)], dim=-1))  # [B, 512]

        av = torch.tanh(self.av_head(emb))
        cls_log = self.cls_head(emb)
        bin_log = self.bin_head(emb)
        hi_log = self.hi_aux_head(emb)
        ext_log = self.ext_aux_head(emb)
        return av, cls_log, bin_log, hi_log, ext_log, F.normalize(emb, p=2, dim=-1)


def _degrade_pstn_batch_to_16k(w8_batch: np.ndarray, is_clean: np.ndarray, rng: np.random.Generator, already_pstn: np.ndarray | None = None) -> np.ndarray:
    """Fast vectorized 8 kHz PSTN degradation -> noise-floor-clamped 16 kHz waveform [B, 40000]."""
    bsz = len(w8_batch)
    out_8k = np.empty((bsz, WIN_SAMPLES_8K), dtype=np.float32)
    for i in range(bsz):
        x = w8_batch[i].astype(np.float32)
        if already_pstn is not None and bool(already_pstn[i]):
            out_8k[i] = x
            continue
        gain = float(10.0 ** (rng.uniform(-4.5, 3.0) / 20.0))
        bp = apply_telephony_bandpass_8k(sanitize_headroom_8k(x * gain))
        cod = g711_ulaw_codec(bp)
        snr_db = float(rng.uniform(28.0, 36.0)) if bool(is_clean[i]) else float(rng.uniform(8.0, 16.0))
        sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
        target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        if rng.random() < 0.50:
            noise = rng.normal(0.0, target_n_rms, size=WIN_SAMPLES_8K).astype(np.float32)
        else:
            noise = apply_telephony_bandpass_8k(_pink_noise(WIN_SAMPLES_8K, rng) * target_n_rms)
        out_8k[i] = np.clip(cod + noise, -1.0, 1.0)

    w16 = sig.resample_poly(out_8k, 2, 1, axis=1).astype(np.float32)
    mu = w16.mean(axis=1, keepdims=True)
    sd = np.maximum(w16.std(axis=1, keepdims=True), 0.008)
    return ((w16 - mu) / sd).astype(np.float32)


def _upsample_16k_safe(w8_batch: np.ndarray) -> np.ndarray:
    w16 = sig.resample_poly(w8_batch.astype(np.float32), 2, 1, axis=1).astype(np.float32)
    mu = w16.mean(axis=1, keepdims=True)
    sd = np.maximum(w16.std(axis=1, keepdims=True), 0.008)
    return ((w16 - mu) / sd).astype(np.float32)


def _load_one_active_w8_i16(wav_path: str) -> np.ndarray:
    x8 = _load_wav_8k(wav_path, apply_peak_norm=False)
    w8, _ = select_active_2_5s_window(x8)
    return np.round(np.clip(w8, -1.0, 1.0) * 32767.0).astype(np.int16)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    ckpt_path = proc / "stage_d_teacher_ft.pt"
    out_npz = proc / "stage_d_teacher_pstn.npz"

    # 1. Collect all train/val unique clips (strictly excluding test & MELD)
    rows_all: list[dict] = []
    seen: set[str] = set()
    with (proc / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in ("train", "val") and r["clip_id"] not in seen:
                seen.add(r["clip_id"])
                rows_all.append(r)
    ext_csv = proc / "manifest_stage_c_ext.csv"
    if ext_csv.exists():
        with ext_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == "train" and r["corpus"] in ("SUBESCO", "URDU") and r["clip_id"] not in seen:
                    seen.add(r["clip_id"])
                    rows_all.append(r)

    tr_clip_rows = [r for r in rows_all if r["split"] == "train"]
    va_clip_rows = [r for r in rows_all if r["split"] == "val"]
    print(f"Teacher Stage D corpus: {len(tr_clip_rows)} train clips, {len(va_clip_rows)} val clips")

    # Pre-load active 2.5s windows into int16 RAM (~550 MB) once
    all_target_rows = tr_clip_rows + va_clip_rows
    print("Pre-loading active 2.5s 8 kHz windows into RAM...")
    t_io = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        w8_clips_i16 = np.stack(list(ex.map(_load_one_active_w8_i16, [r["wav_path"] for r in all_target_rows])), axis=0)
    print(f"Loaded {len(w8_clips_i16)} active windows ({w8_clips_i16.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t_io:.1f}s")

    n_clip_tr = len(tr_clip_rows)
    w8_tr_clips = w8_clips_i16[:n_clip_tr]
    w8_va_clips = w8_clips_i16[n_clip_tr:]

    # Load Step 1 sliding-window stream rows (strictly train-only)
    st_meta = np.load(proc / "stage_d_stream_meta.npz", allow_pickle=False)
    w8_stream_mmap = np.load(proc / "stage_d_stream_w8_tmp.npy", mmap_mode="r")
    n_stream = len(st_meta["y_bin"])
    print(f"Loaded {n_stream} sliding-window train stream chunks for teacher joint adaptation")

    # Prepare aligned training arrays (train clips + stream rows)
    def _meta_arrays(rlist: list[dict]):
        corps = np.array([r["corpus"] for r in rlist])
        emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rlist])
        spks = np.array([r["speaker_id"] for r in rlist])
        gens = np.array([r.get("gender", "") for r in rlist])
        ages = np.array([r.get("age_band", "") for r in rlist])
        yc = np.array([int(r["state_idx"]) for r in rlist], dtype=np.int64)
        yav = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rlist], dtype=np.float32)
        yb = np.array([
            (1.0 if emos[i] == "sad" else (-1.0 if emos[i] == "fearful" else 0.0))
            if corps[i] == "IITKGP-SEHSC"
            else (float(r["binary_distress_target"]) if corps[i] in ("SUBESCO", "URDU") else (1.0 if yc[i] == 4 else 0.0))
            for i, r in enumerate(rlist)
        ], dtype=np.float32)
        return corps, emos, spks, gens, ages, yc, yav, yb

    tr_c, tr_e, tr_s, tr_g, tr_a, tr_yc, tr_yav, tr_yb = _meta_arrays(tr_clip_rows)
    va_c, va_e, va_s, va_g, va_a, va_yc, va_yav, va_yb = _meta_arrays(va_clip_rows)

    st_c = st_meta["corpus"]
    st_e = st_meta["raw_emotion"]
    st_s = st_meta["speaker_id"]
    st_g = st_meta["gender"]
    st_a = st_meta["age_band"]
    st_yc = st_meta["y_cls"].astype(np.int64)
    st_yb = st_meta["y_bin"].astype(np.float32)

    all_c = np.concatenate([tr_c, st_c])
    all_e = np.concatenate([tr_e, st_e])
    all_s = np.concatenate([tr_s, st_s])
    all_g = np.concatenate([tr_g, st_g])
    all_a = np.concatenate([tr_a, st_a])
    all_yc = np.concatenate([tr_yc, st_yc])
    all_yb = np.concatenate([tr_yb, st_yb])
    all_yav = np.concatenate([tr_yav, np.zeros((n_stream, 2), dtype=np.float32)], axis=0)
    is_stream = np.concatenate([np.zeros(n_clip_tr, dtype=bool), np.ones(n_stream, dtype=bool)])

    is_en_clip = (~is_stream) & np.isin(all_c, ["CREMA-D", "RAVDESS"])
    is_hi_clip = (~is_stream) & (all_c == "IITKGP-SEHSC")
    is_ext_clip = (~is_stream) & np.isin(all_c, ["SUBESCO", "URDU"])
    is_hi_neu_anc = (~is_stream) & (all_c == "IITKGP-SEHSC") & (all_e == "neutral")
    is_hi_ang_anc = (~is_stream) & (all_c == "IITKGP-SEHSC") & np.isin(all_e, ["angry", "disgust"])

    uniq_sp = sorted(set(all_s.tolist()))
    spk_map = {s: i for i, s in enumerate(uniq_sp)}
    all_spk_i = np.array([spk_map[s] for s in all_s], dtype=np.int64)
    all_gen_i = np.array([GENDER_TO_ID.get(g, -1) for g in all_g], dtype=np.int64)
    all_age_i = np.array([AGE_TO_ID.get(a, -1) for a in all_a], dtype=np.int64)
    all_y_hi = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in all_e], dtype=np.int64)
    all_y_ext = np.array([EXT_EMO_TO_ID.get(e, 0) for e in all_e], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing PstnSuperTeacher on {device}...")
    torch.manual_seed(42)
    model = PstnSuperTeacher(MODEL_ID).to(device)

    counts = np.bincount(tr_yc[np.isin(tr_c, ["CREMA-D", "RAVDESS"])], minlength=5).astype(np.float32)
    en_priors = np.maximum(counts, 1.0) / float(counts.sum())
    log_priors_t = torch.from_numpy(np.log(en_priors).astype(np.float32)).to(device)

    sw_bin_base = _compute_conditional_demo_weights(all_g, all_a, all_yb, all_c, hi_weight=0.65)
    sw_bin_all = np.where(is_ext_clip, 0.65 * sw_bin_base, np.where(is_stream, 0.85, sw_bin_base)).astype(np.float32)
    cls5_mask = (is_en_clip | ((is_stream) & (all_yc >= 0)) | is_hi_neu_anc | is_hi_ang_anc).astype(np.float32)
    cls5_sw = np.where(is_hi_neu_anc, 2.2, np.where(is_hi_ang_anc, 0.70, 1.0)).astype(np.float32)

    # Precompute deterministic 50/50 clean/noisy 8k PSTN validation waveforms (~1,580 clips)
    rng_va = np.random.default_rng(2026)
    va_clean_flags = np.array([i % 2 == 0 for i in range(len(va_clip_rows))], dtype=bool)
    print("Precomputing deterministic 8 kHz PSTN validation waveforms...")
    va_w16 = _degrade_pstn_batch_to_16k(w8_va_clips.astype(np.float32) / 32767.0, va_clean_flags, rng_va)
    va_en_m = va_c != "IITKGP-SEHSC"
    va_hi_m = va_c == "IITKGP-SEHSC"
    va_hi_neu = va_hi_m & (va_e == "neutral")
    va_hi_ns = va_hi_m & np.isin(va_e, ["neutral", "sad"])
    va_hi_ns_y = (va_e[va_hi_ns] == "sad").astype(np.int64)
    va_bin_v = va_yb >= 0.0
    va_bin_gt = (va_yb[va_bin_v] >= 0.5).astype(np.int64)

    def _eval_val() -> tuple[float, dict]:
        model.eval()
        p5_l, pb_l = [], []
        with torch.no_grad():
            for i in range(0, len(va_w16), 32):
                xb = torch.from_numpy(va_w16[i : i + 32]).to(device)
                _, cl, bl, _, _, _ = model(xb)
                p5_l.append(torch.softmax(cl, dim=-1).cpu().numpy())
                pb_l.append(torch.sigmoid(bl.reshape(-1)).cpu().numpy())
        p5 = np.concatenate(p5_l, axis=0)
        pb = np.concatenate(pb_l, axis=0)
        en_uar, _ = unweighted_average_recall(va_yc[va_en_m], p5[va_en_m].argmax(-1), 5)
        en_pr = float(average_precision_score((va_yc[va_en_m] == 4).astype(int), pb[va_en_m]))
        en_auc = float(roc_auc_score((va_yc[va_en_m] == 4).astype(int), pb[va_en_m]))
        all_auc = float(roc_auc_score(va_bin_gt, pb[va_bin_v]))
        fpr, tpr, _ = roc_curve(va_bin_gt, pb[va_bin_v])
        rec_at_5 = float(tpr[np.where(fpr <= 0.05)[0][-1]])
        hi_ns_auc = float(roc_auc_score(va_hi_ns_y, pb[va_hi_ns]))
        hi_neu_dis = float(np.mean(p5[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        sc = 0.55 * en_pr + 0.50 * rec_at_5 + 0.40 * hi_ns_auc + 0.45 * en_uar - 0.50 * max(hi_neu_dis - 0.03, 0.0)
        return sc, {
            "en_uar": round(en_uar, 4),
            "en_auc": round(en_auc, 4),
            "en_pr": round(en_pr, 4),
            "all_auc": round(all_auc, 4),
            "rec_at_5fpr": round(rec_at_5, 4),
            "hi_ns_auc": round(hi_ns_auc, 4),
            "hi_neu_dis": round(hi_neu_dis, 4),
        }

    # Optimizer with differential LR: lower LR on W2V L8..11, higher LR on heads
    l_params = [p for p in model.top_layers.parameters() if p.requires_grad] + [p for p in model.enc_layer_norm.parameters() if p.requires_grad]
    h_params = (
        list(model.attn_pool.parameters())
        + list(model.proj.parameters())
        + list(model.av_head.parameters())
        + list(model.cls_head.parameters())
        + list(model.bin_head.parameters())
        + list(model.hi_aux_head.parameters())
        + list(model.ext_aux_head.parameters())
    )
    opt = torch.optim.AdamW(
        [{"params": l_params, "lr": 7.5e-5}, {"params": h_params, "lr": 5.0e-4}],
        weight_decay=1.5e-2,
    )
    n_epochs = 6
    bs = 16
    accum_steps = 2
    # Epoch sampling: ALL ~12,600 clips + 3,400 stream samples per epoch = ~16,000 (~1,000 steps)
    steps_per_ep = 16000 // bs
    total_opt_steps = (steps_per_ep // accum_steps) * n_epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_opt_steps, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def _to_dev_tensors(idx_np: np.ndarray):
        return (
            torch.from_numpy(all_yav[idx_np]).to(device),
            torch.from_numpy(all_yc[idx_np]).to(device),
            torch.from_numpy(all_yb[idx_np]).to(device),
            torch.from_numpy(sw_bin_all[idx_np]).to(device),
            torch.from_numpy(cls5_mask[idx_np]).to(device),
            torch.from_numpy(cls5_sw[idx_np]).to(device),
            torch.from_numpy(is_hi_clip[idx_np].astype(np.float32)).to(device),
            torch.from_numpy(is_ext_clip[idx_np].astype(np.float32)).to(device),
            torch.from_numpy(all_y_hi[idx_np]).to(device),
            torch.from_numpy(all_y_ext[idx_np]).to(device),
            torch.from_numpy(all_spk_i[idx_np]).to(device),
            torch.from_numpy(all_gen_i[idx_np]).to(device),
            torch.from_numpy(all_age_i[idx_np]).to(device),
            torch.from_numpy((is_hi_clip[idx_np] & (all_e[idx_np] == "sad")).astype(np.float32)).to(device),
            torch.from_numpy((is_hi_clip[idx_np] & (all_e[idx_np] == "neutral")).astype(np.float32)).to(device),
            torch.from_numpy(is_hi_neu_anc[idx_np]).to(device),
            torch.from_numpy(is_en_clip[idx_np]).to(device),
        )

    sc0, m0 = _eval_val()
    print(f"Epoch 0 (Init before FT): score={sc0:.4f} | {m0}", flush=True)
    best_sc = -999.0
    best_state = None
    rng_tr = np.random.default_rng(777)

    for ep in range(n_epochs):
        model.train()
        clip_perm = rng_tr.permutation(n_clip_tr)
        st_pick = rng_tr.choice(n_stream, size=min(3400, n_stream), replace=False) + n_clip_tr
        ep_idx = np.concatenate([clip_perm, st_pick])
        rng_tr.shuffle(ep_idx)

        t_ep = time.perf_counter()
        opt.zero_grad()
        run_loss = 0.0
        n_b = 0
        for step_i in range(0, len(ep_idx) - bs + 1, bs):
            b_idx = ep_idx[step_i : step_i + bs]
            # Load raw 8k windows cleanly from RAM (clips) or mmap (stream)
            w8_b = np.empty((bs, WIN_SAMPLES_8K), dtype=np.float32)
            m_st = b_idx >= n_clip_tr
            if np.any(~m_st):
                w8_b[~m_st] = w8_tr_clips[b_idx[~m_st]].astype(np.float32) / 32767.0
            if np.any(m_st):
                w8_b[m_st] = np.asarray(w8_stream_mmap[b_idx[m_st] - n_clip_tr], dtype=np.float32) / 32767.0
            clean_fl = rng_tr.random(bs) < 0.50
            x16_np = _degrade_pstn_batch_to_16k(w8_b, clean_fl, rng_tr, already_pstn=m_st)
            xb = torch.from_numpy(x16_np).to(device)

            (
                yav, yc, yb, swb, c5m, c5sw, him, exm, yhi, yex,
                spki, geni, agei, hisad, hineu, hineu_anc, en_m,
            ) = _to_dev_tensors(b_idx)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                av_p, cls_l, bin_l, hi_l, ex_l, _ = model(xb)
                l_av = ccc_loss(av_p[en_m], yav[en_m]) if int(en_m.sum().item()) >= 4 else av_p.sum() * 0.0
                l_cls = logit_adjusted_ce_loss(cls_l, yc.clamp(0, 4), log_priors_t, c5m, tau_la=0.48, sample_weights=c5sw)
                l_neu_margin = (
                    F.relu(cls_l[hineu_anc, 4] - cls_l[hineu_anc, 0] + 1.0).mean()
                    if torch.any(hineu_anc)
                    else cls_l.sum() * 0.0
                )
                l_hi = (F.cross_entropy(hi_l, yhi, reduction="none", label_smoothing=0.04) * him).sum() / him.sum().clamp(min=1.0)
                l_ex = (F.cross_entropy(ex_l, yex, reduction="none", label_smoothing=0.04) * exm).sum() / exm.sum().clamp(min=1.0)
                l_bin = binary_distress_loss(bin_l, yb, sample_weights=swb, pos_weight=2.0)
                l_pauc = top_hard_neg_pauc_loss(bin_l, yb, top_frac=0.14, margin=1.25, sample_weights=swb)
                l_eo = equal_opportunity_logit_gap_loss(bin_l, yb, geni) + equal_opportunity_logit_gap_loss(bin_l, yb, agei)
                l_rk = speaker_paired_margin_loss(bin_l, spki, hisad, hineu, margin=0.85)
                loss = (
                    0.85 * l_av
                    + 1.15 * l_cls
                    + 0.45 * l_neu_margin
                    + 0.35 * l_hi
                    + 0.30 * l_ex
                    + 1.30 * l_bin
                    + 0.70 * l_pauc
                    + 0.30 * l_eo
                    + 0.30 * l_rk
                ) / float(accum_steps)

            scaler.scale(loss).backward()
            run_loss += float(loss.item()) * float(accum_steps)
            n_b += 1
            if n_b % accum_steps == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(l_params + h_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        sc_ep, m_ep = _eval_val()
        if sc_ep > best_sc:
            best_sc = sc_ep
            # Save only trainable weights in fp16 to save disk
            train_keys = {k: v.detach().cpu().half() for k, v in model.state_dict().items() if not k.startswith(("feature_extractor.", "feature_projection.", "pos_conv_embed.", "frozen_layers."))}
            best_state = train_keys
            torch.save(train_keys, ckpt_path)
        print(f"  Epoch {ep + 1}/{n_epochs} loss={run_loss / max(n_b, 1):.4f} val_score={sc_ep:.4f} (best={best_sc:.4f}) {m_ep} [{time.perf_counter() - t_ep:.1f}s]", flush=True)

    # Restore best checkpoint & run clean+noisy GPU target extraction pass
    assert best_state is not None
    cur_sd = model.state_dict()
    for k, v in best_state.items():
        cur_sd[k] = v.to(device).float()
    model.load_state_dict(cur_sd)
    model.eval()

    # Fit val-only Platt scaling on teacher's bin_head logits
    va_logits = []
    with torch.inference_mode():
        for i in range(0, len(va_w16), 32):
            _, _, bl, _, _, _ = model(torch.from_numpy(va_w16[i : i + 32]).to(device))
            va_logits.append(bl.reshape(-1).cpu().numpy())
    va_bin_lo = np.concatenate(va_logits, axis=0)
    t_b, b_b, pre_br, post_br = fit_platt_1d(va_bin_lo[va_bin_v], va_bin_gt)
    print(f"Teacher VAL Platt: T={t_b:.4f}, b={b_b:.4f}, Brier {pre_br:.4f} -> {post_br:.4f}")

    # Extract soft targets for:
    # (1) All `tr_clip_rows` averaged over 1 clean-8k + 1 noisy-8k PSTN view
    # (2) All `n_stream` sliding-window stream rows
    clip_ids_tr = [r["clip_id"] for r in tr_clip_rows]
    clip_emb = np.zeros((n_clip_tr, 512), dtype=np.float16)
    clip_av = np.zeros((n_clip_tr, 2), dtype=np.float32)
    clip_p5_raw = np.zeros((n_clip_tr, 5), dtype=np.float32)
    clip_blog_raw = np.zeros(n_clip_tr, dtype=np.float32)

    rng_ex = np.random.default_rng(4242)
    print(f"Extracting soft targets for {n_clip_tr} train clips (clean+noisy PSTN avg)...")
    t_ext = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
        for start in range(0, n_clip_tr, 24):
            end = min(start + 24, n_clip_tr)
            w8_sub = w8_tr_clips[start:end].astype(np.float32) / 32767.0
            x16_c = _degrade_pstn_batch_to_16k(w8_sub, np.ones(end - start, dtype=bool), rng_ex)
            x16_n = _degrade_pstn_batch_to_16k(w8_sub, np.zeros(end - start, dtype=bool), rng_ex)
            av_c, cl_c, bl_c, _, _, emb_c = model(torch.from_numpy(x16_c).to(device))
            av_n, cl_n, bl_n, _, _, emb_n = model(torch.from_numpy(x16_n).to(device))
            emb_avg = F.normalize(0.5 * (emb_c + emb_n), p=2, dim=-1)
            p5_avg = 0.5 * (torch.softmax(cl_c, dim=-1) + torch.softmax(cl_n, dim=-1))
            clip_emb[start:end] = emb_avg.cpu().numpy().astype(np.float16)
            clip_av[start:end] = (0.5 * (av_c + av_n)).cpu().numpy()
            clip_p5_raw[start:end] = p5_avg.cpu().numpy()
            clip_blog_raw[start:end] = (0.5 * (bl_c + bl_n)).reshape(-1).cpu().numpy()

    # Emotion-constrain clip soft targets cleanly
    clip_p5 = np.zeros_like(clip_p5_raw)
    clip_p5_mask = np.zeros(n_clip_tr, dtype=np.float32)
    clip_pbin_cal = 1.0 / (1.0 + np.exp(-np.clip(clip_blog_raw / t_b + b_b, -20.0, 20.0)))
    clip_pbin = np.full(n_clip_tr, -1.0, dtype=np.float32)
    for i, r in enumerate(tr_clip_rows):
        corp = r["corpus"]
        emo = str(r.get("raw_emotion", "")).lower()
        c5, ok5 = _constrain_5cls_probs(clip_p5_raw[i], corp, emo)
        if ok5:
            clip_p5[i] = c5
            clip_p5_mask[i] = 1.0
        pb = float(clip_pbin_cal[i])
        if corp in ("CREMA-D", "RAVDESS"):
            clip_pbin[i] = pb
        elif emo in ("neutral", "calm", "happy", "joy"):
            clip_pbin[i] = 0.0
        elif emo in ("angry", "anger", "disgust"):
            clip_pbin[i] = float(np.clip(pb, 0.0, 0.15))
        elif emo in ("sad", "sadness"):
            clip_pbin[i] = float(np.clip(pb, 0.10, 0.98))
        elif emo in ("fear", "fearful"):
            clip_pbin[i] = float(np.clip(pb, 0.05, 0.90))

    print(f"Extracting soft targets for {n_stream} sliding-window stream chunks...")
    st_emb = np.zeros((n_stream, 512), dtype=np.float16)
    st_av = np.zeros((n_stream, 2), dtype=np.float32)
    st_p5 = np.zeros((n_stream, 5), dtype=np.float32)
    st_blog = np.zeros(n_stream, dtype=np.float32)
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
        for start in range(0, n_stream, 24):
            end = min(start + 24, n_stream)
            w8_sub = np.asarray(w8_stream_mmap[start:end], dtype=np.float32) / 32767.0
            x16_s = _upsample_16k_safe(w8_sub)
            av_s, cl_s, bl_s, _, _, emb_s = model(torch.from_numpy(x16_s).to(device))
            st_emb[start:end] = emb_s.cpu().numpy().astype(np.float16)
            st_av[start:end] = av_s.cpu().numpy()
            st_p5[start:end] = torch.softmax(cl_s, dim=-1).cpu().numpy()
            st_blog[start:end] = bl_s.reshape(-1).cpu().numpy()

    st_pbin_raw = 1.0 / (1.0 + np.exp(-np.clip(st_blog / t_b + b_b, -20.0, 20.0)))
    # Enforce hard ground-truth ceiling on non-distress transitions (kills EWMA false handoffs!)
    st_pbin = np.where(st_meta["is_hard_nd"] > 0.5, 0.0, np.where(st_yb == 0.0, 0.0, st_pbin_raw)).astype(np.float32)
    clip_blog_cal = ((clip_blog_raw / t_b) + b_b).astype(np.float32)
    clip_blog_cal = np.where(clip_pbin == 0.0, np.minimum(clip_blog_cal, -2.0), clip_blog_cal).astype(np.float32)
    st_blog_cal = ((st_blog / t_b) + b_b).astype(np.float32)
    st_blog_cal = np.where((st_meta["is_hard_nd"] > 0.5) | (st_yb == 0.0), np.minimum(st_blog_cal, -1.8), st_blog_cal).astype(np.float32)

    np.savez(
        out_npz,
        clip_ids=np.array(clip_ids_tr),
        clip_emb=clip_emb,
        clip_av=clip_av,
        clip_p5=clip_p5,
        clip_p5_mask=clip_p5_mask,
        clip_pbin=clip_pbin,
        clip_blog_cal=clip_blog_cal,
        stream_emb=st_emb,
        stream_av=st_av,
        stream_p5=st_p5,
        stream_pbin=st_pbin,
        stream_blog_cal=st_blog_cal,
        platt_t=np.float32(t_b),
        platt_b=np.float32(b_b),
        val_best_score=np.float32(best_sc),
    )
    print(f"Saved Stage D PSTN Super-Teacher targets -> {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t_ext:.1f}s")

    # Immediately remove temp w8 stream file to reclaim ~320 MB disk space
    del w8_stream_mmap
    tmp_w8 = proc / "stage_d_stream_w8_tmp.npy"
    if tmp_w8.exists():
        tmp_w8.unlink()
        print(f"Deleted temporary {tmp_w8.name} (disk reclaimed).")


if __name__ == "__main__":
    main()
