"""Stage D v7.0: Full 12-Layer (`L0..L11`) PSTN SSL + SUPERB Layer-Sum + Meta EARS Freeform Training.

Key v7.0 upgrades over `train_stage_d_ssl6l.py`:
1. Full 12-layer (`L0..L11`) `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` with L0..L7
   frozen in training fp16, L8..L11 fine-tuned, and SUPERB learnable softmax layer-sum pooling
   across L4..L11 (~135 ms p50 / ~149 ms p95 SSL-only CPU latency; < 215 ms E2E p95).
2. Train-only `CREMA-D` `VoiceLevel` boundary de-weighting (`sad in [40,50)`, `fear in [50,60)`)
   excluded from `top_hard_neg_pauc_loss` so borderline negatives stop crushing `CREMA-D` recall.
3. Speaker-disjoint `Meta EARS` freeform monologues (`p001..p079` train / `p080..p087` val; strictly
   0 overlap with held-out `p088..p107` in `call_sim_v2`) with energy-gated active 2.0 s sampling
   plus hard `emo_anger_freeform` and `freeform_speech` negatives.
4. Upgraded train-disjoint PSTN augmentations: VTLN pitch warp (`+/-1.5 st`), 55% noisy (`6-16 dB`,
   white + syllabic-modulated pink), 65% G.711 u-law / 20% 4-bit u-law / 15% harsh 350-2900 Hz
   + 3-bit + 2% PLC packet loss, and Feature SpecAugment (train-only).
5. Top-2 SWA checkpoint comparison strictly on `val` (base `val` + `EARS val`) -> pure FP32 ONNX
   (`models/ssl_pstn_12l_fp32.onnx`) verified at `< 1e-4` PyTorch <-> ONNX parity.
"""
from __future__ import annotations

import copy
import csv
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf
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
)
from train.cache_and_train_all import (
    AGE_TO_ID,
    GENDER_TO_ID,
    HI_RAW_EMO_TO_ID,
    _compute_conditional_demo_weights,
    _pink_noise,
)
from train.stage_d_finetune_teacher import EXT_EMO_TO_ID, MODEL_ID, _load_one_active_w8_i16
from train.train_fusion import (
    HindiEmotionAuxHead,
    MaskedSentenceAdversary,
    binary_distress_loss,
    calibrate_multitask_heads,
    ccc_loss,
    cosine_distill_loss,
    equal_opportunity_logit_gap_loss,
    ganin_lambda,
    kl_distill_5cls_loss,
    logit_adjusted_ce_loss,
    speaker_paired_margin_loss,
    top_hard_neg_pauc_loss,
)

WIN_2S_8K = 2 * SR_8K       # 16,000 samples (2.0 s @ 8 kHz)
WIN_2S_16K = 2 * 16_000     # 32,000 samples (2.0 s @ 16 kHz)
EARS_DISTRESS_STYLES = {
    "emo_distress_freeform",
    "emo_fear_freeform",
    "emo_pain_freeform",
    "emo_sadness_freeform",
}


class PstnSsl12LNet(nn.Module):
    """Full 12-Layer (`L0..L11`) Wav2Vec2-Large-Robust specialist with SUPERB L4..L11 layer-sum."""

    def __init__(self, base_model_id: str = MODEL_ID) -> None:
        super().__init__()
        w2v = Wav2Vec2Model.from_pretrained(base_model_id, local_files_only=True)
        # Keep CNN + positional conv + L0..L7 frozen in fp16 during training to fit 6 GB VRAM comfortably
        self.feature_extractor = w2v.feature_extractor
        self.feature_projection = w2v.feature_projection
        self.pos_conv_embed = w2v.encoder.pos_conv_embed
        self.enc_dropout = w2v.encoder.dropout
        self.frozen_layers = nn.ModuleList(list(w2v.encoder.layers)[:8])
        self._fp16_prefix = True
        for mod in (self.feature_extractor, self.feature_projection, self.pos_conv_embed, self.frozen_layers):
            mod.requires_grad_(False)
            mod.eval()
            mod.half()

        # Fine-tune top 4 semantic affect layers L8..L11
        self.top_layers = nn.ModuleList(list(w2v.encoder.layers)[8:12])
        self.enc_layer_norm = w2v.encoder.layer_norm

        # SUPERB learnable softmax layer-sum across L4..L11 (8 layers)
        self.layer_logits = nn.Parameter(torch.linspace(-0.5, 1.0, 8))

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
        self.energy_gate = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 512),
        )
        self.av_head = nn.Linear(512, 2)
        self.cls_head = nn.Linear(512, 5)
        self.distress_head = nn.Linear(512, 1)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("distress_bias", torch.tensor(0.0, dtype=torch.float32))

    def train(self, mode: bool = True):
        super().train(mode)
        for mod in (self.feature_extractor, self.feature_projection, self.pos_conv_embed, self.frozen_layers):
            mod.eval()
        return self

    def prepare_for_fp32_export(self) -> PstnSsl12LNet:
        """Convert frozen prefix back to pure FP32 and disable fp16/no_grad branch before ONNX export."""
        self._fp16_prefix = False
        self.float().eval().cpu()
        return self

    def forward_with_bottleneck(self, wav_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w32 = wav_16k.float()
        mu = w32.mean(dim=1, keepdim=True)
        var = ((w32 - mu) ** 2).mean(dim=1, keepdim=True)
        sd = torch.clamp(torch.sqrt(var + 1e-12), min=0.008)
        log_rms = torch.log(sd)
        peak = torch.clamp(w32.abs().max(dim=1, keepdim=True)[0], min=0.008)
        crest = torch.log(peak / sd)
        e_feat = torch.cat([log_rms, crest], dim=-1)
        x = (w32 - mu) / sd

        hs: list[torch.Tensor] = []
        if self._fp16_prefix:
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=(x.device.type == "cuda"), dtype=torch.float16):
                    h = self.feature_extractor(x.half()).transpose(1, 2)
                    h, _ = self.feature_projection(h)
                    h = h + self.pos_conv_embed(h)
                    h = self.enc_dropout(h)
                    for idx_l, lyr in enumerate(self.frozen_layers):
                        h = lyr(h)[0]
                        if idx_l >= 4:
                            hs.append(h.detach().float())
            h = h.detach().float()
        else:
            h = self.feature_extractor(x).transpose(1, 2)
            h, _ = self.feature_projection(h)
            h = h + self.pos_conv_embed(h)
            h = self.enc_dropout(h)
            for idx_l, lyr in enumerate(self.frozen_layers):
                h = lyr(h)[0]
                if idx_l >= 4:
                    hs.append(h)

        for lyr in self.top_layers:
            h = lyr(h)[0]
            hs.append(h.float())

        w_l = torch.softmax(self.layer_logits, dim=0)
        h_mix = hs[0] * w_l[0]
        for idx_k in range(1, 8):
            h_mix = h_mix + hs[idx_k] * w_l[idx_k]
        h_mix = self.enc_layer_norm(h_mix)

        # Train-only feature SpecAugment (cleanly omitted in eval()/ONNX export)
        if self.training:
            bsz, t_len, d_dim = h_mix.shape
            if t_len > 12:
                for b_i in range(bsz):
                    if float(torch.rand((), device=h_mix.device).item()) < 0.55:
                        for _ in range(2):
                            w_t = int(torch.randint(4, 11, (1,)).item())
                            t0 = int(torch.randint(0, max(t_len - w_t, 1), (1,)).item())
                            h_mix[b_i, t0 : t0 + w_t, :] = 0.0
            drop_m = (torch.rand((bsz, 1, d_dim), device=h_mix.device) >= 0.08).to(h_mix.dtype) / 0.92
            h_mix = h_mix * drop_m

        w = torch.softmax(self.attn_pool(h_mix), dim=1)
        mean = torch.einsum("bth,btc->bhc", w, h_mix)
        diff = h_mix.unsqueeze(2) - mean.unsqueeze(1)
        var_p = (w.unsqueeze(-1) * (diff * diff)).sum(dim=1)
        std = torch.sqrt(torch.clamp(var_p, min=1e-6))
        z = self.proj(torch.cat([mean.reshape(h_mix.size(0), -1), std.reshape(h_mix.size(0), -1)], dim=-1))
        z = z + 0.15 * self.energy_gate(e_feat)

        av = torch.tanh(self.av_head(z))
        cls_log = self.cls_head(z)
        bin_log = self.distress_head(z)
        return av, cls_log, bin_log, z

    def forward(self, wav_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        av, cls_log, bin_log, _ = self.forward_with_bottleneck(wav_16k)
        probs = torch.softmax(cls_log / self.temperature.clamp(min=0.1), dim=-1)
        p_dis = torch.sigmoid(bin_log / self.distress_temp.clamp(min=0.1) + self.distress_bias)
        return av, probs, p_dis


def _kbit_ulaw_codec(pcm_8k: np.ndarray, bits: int = 4, mu: float = 255.0) -> np.ndarray:
    levels = (1 << bits) - 1
    half = 0.5 * levels
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((comp + 1.0) * half) / half - 1.0
    mag = np.expm1(np.abs(q) * np.log1p(mu)) / mu
    return (np.sign(q) * mag).astype(np.float32)


def _harsh_narrowband_8k(x: np.ndarray) -> np.ndarray:
    sos = sig.butter(4, [350.0, 2900.0], btype="bandpass", fs=SR_8K, output="sos")
    return sig.sosfilt(sos, np.asarray(x, dtype=np.float32)).astype(np.float32)


def _vtln_warp_2s(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_s = len(x)
    rate = float(rng.uniform(0.91, 1.09))
    n_new = max(int(round(n_s * rate)), 16)
    y = sig.resample(x, n_new).astype(np.float32)
    if len(y) >= n_s:
        st = (len(y) - n_s) // 2
        return y[st : st + n_s]
    pad_l = (n_s - len(y)) // 2
    return np.pad(y, (pad_l, n_s - len(y) - pad_l)).astype(np.float32)


def _degrade_pstn_8k_to_2s_16k(
    w8_2s_batch: np.ndarray,
    is_clean: np.ndarray,
    rng: np.random.Generator,
    use_train_codecs: bool = True,
) -> np.ndarray:
    """Apply 8 kHz PSTN degradation (with VTLN, harsh 3-bit + PLC in train) -> 16 kHz [B, 32000]."""
    bsz, n_s = w8_2s_batch.shape
    out_8k = np.empty((bsz, n_s), dtype=np.float32)
    for i in range(bsz):
        x = w8_2s_batch[i].astype(np.float32)
        if use_train_codecs and rng.random() < 0.30:
            x = _vtln_warp_2s(x, rng)
        gain = float(10.0 ** (rng.uniform(-5.0, 3.5) / 20.0)) if use_train_codecs else 1.0
        x_h = sanitize_headroom_8k(x * gain)
        if use_train_codecs:
            r_c = rng.random()
            if r_c < 0.65:
                cod = g711_ulaw_codec(apply_telephony_bandpass_8k(x_h))
            elif r_c < 0.85:
                cod = _kbit_ulaw_codec(apply_telephony_bandpass_8k(x_h), bits=4)
            else:
                cod = _kbit_ulaw_codec(_harsh_narrowband_8k(x_h), bits=3)
                # 2% random 20 ms zero-fill packet loss bursts (strictly train-only PLC hardening)
                burst = int(0.02 * SR_8K)
                for _ in range(2):
                    if rng.random() < 0.50:
                        p0 = int(rng.integers(0, max(n_s - burst, 1)))
                        cod[p0 : p0 + burst] = 0.0
        else:
            cod = g711_ulaw_codec(apply_telephony_bandpass_8k(x_h))

        snr_hi = 36.0
        snr_lo = 26.0 if use_train_codecs else 28.0
        noisy_lo = 6.0 if use_train_codecs else 8.0
        snr_db = float(rng.uniform(snr_lo, snr_hi)) if bool(is_clean[i]) else float(rng.uniform(noisy_lo, 16.0))
        sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
        target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        if (not use_train_codecs) or rng.random() < 0.50:
            noise = rng.normal(0.0, target_n_rms, size=n_s).astype(np.float32)
        else:
            pn = apply_telephony_bandpass_8k(_pink_noise(n_s, rng))
            t_arr = np.linspace(0.0, n_s / float(SR_8K), n_s, dtype=np.float32)
            mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(2.5, 5.5)) * t_arr)
            pn_m = pn * mod
            pn_rms = float(np.sqrt(np.mean(pn_m * pn_m) + 1e-12))
            noise = (pn_m * (target_n_rms / pn_rms)).astype(np.float32)
        out_8k[i] = np.clip(cod + noise, -1.0, 1.0)
    return sig.resample_poly(out_8k, 2, 1, axis=1).astype(np.float32)


def _crossfade_pair_2s(a: np.ndarray, b: np.ndarray, take_tail_frac: float) -> np.ndarray:
    """Crossfade two 2.5 s 8 kHz segments with 150 ms overlap and slice a 2.0 s (16,000) window."""
    fade_n = int(SR_8K * 0.150)
    t = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
    w_out = 0.5 * (1.0 + np.cos(t))
    w_in = 1.0 - w_out
    joined = np.empty(len(a) + len(b) - fade_n, dtype=np.float32)
    n_pre = len(a) - fade_n
    joined[:n_pre] = a[:n_pre]
    joined[n_pre:len(a)] = a[n_pre:] * w_out + b[:fade_n] * w_in
    joined[len(a):] = b[fade_n:]
    max_start = max(len(joined) - WIN_2S_8K, 0)
    st = int(round(max_start * np.clip(take_tail_frac, 0.0, 1.0)))
    return joined[st : st + WIN_2S_8K]


def _load_wav_i16(path: str) -> tuple[np.ndarray, float]:
    x, _ = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = np.clip(x, -1.0, 1.0)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    return np.round(x * 32767.0).astype(np.int16), rms


def _sample_active_slice(arr_i16: np.ndarray, file_rms: float, win_len: int, rng: np.random.Generator) -> np.ndarray:
    n = len(arr_i16)
    if n <= win_len:
        x = arr_i16.astype(np.float32) / 32767.0
        return np.pad(x, (0, win_len - n)).astype(np.float32)
    thr = 0.45 * file_rms
    best_x = None
    best_r = -1.0
    for _ in range(6):
        st = int(rng.integers(0, n - win_len + 1))
        seg = arr_i16[st : st + win_len].astype(np.float32) / 32767.0
        r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if r > best_r:
            best_r = r
            best_x = seg
        if r >= thr:
            return seg
    return best_x if best_x is not None else np.zeros(win_len, dtype=np.float32)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load base + Stage-C train/val clips (strictly excluding test & MELD)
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

    # Load speaker-disjoint Meta EARS train/val manifest (`p001..p079` train, `p080..p087` val)
    ears_tr_man = proc / "manifest_ears_train.csv"
    ears_eval_man = proc / "manifest_ears_eval.csv"
    with ears_eval_man.open("r", encoding="utf-8") as f:
        ears_held_spks = {r["speaker_id"] for r in csv.DictReader(f)}
    with (proc / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        hold_spks = {r["speaker_id"] for r in csv.DictReader(f) if r["split"] in ("val", "test")}

    with ears_tr_man.open("r", encoding="utf-8") as f:
        ears_rows = list(csv.DictReader(f))
    ears_tr_rows = [r for r in ears_rows if r["split"] == "train"]
    ears_va_rows = [r for r in ears_rows if r["split"] == "val"]
    assert not ({r["speaker_id"] for r in ears_rows} & ears_held_spks), "EARS train/val overlaps held-out p088..p107!"
    assert not ({r["speaker_id"] for r in tr_clip_rows} & hold_spks), "Base train overlaps val/test!"
    print(
        f"SSL-12L Train Mix: {len(tr_clip_rows)} base/ext + {len(ears_tr_rows)} EARS train clips | "
        f"{len(va_clip_rows)} base + {len(ears_va_rows)} EARS val clips (0 overlap with test/eval)"
    )

    all_base_rows = tr_clip_rows + va_clip_rows
    print("Pre-loading base 2.5s windows & EARS train/val WAVs into RAM...")
    t_io = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        w8_clips_i16 = np.stack(list(ex.map(_load_one_active_w8_i16, [r["wav_path"] for r in all_base_rows])), axis=0)
        ears_tr_audio = list(ex.map(_load_wav_i16, [r["wav_path"] for r in ears_tr_rows]))
        ears_va_audio = list(ex.map(_load_wav_i16, [r["wav_path"] for r in ears_va_rows]))
    print(f"Loaded base ({w8_clips_i16.nbytes / 1e6:.1f} MB) + EARS ({len(ears_tr_audio)+len(ears_va_audio)} files) in {time.perf_counter() - t_io:.1f}s")

    n_clip_tr = len(tr_clip_rows)
    w8_tr_clips = w8_clips_i16[:n_clip_tr]
    w8_va_clips = w8_clips_i16[n_clip_tr:]

    def _meta(rlist: list[dict]):
        corps = np.array([r["corpus"] for r in rlist])
        emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rlist])
        spks = np.array([r["speaker_id"] for r in rlist])
        gens = np.array([r.get("gender", "") for r in rlist])
        ages = np.array([r.get("age_band", "") for r in rlist])
        ints = np.array([float(r.get("intensity_0_100", 50.0) or 50.0) for r in rlist], dtype=np.float32)
        yc = np.array([int(r["state_idx"]) for r in rlist], dtype=np.int64)
        yav = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rlist], dtype=np.float32)
        ysent = np.array([int(r["sentence_id"]) for r in rlist], dtype=np.int64)
        yfix = np.array([int(r["is_fixed_sentence"]) for r in rlist], dtype=np.int64)
        yb = np.array([
            (1.0 if emos[i] == "sad" else (-1.0 if emos[i] == "fearful" else 0.0))
            if corps[i] == "IITKGP-SEHSC"
            else (float(r["binary_distress_target"]) if corps[i] in ("SUBESCO", "URDU") else (1.0 if yc[i] == 4 else 0.0))
            for i, r in enumerate(rlist)
        ], dtype=np.float32)
        return corps, emos, spks, gens, ages, ints, yc, yav, ysent, yfix, yb

    tr_c, tr_e, tr_s, tr_g, tr_a, tr_int, tr_yc, tr_yav, tr_ysent, tr_yfix, tr_yb = _meta(tr_clip_rows)
    va_c, va_e, _, _, _, _, va_yc, _, _, _, va_yb = _meta(va_clip_rows)

    # CREMA-D VoiceLevel boundary de-weighting (train-only): mark borderline [40,50) sad and [50,60) fear with yb=0.28
    crema_border = (
        (tr_c == "CREMA-D")
        & (
            ((tr_e == "sad") & (tr_int >= 40.0) & (tr_int < 50.0))
            | ((tr_e == "fearful") & (tr_int >= 50.0) & (tr_int < 60.0))
        )
    )
    tr_yb_eff = tr_yb.copy()
    tr_yb_eff[crema_border] = 0.28
    print(f"CREMA-D train borderline sad/fear de-weighted (yb=0.28, excluded from pAUC): {int(crema_border.sum())} clips")

    # Load 12L Super-Teacher soft targets aligned by clip_id
    tp = np.load(proc / "stage_d_teacher_pstn.npz", allow_pickle=False)
    t_map = {str(c): i for i, c in enumerate(tp["clip_ids"].tolist())}
    t_has = np.zeros(n_clip_tr, dtype=bool)
    t_emb = np.zeros((n_clip_tr, 512), dtype=np.float32)
    t_p5 = np.zeros((n_clip_tr, 5), dtype=np.float32)
    t_p5m = np.zeros(n_clip_tr, dtype=np.float32)
    t_pb = np.full(n_clip_tr, -1.0, dtype=np.float32)
    t_blog = np.zeros(n_clip_tr, dtype=np.float32)
    for i, r in enumerate(tr_clip_rows):
        p = t_map.get(r["clip_id"])
        if p is not None:
            t_has[i] = True
            t_emb[i] = tp["clip_emb"][p].astype(np.float32)
            t_p5[i] = tp["clip_p5"][p].astype(np.float32)
            t_p5m[i] = float(tp["clip_p5_mask"][p])
            t_pb[i] = float(tp["clip_pbin"][p])
            t_blog[i] = float(tp["clip_blog_cal"][p])
    del tp

    # Speaker index pools for on-the-fly crossfaded 2.0 s transitions (base + EARS train speakers)
    # Format: ("base", idx) or ("ears", idx)
    spk_pools: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(
        lambda: {"d": [], "nd": [], "calm": [], "hard_nd": []}
    )
    for i, r in enumerate(tr_clip_rows):
        if r["corpus"] not in ("CREMA-D", "RAVDESS", "IITKGP-SEHSC", "SUBESCO"):
            continue
        sp = r["speaker_id"]
        ref = ("base", i)
        if tr_yb_eff[i] >= 0.5:
            spk_pools[sp]["d"].append(ref)
        elif tr_yb_eff[i] == 0.0:
            spk_pools[sp]["nd"].append(ref)
            if r["corpus"] != "IITKGP-SEHSC":
                if tr_yc[i] == 0:
                    spk_pools[sp]["calm"].append(ref)
                elif tr_yc[i] == 2 or (tr_yc[i] in (1, 3) and not crema_border[i]):
                    spk_pools[sp]["hard_nd"].append(ref)

    for i, r in enumerate(ears_tr_rows):
        sp = r["speaker_id"]
        st = r["style"]
        ref = ("ears", i)
        if st in EARS_DISTRESS_STYLES:
            spk_pools[sp]["d"].append(ref)
        else:
            spk_pools[sp]["nd"].append(ref)
            if st == "emo_anger_freeform":
                spk_pools[sp]["hard_nd"].append(ref)
            else:
                spk_pools[sp]["calm"].append(ref)

    stream_spks = sorted(s for s, d in spk_pools.items() if d["d"] and d["nd"])
    print(f"On-the-fly 2.0 s crossfaded stream pools: {len(stream_spks)} speakers (base + EARS)")

    # Prepare EARS per-style balanced sampling index pools
    ears_pos_idx = [i for i, r in enumerate(ears_tr_rows) if r["style"] in EARS_DISTRESS_STYLES]
    ears_ang_idx = [i for i, r in enumerate(ears_tr_rows) if r["style"] == "emo_anger_freeform"]
    ears_clm_idx = [i for i, r in enumerate(ears_tr_rows) if r["style"] in ("emo_neutral_freeform", "freeform_speech")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = PstnSsl12LNet(MODEL_ID).to(device)
    hi_aux = HindiEmotionAuxHead(bottleneck_dim=512, n_classes=6).to(device)
    ext_aux = HindiEmotionAuxHead(bottleneck_dim=512, n_classes=6).to(device)
    adv_en = MaskedSentenceAdversary(bottleneck_dim=512, n_sentences=12).to(device)
    adv_hi = MaskedSentenceAdversary(bottleneck_dim=512, n_sentences=15).to(device)

    is_en_clip = np.isin(tr_c, ["CREMA-D", "RAVDESS"])
    is_hi_clip = tr_c == "IITKGP-SEHSC"
    is_ext_clip = np.isin(tr_c, ["SUBESCO", "URDU"])
    is_sa_neu_anc = (is_hi_clip | is_ext_clip) & np.isin(tr_e, ["neutral", "happy", "calm"])
    is_sa_ang_anc = (is_hi_clip | is_ext_clip) & np.isin(tr_e, ["angry", "disgust"])
    tr_yc_eff = tr_yc.copy()
    tr_yc_eff[is_sa_neu_anc] = 0
    tr_yc_eff[is_sa_ang_anc] = 2

    counts = np.bincount(tr_yc[is_en_clip], minlength=5).astype(np.float32)
    log_priors_t = torch.from_numpy(np.log(np.maximum(counts, 1.0) / float(counts.sum())).astype(np.float32)).to(device)

    sw_bin = _compute_conditional_demo_weights(tr_g, tr_a, tr_yb, tr_c, hi_weight=0.65)
    sw_bin = np.where(is_ext_clip, 0.65 * sw_bin, sw_bin)
    # Downweight borderline CREMA-D; keep 1.50x hard-negative strictly on crisp non-distress (angry/neutral anchors)
    sw_bin = np.where(crema_border, 0.35 * sw_bin, sw_bin)
    sw_bin = np.where(is_en_clip & (tr_yc == 2) & (tr_yb_eff == 0.0), 1.50 * sw_bin, sw_bin)
    sw_bin = np.where((tr_c == "CREMA-D") & (tr_yb_eff >= 0.5), 1.45 * sw_bin, sw_bin).astype(np.float32)
    cls5_mask = (is_en_clip | is_sa_neu_anc | is_sa_ang_anc).astype(np.float32)
    cls5_sw = np.where(
        is_hi_clip & (tr_e == "neutral"),
        2.40,
        np.where(is_sa_neu_anc, 1.40, np.where(is_sa_ang_anc, 0.70, 1.0)),
    ).astype(np.float32)

    all_sp_names = sorted(set(tr_s.tolist()) | {r["speaker_id"] for r in ears_tr_rows})
    spk_map = {s: i for i, s in enumerate(all_sp_names)}
    tr_spk_i = np.array([spk_map[s] for s in tr_s], dtype=np.int64)
    ears_spk_i = np.array([spk_map[r["speaker_id"]] for r in ears_tr_rows], dtype=np.int64)
    tr_gen_i = np.array([GENDER_TO_ID.get(g, -1) for g in tr_g], dtype=np.int64)
    tr_age_i = np.array([AGE_TO_ID.get(a, -1) for a in tr_a], dtype=np.int64)
    tr_y_hi = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in tr_e], dtype=np.int64)
    tr_y_ext = np.array([EXT_EMO_TO_ID.get(e, 0) for e in tr_e], dtype=np.int64)
    tr_m_crema = ((tr_c == "CREMA-D") & (tr_yfix == 1)).astype(np.float32)
    tr_m_iit = ((tr_c == "IITKGP-SEHSC") & (tr_yfix == 1)).astype(np.float32)

    # Precompute deterministic trailing 2.0 s validation waveforms (base val + unseen EARS val p080..p087)
    rng_va = np.random.default_rng(2026)
    va_clean = np.array([i % 2 == 0 for i in range(len(va_clip_rows))], dtype=bool)
    va_w16_2s = _degrade_pstn_8k_to_2s_16k(
        w8_va_clips[:, -WIN_2S_8K:].astype(np.float32) / 32767.0, va_clean, rng_va, use_train_codecs=False
    )
    rng_va_e = np.random.default_rng(2027)
    e_va_w8_list, e_va_y_list = [], []
    for r, (arr_i16, f_rms) in zip(ears_va_rows, ears_va_audio):
        n_wins = 8 if r["style"] == "freeform_speech" else 4
        for _ in range(n_wins):
            e_va_w8_list.append(_sample_active_slice(arr_i16, f_rms, WIN_2S_8K, rng_va_e))
            e_va_y_list.append(int(r["is_distress"]))
    e_va_w8 = np.stack(e_va_w8_list, axis=0)
    e_va_clean = np.array([i % 2 == 0 for i in range(len(e_va_w8))], dtype=bool)
    e_va_w16_2s = _degrade_pstn_8k_to_2s_16k(e_va_w8, e_va_clean, rng_va_e, use_train_codecs=False)
    e_va_y = np.array(e_va_y_list, dtype=np.int64)
    del e_va_w8_list, e_va_w8, ears_va_audio
    print(f"Validation sets ready: base={len(va_w16_2s)} clips, EARS val={len(e_va_w16_2s)} active 2s windows ({int(e_va_y.sum())}+ / {int((1-e_va_y).sum())}-)")

    va_en_m = va_c != "IITKGP-SEHSC"
    va_hi_m = va_c == "IITKGP-SEHSC"
    va_hi_neu = va_hi_m & (va_e == "neutral")
    va_hi_ns = va_hi_m & np.isin(va_e, ["neutral", "sad"])
    va_hi_ns_y = (va_e[va_hi_ns] == "sad").astype(np.int64)
    va_bv = va_yb >= 0.0
    va_bgt = (va_yb[va_bv] >= 0.5).astype(np.int64)

    def _eval_val() -> tuple[float, dict]:
        model.eval()
        p5_l, pb_l = [], []
        with torch.inference_mode():
            for i in range(0, len(va_w16_2s), 32):
                _, cl, bl, _ = model.forward_with_bottleneck(torch.from_numpy(va_w16_2s[i : i + 32]).to(device))
                p5_l.append(torch.softmax(cl, dim=-1).cpu().numpy())
                pb_l.append(torch.sigmoid(bl.reshape(-1)).cpu().numpy())
            epb_l = []
            for i in range(0, len(e_va_w16_2s), 32):
                _, _, bl, _ = model.forward_with_bottleneck(torch.from_numpy(e_va_w16_2s[i : i + 32]).to(device))
                epb_l.append(torch.sigmoid(bl.reshape(-1)).cpu().numpy())
        p5 = np.concatenate(p5_l, axis=0)
        pb = np.concatenate(pb_l, axis=0)
        epb = np.concatenate(epb_l, axis=0)

        en_uar, _ = unweighted_average_recall(va_yc[va_en_m], p5[va_en_m].argmax(-1), 5)
        en_pr = float(average_precision_score((va_yc[va_en_m] == 4).astype(int), pb[va_en_m]))
        all_auc = float(roc_auc_score(va_bgt, pb[va_bv]))
        fpr, tpr, _ = roc_curve(va_bgt, pb[va_bv])
        rec5 = float(tpr[np.where(fpr <= 0.05)[0][-1]])
        hi_ns_auc = float(roc_auc_score(va_hi_ns_y, pb[va_hi_ns]))
        hi_neu_dis = float(np.mean(p5[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        ears_auc = float(roc_auc_score(e_va_y, epb))
        ears_pr = float(average_precision_score(e_va_y, epb))

        sc = 0.40 * en_pr + 0.35 * rec5 + 0.35 * ears_auc + 0.35 * hi_ns_auc + 0.45 * en_uar - 0.80 * max(hi_neu_dis - 0.03, 0.0)
        return sc, {
            "en_uar": round(en_uar, 4),
            "en_pr": round(en_pr, 4),
            "all_auc": round(all_auc, 4),
            "rec5": round(rec5, 4),
            "ears_auc": round(ears_auc, 4),
            "ears_pr": round(ears_pr, 4),
            "hi_ns_auc": round(hi_ns_auc, 4),
            "hi_neu_dis": round(hi_neu_dis, 4),
        }

    enc_params = [p for p in model.top_layers.parameters() if p.requires_grad] + [p for p in model.enc_layer_norm.parameters() if p.requires_grad]
    head_params = (
        [model.layer_logits]
        + list(model.attn_pool.parameters())
        + list(model.proj.parameters())
        + list(model.energy_gate.parameters())
        + list(model.av_head.parameters())
        + list(model.cls_head.parameters())
        + list(model.distress_head.parameters())
        + list(hi_aux.parameters())
        + list(ext_aux.parameters())
        + list(adv_en.parameters())
        + list(adv_hi.parameters())
    )
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": 6.0e-5}, {"params": head_params, "lr": 4.5e-4}],
        weight_decay=1.5e-2,
    )
    n_epochs = 6
    bs = 16
    accum_steps = 2
    n_ears_ep = 4200
    n_stream_ep = 3600
    steps_per_ep = (n_clip_tr + n_ears_ep + n_stream_ep) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max((steps_per_ep // accum_steps) * n_epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def _pull_pool_seg(ref: tuple[str, int], rng_s: np.random.Generator) -> np.ndarray:
        kind, idx = ref
        if kind == "base":
            return w8_tr_clips[idx].astype(np.float32) / 32767.0
        arr_i16, f_rms = ears_tr_audio[idx]
        return _sample_active_slice(arr_i16, f_rms, WIN_SAMPLES_8K, rng_s)

    def _synth_stream_slot(rng_s: np.random.Generator) -> tuple[np.ndarray, float, int]:
        sp = stream_spks[int(rng_s.integers(0, len(stream_spks)))]
        pool = spk_pools[sp]
        is_dis = bool(rng_s.random() < 0.50)
        if not is_dis:
            r_nd = rng_s.random()
            if pool["hard_nd"] and pool["calm"] and r_nd < 0.45:
                i1 = pool["hard_nd"][int(rng_s.integers(0, len(pool["hard_nd"])))]
                i2 = pool["calm"][int(rng_s.integers(0, len(pool["calm"])))]
                frac = float(rng_s.uniform(0.45, 0.95))
            elif pool["hard_nd"] and r_nd < 0.75:
                i1 = pool["hard_nd"][int(rng_s.integers(0, len(pool["hard_nd"])))]
                i2 = pool["hard_nd"][int(rng_s.integers(0, len(pool["hard_nd"])))]
                frac = float(rng_s.uniform(0.20, 0.90))
            else:
                i1 = pool["nd"][int(rng_s.integers(0, len(pool["nd"])))]
                i2 = pool["nd"][int(rng_s.integers(0, len(pool["nd"])))]
                frac = float(rng_s.uniform(0.20, 0.90))
            return _crossfade_pair_2s(_pull_pool_seg(i1, rng_s), _pull_pool_seg(i2, rng_s), frac), 0.0, spk_map[sp]
        else:
            i1 = (
                pool["nd"][int(rng_s.integers(0, len(pool["nd"])))]
                if rng_s.random() < 0.60
                else pool["d"][int(rng_s.integers(0, len(pool["d"])))]
            )
            i2 = pool["d"][int(rng_s.integers(0, len(pool["d"])))]
            frac = float(rng_s.uniform(0.45, 1.00))
            return _crossfade_pair_2s(_pull_pool_seg(i1, rng_s), _pull_pool_seg(i2, rng_s), frac), 1.0, spk_map[sp]

    top_states: list[tuple[float, int, dict[str, torch.Tensor]]] = []
    ckpt_pt = proc / "stage_d_ssl12l_ft.pt"
    rng_tr = np.random.default_rng(777)

    ears_slot_base = n_clip_tr
    stream_slot_base = n_clip_tr + n_ears_ep

    for ep in range(n_epochs):
        model.train()
        for aux_m in (hi_aux, ext_aux, adv_en, adv_hi):
            aux_m.train()
        lam = ganin_lambda(ep / max(n_epochs - 1, 1), max_lam=0.25)

        clip_perm = rng_tr.permutation(n_clip_tr)
        ears_ids = np.arange(ears_slot_base, ears_slot_base + n_ears_ep, dtype=np.int64)
        st_ids = np.arange(stream_slot_base, stream_slot_base + n_stream_ep, dtype=np.int64)
        ep_idx = np.concatenate([clip_perm, ears_ids, st_ids])
        rng_tr.shuffle(ep_idx)

        t_ep = time.perf_counter()
        opt.zero_grad()
        run_loss = 0.0
        n_b = 0
        max_off_2s = WIN_SAMPLES_8K - WIN_2S_8K

        for step_i in range(0, len(ep_idx) - bs + 1, bs):
            b_idx = ep_idx[step_i : step_i + bs]
            m_ears = (b_idx >= ears_slot_base) & (b_idx < stream_slot_base)
            m_st = b_idx >= stream_slot_base
            m_nonbase = m_ears | m_st
            c_sel = np.where(m_nonbase, 0, b_idx)

            w8_2s_b = np.empty((bs, WIN_2S_8K), dtype=np.float32)
            yb_np = tr_yb_eff[c_sel].copy()
            swb_np = sw_bin[c_sel].copy()
            yc_np = tr_yc_eff[c_sel].copy()
            c5m_np = np.where(m_nonbase, 0.0, cls5_mask[c_sel]).astype(np.float32)
            c5sw_np = cls5_sw[c_sel].copy()
            him_np = np.where(m_nonbase, 0.0, is_hi_clip.astype(np.float32)[c_sel]).astype(np.float32)
            exm_np = np.where(m_nonbase, 0.0, is_ext_clip.astype(np.float32)[c_sel]).astype(np.float32)
            enm_np = (~m_nonbase) & is_en_clip[c_sel]
            sane_np = (~m_nonbase) & is_sa_neu_anc[c_sel]
            hineu_np = (~m_nonbase) & is_hi_clip[c_sel] & (tr_e[c_sel] == "neutral")
            spki_np = tr_spk_i[c_sel].copy()
            geni_np = np.where(m_nonbase, -1, tr_gen_i[c_sel]).astype(np.int64)
            agei_np = np.where(m_nonbase, -1, tr_age_i[c_sel]).astype(np.int64)
            mcre_np = np.where(m_nonbase, 0.0, tr_m_crema[c_sel]).astype(np.float32)
            miit_np = np.where(m_nonbase, 0.0, tr_m_iit[c_sel]).astype(np.float32)
            tpb_np = np.where(m_nonbase, -1.0, t_pb[c_sel]).astype(np.float32)
            tp5m_np = (~m_nonbase) & (t_p5m[c_sel] > 0.5)
            thas_np = (~m_nonbase) & t_has[c_sel]

            for j in range(bs):
                if m_st[j]:
                    w2s, y_st, s_i = _synth_stream_slot(rng_tr)
                    w8_2s_b[j] = w2s
                    yb_np[j] = y_st
                    swb_np[j] = 1.15 if y_st == 0.0 else 1.00
                    spki_np[j] = s_i
                elif m_ears[j]:
                    r_pick = rng_tr.random()
                    if r_pick < 0.50:
                        ei = ears_pos_idx[int(rng_tr.integers(0, len(ears_pos_idx)))]
                        yb_np[j] = 1.0
                        swb_np[j] = 1.25
                        c5m_np[j] = 0.0
                    elif r_pick < 0.72:
                        ei = ears_ang_idx[int(rng_tr.integers(0, len(ears_ang_idx)))]
                        yb_np[j] = 0.0
                        swb_np[j] = 1.65
                        yc_np[j] = 2
                        c5m_np[j] = 1.0
                        c5sw_np[j] = 0.85
                    else:
                        ei = ears_clm_idx[int(rng_tr.integers(0, len(ears_clm_idx)))]
                        yb_np[j] = 0.0
                        swb_np[j] = 1.20
                        yc_np[j] = 0
                        c5m_np[j] = 1.0
                        c5sw_np[j] = 0.85
                        sane_np[j] = True
                    arr_i16, f_rms = ears_tr_audio[ei]
                    w8_2s_b[j] = _sample_active_slice(arr_i16, f_rms, WIN_2S_8K, rng_tr)
                    spki_np[j] = ears_spk_i[ei]
                else:
                    ci = int(b_idx[j])
                    off = int(rng_tr.integers(0, max_off_2s + 1)) if max_off_2s > 0 else 0
                    w8_2s_b[j] = w8_tr_clips[ci, off : off + WIN_2S_8K].astype(np.float32) / 32767.0

            clean_fl = rng_tr.random(bs) < 0.45
            x16_np = _degrade_pstn_8k_to_2s_16k(w8_2s_b, clean_fl, rng_tr, use_train_codecs=True)
            xb = torch.from_numpy(x16_np).to(device)

            yav = torch.from_numpy(tr_yav[c_sel]).to(device)
            yc = torch.from_numpy(yc_np).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            swb_t = torch.from_numpy(swb_np).to(device)
            c5m_t = torch.from_numpy(c5m_np).to(device)
            c5sw_t = torch.from_numpy(c5sw_np).to(device)
            him_t = torch.from_numpy(him_np).to(device)
            exm_t = torch.from_numpy(exm_np).to(device)
            enm_t = torch.from_numpy(enm_np).to(device)
            sane_t = torch.from_numpy(sane_np).to(device)
            yhi = torch.from_numpy(tr_y_hi[c_sel]).to(device)
            yex = torch.from_numpy(tr_y_ext[c_sel]).to(device)
            ysent = torch.from_numpy(tr_ysent[c_sel]).to(device)
            mcre_t = torch.from_numpy(mcre_np).to(device)
            miit_t = torch.from_numpy(miit_np).to(device)
            spki_t = torch.from_numpy(spki_np).to(device)
            geni_t = torch.from_numpy(geni_np).to(device)
            agei_t = torch.from_numpy(agei_np).to(device)
            hisad_t = torch.from_numpy(((~m_nonbase) & is_hi_clip[c_sel] & (tr_e[c_sel] == "sad")).astype(np.float32)).to(device)
            hineu_t = torch.from_numpy(hineu_np.astype(np.float32)).to(device)

            temb_t = torch.from_numpy(t_emb[c_sel]).to(device)
            tp5_t = torch.from_numpy(t_p5[c_sel]).to(device)
            tp5m_t = torch.from_numpy(tp5m_np).to(device)
            tpb_t = torch.from_numpy(tpb_np).to(device)
            tblog_t = torch.from_numpy(t_blog[c_sel]).to(device)
            thas_t = torch.from_numpy(thas_np).to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                av_p, cls_l, bin_l, z = model.forward_with_bottleneck(xb)
                l_av = ccc_loss(av_p[enm_t], yav[enm_t]) if int(enm_t.sum().item()) >= 4 else av_p.sum() * 0.0
                l_cls = logit_adjusted_ce_loss(cls_l, yc.clamp(0, 4), log_priors_t, c5m_t, tau_la=0.42, sample_weights=c5sw_t, label_smoothing=0.03)
                l_neu_margin = (
                    F.relu(cls_l[sane_t, 4] - cls_l[sane_t, 0] + 1.5).mean()
                    + 0.35 * F.relu(cls_l[sane_t, 3] - cls_l[sane_t, 0] + 0.5).mean()
                    if torch.any(sane_t)
                    else cls_l.sum() * 0.0
                )
                l_hi = (F.cross_entropy(hi_aux(z), yhi, reduction="none", label_smoothing=0.04) * him_t).sum() / him_t.sum().clamp(min=1.0)
                l_ex = (F.cross_entropy(ext_aux(z), yex, reduction="none", label_smoothing=0.04) * exm_t).sum() / exm_t.sum().clamp(min=1.0)
                l_bin = binary_distress_loss(bin_l, yb, sample_weights=swb_t, pos_weight=2.0)
                l_pauc = top_hard_neg_pauc_loss(bin_l, yb, top_frac=0.14, margin=1.25, sample_weights=swb_t)
                l_eo = equal_opportunity_logit_gap_loss(bin_l, yb, geni_t) + equal_opportunity_logit_gap_loss(bin_l, yb, agei_t)
                l_rk = speaker_paired_margin_loss(bin_l, spki_t, hisad_t, hineu_t, margin=0.85)

                ce_en = F.cross_entropy(adv_en(z, lam), ysent.clamp(0, 11), reduction="none")
                l_adv_en = (ce_en * mcre_t).sum() / mcre_t.sum().clamp(min=1.0)
                ce_hi = F.cross_entropy(adv_hi(z, lam), ysent.clamp(0, 14), reduction="none")
                l_adv_hi = (ce_hi * miit_t).sum() / miit_t.sum().clamp(min=1.0)

                l_emb_kd = cosine_distill_loss(F.normalize(z[thas_t], p=2, dim=-1), temb_t[thas_t]) if torch.any(thas_t) else z.sum() * 0.0
                l_kl5 = kl_distill_5cls_loss(cls_l, tp5_t, tp5m_t, temp=2.0)
                l_bin_kd = binary_distress_loss(bin_l, tpb_t, sample_weights=swb_t, pos_weight=1.5)
                tm_blog = thas_t & (tpb_t >= 0.0)
                l_blog_mse = F.smooth_l1_loss(bin_l.reshape(-1)[tm_blog], tblog_t[tm_blog].clamp(-6.0, 6.0)) if torch.any(tm_blog) else z.sum() * 0.0

                l_rev = z.sum() * 0.0
                if n_b % 6 == 0 and int(enm_t.sum().item()) >= 4:
                    av_rev, _, _, _ = model.forward_with_bottleneck(torch.flip(xb[enm_t], dims=[1]))
                    l_rev = F.smooth_l1_loss(av_rev[:, 0], av_p[enm_t, 0].detach())

                loss = (
                    0.85 * l_av
                    + 1.15 * l_cls
                    + 0.65 * l_neu_margin
                    + 0.35 * l_hi
                    + 0.30 * l_ex
                    + 1.35 * l_bin
                    + 0.75 * l_pauc
                    + 0.30 * l_eo
                    + 0.30 * l_rk
                    + 0.18 * (l_adv_en + l_adv_hi)
                    + 0.35 * l_emb_kd
                    + 0.25 * l_kl5
                    + 0.55 * l_bin_kd
                    + 0.25 * l_blog_mse
                    + 0.25 * l_rev
                ) / float(accum_steps)

            scaler.scale(loss).backward()
            run_loss += float(loss.item()) * float(accum_steps)
            n_b += 1
            if n_b % accum_steps == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        sc_ep, m_ep = _eval_val()
        save_sd = {
            k: v.detach().cpu().half()
            for k, v in model.state_dict().items()
            if not k.startswith(("feature_extractor.", "feature_projection.", "pos_conv_embed.", "frozen_layers."))
        }
        top_states.append((sc_ep, ep + 1, save_sd))
        top_states.sort(key=lambda x: x[0], reverse=True)
        top_states = top_states[:2]
        w_lyr_np = np.round(torch.softmax(model.layer_logits.detach().cpu(), dim=0).numpy(), 3).tolist()
        print(
            f"  [SSL-12L] Epoch {ep + 1}/{n_epochs} loss={run_loss / max(n_b, 1):.4f} "
            f"val_sc={sc_ep:.4f} (best={top_states[0][0]:.4f}@ep{top_states[0][1]}) "
            f"L4..11_wts={w_lyr_np} {m_ep} [{time.perf_counter() - t_ep:.1f}s]",
            flush=True,
        )

    def _load_trainable_sd(sd_half: dict[str, torch.Tensor]) -> None:
        cur_sd = model.state_dict()
        for k, v in sd_half.items():
            cur_sd[k] = v.to(device).float()
        model.load_state_dict(cur_sd)

    # Compare single best epoch vs SWA(top-2) strictly on val
    best_sc, best_ep, best_state = top_states[0]
    if len(top_states) >= 2:
        swa_sd = {k: 0.5 * (top_states[0][2][k].float() + top_states[1][2][k].float()) for k in top_states[0][2]}
        _load_trainable_sd(swa_sd)
        swa_sc, swa_m = _eval_val()
        print(f"  [SWA top-2 ep{top_states[0][1]}+ep{top_states[1][1]}] val_sc={swa_sc:.4f} vs best={best_sc:.4f} {swa_m}")
        if swa_sc > best_sc:
            best_sc = swa_sc
            best_state = {k: v.half() for k, v in swa_sd.items()}
            print("  -> Promoted SWA(top-2) state strictly on val!")

    torch.save(best_state, ckpt_pt)
    _load_trainable_sd(best_state)
    model.eval()

    # Calibrate 5-class temperature + binary Platt strictly on base validation split
    va_lg_l, va_bn_l = [], []
    with torch.inference_mode():
        for i in range(0, len(va_w16_2s), 32):
            _, cl, bl, _ = model.forward_with_bottleneck(torch.from_numpy(va_w16_2s[i : i + 32]).to(device))
            va_lg_l.append(cl.cpu()); va_bn_l.append(bl.cpu())
    cal_info = calibrate_multitask_heads(
        model,
        torch.cat(va_lg_l, dim=0),
        torch.from_numpy(va_yc),
        torch.from_numpy(va_en_m),
        torch.cat(va_bn_l, dim=0),
        torch.from_numpy(va_yb),
    )
    print(f"SSL-12L Val Calibration: {cal_info}")

    # Convert to pure FP32 CPU model and export ONNX + verify < 1e-4 parity
    model.prepare_for_fp32_export()
    out_onnx = models_dir / "ssl_pstn_12l_fp32.onnx"
    dummy = torch.randn(1, WIN_2S_16K, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            str(out_onnx),
            input_names=["wav_16k"],
            output_names=["av", "probs", "p_distress_bin"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    rng_p = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(10):
        x = rng_p.normal(0.0, 0.15, (1, WIN_2S_16K)).astype(np.float32)
        with torch.no_grad():
            av_pt, pr_pt, pb_pt = model(torch.from_numpy(x))
        av_ox, pr_ox, pb_ox = sess.run(None, {"wav_16k": x})
        max_diff = max(
            max_diff,
            float(np.max(np.abs(av_pt.numpy() - av_ox))),
            float(np.max(np.abs(pr_pt.numpy() - pr_ox))),
            float(np.max(np.abs(pb_pt.numpy() - pb_ox))),
        )
    assert max_diff < 1e-4, f"SSL-12L PyTorch<->ONNX parity violation: {max_diff}"
    print(f"Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.1f} MB) | max_abs_diff={max_diff:.2e} (<1e-4 PASS)")


if __name__ == "__main__":
    main()
