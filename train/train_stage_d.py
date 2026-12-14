"""Stage D Step 3: SpecConformerDualBranchNet Student Training & ONNX Export (v6.0).

Trains high-capacity `SpecConformerDualBranchNet` (`~6.8M` params, `~21 ms` CPU FP32 ONNX @ 2T)
on the combined `~33,600` training rows:
- `20,538` multi-codec base views (`stage_c_base_M.npy` mmap)
- `5,056` external South-Asian views (`SUBESCO + URDU`, `stage_c_ext_M.npy` mmap)
- `~8,000` 1 Hz sliding-window crossfaded stream chunks (`stage_d_stream_M.npy` mmap)
distilled from the 8 kHz PSTN Super-Teacher (`stage_d_teacher_pstn.npz`).

Uses Top-Hard-Negative pAUC Ranking Loss + soft/logit distillation + Menon LA + Hindi neutral guard
+ EO fairness + Dual Masked GRL, calibrates on `split == 'val'`, verifies `< 1e-4` ONNX parity,
and exports FP32 ONNX to `models/dual_branch_fp32.onnx`.
"""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from eval.metrics import concordance_correlation_coefficient, unweighted_average_recall
from runtime.audio_dsp import prepare_2_5s_window
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser, transform_speaker_corpus
from train.cache_and_train_all import (
    AGE_TO_ID,
    GENDER_TO_ID,
    HI_RAW_EMO_TO_ID,
    _apply_eg_channel_dropout,
    _compute_conditional_demo_weights,
    _update_ema,
)
from train.stage_c_extract_teacher import _l2_norm_rows
from train.train_fusion import (
    HindiEmotionAuxHead,
    MaskedSentenceAdversary,
    SpecConformerDualBranchNet,
    TeacherEmbedProjector,
    balanced_masked_ce_loss,
    binary_distress_loss,
    calibrate_multitask_heads,
    ccc_loss,
    cosine_distill_loss,
    equal_opportunity_logit_gap_loss,
    export_dual_branch_onnx,
    ganin_lambda,
    kl_distill_5cls_loss,
    logit_adjusted_ce_loss,
    speaker_paired_margin_loss,
    spec_augment_logmel,
    top_hard_neg_pauc_loss,
)

EXT_EMO_TO_ID = {
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "disgust": 3,
    "fearful": 4,
    "sad": 5,
}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load locked v5.1/v5.2 priors (shared across all specialists -> zero prior drift!)
    priors_p = models_dir / "priors_egemaps_8k.npz"
    pd_np = np.load(priors_p)
    priors = NormaliserPriors(mu_pop=pd_np["mu_pop"], sigma_pop=pd_np["sigma_pop"])

    # 2. Load Base v7 cache + mmap mels
    with (proc / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        base_manifest = list(csv.DictReader(f))
    cd_base = np.load(proc / "features_cache_8k.npz", allow_pickle=False)
    base_X_raw = cd_base["X_raw"].astype(np.float32)
    base_m_idx = cd_base["manifest_indices"].astype(np.int32)
    del cd_base
    base_M_mmap = np.load(proc / "stage_c_base_M.npy", mmap_mode="r")
    base_rows = [base_manifest[int(i)] for i in base_m_idx]

    base_splits = np.array([r["split"] for r in base_rows])
    base_corpora = np.array([r["corpus"] for r in base_rows])
    base_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in base_rows])
    base_spks = np.array([r["speaker_id"] for r in base_rows])
    base_genders = np.array([r["gender"] for r in base_rows])
    base_ages = np.array([r["age_band"] for r in base_rows])
    base_cids = np.array([r["clip_id"] for r in base_rows])
    base_y_cls = np.array([int(r["state_idx"]) for r in base_rows], dtype=np.int64)
    base_y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in base_rows], dtype=np.float32)
    base_y_sent = np.array([int(r["sentence_id"]) for r in base_rows], dtype=np.int64)
    base_is_fixed = np.array([int(r["is_fixed_sentence"]) for r in base_rows], dtype=np.int64)
    base_y_bin = np.array([
        (1.0 if base_emos[i] == "sad" else (-1.0 if base_emos[i] == "fearful" else 0.0))
        if base_corpora[i] == "IITKGP-SEHSC"
        else (1.0 if base_y_cls[i] == 4 else 0.0)
        for i in range(len(base_rows))
    ], dtype=np.float32)

    tr_b = base_splits == "train"
    va_b = base_splits == "val"
    en_tr_b = tr_b & (base_corpora != "IITKGP-SEHSC")
    base_tr_idx = np.flatnonzero(tr_b)
    base_va_idx = np.flatnonzero(va_b)

    # Normalise base features using shared priors (trajectory + cold start)
    base_X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in base_X_raw], axis=0)
    base_X_traj = np.zeros_like(base_X_cold)
    base_X_traj[tr_b] = transform_speaker_corpus(base_X_raw[tr_b], base_spks[tr_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    base_X_traj[va_b] = transform_speaker_corpus(base_X_raw[va_b], base_spks[va_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)

    # 3. Load External Stage C (`SUBESCO + URDU`) train cache
    with (proc / "manifest_stage_c_ext.csv").open("r", encoding="utf-8") as f:
        ext_manifest = {r["clip_id"]: r for r in csv.DictReader(f)}
    ext_tr_ids_all = [str(x) for x in np.load(proc / "stage_c_ext_train_ids.npy", allow_pickle=False).tolist()]
    ext_tr_rows_all = [ext_manifest[cid] for cid in ext_tr_ids_all]
    keep_ext = np.array([r["corpus"] in ("SUBESCO", "URDU") for r in ext_tr_rows_all], dtype=bool)
    ext_orig_idx = np.flatnonzero(keep_ext)
    ext_tr_rows = [ext_tr_rows_all[i] for i in ext_orig_idx]
    ext_X_raw = np.load(proc / "stage_c_ext_X.npy", allow_pickle=False).astype(np.float32)[ext_orig_idx]
    ext_M_mmap = np.load(proc / "stage_c_ext_M.npy", mmap_mode="r")
    ext_spks = np.array([r["speaker_id"] for r in ext_tr_rows])
    ext_X_traj = transform_speaker_corpus(ext_X_raw, ext_spks, priors, simulate_call_resets=True, reset_prob=0.25, seed=42)

    # 4. Load Stage D sliding-window stream cache (`stage_d_stream`)
    st_meta = np.load(proc / "stage_d_stream_meta.npz", allow_pickle=False)
    st_M_mmap = np.load(proc / "stage_d_stream_M.npy", mmap_mode="r")
    st_X_93 = st_meta["X_93"].astype(np.float32)
    n_base_tr = int(len(base_tr_idx))
    n_ext_tr = int(len(ext_tr_rows))
    n_st_tr = int(len(st_X_93))
    n_tot_tr = n_base_tr + n_ext_tr + n_st_tr

    # 5. Load Stage D PSTN Super-Teacher aligned targets
    tp = np.load(proc / "stage_d_teacher_pstn.npz", allow_pickle=False)
    t_id_map = {str(c): i for i, c in enumerate(tp["clip_ids"].tolist())}
    t_clip_emb = _l2_norm_rows(tp["clip_emb"])
    t_clip_av = tp["clip_av"].astype(np.float32)
    t_clip_p5 = tp["clip_p5"].astype(np.float32)
    t_clip_p5m = tp["clip_p5_mask"].astype(np.float32)
    t_clip_pb = tp["clip_pbin"].astype(np.float32)
    t_clip_blog = tp["clip_blog_cal"].astype(np.float32)

    t_st_emb = _l2_norm_rows(tp["stream_emb"])
    t_st_av = tp["stream_av"].astype(np.float32)
    t_st_p5 = tp["stream_p5"].astype(np.float32)
    t_st_pb = tp["stream_pbin"].astype(np.float32)
    t_st_blog = tp["stream_blog_cal"].astype(np.float32)

    # Concatenate combined train tensors
    ext_corpora = np.array([r["corpus"] for r in ext_tr_rows])
    ext_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in ext_tr_rows])
    ext_genders = np.array([r["gender"] for r in ext_tr_rows])
    ext_ages = np.array([r["age_band"] for r in ext_tr_rows])
    ext_cids = np.array([r["clip_id"] for r in ext_tr_rows])
    ext_y_cls = np.array([int(r["state_idx"]) for r in ext_tr_rows], dtype=np.int64)
    ext_y_bin = np.array([float(r["binary_distress_target"]) for r in ext_tr_rows], dtype=np.float32)

    tr_X = np.concatenate([base_X_traj[base_tr_idx], ext_X_traj, st_X_93], axis=0)
    tr_corpora = np.concatenate([base_corpora[base_tr_idx], ext_corpora, st_meta["corpus"]])
    tr_emos = np.concatenate([base_emos[base_tr_idx], ext_emos, st_meta["raw_emotion"]])
    tr_spks = np.concatenate([base_spks[base_tr_idx], ext_spks, st_meta["speaker_id"]])
    tr_genders = np.concatenate([base_genders[base_tr_idx], ext_genders, st_meta["gender"]])
    tr_ages = np.concatenate([base_ages[base_tr_idx], ext_ages, st_meta["age_band"]])
    tr_y_cls = np.concatenate([base_y_cls[base_tr_idx], ext_y_cls, st_meta["y_cls"].astype(np.int64)])
    tr_y_bin = np.concatenate([base_y_bin[base_tr_idx], ext_y_bin, st_meta["y_bin"].astype(np.float32)])
    tr_y_av = np.concatenate([base_y_av[base_tr_idx], np.zeros((n_ext_tr, 2), dtype=np.float32), t_st_av], axis=0)
    tr_y_sent = np.concatenate([base_y_sent[base_tr_idx], np.zeros(n_ext_tr + n_st_tr, dtype=np.int64)])
    tr_is_fixed = np.concatenate([base_is_fixed[base_tr_idx], np.zeros(n_ext_tr + n_st_tr, dtype=np.int64)])
    tr_is_hard_nd = np.concatenate([np.zeros(n_base_tr + n_ext_tr, dtype=np.float32), st_meta["is_hard_nd"].astype(np.float32)])

    src_group = np.concatenate([
        np.zeros(n_base_tr, dtype=np.int64),
        np.ones(n_ext_tr, dtype=np.int64),
        np.full(n_st_tr, 2, dtype=np.int64),
    ])

    # Align teacher targets cleanly across all 3 sources
    tr_t_has = np.zeros(n_tot_tr, dtype=np.float32)
    tr_t_emb = np.zeros((n_tot_tr, 512), dtype=np.float32)
    tr_t_av = np.zeros((n_tot_tr, 2), dtype=np.float32)
    tr_t_p5 = np.zeros((n_tot_tr, 5), dtype=np.float32)
    tr_t_p5m = np.zeros(n_tot_tr, dtype=np.float32)
    tr_t_pb = np.full(n_tot_tr, -1.0, dtype=np.float32)
    tr_t_blog = np.zeros(n_tot_tr, dtype=np.float32)

    clip_cids = np.concatenate([base_cids[base_tr_idx], ext_cids])
    for i, cid in enumerate(clip_cids):
        p = t_id_map.get(str(cid))
        if p is not None:
            tr_t_has[i] = 1.0
            tr_t_emb[i] = t_clip_emb[p]
            tr_t_av[i] = t_clip_av[p]
            tr_t_p5[i] = t_clip_p5[p]
            tr_t_p5m[i] = t_clip_p5m[p]
            tr_t_pb[i] = t_clip_pb[p]
            tr_t_blog[i] = t_clip_blog[p]

    st_off = n_base_tr + n_ext_tr
    tr_t_has[st_off:] = 1.0
    tr_t_emb[st_off:] = t_st_emb
    tr_t_av[st_off:] = t_st_av
    tr_t_p5[st_off:] = t_st_p5
    tr_t_p5m[st_off:] = 0.0
    tr_t_pb[st_off:] = t_st_pb
    tr_t_blog[st_off:] = t_st_blog

    print(f"SpecConformer v6.0 Train Mix: base={n_base_tr}, ext={n_ext_tr}, stream={n_st_tr}, total={n_tot_tr} | teacher_cov={tr_t_has.mean():.2%}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = np.bincount(base_y_cls[en_tr_b], minlength=5).astype(np.float32)
    log_priors_t = torch.from_numpy(np.log(np.maximum(counts, 1.0) / float(counts.sum())).astype(np.float32)).to(device)

    is_base = src_group == 0
    is_ext = src_group == 1
    is_stream = src_group == 2
    is_base_en = is_base & np.isin(tr_corpora, ["CREMA-D", "RAVDESS"])
    is_base_hi = is_base & (tr_corpora == "IITKGP-SEHSC")
    is_hi_neu_anc = is_base_hi & (tr_emos == "neutral")
    is_hi_ang_anc = is_base_hi & np.isin(tr_emos, ["angry", "disgust"])

    sw_bin_base = _compute_conditional_demo_weights(
        tr_genders[is_base], tr_ages[is_base], tr_y_bin[is_base], tr_corpora[is_base], hi_weight=0.60
    )
    sw_bin_stream = np.where(tr_is_hard_nd[is_stream] > 0.5, 1.20, 1.0).astype(np.float32)
    sw_bin_np = np.concatenate([sw_bin_base, np.full(n_ext_tr, 0.55, dtype=np.float32), sw_bin_stream], axis=0)

    cls5_mask_np = ((is_base_en) | (is_stream & (tr_y_cls >= 0)) | is_hi_neu_anc | is_hi_ang_anc).astype(np.float32)
    cls5_sw_np = np.where(is_hi_neu_anc, 2.20, np.where(is_hi_ang_anc, 0.70, 1.0)).astype(np.float32)

    uniq_tr_s = sorted(set(tr_spks.tolist()))
    s_map = {s: i for i, s in enumerate(uniq_tr_s)}
    spk_int_np = np.array([s_map[s] for s in tr_spks], dtype=np.int64)
    gender_np = np.array([GENDER_TO_ID.get(g, -1) for g in tr_genders], dtype=np.int64)
    age_np = np.array([AGE_TO_ID.get(a, -1) for a in tr_ages], dtype=np.int64)
    y_hi_np = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in tr_emos], dtype=np.int64)
    y_ext_np = np.array([EXT_EMO_TO_ID.get(e, 0) for e in tr_emos], dtype=np.int64)

    # Tensors
    X_tr_t = torch.from_numpy(tr_X).to(device)
    y_cls_t = torch.from_numpy(tr_y_cls).to(device)
    y_bin_t = torch.from_numpy(tr_y_bin).to(device)
    sw_bin_t = torch.from_numpy(sw_bin_np).to(device)
    cls5_m_t = torch.from_numpy(cls5_mask_np).to(device)
    cls5_sw_t = torch.from_numpy(cls5_sw_np).to(device)
    hi_aux_m_t = torch.from_numpy(is_base_hi.astype(np.float32)).to(device)
    ext_aux_m_t = torch.from_numpy(is_ext.astype(np.float32)).to(device)
    y_hi_t = torch.from_numpy(y_hi_np).to(device)
    y_ext_t = torch.from_numpy(y_ext_np).to(device)
    spk_t = torch.from_numpy(spk_int_np).to(device)
    gen_t = torch.from_numpy(gender_np).to(device)
    age_t = torch.from_numpy(age_np).to(device)
    hi_sad_t = torch.from_numpy((is_base_hi & (tr_emos == "sad")).astype(np.float32)).to(device)
    hi_neu_t = torch.from_numpy((is_base_hi & (tr_emos == "neutral")).astype(np.float32)).to(device)
    hi_neu_anc_t = torch.from_numpy(is_hi_neu_anc).to(device)
    av_tgt_t = torch.from_numpy(np.where((is_ext[:, None]), tr_t_av, tr_y_av)).to(device)
    av_en_m_t = torch.from_numpy(is_base_en).to(device)
    av_kd_m_t = torch.from_numpy(is_ext | is_stream).to(device)
    y_sent_t = torch.from_numpy(tr_y_sent).to(device)
    m_crema_t = torch.from_numpy(((is_base) & (tr_corpora == "CREMA-D") & (tr_is_fixed == 1)).astype(np.float32)).to(device)
    m_iitkgp_t = torch.from_numpy(((is_base) & (tr_corpora == "IITKGP-SEHSC") & (tr_is_fixed == 1)).astype(np.float32)).to(device)

    t_has_t = torch.from_numpy(tr_t_has).to(device)
    t_emb_t = torch.from_numpy(tr_t_emb).to(device)
    t_av_t = torch.from_numpy(tr_t_av).to(device)
    t_p5_t = torch.from_numpy(tr_t_p5).to(device)
    t_p5m_t = torch.from_numpy((tr_t_p5m * is_base_en.astype(np.float32)) > 0.5).to(device)
    t_pb_t = torch.from_numpy(tr_t_pb).to(device)
    t_blog_t = torch.from_numpy(tr_t_blog).to(device)
    src_t = torch.from_numpy(src_group).to(device)

    # Validation tensors
    X_va_cold_t = torch.from_numpy(base_X_cold[va_b]).to(device)
    X_va_traj_t = torch.from_numpy(base_X_traj[va_b]).to(device)
    va_en_rel = base_corpora[va_b] != "IITKGP-SEHSC"
    va_hi_rel = base_corpora[va_b] == "IITKGP-SEHSC"
    va_hi_ns = va_hi_rel & np.isin(base_emos[va_b], ["neutral", "sad"])
    va_hi_ns_y = (base_emos[va_b][va_hi_ns] == "sad").astype(np.int64)
    va_bin_valid = base_y_bin[va_b] >= 0.0
    va_bin_gt = (base_y_bin[va_b][va_bin_valid] >= 0.5).astype(np.int64)
    va_m_dis = va_en_rel & (base_y_cls[va_b] == 4) & (base_genders[va_b] == "male")
    va_f_dis = va_en_rel & (base_y_cls[va_b] == 4) & (base_genders[va_b] == "female")

    def _eval_val_score(av_np: np.ndarray, cls_log_np: np.ndarray, bin_log_np: np.ndarray) -> tuple[float, dict]:
        ex = np.exp(cls_log_np - cls_log_np.max(axis=-1, keepdims=True))
        p_np = ex / np.sum(ex, axis=-1, keepdims=True)
        vu_en, per_en = unweighted_average_recall(base_y_cls[va_b][va_en_rel], p_np[va_en_rel].argmax(-1), 5)
        vc_en = 0.5 * (
            concordance_correlation_coefficient(base_y_av[va_b][va_en_rel, 0], av_np[va_en_rel, 0])
            + concordance_correlation_coefficient(base_y_av[va_b][va_en_rel, 1], av_np[va_en_rel, 1])
        )
        p_bin_v = 1.0 / (1.0 + np.exp(-np.clip(bin_log_np, -20.0, 20.0)))
        en_pr = float(average_precision_score((base_y_cls[va_b][va_en_rel] == 4).astype(int), p_bin_v[va_en_rel]))
        all_auc = float(roc_auc_score(va_bin_gt, p_bin_v[va_bin_valid]))
        fpr, tpr, _ = roc_curve(va_bin_gt, p_bin_v[va_bin_valid])
        rec5 = float(tpr[np.where(fpr <= 0.05)[0][-1]])
        ns_auc = float(roc_auc_score(va_hi_ns_y, p_bin_v[va_hi_ns]))
        va_hi_neu = va_hi_rel & (base_emos[va_b] == "neutral")
        neu_dis = float(np.mean(p_np[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        grp_recs = [float(np.mean(p_bin_v[m] >= 0.35)) for m in (va_m_dis, va_f_dis) if np.any(m)]
        worst_grp = min(grp_recs) if grp_recs else 0.0
        sc = vu_en + 0.35 * vc_en + 0.85 * en_pr + 0.65 * rec5 + 0.45 * ns_auc + 0.25 * worst_grp - 0.80 * max(neu_dis - 0.04, 0.0)
        return sc, {
            "en_uar": round(vu_en, 4),
            "av_ccc": round(vc_en, 4),
            "en_pr": round(en_pr, 4),
            "all_auc": round(all_auc, 4),
            "rec5": round(rec5, 4),
            "hi_ns_auc": round(ns_auc, 4),
            "hi_neu_dis": round(neu_dis, 4),
        }

    def _load_mel_batch(idx_np: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx_np), 3, 64, 251), dtype=np.float32)
        m_base = idx_np < n_base_tr
        m_ext = (idx_np >= n_base_tr) & (idx_np < n_base_tr + n_ext_tr)
        m_st = idx_np >= n_base_tr + n_ext_tr
        if np.any(m_base):
            out[m_base] = np.asarray(base_M_mmap[base_tr_idx[idx_np[m_base]]], dtype=np.float32)
        if np.any(m_ext):
            out[m_ext] = np.asarray(ext_M_mmap[ext_orig_idx[idx_np[m_ext] - n_base_tr]], dtype=np.float32)
        if np.any(m_st):
            out[m_st] = np.asarray(st_M_mmap[idx_np[m_st] - (n_base_tr + n_ext_tr)], dtype=np.float32)
        return out

    torch.manual_seed(42)
    model = SpecConformerDualBranchNet(
        egemaps_dim=93, in_mel_channels=3, d_model=256, n_layers=4, bottleneck_dim=256, n_classes=5, sanitize_features=True
    ).to(device)
    hi_aux = HindiEmotionAuxHead(bottleneck_dim=256, n_classes=6).to(device)
    ext_aux = HindiEmotionAuxHead(bottleneck_dim=256, n_classes=6).to(device)
    adv_en = MaskedSentenceAdversary(bottleneck_dim=256, n_sentences=12).to(device)
    adv_hi = MaskedSentenceAdversary(bottleneck_dim=256, n_sentences=15).to(device)
    emb_proj = TeacherEmbedProjector(bottleneck_dim=256, teacher_dim=512).to(device)

    all_params = (
        list(model.parameters())
        + list(hi_aux.parameters())
        + list(ext_aux.parameters())
        + list(adv_en.parameters())
        + list(adv_hi.parameters())
        + list(emb_proj.parameters())
    )
    opt = torch.optim.AdamW(all_params, lr=8.5e-4, weight_decay=2.5e-2)
    n_epochs = 22
    bs = 96
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs - 2, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    best_sc, best_dst = -999.0, None
    no_imp = 0
    t0 = time.perf_counter()
    print(f"\nTraining SpecConformerDualBranchNet (v6.0, 256-d bottleneck) on {n_tot_tr} rows ({device})...")

    for ep in range(n_epochs):
        if ep < 2:
            for pg in opt.param_groups:
                pg["lr"] = 8.5e-4 * float(ep + 1) / 2.0
        for m in (model, hi_aux, ext_aux, adv_en, adv_hi, emb_proj):
            m.train()
        lam = ganin_lambda(ep / max(n_epochs - 1, 1), max_lam=0.20)
        perm = np.random.default_rng(242 + ep).permutation(n_tot_tr)

        for start in range(0, n_tot_tr, bs):
            idx_np = perm[start : start + bs]
            if len(idx_np) < 8:
                continue
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_b = spec_augment_logmel(torch.from_numpy(_load_mel_batch(idx_np)).to(device))
            x_b = _apply_eg_channel_dropout(X_tr_t[idx_t], p_mic=0.15)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                av_p, cls_log, bin_log, z = model.forward_with_bottleneck(x_b, mel_b)

                m_en_av = av_en_m_t[idx_t]
                l_av_en = ccc_loss(av_p[m_en_av], av_tgt_t[idx_t][m_en_av]) if int(m_en_av.sum().item()) >= 4 else av_p.sum() * 0.0
                m_kd_av = av_kd_m_t[idx_t]
                l_av_kd_av = ccc_loss(av_p[m_kd_av], t_av_t[idx_t][m_kd_av]) if int(m_kd_av.sum().item()) >= 4 else av_p.sum() * 0.0
                l_av = l_av_en + 0.35 * l_av_kd_av

                l_cls = logit_adjusted_ce_loss(
                    cls_log, y_cls_t[idx_t].clamp(0, 4), log_priors_t, cls5_m_t[idx_t],
                    tau_la=0.48, sample_weights=cls5_sw_t[idx_t], label_smoothing=0.03,
                )
                hna = hi_neu_anc_t[idx_t]
                l_neu_margin = F.relu(cls_log[hna, 4] - cls_log[hna, 0] + 1.0).mean() if torch.any(hna) else cls_log.sum() * 0.0

                l_hi = balanced_masked_ce_loss(hi_aux(z), y_hi_t[idx_t], hi_aux_m_t[idx_t], label_smoothing=0.05)
                l_ext = balanced_masked_ce_loss(ext_aux(z), y_ext_t[idx_t], ext_aux_m_t[idx_t], label_smoothing=0.05)

                # Hard base + stream binary supervision + top hard-neg pAUC ranking loss
                base_or_st = (src_t[idx_t] != 1)
                bin_tgt_hs = torch.where(base_or_st, y_bin_t[idx_t], torch.full_like(y_bin_t[idx_t], -1.0))
                l_bin = binary_distress_loss(bin_log, bin_tgt_hs, sample_weights=sw_bin_t[idx_t], pos_weight=2.0)
                l_pauc = top_hard_neg_pauc_loss(bin_log, bin_tgt_hs, top_frac=0.12, margin=1.25, sample_weights=sw_bin_t[idx_t])

                l_eo = (
                    equal_opportunity_logit_gap_loss(bin_log, y_bin_t[idx_t], gen_t[idx_t])
                    + equal_opportunity_logit_gap_loss(bin_log, y_bin_t[idx_t], age_t[idx_t])
                )
                l_rank = speaker_paired_margin_loss(bin_log, spk_t[idx_t], hi_sad_t[idx_t], hi_neu_t[idx_t], margin=0.90)

                ce_en = F.cross_entropy(adv_en(z, lam), y_sent_t[idx_t].clamp(0, 11), reduction="none")
                l_adv_en = (ce_en * m_crema_t[idx_t]).sum() / m_crema_t[idx_t].sum().clamp(min=1.0)
                ce_hi = F.cross_entropy(adv_hi(z, lam), y_sent_t[idx_t].clamp(0, 14), reduction="none")
                l_adv_hi = (ce_hi * m_iitkgp_t[idx_t]).sum() / m_iitkgp_t[idx_t].sum().clamp(min=1.0)

                # PSTN Super-Teacher distillation
                tm = t_has_t[idx_t] > 0.5
                l_emb_kd = cosine_distill_loss(emb_proj(z[tm]), t_emb_t[idx_t][tm]) if torch.any(tm) else z.sum() * 0.0
                l_kl5 = kl_distill_5cls_loss(cls_log, t_p5_t[idx_t], t_p5m_t[idx_t], temp=2.0)
                l_bin_kd = binary_distress_loss(bin_log, t_pb_t[idx_t], sample_weights=sw_bin_t[idx_t], pos_weight=1.5)
                tm_blog = tm & (t_pb_t[idx_t] >= 0.0)
                l_blog_mse = (
                    F.smooth_l1_loss(bin_log.reshape(-1)[tm_blog], t_blog_t[idx_t][tm_blog].clamp(-6.0, 6.0))
                    if torch.any(tm_blog)
                    else z.sum() * 0.0
                )

                loss = (
                    0.90 * l_av
                    + 1.25 * l_cls
                    + 0.45 * l_neu_margin
                    + 0.35 * l_hi
                    + 0.30 * l_ext
                    + 1.30 * l_bin
                    + 0.75 * l_pauc
                    + 0.35 * l_eo
                    + 0.35 * l_rank
                    + 0.15 * (l_adv_en + l_adv_hi)
                    + 0.45 * l_emb_kd
                    + 0.25 * l_kl5
                    + 0.50 * l_bin_kd
                    + 0.25 * l_blog_mse
                )

            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(opt)
            scaler.update()
            _update_ema(ema_sd, model, decay=0.995)

        if ep >= 2:
            sched.step()

        cur_st = copy.deepcopy(model.state_dict())
        model.load_state_dict(ema_sd)
        model.eval()
        va_av_c, va_log_c, va_bin_c = [], [], []
        va_av_t, va_log_t, va_bin_t = [], [], []
        with torch.no_grad():
            for i in range(0, len(base_va_idx), 128):
                mb = torch.from_numpy(np.asarray(base_M_mmap[base_va_idx[i : i + 128]], dtype=np.float32)).to(device)
                av_c, lg_c, bn_c, _ = model.forward_with_bottleneck(X_va_cold_t[i : i + 128], mb)
                av_t, lg_t, bn_t, _ = model.forward_with_bottleneck(X_va_traj_t[i : i + 128], mb)
                va_av_c.append(av_c.cpu()); va_log_c.append(lg_c.cpu()); va_bin_c.append(bn_c.cpu())
                va_av_t.append(av_t.cpu()); va_log_t.append(lg_t.cpu()); va_bin_t.append(bn_t.cpu())

        sc_c, info_c = _eval_val_score(torch.cat(va_av_c).numpy(), torch.cat(va_log_c).numpy(), torch.cat(va_bin_c).numpy().reshape(-1))
        sc_t, _ = _eval_val_score(torch.cat(va_av_t).numpy(), torch.cat(va_log_t).numpy(), torch.cat(va_bin_t).numpy().reshape(-1))
        sc_ep = 0.5 * (sc_c + sc_t)
        if sc_ep > best_sc:
            best_sc = sc_ep
            best_dst = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
            no_imp = 0
        else:
            no_imp += 1
        print(f"  [SpecConformer v6.0] ep {ep + 1:2d}/{n_epochs} val_sc={sc_ep:.4f} (best={best_sc:.4f}) {info_c} [{time.perf_counter() - t0:.1f}s]", flush=True)
        model.load_state_dict(cur_st)
        if no_imp >= 6 and ep >= 10:
            print(f"  [SpecConformer v6.0] early stop at epoch {ep + 1}")
            break

    assert best_dst is not None
    model.load_state_dict(best_dst)
    model.eval().cpu()

    # Calibrate on val strictly (temp + binary Platt)
    va_av_l, va_lg_l, va_bn_l = [], [], []
    with torch.no_grad():
        for i in range(0, len(base_va_idx), 128):
            a_v, l_v, b_v, _ = model.forward_with_bottleneck(
                torch.from_numpy(base_X_cold[va_b][i : i + 128]),
                torch.from_numpy(np.asarray(base_M_mmap[base_va_idx[i : i + 128]], dtype=np.float32)),
            )
            va_av_l.append(a_v); va_lg_l.append(l_v); va_bn_l.append(b_v)
    va_log_cpu = torch.cat(va_lg_l, dim=0)
    va_bin_cpu = torch.cat(va_bn_l, dim=0)
    db_cal = calibrate_multitask_heads(
        model,
        va_log_cpu,
        torch.from_numpy(base_y_cls[va_b]),
        torch.from_numpy(va_en_rel),
        va_bin_cpu,
        torch.from_numpy(base_y_bin[va_b]),
    )
    print(f"Calibrated SpecConformerDualBranchNet on val: {db_cal}")

    out_onnx = models_dir / "dual_branch_fp32.onnx"
    export_dual_branch_onnx(model, out_onnx)

    # Verify strict PyTorch <-> ONNX parity (< 1e-4)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    rng_p = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(10):
        eg = rng_p.normal(0, 1.0, (1, 93)).astype(np.float32)
        mel = rng_p.normal(0, 1.0, (1, 3, 64, 251)).astype(np.float32)
        with torch.no_grad():
            av_pt, pr_pt, pb_pt = model(torch.from_numpy(eg), torch.from_numpy(mel))
        av_ox, pr_ox, pb_ox = sess.run(None, {"egemaps_93": eg, "logmel_8k": mel})
        max_diff = max(
            max_diff,
            float(np.max(np.abs(av_pt.numpy() - av_ox))),
            float(np.max(np.abs(pr_pt.numpy() - pr_ox))),
            float(np.max(np.abs(pb_pt.numpy() - pb_ox))),
        )
    assert max_diff < 1e-4, f"PyTorch<->ONNX parity violation: {max_diff}"
    print(f"Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.1f} MB) | max_abs_diff={max_diff:.2e} (<1e-4 PASS)")


if __name__ == "__main__":
    main()
