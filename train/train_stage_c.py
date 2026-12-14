"""Stage C End-to-End Student Training: Multi-Corpus + Offline SSL Teacher Knowledge Distillation.

Trains EQlizer v5.0 (Zero-ASR, CPU <500 ms SLA, ONNX FP32):
- Loads frozen base v7 multi-codec cache (`stage_c_base_M.npy` mmap) + external Stage C cache
  (`stage_c_ext_X.npy`, `stage_c_ext_M.npy` mmap from SUBESCO + MELD + URDU) + SSL teacher probes
  (`stage_c_teacher_probes.npz` from `audEERING wav2vec2-large-robust-12-ft-emotion-msp-dim`).
- Computes speaker-equalized population priors strictly on `split == 'train'`.
- Trains Tier-0 v5 (`tier0_egemaps_fp32.onnx`) & Dual-Branch v5 (`dual_branch_fp32.onnx`,
  bottleneck_dim=192, sanitize_features=True) via:
  * Base 5-class Logit-Adjusted CE, Circumplex A/V CCC, Binary Distress BCE, EO logit-gap,
    Speaker-paired margin (HI sad > HI neutral), HI 6-class aux, Masked Sentence GRL
  * External coarse 6-emotion aux head
  * Clean-teacher -> noisy-student distillation: L2-norm 1024-d cosine embedding matching,
    3-d [Arousal, Dominance, Valence] CCC+L1 matching, constrained 5-class KL & binary BCE KD
- Trains teacher-augmented Pitch/Codec-Sanitized HistGBDT 5-class & Binary ONNX models.
- Runs strictly `val`-only ensemble blend, Platt calibration, F0 guard, and Stage-1 entropy
  calibration, writing `models/ensemble_config.json`, `eval/dual_branch_results.json`, and
  `eval/tier0_results.json`.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import (
    NormaliserPriors,
    PriorClampedNormaliser,
    sanitize_egemaps_93_np,
    transform_speaker_corpus,
)
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import _normalized_entropy
from runtime.schemas import GateContext
from runtime.stream_engine import StreamingSession
from train.cache_and_train_all import (
    AGE_TO_ID,
    GENDER_TO_ID,
    HI_RAW_EMO_TO_ID,
    _apply_cls_adj,
    _apply_eg_channel_dropout,
    _blend_probs_5cls,
    _blend_raw_bin_logits,
    _compute_conditional_demo_weights,
    _fit_f0_cal_slope_val,
    _fit_temperature_5cls,
    _update_ema,
)
from train.export_gbdt_onnx import export_hgb_5class_onnx, export_hgb_binary_onnx
from train.train_fusion import (
    DualBranchAcousticNet,
    HindiEmotionAuxHead,
    MaskedSentenceAdversary,
    TeacherADVHead,
    TeacherEmbedProjector,
    Tier0EGemapsMLP,
    balanced_masked_ce_loss,
    binary_distress_loss,
    calibrate_multitask_heads,
    ccc_loss,
    cosine_distill_loss,
    equal_opportunity_logit_gap_loss,
    export_dual_branch_onnx,
    export_tier0_onnx,
    fit_platt_1d,
    ganin_lambda,
    kl_distill_5cls_loss,
    logit_adjusted_ce_loss,
    speaker_paired_margin_loss,
    spec_augment_logmel,
)

EXT_EMO_TO_ID = {
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "disgust": 3,
    "fearful": 4,
    "sad": 5,
}


def _hi_4class_uar(probs_np: np.ndarray, y_gt: np.ndarray) -> float:
    p4 = np.stack([probs_np[:, 0], probs_np[:, 2], probs_np[:, 1], probs_np[:, 3] + probs_np[:, 4]], axis=-1)
    pred4 = p4.argmax(-1)
    gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
    gt4 = np.array([gt_map.get(int(c), 0) for c in y_gt], dtype=np.int64)
    return unweighted_average_recall(gt4, pred4, 4)[0]


def _load_teacher_aligned(
    probes_path: Path, clip_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    td = np.load(probes_path, allow_pickle=False)
    t_ids = td["clip_ids"].tolist()
    id_to_pos = {str(cid): i for i, cid in enumerate(t_ids)}

    embs_src = td["embs_norm"]
    adv_src = td["adv_scaled"]
    p5_src = td["p5_constrained"]
    p5m_src = td["p5_mask"]
    pb_src = td["pbin_constrained"]

    n = len(clip_ids)
    has_t = np.zeros(n, dtype=np.float32)
    embs = np.zeros((n, embs_src.shape[1]), dtype=np.float32)
    adv = np.zeros((n, 3), dtype=np.float32)
    p5 = np.zeros((n, 5), dtype=np.float32)
    p5m = np.zeros(n, dtype=np.float32)
    pbin = np.full(n, -1.0, dtype=np.float32)

    for i, cid in enumerate(clip_ids):
        pos = id_to_pos.get(cid)
        if pos is not None:
            has_t[i] = 1.0
            embs[i] = embs_src[pos].astype(np.float32)
            adv[i] = adv_src[pos].astype(np.float32)
            p5[i] = p5_src[pos].astype(np.float32)
            p5m[i] = float(p5m_src[pos])
            pbin[i] = float(pb_src[pos])
    return has_t, embs, adv, p5, p5m, pbin


def _calibrate_stage1_entropy_val(root: Path, n_calls_per_class: int = 24) -> tuple[float, float]:
    """Measure val streaming non-distress norm_entropy and distress p10 to calibrate Stage-1 guard."""
    from eval.sweep_operating_point import _collect_val_traces

    traces = _collect_val_traces(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        n_calls_per_class=n_calls_per_class,
        clips_per_call=8,
    )
    ne_nd, pd_d = [], []
    for ct, onset, obs_seq in traces:
        for o in obs_seq:
            if o.voiced_ratio >= 0.15 and o.snr_db >= 5.0:
                ne = _normalized_entropy(o.probs)
                pd = o.distress_prob if o.distress_prob is not None else o.probs[4]
                if ct == "non_distress" or (onset is not None and o.t_sec <= onset):
                    ne_nd.append(ne)
                else:
                    pd_d.append(pd)

    q985 = float(np.quantile(ne_nd, 0.985)) if ne_nd else 0.96
    cal_max_ent = round(float(np.clip(np.ceil(q985 * 100.0) / 100.0, 0.90, 0.98)), 2)
    q10 = float(np.quantile(pd_d, 0.10)) if pd_d else 0.05
    cal_floor = round(float(np.clip(np.floor(q10 * 100.0) / 100.0, 0.03, 0.08)), 2)
    print(f"Val streaming Stage-1 entropy calibration: q98.5={q985:.4f} -> max_norm_entropy={cal_max_ent:.2f}, distress_p10={q10:.4f} -> floor={cal_floor:.2f}")
    return cal_max_ent, cal_floor


def compute_winsorized_priors(
    X_raw: np.ndarray,
    prior_w: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> NormaliserPriors:
    """Compute weighted population priors after train-split percentile winsorization (prevents openSMILE stddevNorm spikes)."""
    x = np.asarray(X_raw, dtype=np.float32)
    w = np.asarray(prior_w, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    lo = np.percentile(x, low_pct, axis=0)
    hi = np.percentile(x, high_pct, axis=0)
    x_win = np.clip(x, lo, hi).astype(np.float32)
    mu_pop = np.sum(x_win * w[:, None], axis=0).astype(np.float32)
    var_pop = np.sum(((x_win - mu_pop[None, :]) ** 2) * w[:, None], axis=0)
    sig_pop = np.maximum(np.sqrt(var_pop), 1e-4).astype(np.float32)
    return NormaliserPriors(mu_pop=mu_pop, sigma_pop=sig_pop)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage C student distillation training")
    ap.add_argument(
        "--commercial-clean",
        action="store_true",
        help="Exclude non-commercial external corpora (e.g. URDU) from external training rows.",
    )
    ap.add_argument(
        "--output-onnx",
        type=str,
        default="models/dual_branch_stage_c_fp32.onnx",
        help="Output path for the distilled Stage-C Dual-Branch ONNX graph.",
    )
    args, _ = ap.parse_known_args()

    root = Path(__file__).resolve().parents[1]
    proc_dir = root / "data" / "processed"
    models_dir = root / "models"
    eval_dir = root / "eval"
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. Load Base v7 Cache + External Stage C Cache + Teacher Probes
    # =========================================================================
    with (proc_dir / "manifest_frozen.csv").open("r", encoding="utf-8") as f:
        base_manifest = list(csv.DictReader(f))
    cd_base = np.load(proc_dir / "features_cache_8k.npz", allow_pickle=False)
    assert int(cd_base.get("schema_v", 0)) == 7, "Expected v7 base features cache!"
    base_X_raw = cd_base["X_raw"].astype(np.float32)
    base_m_idx = cd_base["manifest_indices"].astype(np.int32)
    del cd_base
    base_M_mmap = np.load(proc_dir / "stage_c_base_M.npy", mmap_mode="r")
    base_rows = [base_manifest[int(i)] for i in base_m_idx]

    with (proc_dir / "manifest_stage_c_ext.csv").open("r", encoding="utf-8") as f:
        ext_manifest = {r["clip_id"]: r for r in csv.DictReader(f)}
    ext_tr_ids_all = [str(x) for x in np.load(proc_dir / "stage_c_ext_train_ids.npy", allow_pickle=False).tolist()]
    ext_tr_rows_all = [ext_manifest[cid] for cid in ext_tr_ids_all]
    allowed_ext = ("SUBESCO",) if args.commercial_clean else ("SUBESCO", "URDU")
    keep_ext = np.array([r["corpus"] in allowed_ext for r in ext_tr_rows_all], dtype=bool)
    ext_orig_idx = np.flatnonzero(keep_ext)
    ext_tr_rows = [ext_tr_rows_all[i] for i in ext_orig_idx]
    ext_X_raw = np.load(proc_dir / "stage_c_ext_X.npy", allow_pickle=False).astype(np.float32)[ext_orig_idx]
    ext_M_mmap = np.load(proc_dir / "stage_c_ext_M.npy", mmap_mode="r")

    # Splits inside base
    base_splits = np.array([r["split"] for r in base_rows])
    base_corpora = np.array([r["corpus"] for r in base_rows])
    base_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in base_rows])
    base_spks = np.array([r["speaker_id"] for r in base_rows])
    base_genders = np.array([r["gender"] for r in base_rows])
    base_ages = np.array([r["age_band"] for r in base_rows])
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
    te_b = base_splits == "test"
    en_tr_b = tr_b & (base_corpora != "IITKGP-SEHSC")
    en_va_b = va_b & (base_corpora != "IITKGP-SEHSC")
    en_te_b = te_b & (base_corpora != "IITKGP-SEHSC")
    hi_te_b = te_b & (base_corpora == "IITKGP-SEHSC")

    base_tr_idx = np.flatnonzero(tr_b)
    base_va_idx = np.flatnonzero(va_b)
    en_te_idx = np.flatnonzero(en_te_b)
    hi_te_idx = np.flatnonzero(hi_te_b)

    # Combined train rows = base train (20,538) + external train (~9,500)
    n_base_tr = len(base_tr_idx)
    n_ext_tr = len(ext_tr_rows)
    n_tot_tr = n_base_tr + n_ext_tr
    tr_rows_all = [base_rows[i] for i in base_tr_idx] + ext_tr_rows
    tr_cids_all = [r["clip_id"] for r in tr_rows_all]
    tr_corpora = np.array([r["corpus"] for r in tr_rows_all])
    tr_spks = np.array([r["speaker_id"] for r in tr_rows_all])
    tr_genders = np.array([r["gender"] for r in tr_rows_all])
    tr_ages = np.array([r["age_band"] for r in tr_rows_all])
    tr_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in tr_rows_all])
    tr_y_cls = np.array([int(r["state_idx"]) for r in tr_rows_all], dtype=np.int64)
    tr_y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in tr_rows_all], dtype=np.float32)
    tr_y_sent = np.array([int(r["sentence_id"]) for r in tr_rows_all], dtype=np.int64)
    tr_is_fixed = np.array([int(r["is_fixed_sentence"]) for r in tr_rows_all], dtype=np.int64)
    tr_y_bin = np.concatenate([
        base_y_bin[base_tr_idx],
        np.array([float(r["binary_distress_target"]) for r in ext_tr_rows], dtype=np.float32),
    ])

    tr_X_raw_all = np.concatenate([base_X_raw[base_tr_idx], ext_X_raw], axis=0)

    # Base-anchored speaker-equalized priors strictly on train (85% base, 15% SUBESCO+URDU)
    base_spks_tr = tr_spks[:n_base_tr]
    ext_spks_tr = tr_spks[n_base_tr:]
    u_b, c_b = np.unique(base_spks_tr, return_counts=True)
    m_b = dict(zip(u_b, c_b))
    pw_b = np.array([1.0 / m_b[s] for s in base_spks_tr], dtype=np.float64)
    pw_b = 0.85 * (pw_b / pw_b.sum())
    u_e, c_e = np.unique(ext_spks_tr, return_counts=True)
    m_e = dict(zip(u_e, c_e))
    pw_e = np.array([1.0 / m_e[s] for s in ext_spks_tr], dtype=np.float64)
    pw_e = 0.15 * (pw_e / pw_e.sum())
    prior_w = np.concatenate([pw_b, pw_e], axis=0)
    priors = compute_winsorized_priors(tr_X_raw_all, prior_w)
    mu_pop, sig_pop = priors.mu_pop, priors.sigma_pop
    np.savez(models_dir / "priors_egemaps_8k.npz", mu_pop=mu_pop, sigma_pop=sig_pop)

    # Precompute cold-start & trajectory normalized 93-d eGeMAPS
    base_X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in base_X_raw], axis=0)
    base_X_traj = np.zeros_like(base_X_cold)
    base_X_traj[tr_b] = transform_speaker_corpus(base_X_raw[tr_b], base_spks[tr_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=42)
    base_X_traj[va_b] = transform_speaker_corpus(base_X_raw[va_b], base_spks[va_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=123)
    base_X_traj[te_b] = transform_speaker_corpus(base_X_raw[te_b], base_spks[te_b], priors, simulate_call_resets=True, reset_prob=0.25, seed=456)

    ext_X_cold = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in ext_X_raw], axis=0)
    ext_X_traj = transform_speaker_corpus(
        ext_X_raw, np.array([r["speaker_id"] for r in ext_tr_rows]), priors, simulate_call_resets=True, reset_prob=0.25, seed=777
    )
    tr_X_cold = np.concatenate([base_X_cold[base_tr_idx], ext_X_cold], axis=0)
    tr_X_traj = np.concatenate([base_X_traj[base_tr_idx], ext_X_traj], axis=0)

    base_X_cold_san = sanitize_egemaps_93_np(base_X_cold)
    base_X_traj_san = sanitize_egemaps_93_np(base_X_traj)
    tr_X_cold_san = np.concatenate([base_X_cold_san[base_tr_idx], sanitize_egemaps_93_np(ext_X_cold)], axis=0)
    tr_X_traj_san = np.concatenate([base_X_traj_san[base_tr_idx], sanitize_egemaps_93_np(ext_X_traj)], axis=0)

    # Load aligned teacher targets for all train rows
    probes_path = proc_dir / "stage_c_teacher_probes.npz"
    tr_has_t, tr_t_emb, tr_t_adv, tr_t_p5, tr_t_p5m, tr_t_pbin = _load_teacher_aligned(probes_path, tr_cids_all)
    print(f"Stage C Train Mix: base={n_base_tr}, ext={n_ext_tr}, total={n_tot_tr} | teacher coverage={tr_has_t.mean():.2%}")

    # Baseline #1 check
    ridge_a = Ridge(alpha=20.0).fit(base_X_traj[en_tr_b], base_y_av[en_tr_b, 0])
    ridge_v = Ridge(alpha=20.0).fit(base_X_traj[en_tr_b], base_y_av[en_tr_b, 1])
    logreg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(base_X_traj[en_tr_b], base_y_cls[en_tr_b])
    b_uar_traj, _ = unweighted_average_recall(base_y_cls[en_te_b], logreg.predict(base_X_traj[en_te_b]), 5)
    b_uar_cold, _ = unweighted_average_recall(base_y_cls[en_te_b], logreg.predict(base_X_cold[en_te_b]), 5)
    b_uar = max(b_uar_traj, b_uar_cold)
    b_ccc_a = concordance_correlation_coefficient(base_y_av[en_te_b, 0], np.clip(ridge_a.predict(base_X_cold[en_te_b]), -1.0, 1.0))
    b_ccc_v = concordance_correlation_coefficient(base_y_av[en_te_b, 1], np.clip(ridge_v.predict(base_X_cold[en_te_b]), -1.0, 1.0))
    print(f"Baseline #1 (LogReg EN test): traj UAR={b_uar_traj:.4f}, cold UAR={b_uar_cold:.4f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # EN priors for Menon Logit Adjustment
    counts = np.bincount(base_y_cls[en_tr_b], minlength=5).astype(np.float32)
    en_priors_np = np.maximum(counts, 1.0) / float(counts.sum())
    log_priors_np = np.log(en_priors_np).astype(np.float32)
    log_priors_t = torch.from_numpy(log_priors_np).to(device)

    # Sample weights & supervision masks across combined train set
    is_base_en = np.isin(tr_corpora, ["CREMA-D", "RAVDESS"])
    is_base_hi = tr_corpora == "IITKGP-SEHSC"
    is_ext = ~np.isin(tr_corpora, ["CREMA-D", "RAVDESS", "IITKGP-SEHSC"])
    is_hi_neu_anchor = is_base_hi & (tr_emos == "neutral")
    is_hi_ang_anchor = is_base_hi & np.isin(tr_emos, ["angry", "disgust"])

    sw_tr_np = np.ones(n_tot_tr, dtype=np.float32)
    base_subgroups = [f"{g}_{a}" for g, a in zip(tr_genders[:n_base_tr], tr_ages[:n_base_tr])]
    uniq_sg, sg_cnts = np.unique(base_subgroups, return_counts=True)
    sg_map = dict(zip(uniq_sg, sg_cnts))
    mean_sg = float(np.mean(sg_cnts))
    for k_i, sg in enumerate(base_subgroups):
        sw_tr_np[k_i] = float(np.clip(np.sqrt(mean_sg / max(sg_map[sg], 1)), 0.75, 1.75))

    sw_bin_base = _compute_conditional_demo_weights(
        tr_genders[:n_base_tr], tr_ages[:n_base_tr], tr_y_bin[:n_base_tr], tr_corpora[:n_base_tr], hi_weight=0.45
    )
    sw_bin_np = np.concatenate([sw_bin_base, np.full(n_ext_tr, 0.55, dtype=np.float32)], axis=0)

    cls5_mask_np = (is_base_en | is_hi_neu_anchor | is_hi_ang_anchor).astype(np.float32)
    hi_anchor_w = np.where(is_hi_neu_anchor, 0.75, np.where(is_hi_ang_anchor, 0.45, 1.0)).astype(np.float32)
    cls5_sw_np = sw_tr_np * hi_anchor_w

    hi_aux_mask_np = is_base_hi.astype(np.float32)
    ext_aux_mask_np = is_ext.astype(np.float32)
    y_hi_np = np.array([HI_RAW_EMO_TO_ID.get(e, 0) for e in tr_emos], dtype=np.int64)
    y_ext_np = np.array([EXT_EMO_TO_ID.get(e, 0) for e in tr_emos], dtype=np.int64)

    uniq_tr_s = sorted(set(tr_spks.tolist()))
    s_map = {s: i for i, s in enumerate(uniq_tr_s)}
    spk_int_np = np.array([s_map[s] for s in tr_spks], dtype=np.int64)
    gender_np = np.array([GENDER_TO_ID.get(g, -1) for g in tr_genders], dtype=np.int64)
    age_np = np.array([AGE_TO_ID.get(a, -1) for a in tr_ages], dtype=np.int64)

    hi_sad_np = (is_base_hi & (tr_emos == "sad")).astype(np.float32)
    hi_neu_np = (is_base_hi & (tr_emos == "neutral")).astype(np.float32)
    m_crema_np = ((tr_corpora == "CREMA-D") & (tr_is_fixed == 1)).astype(np.float32)
    m_iitkgp_np = ((tr_corpora == "IITKGP-SEHSC") & (tr_is_fixed == 1)).astype(np.float32)

    kd_w_np = np.where(is_ext, 0.55, 1.0).astype(np.float32)
    kd_cls_mask_np = ((tr_has_t > 0.5) & (tr_t_p5m > 0.5) & is_base_en).astype(np.float32)
    # Use base AV targets on EN base, teacher AV ([0,2] = Arousal, Valence) on external
    av_tgt_np = np.where(is_ext[:, None], tr_t_adv[:, [0, 2]], tr_y_av).astype(np.float32)
    av_mask_np = ((~is_base_hi) & ((~is_ext) | (tr_has_t > 0.5))).astype(np.float32)
    av_sw_np = np.where(is_ext, 0.45, 1.0).astype(np.float32)

    # Tensors
    X_tr_t = torch.from_numpy(tr_X_traj).to(device)
    y_cls_t = torch.from_numpy(tr_y_cls).to(device)
    y_bin_t = torch.from_numpy(tr_y_bin).to(device)
    sw_bin_t = torch.from_numpy(sw_bin_np).to(device)
    cls5_m_t = torch.from_numpy(cls5_mask_np).to(device)
    cls5_sw_t = torch.from_numpy(cls5_sw_np).to(device)
    hi_aux_m_t = torch.from_numpy(hi_aux_mask_np).to(device)
    ext_aux_m_t = torch.from_numpy(ext_aux_mask_np).to(device)
    y_hi_t = torch.from_numpy(y_hi_np).to(device)
    y_ext_t = torch.from_numpy(y_ext_np).to(device)
    spk_t = torch.from_numpy(spk_int_np).to(device)
    gen_t = torch.from_numpy(gender_np).to(device)
    age_t = torch.from_numpy(age_np).to(device)
    y_sent_t = torch.from_numpy(tr_y_sent).to(device)
    m_crema_t = torch.from_numpy(m_crema_np).to(device)
    m_iitkgp_t = torch.from_numpy(m_iitkgp_np).to(device)
    hi_sad_t = torch.from_numpy(hi_sad_np).to(device)
    hi_neu_t = torch.from_numpy(hi_neu_np).to(device)

    has_t_t = torch.from_numpy(tr_has_t).to(device)
    t_emb_t = torch.from_numpy(tr_t_emb).to(device)
    t_adv_t = torch.from_numpy(tr_t_adv).to(device)
    t_p5_t = torch.from_numpy(tr_t_p5).to(device)
    kd_cls_m_t = torch.from_numpy(kd_cls_mask_np).to(device)
    t_pbin_t = torch.from_numpy(tr_t_pbin).to(device)
    kd_w_t = torch.from_numpy(kd_w_np).to(device)
    av_tgt_t = torch.from_numpy(av_tgt_np).to(device)
    av_m_t = torch.from_numpy(av_mask_np).to(device)
    av_sw_t = torch.from_numpy(av_sw_np).to(device)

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
    va_a31_dis = va_en_rel & (base_y_cls[va_b] == 4) & (base_ages[va_b] == "31-50")
    va_a18_dis = va_en_rel & (base_y_cls[va_b] == 4) & (base_ages[va_b] == "18-30")

    def _eval_val_score(av_np: np.ndarray, cls_log_np: np.ndarray, bin_log_np: np.ndarray) -> float:
        ex = np.exp(cls_log_np - cls_log_np.max(axis=-1, keepdims=True))
        p_np = ex / np.sum(ex, axis=-1, keepdims=True)
        vu_en, per_en = unweighted_average_recall(base_y_cls[va_b][va_en_rel], p_np[va_en_rel].argmax(-1), 5)
        vc_en = 0.5 * (
            concordance_correlation_coefficient(base_y_av[va_b][va_en_rel, 0], av_np[va_en_rel, 0])
            + concordance_correlation_coefficient(base_y_av[va_b][va_en_rel, 1], av_np[va_en_rel, 1])
        )
        p_bin_v = 1.0 / (1.0 + np.exp(-np.clip(bin_log_np, -20.0, 20.0)))
        pr_auc = float(average_precision_score(va_bin_gt, p_bin_v[va_bin_valid])) if len(np.unique(va_bin_gt)) > 1 else 0.0
        ns_auc = float(roc_auc_score(va_hi_ns_y, p_bin_v[va_hi_ns])) if len(np.unique(va_hi_ns_y)) > 1 else 0.5
        va_hi_neu = va_hi_rel & (base_emos[va_b] == "neutral")
        neu_dis_rate = float(np.mean(p_np[va_hi_neu].argmax(-1) == 4)) if np.any(va_hi_neu) else 0.0
        res_rec = float(per_en.get(3, 0.0))
        str_rec = float(per_en.get(1, 0.0))
        grp_recs = [float(np.mean(p_bin_v[m] >= 0.35)) for m in (va_m_dis, va_f_dis) if np.any(m)]
        worst_grp = min(grp_recs) if grp_recs else 0.0
        return vu_en + 0.40 * vc_en + 0.65 * pr_auc + 0.45 * ns_auc + 0.20 * res_rec + 0.15 * str_rec + 0.25 * worst_grp - 0.30 * neu_dis_rate

    def _compute_batch_loss(
        av_p: torch.Tensor,
        cls_log: torch.Tensor,
        bin_log: torch.Tensor,
        z: torch.Tensor,
        idx_t: torch.Tensor,
        hi_aux_m: HindiEmotionAuxHead,
        ext_aux_m: HindiEmotionAuxHead,
        adv_en_m: MaskedSentenceAdversary,
        adv_hi_m: MaskedSentenceAdversary,
        emb_proj_m: TeacherEmbedProjector,
        adv_t_m: TeacherADVHead,
        lam: float,
    ) -> torch.Tensor:
        am = av_m_t[idx_t].bool()
        base_av_m = am & (idx_t < n_base_tr)
        ext_av_m = am & (idx_t >= n_base_tr)
        l_av_base = ccc_loss(av_p[base_av_m], av_tgt_t[idx_t][base_av_m]) if int(base_av_m.sum().item()) >= 4 else av_p.sum() * 0.0
        l_av_ext = ccc_loss(av_p[ext_av_m], av_tgt_t[idx_t][ext_av_m]) if int(ext_av_m.sum().item()) >= 4 else av_p.sum() * 0.0
        l_av = l_av_base + 0.40 * l_av_ext
        l_cls = logit_adjusted_ce_loss(
            cls_log, y_cls_t[idx_t], log_priors_t, cls5_m_t[idx_t],
            tau_la=0.68, sample_weights=cls5_sw_t[idx_t], label_smoothing=0.03,
        )
        l_hi = balanced_masked_ce_loss(hi_aux_m(z), y_hi_t[idx_t], hi_aux_m_t[idx_t], label_smoothing=0.05)
        l_ext = balanced_masked_ce_loss(ext_aux_m(z), y_ext_t[idx_t], ext_aux_m_t[idx_t], label_smoothing=0.05)
        # Hard binary supervision on base + soft distress constraints via KD below
        base_bin_tgt = torch.where(idx_t < n_base_tr, y_bin_t[idx_t], torch.full_like(y_bin_t[idx_t], -1.0))
        l_bin = binary_distress_loss(bin_log, base_bin_tgt, sample_weights=sw_bin_t[idx_t], pos_weight=2.0)
        l_eo = (
            equal_opportunity_logit_gap_loss(bin_log, y_bin_t[idx_t], gen_t[idx_t])
            + equal_opportunity_logit_gap_loss(bin_log, y_bin_t[idx_t], age_t[idx_t])
        )
        l_rank = speaker_paired_margin_loss(bin_log, spk_t[idx_t], hi_sad_t[idx_t], hi_neu_t[idx_t], margin=0.85)
        ce_en = F.cross_entropy(adv_en_m(z, lam), y_sent_t[idx_t].clamp(0, 11), reduction="none")
        l_adv_en = (ce_en * m_crema_t[idx_t]).sum() / m_crema_t[idx_t].sum().clamp(min=1.0)
        ce_hi = F.cross_entropy(adv_hi_m(z, lam), y_sent_t[idx_t].clamp(0, 14), reduction="none")
        l_adv_hi = (ce_hi * m_iitkgp_t[idx_t]).sum() / m_iitkgp_t[idx_t].sum().clamp(min=1.0)

        # SSL Knowledge Distillation Losses (base + external)
        tm = has_t_t[idx_t] > 0.5
        if torch.any(tm):
            l_emb_kd = cosine_distill_loss(emb_proj_m(z[tm]), t_emb_t[idx_t][tm], sample_weights=kd_w_t[idx_t][tm])
            pred_adv3 = adv_t_m(z[tm])
            tgt_adv3 = t_adv_t[idx_t][tm]
            l_adv_kd = 0.6 * ccc_loss(pred_adv3, tgt_adv3) + 0.4 * F.smooth_l1_loss(pred_adv3, tgt_adv3)
        else:
            l_emb_kd = z.sum() * 0.0
            l_adv_kd = z.sum() * 0.0
        l_kl5 = kl_distill_5cls_loss(cls_log, t_p5_t[idx_t], kd_cls_m_t[idx_t], temp=2.0, sample_weights=kd_w_t[idx_t])
        # Constrained soft binary distillation across base + external
        kd_bin_w = sw_bin_t[idx_t] * kd_w_t[idx_t]
        l_bin_kd = binary_distress_loss(bin_log, t_pbin_t[idx_t], sample_weights=kd_bin_w, pos_weight=1.5)

        return (
            l_av_base
            + 0.25 * l_av_ext
            + 1.35 * l_cls
            + 0.40 * l_hi
            + 0.35 * l_ext
            + 1.25 * l_bin
            + 0.35 * l_eo
            + 0.35 * l_rank
            + 0.15 * (l_adv_en + l_adv_hi)
            + 0.45 * l_emb_kd
            + 0.30 * l_adv_kd
            + 0.20 * l_kl5
            + 0.45 * l_bin_kd
        )

    # =========================================================================
    # 2. Train Tier-0 v5 (Distilled eGeMAPS 93-d GLU MLP)
    # =========================================================================
    print(f"\nTraining Tier-0 v5 (Stage C distilled) on {n_tot_tr} rows ({device})...")
    torch.manual_seed(42)
    t0_model = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5, sanitize_features=True).to(device)
    t0_hi_aux = HindiEmotionAuxHead(bottleneck_dim=128, n_classes=6).to(device)
    t0_ext_aux = HindiEmotionAuxHead(bottleneck_dim=128, n_classes=6).to(device)
    t0_adv_en = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
    t0_adv_hi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
    t0_emb_proj = TeacherEmbedProjector(bottleneck_dim=128, teacher_dim=1024).to(device)
    t0_adv_head = TeacherADVHead(bottleneck_dim=128).to(device)

    opt_t0 = torch.optim.AdamW(
        list(t0_model.parameters()) + list(t0_hi_aux.parameters()) + list(t0_ext_aux.parameters())
        + list(t0_adv_en.parameters()) + list(t0_adv_hi.parameters())
        + list(t0_emb_proj.parameters()) + list(t0_adv_head.parameters()),
        lr=1.2e-3,
        weight_decay=1.5e-2,
    )
    sched_t0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t0, T_max=36)
    t0_ema = {k: v.detach().clone() for k, v in t0_model.state_dict().items()}
    best_s, best_st = -999.0, None
    for ep in range(36):
        for m in (t0_model, t0_hi_aux, t0_ext_aux, t0_adv_en, t0_adv_hi, t0_emb_proj, t0_adv_head):
            m.train()
        lam = ganin_lambda(ep / 35.0, max_lam=0.20)
        perm = torch.randperm(n_tot_tr, device=device)
        for i in range(0, n_tot_tr, 128):
            idx = perm[i : i + 128]
            if len(idx) < 4:
                continue
            x_b = _apply_eg_channel_dropout(X_tr_t[idx], p_mic=0.15)
            av_p, cls_log, bin_log, z = t0_model.forward_with_bottleneck(x_b)
            loss = _compute_batch_loss(
                av_p, cls_log, bin_log, z, idx,
                t0_hi_aux, t0_ext_aux, t0_adv_en, t0_adv_hi, t0_emb_proj, t0_adv_head, lam,
            )
            opt_t0.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(t0_model.parameters(), 1.0)
            opt_t0.step()
            _update_ema(t0_ema, t0_model)
        sched_t0.step()

        cur_st = copy.deepcopy(t0_model.state_dict())
        t0_model.load_state_dict(t0_ema); t0_model.eval()
        with torch.no_grad():
            av_c, log_c, bin_c, _ = t0_model.forward_with_bottleneck(X_va_cold_t)
            av_t, log_t, bin_t, _ = t0_model.forward_with_bottleneck(X_va_traj_t)
        sc = 0.5 * (
            _eval_val_score(av_c.cpu().numpy(), log_c.cpu().numpy(), bin_c.cpu().numpy().reshape(-1))
            + _eval_val_score(av_t.cpu().numpy(), log_t.cpu().numpy(), bin_t.cpu().numpy().reshape(-1))
        )
        if sc > best_s:
            best_s = sc
            best_st = {k: v.detach().cpu().clone() for k, v in t0_ema.items()}
        t0_model.load_state_dict(cur_st)

    t0_model.load_state_dict(best_st)
    t0_model.eval().cpu()
    with torch.no_grad():
        _, lv0, bv0, _ = t0_model.forward_with_bottleneck(torch.from_numpy(base_X_cold[va_b]))
    t0_cal = calibrate_multitask_heads(
        t0_model, lv0, torch.from_numpy(base_y_cls[va_b]), torch.from_numpy(va_en_rel), bv0, torch.from_numpy(base_y_bin[va_b])
    )
    t0_onnx = export_tier0_onnx(t0_model, models_dir / "tier0_egemaps_fp32.onnx")

    with torch.no_grad():
        av_te0, p_te0, pb_te0 = t0_model(torch.from_numpy(base_X_cold[en_te_b]))
        _, p_te0_t, _ = t0_model(torch.from_numpy(base_X_traj[en_te_b]))
        _, hi_p_te0, hi_pb_te0 = t0_model(torch.from_numpy(base_X_cold[hi_te_b]))
    t0_cls = p_te0.numpy().argmax(-1)
    t0_uar, t0_per = unweighted_average_recall(base_y_cls[en_te_b], t0_cls, 5)
    t0_uar_traj, _ = unweighted_average_recall(base_y_cls[en_te_b], p_te0_t.numpy().argmax(-1), 5)
    t0_ca = concordance_correlation_coefficient(base_y_av[en_te_b, 0], av_te0[:, 0].numpy())
    t0_cv = concordance_correlation_coefficient(base_y_av[en_te_b, 1], av_te0[:, 1].numpy())
    t0_pb_np = pb_te0.numpy().reshape(-1)
    t0_gt_bin = (base_y_cls[en_te_b] == 4).astype(np.int64)
    t0_pr_auc = float(average_precision_score(t0_gt_bin, t0_pb_np))
    t0_auroc = float(roc_auc_score(t0_gt_bin, t0_pb_np))
    _, t0_lo, t0_hi = speaker_bootstrap_ci(
        base_y_cls[en_te_b], t0_cls, base_spks[en_te_b], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )
    hi_valid_te = base_y_bin[hi_te_b] >= 0.0
    hi_gt_te = (base_y_bin[hi_te_b][hi_valid_te] >= 0.5).astype(np.int64)
    t0_hi_uar4 = _hi_4class_uar(hi_p_te0.numpy(), base_y_cls[hi_te_b])
    t0_hi_pb = hi_pb_te0.numpy().reshape(-1)
    t0_hi_auroc = float(roc_auc_score(hi_gt_te, t0_hi_pb[hi_valid_te]))
    t0_hi_prauc = float(average_precision_score(hi_gt_te, t0_hi_pb[hi_valid_te]))

    t0_res = {
        "stage": "stage_c_v5.1",
        "n_train": n_tot_tr, "n_train_base": n_base_tr, "n_train_ext": n_ext_tr,
        "n_val": int(va_b.sum()), "n_test": int(en_te_b.sum() + hi_te_b.sum()),
        "n_test_en": int(en_te_b.sum()), "n_test_hi": int(hi_te_b.sum()),
        "temperature": t0_cal["temperature"], "calibration": t0_cal, "onnx_path": t0_onnx.relative_to(root).as_posix(),
        "baseline_egemaps_ridge": {"arousal_ccc": round(b_ccc_a, 4), "valence_ccc": round(b_ccc_v, 4), "uar_5class": round(b_uar, 4)},
        "tier0_egemaps_mlp_grl": {
            "arousal_ccc": round(t0_ca, 4), "valence_ccc": round(t0_cv, 4),
            "uar_5class": round(t0_uar, 4), "uar_5class_traj": round(t0_uar_traj, 4),
            "uar_speaker_ci95": [round(t0_lo, 4), round(t0_hi, 4)],
            "binary_distress_pr_auc": round(t0_pr_auc, 4),
            "binary_distress_auroc": round(t0_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in t0_per.items()},
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(t0_hi_uar4, 4),
            "binary_distress_auroc": round(t0_hi_auroc, 4),
            "binary_distress_pr_auc": round(t0_hi_prauc, 4),
        },
    }
    (eval_dir / "tier0_results.json").write_text(json.dumps(t0_res, indent=2), encoding="utf-8")
    print("TIER-0 v5.0:", json.dumps(t0_res["tier0_egemaps_mlp_grl"], indent=2), flush=True)

    # =========================================================================
    # 3. Train Dual-Branch v5 (bottleneck_dim=192 + mmap mels + SSL Distilled)
    # =========================================================================
    def _load_tr_mel_batch(idx_np: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx_np), 3, 64, 251), dtype=np.float32)
        m_b = idx_np < n_base_tr
        if np.any(m_b):
            out[m_b] = np.asarray(base_M_mmap[base_tr_idx[idx_np[m_b]]], dtype=np.float32)
        if np.any(~m_b):
            out[~m_b] = np.asarray(ext_M_mmap[ext_orig_idx[idx_np[~m_b] - n_base_tr]], dtype=np.float32)
        return out

    print(f"\nTraining Dual-Branch v5.1 (bottleneck=192, SSL distilled SUBESCO+URDU) on {n_tot_tr} rows ({device})...")
    torch.manual_seed(42)
    db_model = DualBranchAcousticNet(
        egemaps_dim=93, in_mel_channels=3, bottleneck_dim=192, n_classes=5, sanitize_features=True
    ).to(device)
    db_hi_aux = HindiEmotionAuxHead(bottleneck_dim=192, n_classes=6).to(device)
    db_ext_aux = HindiEmotionAuxHead(bottleneck_dim=192, n_classes=6).to(device)
    db_adv_en = MaskedSentenceAdversary(bottleneck_dim=192, n_sentences=12).to(device)
    db_adv_hi = MaskedSentenceAdversary(bottleneck_dim=192, n_sentences=15).to(device)
    db_emb_proj = TeacherEmbedProjector(bottleneck_dim=192, teacher_dim=1024).to(device)
    db_adv_head = TeacherADVHead(bottleneck_dim=192).to(device)

    opt_db = torch.optim.AdamW(
        list(db_model.parameters()) + list(db_hi_aux.parameters()) + list(db_ext_aux.parameters())
        + list(db_adv_en.parameters()) + list(db_adv_hi.parameters())
        + list(db_emb_proj.parameters()) + list(db_adv_head.parameters()),
        lr=1.1e-3,
        weight_decay=2.0e-2,
    )
    n_ep_db = 18
    sched_db = torch.optim.lr_scheduler.CosineAnnealingLR(opt_db, T_max=max(n_ep_db - 2, 1))
    scaler_db = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    db_ema = {k: v.detach().clone() for k, v in db_model.state_dict().items()}

    best_ds, best_dst = -999.0, None
    no_imp = 0
    t_db0 = time.perf_counter()
    for ep in range(n_ep_db):
        if ep < 2:
            for pg in opt_db.param_groups:
                pg["lr"] = 1.1e-3 * float(ep + 1) / 2.0
        for m in (db_model, db_hi_aux, db_ext_aux, db_adv_en, db_adv_hi, db_emb_proj, db_adv_head):
            m.train()
        lam = ganin_lambda(ep / max(n_ep_db - 1, 1), max_lam=0.20)
        perm = np.random.default_rng(142 + ep).permutation(n_tot_tr)
        for i in range(0, n_tot_tr, 96):
            idx_np = perm[i : i + 96]
            if len(idx_np) < 4:
                continue
            idx_t = torch.from_numpy(idx_np).to(device)
            mel_b = spec_augment_logmel(torch.from_numpy(_load_tr_mel_batch(idx_np)).to(device))
            x_b = _apply_eg_channel_dropout(X_tr_t[idx_t], p_mic=0.15)
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                av_p, cls_log, bin_log, z = db_model.forward_with_bottleneck(x_b, mel_b)
                loss = _compute_batch_loss(
                    av_p, cls_log, bin_log, z, idx_t,
                    db_hi_aux, db_ext_aux, db_adv_en, db_adv_hi, db_emb_proj, db_adv_head, lam,
                )
            opt_db.zero_grad()
            scaler_db.scale(loss).backward()
            scaler_db.unscale_(opt_db)
            torch.nn.utils.clip_grad_norm_(db_model.parameters(), 1.0)
            scaler_db.step(opt_db)
            scaler_db.update()
            _update_ema(db_ema, db_model)
        if ep >= 2:
            sched_db.step()

        cur_st = copy.deepcopy(db_model.state_dict())
        db_model.load_state_dict(db_ema)
        db_model.eval()
        va_av_c, va_log_c, va_bin_c = [], [], []
        va_av_t, va_log_t, va_bin_t = [], [], []
        with torch.no_grad():
            for i in range(0, len(base_va_idx), 128):
                mb = torch.from_numpy(np.asarray(base_M_mmap[base_va_idx[i : i + 128]], dtype=np.float32)).to(device)
                av_c, lg_c, bn_c, _ = db_model.forward_with_bottleneck(X_va_cold_t[i : i + 128], mb)
                av_t, lg_t, bn_t, _ = db_model.forward_with_bottleneck(X_va_traj_t[i : i + 128], mb)
                va_av_c.append(av_c.cpu()); va_log_c.append(lg_c.cpu()); va_bin_c.append(bn_c.cpu())
                va_av_t.append(av_t.cpu()); va_log_t.append(lg_t.cpu()); va_bin_t.append(bn_t.cpu())
        sc_db = 0.5 * (
            _eval_val_score(torch.cat(va_av_c).numpy(), torch.cat(va_log_c).numpy(), torch.cat(va_bin_c).numpy().reshape(-1))
            + _eval_val_score(torch.cat(va_av_t).numpy(), torch.cat(va_log_t).numpy(), torch.cat(va_bin_t).numpy().reshape(-1))
        )
        if sc_db > best_ds:
            best_ds = sc_db
            best_dst = {k: v.detach().cpu().clone() for k, v in db_ema.items()}
            no_imp = 0
        else:
            no_imp += 1
        print(f"  [Dual-Branch v5.0] epoch {ep + 1:2d}/{n_ep_db} val_score={sc_db:.4f} best={best_ds:.4f} ({time.perf_counter() - t_db0:.1f}s)", flush=True)
        db_model.load_state_dict(cur_st)
        if no_imp >= 6 and ep >= 8:
            print(f"  [Dual-Branch v5.0] early stopping at epoch {ep + 1} (best={best_ds:.4f})")
            break

    db_model.load_state_dict(best_dst)
    db_model.eval().cpu()

    def _run_db_cpu(X_np: np.ndarray, global_idx: np.ndarray):
        av_l, lg_l, bn_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(X_np), 128):
                a_v, l_v, b_v, _ = db_model.forward_with_bottleneck(
                    torch.from_numpy(X_np[i : i + 128]),
                    torch.from_numpy(np.asarray(base_M_mmap[global_idx[i : i + 128]], dtype=np.float32)),
                )
                av_l.append(a_v); lg_l.append(l_v); bn_l.append(b_v)
        return torch.cat(av_l, dim=0), torch.cat(lg_l, dim=0), torch.cat(bn_l, dim=0)

    _, va_log_cpu, va_bin_cpu = _run_db_cpu(base_X_cold[va_b], base_va_idx)
    db_cal = calibrate_multitask_heads(
        db_model,
        va_log_cpu,
        torch.from_numpy(base_y_cls[va_b]),
        torch.from_numpy(va_en_rel),
        va_bin_cpu,
        torch.from_numpy(base_y_bin[va_b]),
    )
    out_onnx_path = Path(args.output_onnx)
    if not out_onnx_path.is_absolute():
        out_onnx_path = root / out_onnx_path
    db_onnx = export_dual_branch_onnx(db_model, out_onnx_path)

    # =========================================================================
    # 4. Teacher-Disambiguated HistGBDT ONNX Ensemble (v5.0)
    # =========================================================================
    print("Training teacher-disambiguated HistGBDT ONNX models...")
    hi_anchor_m = is_base_hi & np.isin(tr_emos, ["neutral", "angry", "disgust"])
    ext_valid_g5 = is_ext & (tr_has_t > 0.5) & (tr_t_p5m > 0.5)
    ext_hard_5 = tr_t_p5.argmax(-1)
    y_5_for_gbdt = np.where(is_ext, ext_hard_5, tr_y_cls).astype(np.int64)

    cand_gbdt5 = []
    for anchor_w, ext_w in ((0.35, 0.0), (0.35, 0.20), (0.35, 0.35)):
        m_tr = is_base_en | ((anchor_w > 0.0) & hi_anchor_m) | ((ext_w > 0.0) & ext_valid_g5)
        c_cnt = np.bincount(tr_y_cls[is_base_en], minlength=5).astype(np.float64)
        cw_map = c_cnt.sum() / (5.0 * np.maximum(c_cnt, 1.0))
        sw_g = cw_map[y_5_for_gbdt[m_tr]]
        w_dom = np.where(tr_corpora[m_tr] == "IITKGP-SEHSC", anchor_w, np.where(~np.isin(tr_corpora[m_tr], ["CREMA-D", "RAVDESS", "IITKGP-SEHSC"]), ext_w, 1.0))
        demo_w = _compute_conditional_demo_weights(
            tr_genders[m_tr], tr_ages[m_tr], tr_y_bin[m_tr], tr_corpora[m_tr], hi_weight=1.0
        ).astype(np.float64)
        sw_full = sw_g * w_dom * demo_w

        X_g5_tr = np.concatenate([tr_X_traj_san[m_tr], tr_X_cold_san[m_tr]], axis=0)
        y_g5_tr = np.concatenate([y_5_for_gbdt[m_tr], y_5_for_gbdt[m_tr]], axis=0)
        sw_g5_tr = np.concatenate([sw_full, sw_full], axis=0)

        clf5 = HistGradientBoostingClassifier(
            max_iter=280, max_depth=5, max_features=0.5, learning_rate=0.04,
            l2_regularization=5.0, min_samples_leaf=35, random_state=42,
        )
        clf5.fit(X_g5_tr, y_g5_tr, sample_weight=sw_g5_tr)
        p_va_c = clf5.predict_proba(base_X_cold_san[va_b])
        p_va_t = clf5.predict_proba(base_X_traj_san[va_b])
        u_c, per_c = unweighted_average_recall(base_y_cls[va_b][va_en_rel], p_va_c[va_en_rel].argmax(-1), 5)
        u_t, per_t = unweighted_average_recall(base_y_cls[va_b][va_en_rel], p_va_t[va_en_rel].argmax(-1), 5)
        uar_va = 0.5 * (u_c + u_t)
        res_va = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
        va_hi_neu_m = va_hi_rel & (base_emos[va_b] == "neutral")
        neu_calm_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
        neu_dis_va = float(np.mean(p_va_c[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
        val_obj = uar_va + 0.15 * res_va + 0.20 * neu_calm_va - 0.20 * neu_dis_va
        print(f"  [GBDT-5cls hi={anchor_w} ext={ext_w}] val_EN_UAR={uar_va:.4f} (res={res_va:.2%}) | obj={val_obj:.4f}")
        cand_gbdt5.append((val_obj, anchor_w, ext_w, clf5))

    cand_gbdt5.sort(key=lambda x: -x[0])
    best_anchor_w, best_ext5_w, hgb5 = cand_gbdt5[0][1], cand_gbdt5[0][2], cand_gbdt5[0][3]
    hgb5_va_logits = hgb5.decision_function(base_X_cold_san[va_b][va_en_rel])
    hgb5_temp = _fit_temperature_5cls(hgb5_va_logits, base_y_cls[va_b][va_en_rel], t_min=0.45)
    gbdt5_onnx = export_hgb_5class_onnx(hgb5, models_dir / "egemaps_gbdt_5cls.onnx", n_features=93, temperature=hgb5_temp)

    # Binary GBDT (zeroing 0, 40, 46, 52 + optional teacher-confident external rows)
    base_X_cold_bin_san = base_X_cold_san.copy()
    base_X_traj_bin_san = base_X_traj_san.copy()
    base_X_cold_bin_san[:, (0, 40, 46, 52)] = 0.0
    base_X_traj_bin_san[:, (0, 40, 46, 52)] = 0.0
    tr_X_cold_bin_san = tr_X_cold_san.copy()
    tr_X_traj_bin_san = tr_X_traj_san.copy()
    tr_X_cold_bin_san[:, (0, 40, 46, 52)] = 0.0
    tr_X_traj_bin_san[:, (0, 40, 46, 52)] = 0.0

    ext_bin_clean = is_ext & (tr_has_t > 0.5) & ((tr_t_pbin >= 0.65) | ((tr_t_pbin >= 0.0) & (tr_t_pbin <= 0.25)))
    y_bin_for_gbdt = np.where(is_ext, (tr_t_pbin >= 0.5).astype(np.float32), tr_y_bin)

    cand_gbdt_bin = []
    for hi_bw, ext_bw in ((0.0, 0.0), (0.0, 0.20), (0.25, 0.0), (0.25, 0.20)):
        bm = (is_base_en & (tr_y_bin >= 0.0)) | ((hi_bw > 0.0) & is_base_hi & (tr_y_bin >= 0.0)) | ((ext_bw > 0.0) & ext_bin_clean)
        y_bt = (y_bin_for_gbdt[bm] >= 0.5).astype(np.int64)
        pos_w_b = float((y_bt == 0).sum()) / max(float((y_bt == 1).sum()), 1.0)
        sw_demo_b = _compute_conditional_demo_weights(
            tr_genders[bm], tr_ages[bm], y_bin_for_gbdt[bm], tr_corpora[bm], hi_weight=max(hi_bw, 0.01)
        ).astype(np.float64)
        w_ext_b = np.where(~np.isin(tr_corpora[bm], ["CREMA-D", "RAVDESS", "IITKGP-SEHSC"]), ext_bw, 1.0)
        sw_b = sw_demo_b * w_ext_b * np.where(y_bt == 1, min(pos_w_b, 3.5), 1.0)

        X_gb_tr = np.concatenate([tr_X_traj_bin_san[bm], tr_X_cold_bin_san[bm]], axis=0)
        y_gb_tr = np.concatenate([y_bt, y_bt], axis=0)
        sw_gb_tr = np.concatenate([sw_b, sw_b], axis=0)

        clf_b = HistGradientBoostingClassifier(
            max_iter=240, max_depth=4, max_features=0.5, learning_rate=0.04,
            l2_regularization=5.0, min_samples_leaf=35, random_state=42,
        )
        clf_b.fit(X_gb_tr, y_gb_tr, sample_weight=sw_gb_tr)
        raw_va_b = clf_b.decision_function(base_X_cold_bin_san[va_b])
        td_b, bd_b, _, _ = fit_platt_1d(raw_va_b[va_bin_valid], va_bin_gt)
        p_va_b = 1.0 / (1.0 + np.exp(-np.clip(raw_va_b / td_b + bd_b, -20.0, 20.0)))
        en_pr = float(average_precision_score((base_y_cls[va_b][va_en_rel] == 4).astype(int), p_va_b[va_en_rel]))
        ns_auc_b = float(roc_auc_score(va_hi_ns_y, p_va_b[va_hi_ns])) if len(np.unique(va_hi_ns_y)) > 1 else 0.5
        thr_med = float(np.median(p_va_b[va_en_rel & (base_y_cls[va_b] == 4)]))
        m_r = float(np.mean(p_va_b[va_m_dis] >= thr_med)) if np.any(va_m_dis) else 0.0
        f_r = float(np.mean(p_va_b[va_f_dis] >= thr_med)) if np.any(va_f_dis) else 0.0
        a31_r = float(np.mean(p_va_b[va_a31_dis] >= thr_med)) if np.any(va_a31_dis) else 0.0
        a18_r = float(np.mean(p_va_b[va_a18_dis] >= thr_med)) if np.any(va_a18_dis) else 0.0
        b_obj = en_pr + 0.40 * ns_auc_b - 0.15 * abs(m_r - f_r) - 0.10 * abs(a31_r - a18_r)
        print(f"  [GBDT-bin hi={hi_bw} ext={ext_bw}] val_EN_PRAUC={en_pr:.4f} | HI_ns_AUC={ns_auc_b:.4f} | obj={b_obj:.4f}")
        cand_gbdt_bin.append((b_obj, hi_bw, ext_bw, clf_b, td_b, bd_b))

    cand_gbdt_bin.sort(key=lambda x: -x[0])
    best_hi_bw, best_ext_bw, hgb_bin, td_gb, bd_gb = (
        cand_gbdt_bin[0][1], cand_gbdt_bin[0][2], cand_gbdt_bin[0][3], cand_gbdt_bin[0][4], cand_gbdt_bin[0][5]
    )
    gbdt_bin_onnx = export_hgb_binary_onnx(hgb_bin, models_dir / "egemaps_gbdt_bin.onnx", n_features=93, temp=td_gb, bias=bd_gb)

    # =========================================================================
    # 5. Strictly Val-Only Ensemble Blend, Calibration & Entropy Calibration
    # =========================================================================
    def _softmax_np(l: np.ndarray, t: float = 1.0) -> np.ndarray:
        z = l / max(t, 0.1)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    _, va_lg_c, va_bn_c = _run_db_cpu(base_X_cold[va_b], base_va_idx)
    _, va_lg_t, va_bn_t = _run_db_cpu(base_X_traj[va_b], base_va_idx)
    p_db_va_c = _softmax_np(va_lg_c.numpy(), float(db_model.temperature.item()))
    p_db_va_t = _softmax_np(va_lg_t.numpy(), float(db_model.temperature.item()))
    pb_db_va_c = torch.sigmoid(va_bn_c / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)
    pb_db_va_t = torch.sigmoid(va_bn_t / db_model.distress_temp + db_model.distress_bias).numpy().reshape(-1)

    p_gb_va_c = _softmax_np(hgb5.decision_function(base_X_cold_san[va_b]), hgb5_temp)
    p_gb_va_t = _softmax_np(hgb5.decision_function(base_X_traj_san[va_b]), hgb5_temp)
    pb_gb_va_c = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(base_X_cold_bin_san[va_b]) / td_gb + bd_gb, -20.0, 20.0)))
    pb_gb_va_t = 1.0 / (1.0 + np.exp(-np.clip(hgb_bin.decision_function(base_X_traj_bin_san[va_b]) / td_gb + bd_gb, -20.0, 20.0)))

    log_priors_centered = log_priors_np - float(np.mean(log_priors_np))
    best_cls_cfg = ("linear", 0.25, 0.0, -999.0)
    va_hi_neu_m = va_hi_rel & (base_emos[va_b] == "neutral")
    for bmode in ("linear", "log_poe"):
        for wc in (0.0, 0.15, 0.25, 0.35, 0.45):
            pc_raw = _blend_probs_5cls(p_db_va_c, p_gb_va_c, wc, bmode)
            pt_raw = _blend_probs_5cls(p_db_va_t, p_gb_va_t, wc, bmode)
            for tau_post in (-0.25, 0.0):
                adj_vec = -tau_post * log_priors_centered
                pc = _apply_cls_adj(pc_raw, adj_vec)
                pt = _apply_cls_adj(pt_raw, adj_vec)
                uc, per_c = unweighted_average_recall(base_y_cls[va_b][va_en_rel], pc[va_en_rel].argmax(-1), 5)
                ut, per_t = unweighted_average_recall(base_y_cls[va_b][va_en_rel], pt[va_en_rel].argmax(-1), 5)
                u_en = 0.5 * (uc + ut)
                res_rec = 0.5 * (per_c.get(3, 0.0) + per_t.get(3, 0.0))
                str_rec = 0.5 * (per_c.get(1, 0.0) + per_t.get(1, 0.0))
                neu_calm = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 0)) if np.any(va_hi_neu_m) else 0.0
                neu_ang = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 2)) if np.any(va_hi_neu_m) else 0.0
                neu_dis = float(np.mean(pc[va_hi_neu_m].argmax(-1) == 4)) if np.any(va_hi_neu_m) else 0.0
                sc = u_en + 0.20 * res_rec + 0.15 * str_rec + 0.15 * neu_calm - 0.20 * neu_ang - 0.20 * neu_dis
                if sc > best_cls_cfg[3]:
                    best_cls_cfg = (bmode, wc, tau_post, sc)

    best_blend_mode, best_wc, best_tau_post, _ = best_cls_cfg
    cls_adj_bias = (-best_tau_post * log_priors_centered).astype(np.float64)

    best_wb, best_wb_sc = 0.25, -999.0
    for wb in (0.0, 0.15, 0.25, 0.40):
        lo_c = _blend_raw_bin_logits(pb_db_va_c, pb_gb_va_c, wb)
        lo_t = _blend_raw_bin_logits(pb_db_va_t, pb_gb_va_t, wb)
        bc = 1.0 / (1.0 + np.exp(-np.clip(lo_c, -20.0, 20.0)))
        bt = 1.0 / (1.0 + np.exp(-np.clip(lo_t, -20.0, 20.0)))
        pr_v = 0.5 * (
            float(average_precision_score(va_bin_gt, bc[va_bin_valid]))
            + float(average_precision_score(va_bin_gt, bt[va_bin_valid]))
        )
        ns_v = 0.5 * (
            float(roc_auc_score(va_hi_ns_y, bc[va_hi_ns]))
            + float(roc_auc_score(va_hi_ns_y, bt[va_hi_ns]))
        )
        thr_med = float(np.median(bc[va_en_rel & (base_y_cls[va_b] == 4)]))
        m_r = float(np.mean(bc[va_m_dis] >= thr_med)) if np.any(va_m_dis) else 0.0
        f_r = float(np.mean(bc[va_f_dis] >= thr_med)) if np.any(va_f_dis) else 0.0
        a31_r = float(np.mean(bc[va_a31_dis] >= thr_med)) if np.any(va_a31_dis) else 0.0
        a18_r = float(np.mean(bc[va_a18_dis] >= thr_med)) if np.any(va_a18_dis) else 0.0
        sc = pr_v + 0.45 * ns_v - 0.20 * abs(m_r - f_r) - 0.15 * abs(a31_r - a18_r)
        if sc > best_wb_sc:
            best_wb_sc = sc
            best_wb = wb

    lo_va_c = _blend_raw_bin_logits(pb_db_va_c, pb_gb_va_c, best_wb)
    lo_va_t = _blend_raw_bin_logits(pb_db_va_t, pb_gb_va_t, best_wb)
    f0_slope, f0_intercept = _fit_f0_cal_slope_val(lo_va_c, base_X_cold[va_b, 88], base_y_bin[va_b], va_bin_valid)
    lo_va_deb_c = lo_va_c - f0_slope * base_X_cold[va_b, 88] + f0_intercept
    lo_va_deb_t = lo_va_t - f0_slope * base_X_traj[va_b, 88] + f0_intercept
    lo_va_both = np.concatenate([lo_va_deb_c[va_bin_valid], lo_va_deb_t[va_bin_valid]], axis=0)
    gt_va_both = np.concatenate([va_bin_gt, va_bin_gt], axis=0)
    bin_post_temp, bin_post_bias, pre_br, post_br = fit_platt_1d(lo_va_both, gt_va_both)

    ens_cfg = {
        "model_version": "eqlizer-v5.2",
        "dsp_schema": "pcen_v2_8k",
        "w_gbdt_cls": round(best_wc, 4),
        "w_gbdt_bin": round(best_wb, 4),
        "gbdt5_hi_anchor_weight": best_anchor_w,
        "gbdt5_ext_weight": best_ext5_w,
        "gbdt5_temperature": round(hgb5_temp, 4),
        "gbdt_bin_hi_weight": best_hi_bw,
        "gbdt_bin_ext_weight": best_ext_bw,
        "gbdt_bin_platt_temp": round(td_gb, 4),
        "gbdt_bin_platt_bias": round(bd_gb, 4),
        "gbdt5_onnx": gbdt5_onnx.relative_to(root).as_posix(),
        "gbdt_bin_onnx": gbdt_bin_onnx.relative_to(root).as_posix(),
        "blend_mode": best_blend_mode,
        "bin_blend_mode": "log_poe",
        "gbdt5_runtime_temp_scale": 1.0,
        "feature_sanitizer": "v2_pitch_rel_codec_mask",
        "cls_logit_adj_bias": [round(float(x), 4) for x in cls_adj_bias.tolist()],
        "tau_post_logit_adj": round(best_tau_post, 4),
        "f0_cal_slope": f0_slope,
        "f0_cal_intercept": f0_intercept,
        "bin_post_temp": round(bin_post_temp, 4),
        "bin_post_bias": round(bin_post_bias, 4),
        "stage1_calibrated_max_norm_entropy": 0.97,
        "stage1_calibrated_entropy_abstain_floor": 0.05,
    }
    (models_dir / "ensemble_config.json").write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    cal_max_ent, cal_floor = _calibrate_stage1_entropy_val(root, n_calls_per_class=24)
    ens_cfg["stage1_calibrated_max_norm_entropy"] = cal_max_ent
    ens_cfg["stage1_calibrated_entropy_abstain_floor"] = cal_floor
    (models_dir / "ensemble_config.json").write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
    print(f"Post-blend Platt Brier {pre_br:.4f} -> {post_br:.4f}")

    # =========================================================================
    # 6. Evaluate Promoted v5.0 ONNX Ensemble on Held-Out Frozen TEST
    # =========================================================================
    pred_runtime = OnnxDualBranchPredictor(db_onnx, n_threads=4)

    def _eval_test_onnx(global_idx: np.ndarray, X_arr: np.ndarray):
        n_s = len(global_idx)
        av_o = np.zeros((n_s, 2), dtype=np.float32)
        p5_o = np.zeros((n_s, 5), dtype=np.float32)
        pb_o = np.zeros(n_s, dtype=np.float32)
        for k, gi in enumerate(global_idx):
            a, v, p5, pb = pred_runtime.predict_from_features(X_arr[k], np.asarray(base_M_mmap[gi], dtype=np.float32))
            av_o[k, 0] = a; av_o[k, 1] = v
            p5_o[k] = p5; pb_o[k] = pb
        return av_o, p5_o, pb_o

    db_av, p_ens_te_c, pb_ens_te_c = _eval_test_onnx(en_te_idx, base_X_cold[en_te_b])
    _, p_ens_te_t, _ = _eval_test_onnx(en_te_idx, base_X_traj[en_te_b])
    _, p_ens_hi_c, pb_ens_hi_c = _eval_test_onnx(hi_te_idx, base_X_cold[hi_te_b])

    te_av_c, te_lg_c, _ = _run_db_cpu(base_X_cold[en_te_b], en_te_idx)
    db_only_uar_c, db_only_per = unweighted_average_recall(base_y_cls[en_te_b], te_lg_c.numpy().argmax(-1), 5)
    p_gb_te_c = _softmax_np(hgb5.decision_function(base_X_cold_san[en_te_b]), hgb5_temp)
    gb5_uar_c, gb5_per_c = unweighted_average_recall(base_y_cls[en_te_b], p_gb_te_c.argmax(-1), 5)

    ens_cls_c = p_ens_te_c.argmax(-1)
    ens_cls_t = p_ens_te_t.argmax(-1)
    ens_uar_c, ens_per_c = unweighted_average_recall(base_y_cls[en_te_b], ens_cls_c, 5)
    ens_uar_t, _ = unweighted_average_recall(base_y_cls[en_te_b], ens_cls_t, 5)
    db_ca = concordance_correlation_coefficient(base_y_av[en_te_b, 0], db_av[:, 0])
    db_cv = concordance_correlation_coefficient(base_y_av[en_te_b, 1], db_av[:, 1])
    db_gt_bin = (base_y_cls[en_te_b] == 4).astype(np.int64)
    ens_pr_auc = float(average_precision_score(db_gt_bin, pb_ens_te_c))
    ens_auroc = float(roc_auc_score(db_gt_bin, pb_ens_te_c))
    _, ens_lo, ens_hi = speaker_bootstrap_ci(
        base_y_cls[en_te_b], ens_cls_c, base_spks[en_te_b], lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=500
    )

    ens_hi_uar4 = _hi_4class_uar(p_ens_hi_c, base_y_cls[hi_te_b])
    ens_hi_auroc = float(roc_auc_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    ens_hi_prauc = float(average_precision_score(hi_gt_te, pb_ens_hi_c[hi_valid_te]))
    hi_ns_te = np.isin(base_emos[hi_te_b], ["neutral", "sad"])
    hi_ns_y_te = (base_emos[hi_te_b][hi_ns_te] == "sad").astype(np.int64)
    ens_hi_ns_auroc = float(roc_auc_score(hi_ns_y_te, pb_ens_hi_c[hi_ns_te]))
    hi_neu_te = base_emos[hi_te_b] == "neutral"
    ens_hi_neu_dis = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 4))
    ens_hi_neu_calm = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 0))
    ens_hi_neu_ang = float(np.mean(p_ens_hi_c[hi_neu_te].argmax(-1) == 2))

    db_json_path = eval_dir / "dual_branch_results.json"
    old_lat = json.loads(db_json_path.read_text(encoding="utf-8")).get("latency_cpu_ms", {}) if db_json_path.exists() else {}
    db_res = {
        "stage": "stage_c_v5.1",
        "n_train": n_tot_tr, "n_train_base": n_base_tr, "n_train_ext": n_ext_tr,
        "n_val": int(va_b.sum()), "n_test": int(en_te_b.sum() + hi_te_b.sum()),
        "n_test_en": int(en_te_b.sum()), "n_test_hi": int(hi_te_b.sum()),
        "temperature": db_cal["temperature"], "calibration": db_cal,
        "onnx_path": db_onnx.relative_to(root).as_posix(),
        "ensemble_config": ens_cfg,
        "baseline_logreg_en_uar_cold": round(b_uar_cold, 4),
        "baseline_logreg_en_uar_traj": round(b_uar_traj, 4),
        "gbdt_standalone_en_uar": round(gb5_uar_c, 4),
        "gbdt_standalone_per_class": {str(k): round(v, 4) for k, v in gb5_per_c.items()},
        "dual_branch_standalone_en_uar": round(db_only_uar_c, 4),
        "dual_branch_standalone_per_class": {str(k): round(v, 4) for k, v in db_only_per.items()},
        "dual_branch_metrics": {
            "arousal_ccc": round(db_ca, 4), "valence_ccc": round(db_cv, 4),
            "uar_5class": round(ens_uar_c, 4), "uar_5class_traj": round(ens_uar_t, 4),
            "uar_speaker_ci95": [round(ens_lo, 4), round(ens_hi, 4)],
            "binary_distress_pr_auc": round(ens_pr_auc, 4),
            "binary_distress_auroc": round(ens_auroc, 4),
            "per_class_recall": {str(k): round(v, 4) for k, v in ens_per_c.items()},
            "distressed_recall_cls4": round(ens_per_c.get(4, 0.0), 4),
        },
        "iitkgp_hi_test": {
            "uar_4class_leakfree": round(ens_hi_uar4, 4),
            "binary_distress_auroc": round(ens_hi_auroc, 4),
            "binary_distress_pr_auc": round(ens_hi_prauc, 4),
            "sad_vs_neutral_auroc": round(ens_hi_ns_auroc, 4),
            "neutral_to_distressed_rate": round(ens_hi_neu_dis, 4),
            "neutral_to_calm_rate": round(ens_hi_neu_calm, 4),
            "neutral_to_angry_rate": round(ens_hi_neu_ang, 4),
        },
        "latency_cpu_ms": old_lat,
    }
    db_json_path.write_text(json.dumps(db_res, indent=2), encoding="utf-8")
    print("DUAL-BRANCH v5.0 + ENSEMBLE:", json.dumps(db_res, indent=2))


if __name__ == "__main__":
    main()
