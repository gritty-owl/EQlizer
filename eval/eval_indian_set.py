"""Held-Out Evaluation on the Indian Benchmark Suite (Promoted Dual-Branch v3 + GBDT Ensemble + Tier-0 v3):
1. 148-Clip Zero-Shot Consented Indian Debt-Collection Set (`local_audio/`: 7 unseen speakers, 6M + 1F, EN + HI, Matched-Text + Contradiction)
2. 720-Clip Held-Out Gender-Balanced `IITKGP-SEHSC` Hindi Test Split (4 unseen speakers: 2M + 2F, sessions 1..2, 15 fixed Hindi sentences)

Strictly unpooled per-corpus reporting (including unpooled time-reversed arousal r and abstention rate),
evaluating distress recall at the DEPLOYED operating point tau from `eval/operating_point_sweep.json`
alongside threshold-free AUROC and PR-AUC.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import speaker_bootstrap_ci, unweighted_average_recall
from runtime.audio_dsp import (
    SR_8K,
    SobbingSafeVADTracker,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    select_active_2_5s_window,
)
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, STATE_NAMES, WindowObservation
from train.run_tier0_pipeline import _load_wav_8k

STATE_TO_IDX = {s: i for i, s in enumerate(STATE_NAMES)}


def _load_deployed_gate_cfg(root: Path) -> GateConfig:
    return load_runtime_gate_config(
        root / "models",
        fallback_sweep_json=root / "eval" / "operating_point_sweep.json",
    )


def _load_indian_eval_rows(root: Path) -> list[dict]:
    """Load untouched `local_audio/` (148 clips) + held-out unseen `IITKGP-SEHSC` test clips."""
    rows: list[dict] = []

    meta_csv = root / "local_audio" / "meta.csv"
    with meta_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "source": "local_audio",
                    "clip_id": r["clip_name"],
                    "wav_abs": str(root / r["wav_path"]),
                    "speaker_token": r["speaker_token"],
                    "language": r["language"],
                    "gender": r["gender"],  # M / F
                    "clip_type": r["clip_type"],
                    "prompt_id": r["prompt_id"],
                    "raw_emotion": r["elicited_state"],
                    "elicited_state": r["elicited_state"],
                    "binary_distress_target": 1.0 if r["elicited_state"] == "distressed" else 0.0,
                }
            )

    manifest_csv = root / "data" / "processed" / "manifest_frozen.csv"
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["corpus"] == "IITKGP-SEHSC" and r["split"] == "test":
                    wav_p = Path(r["wav_path"])
                    if not wav_p.exists():
                        continue
                    emo = str(r.get("raw_emotion", "")).lower()
                    b_tgt = 1.0 if emo == "sad" else (-1.0 if emo == "fearful" else 0.0)
                    rows.append(
                        {
                            "source": "iitkgp_sehsc_test",
                            "clip_id": r["clip_id"],
                            "wav_abs": str(wav_p),
                            "speaker_token": r["speaker_id"],
                            "language": "HI",
                            "gender": "F" if r["gender"] == "female" else "M",
                            "clip_type": "matched_text_hi",
                            "prompt_id": f"IITKGP_S{r['sentence_id']}",
                            "raw_emotion": emo,
                            "elicited_state": r["state_label"],
                            "binary_distress_target": b_tgt,
                        }
                    )
    return rows


def _summarize_gender(
    yt: np.ndarray,
    p_cls: np.ndarray,
    p_dis: np.ndarray,
    y_bin: np.ndarray,
    spk_a: np.ndarray,
    gen_a: np.ndarray,
    deployed_tau: float,
    n_cls: int = 5,
) -> dict:
    m_mask = gen_a == "M"
    f_mask = gen_a == "F"
    m_uar, _ = unweighted_average_recall(yt[m_mask], p_cls[m_mask], n_cls) if np.any(m_mask) else (0.0, {})
    f_uar, _ = unweighted_average_recall(yt[f_mask], p_cls[f_mask], n_cls) if np.any(f_mask) else (0.0, {})
    m_pos = m_mask & (y_bin >= 0.5)
    f_pos = f_mask & (y_bin >= 0.5)
    m_dis_rec = float(np.mean(p_dis[m_pos] >= deployed_tau)) if np.any(m_pos) else 0.0
    f_dis_rec = float(np.mean(p_dis[f_pos] >= deployed_tau)) if np.any(f_pos) else 0.0
    m_val = m_mask & (y_bin >= 0.0)
    f_val = f_mask & (y_bin >= 0.0)
    m_auc = float(roc_auc_score((y_bin[m_val] >= 0.5).astype(int), p_dis[m_val])) if len(np.unique(y_bin[m_val] >= 0.5)) > 1 else 0.0
    f_auc = float(roc_auc_score((y_bin[f_val] >= 0.5).astype(int), p_dis[f_val])) if len(np.unique(y_bin[f_val] >= 0.5)) > 1 else 0.0
    n_m_spk = int(len(np.unique(spk_a[m_mask]))) if np.any(m_mask) else 0
    n_f_spk = int(len(np.unique(spk_a[f_mask]))) if np.any(f_mask) else 0
    return {
        "deployed_tau": round(deployed_tau, 4),
        "M_uar": round(m_uar, 4),
        "F_uar": round(f_uar, 4),
        "delta": round(abs(m_uar - f_uar), 4),
        "M_distress_recall_at_deployed_tau": round(m_dis_rec, 4),
        "F_distress_recall_at_deployed_tau": round(f_dis_rec, 4),
        "distress_recall_delta": round(abs(m_dis_rec - f_dis_rec), 4),
        "M_binary_auroc": round(m_auc, 4),
        "F_binary_auroc": round(f_auc, 4),
        "n_male_speakers": n_m_spk,
        "n_female_speakers": n_f_spk,
        "low_speaker_sample_warning": bool(n_m_spk < 3 or n_f_spk < 3),
    }


def run_indian_eval(root: Path) -> dict:
    rows = _load_indian_eval_rows(root)
    gate_cfg = _load_deployed_gate_cfg(root)
    deployed_tau = float(gate_cfg.tau_distress)

    mdir = root / "models"
    if (mdir / "dual_branch_fp32.onnx").exists() and (mdir / "ensemble_config.json").exists():
        stack = load_runtime_stack(mdir, n_threads=2)
        priors = stack.priors
        db_pred = stack.predictor
        ext = stack.egemaps_extractor
        gate_cfg = stack.gate_cfg
    else:
        priors_d = np.load(mdir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        db_pred = OnnxDualBranchPredictor(mdir / "dual_branch_fp32.onnx", n_threads=2)
        ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    t0_pred = OnnxTier0Predictor(mdir / "tier0_egemaps_fp32.onnx", n_threads=2)
    use_amr = has_amrnb_encoder()
    rng = np.random.default_rng(2026)

    cond_results: dict[str, dict] = {}
    csv_export_rows: list[dict] = []

    for cond in ("g711_alaw_8k", "amrnb_4.75k_babble10db"):
        y_true, y_bin, p_t0_cls, p_db_cls = [], [], [], []
        p_db_probs, p_db_bin = [], []
        a_db_fwd, a_db_rev = [], []
        sources, spks, langs, genders, clip_types, raw_emos = [], [], [], [], [], []
        abstain_flags, active_flags = [], []

        for r in rows:
            vad_f = SobbingSafeVADTracker(sr=SR_8K)
            vad_r = SobbingSafeVADTracker(sr=SR_8K)
            gate = SafetyGate(cfg=gate_cfg)

            x8 = _load_wav_8k(r["wav_abs"], apply_peak_norm=True)
            bp = apply_telephony_bandpass_8k(x8)
            if cond == "g711_alaw_8k":
                x_deg = g711_alaw_codec(bp)
            else:
                cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if use_amr else g711_alaw_codec(bp)
                x_deg = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)

            w8, w16 = select_active_2_5s_window(x_deg)
            w8_rev, w16_rev = select_active_2_5s_window(x_deg[::-1].copy())
            vm = vad_f.analyze_window(w8)
            vm_rev = vad_r.analyze_window(w8_rev)

            f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
            f88_rev = np.nan_to_num(ext.extract(w8_rev), nan=0.0)
            n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=(vm.voiced_ratio >= 0.15))
            n93_rev = PriorClampedNormaliser(priors).transform(f88_rev, is_voiced=(vm_rev.voiced_ratio >= 0.15))

            out0 = t0_pred.predict(w8, w16, n93)
            pr0 = out0[2]

            out1 = db_pred.predict(w8, w16, n93)
            a1, v1, pr1, bd1 = out1[0], out1[1], out1[2], (float(out1[3]) if len(out1) >= 4 else float(out1[2][4]))
            out1_rev = db_pred.predict(w8_rev, w16_rev, n93_rev)
            a1_rev = out1_rev[0]

            is_act = vm.voiced_ratio >= 0.15
            is_abs = False
            if is_act:
                dec = gate.decide(
                    WindowObservation(1.0, vm.voiced_ratio, vm.pause_ratio, vm.snr_db, a1, v1, pr1, distress_prob=bd1),
                    GateContext(call_id="IND-EVAL", borrower_token=r["speaker_token"]),
                )
                is_abs = "R-UNCERTAIN-AUDIO" in dec.reason_codes

            st_idx = STATE_TO_IDX[r["elicited_state"]]
            y_true.append(st_idx)
            y_bin.append(float(r["binary_distress_target"]))
            p_t0_cls.append(int(np.argmax(pr0)))
            p_db_cls.append(int(np.argmax(pr1)))
            p_db_probs.append(pr1)
            p_db_bin.append(bd1)
            a_db_fwd.append(a1)
            a_db_rev.append(a1_rev)
            sources.append(r["source"])
            spks.append(r["speaker_token"])
            langs.append(r["language"])
            genders.append(r["gender"])
            clip_types.append(r["clip_type"])
            raw_emos.append(r["raw_emotion"])
            active_flags.append(is_act)
            abstain_flags.append(is_abs)

            if cond == "g711_alaw_8k":
                csv_export_rows.append(
                    {
                        "source": r["source"],
                        "clip_id": r["clip_id"],
                        "speaker_token": r["speaker_token"],
                        "language": r["language"],
                        "gender": r["gender"],
                        "clip_type": r["clip_type"],
                        "prompt_id": r["prompt_id"],
                        "elicited_state": r["elicited_state"],
                        "elicited_state_idx": st_idx,
                        "snr_db": round(vm.snr_db, 2),
                        "voiced_ratio": round(vm.voiced_ratio, 3),
                        "db_arousal": round(a1, 4),
                        "db_valence": round(v1, 4),
                        "db_pred_state": STATE_NAMES[int(np.argmax(pr1))],
                        "db_p_distress_bin": round(bd1, 4),
                        **{f"db_p_{STATE_NAMES[i]}": round(pr1[i], 4) for i in range(5)},
                    }
                )

        yt = np.array(y_true, dtype=np.int64)
        yb = np.array(y_bin, dtype=np.float32)
        p0 = np.array(p_t0_cls, dtype=np.int64)
        p1 = np.array(p_db_cls, dtype=np.int64)
        pr1_a = np.array(p_db_probs, dtype=np.float32)
        bd1_a = np.array(p_db_bin, dtype=np.float32)
        af_a = np.array(a_db_fwd, dtype=np.float32)
        ar_a = np.array(a_db_rev, dtype=np.float32)
        src_a = np.array(sources)
        spk_a = np.array(spks)
        lang_a = np.array(langs)
        gen_a = np.array(genders)
        ctype_a = np.array(clip_types)
        remo_a = np.array(raw_emos)
        act_a = np.array(active_flags, dtype=bool)
        abs_a = np.array(abstain_flags, dtype=bool)

        # 1. Zero-shot local_audio (148 clips) full 5-class + binary distress metrics (unpooled!)
        loc_mask = src_a == "local_audio"
        loc_db_uar, loc_db_per = unweighted_average_recall(yt[loc_mask], p1[loc_mask], 5)
        loc_t0_uar, _ = unweighted_average_recall(yt[loc_mask], p0[loc_mask], 5)
        _, loc_lo, loc_hi = speaker_bootstrap_ci(
            yt[loc_mask], p1[loc_mask], spk_a[loc_mask], lambda a, b: unweighted_average_recall(a, b, 5)[0], n_boot=400
        )
        loc_cm = confusion_matrix(yt[loc_mask], p1[loc_mask], labels=[0, 1, 2, 3, 4]).tolist()
        loc_gt_bin = (yt[loc_mask] == 4).astype(np.int64)
        loc_auroc = float(roc_auc_score(loc_gt_bin, bd1_a[loc_mask]))
        loc_prauc = float(average_precision_score(loc_gt_bin, bd1_a[loc_mask]))
        loc_rev_r = float(pearsonr(af_a[loc_mask], ar_a[loc_mask]).statistic)
        loc_abs = float(np.sum(abs_a[loc_mask]) / max(int(np.sum(act_a[loc_mask])), 1))

        mt_mask = loc_mask & (ctype_a == "matched_text")
        co_mask = loc_mask & (ctype_a == "contradiction")
        mt_uar, _ = unweighted_average_recall(yt[mt_mask], p1[mt_mask], 5)
        co_acc = float(np.mean(p1[co_mask] == yt[co_mask])) if np.any(co_mask) else 0.0
        co_dis_rec = float(np.mean((p1[co_mask] == 4)[yt[co_mask] == 4])) if np.any(co_mask & (yt == 4)) else 0.0
        co_calm_rec = float(np.mean((p1[co_mask] == 0)[yt[co_mask] == 0])) if np.any(co_mask & (yt == 0)) else 0.0

        loc_en_uar, _ = unweighted_average_recall(yt[loc_mask & (lang_a == "EN")], p1[loc_mask & (lang_a == "EN")], 5)
        loc_hi_uar, _ = unweighted_average_recall(yt[loc_mask & (lang_a == "HI")], p1[loc_mask & (lang_a == "HI")], 5)

        # 2. IITKGP-SEHSC unseen test (4 speakers: 2M + 2F) leak-free 4-class + binary distress (unpooled!)
        iit_mask = src_a == "iitkgp_sehsc_test"
        iit_sub = None
        if np.any(iit_mask):
            pr_hi = pr1_a[iit_mask]
            p4_hi = np.stack([pr_hi[:, 0], pr_hi[:, 2], pr_hi[:, 1], pr_hi[:, 3] + pr_hi[:, 4]], axis=-1).argmax(-1)
            gt_map = {0: 0, 2: 1, 1: 2, 4: 3}
            gt4_hi = np.array([gt_map.get(int(c), 0) for c in yt[iit_mask]], dtype=np.int64)
            iit_uar4, iit_per4 = unweighted_average_recall(gt4_hi, p4_hi, 4)
            _, iit_lo, iit_hi = speaker_bootstrap_ci(
                gt4_hi, p4_hi, spk_a[iit_mask], lambda a, b: unweighted_average_recall(a, b, 4)[0], n_boot=400
            )
            hi_valid_b = iit_mask & (yb >= 0.0)
            hi_gt_b = (yb[hi_valid_b] >= 0.5).astype(np.int64)
            hi_auroc = float(roc_auc_score(hi_gt_b, bd1_a[hi_valid_b]))
            hi_prauc = float(average_precision_score(hi_gt_b, bd1_a[hi_valid_b]))
            hi_ns_m = iit_mask & np.isin(remo_a, ["neutral", "sad"])
            hi_ns_auc = float(roc_auc_score((remo_a[hi_ns_m] == "sad").astype(int), bd1_a[hi_ns_m]))
            hi_neu_dis = float(np.mean(p1[iit_mask & (remo_a == "neutral")] == 4))
            hi_rev_r = float(pearsonr(af_a[iit_mask], ar_a[iit_mask]).statistic)
            hi_abs = float(np.sum(abs_a[iit_mask]) / max(int(np.sum(act_a[iit_mask])), 1))
            names4 = ("calm_cooperative", "angry", "fear_stressed", "sad_distressed")
            iit_sub = {
                "n_clips": int(iit_mask.sum()),
                "n_speakers": int(len(np.unique(spk_a[iit_mask]))),
                "time_reversed_arousal_r": round(hi_rev_r, 4),
                "abstention_rate": round(hi_abs, 4),
                "dual_branch_uar_4class_leakfree": round(iit_uar4, 4),
                "uar_speaker_ci95": [round(iit_lo, 4), round(iit_hi, 4)],
                "per_class_recall_4class": {names4[k]: round(v, 4) for k, v in iit_per4.items()},
                "binary_distress_auroc": round(hi_auroc, 4),
                "binary_distress_pr_auc": round(hi_prauc, 4),
                "sad_vs_neutral_auroc": round(hi_ns_auc, 4),
                "neutral_to_distressed_rate": round(hi_neu_dis, 4),
                "gender_fairness": _summarize_gender(
                    gt4_hi, p4_hi, bd1_a[iit_mask], yb[iit_mask], spk_a[iit_mask], gen_a[iit_mask], deployed_tau, n_cls=4
                ),
            }

        ssl_name = getattr(db_pred, "ssl_onnx_name", None) or "ssl_pstn_6l_fp32.onnx"
        aux_name = getattr(db_pred, "aux_db_onnx_name", None) or "dual_branch_stage_c_fp32.onnx"
        if getattr(db_pred, "has_ssl_specialist", False) and getattr(db_pred, "has_gbdt_ensemble", False):
            model_label = f"dual_branch_fp32.onnx + {ssl_name} + egemaps_gbdt_onnx_ensemble"
        elif getattr(db_pred, "has_ssl_specialist", False):
            model_label = f"dual_branch_fp32.onnx + {ssl_name}"
        elif getattr(db_pred, "has_aux_dual_branch", False) and getattr(db_pred, "has_gbdt_ensemble", False):
            model_label = f"dual_branch_fp32.onnx + {aux_name} + egemaps_gbdt_onnx_ensemble"
        elif getattr(db_pred, "has_gbdt_ensemble", False):
            model_label = "dual_branch_fp32.onnx + egemaps_gbdt_onnx_ensemble"
        else:
            model_label = "dual_branch_fp32.onnx"
        cond_results[cond] = {
            "n_clips": len(rows),
            "n_speakers": int(len(np.unique(spk_a))),
            "promoted_model": model_label,
            "deployed_tau_distress": round(deployed_tau, 4),
            "local_audio_148_zero_shot": {
                "n_clips": int(loc_mask.sum()),
                "n_speakers": int(len(np.unique(spk_a[loc_mask]))),
                "time_reversed_arousal_r": round(loc_rev_r, 4),
                "abstention_rate": round(loc_abs, 4),
                "dual_branch_uar_5class": round(loc_db_uar, 4),
                "dual_branch_uar_speaker_ci95": [round(loc_lo, 4), round(loc_hi, 4)],
                "dual_branch_per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in loc_db_per.items()},
                "confusion_matrix_5x5": loc_cm,
                "binary_distress_auroc": round(loc_auroc, 4),
                "binary_distress_pr_auc": round(loc_prauc, 4),
                "tier0_uar_5class": round(loc_t0_uar, 4),
                "matched_text_140_uar": round(mt_uar, 4),
                "contradiction_8_accuracy": round(co_acc, 4),
                "contradiction_distress_recall": round(co_dis_rec, 4),
                "contradiction_calm_recall": round(co_calm_rec, 4),
                "language_fairness": {
                    "EN_uar": round(loc_en_uar, 4),
                    "HI_uar": round(loc_hi_uar, 4),
                    "delta": round(abs(loc_en_uar - loc_hi_uar), 4),
                },
                "gender_fairness": _summarize_gender(
                    yt[loc_mask], p1[loc_mask], bd1_a[loc_mask], yb[loc_mask], spk_a[loc_mask], gen_a[loc_mask], deployed_tau, n_cls=5
                ),
            },
            "iitkgp_hindi_unseen_2m2f": iit_sub,
        }

    out_csv = root / "data" / "processed" / "indian_eval_outputs.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_export_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_export_rows)

    out_json = root / "eval" / "indian_eval_results.json"
    out_json.write_text(json.dumps(cond_results, indent=2), encoding="utf-8")
    print(json.dumps(cond_results, indent=2))
    return cond_results


if __name__ == "__main__":
    run_indian_eval(Path(__file__).resolve().parents[1])
