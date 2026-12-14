"""Stage C Held-Out External Generalization Benchmark (SUBESCO, MELD Test, URDU).

Evaluates the promoted ONNX ensemble (`models/dual_branch_fp32.onnx` + GBDT) under unseen
G.711 A-law telephony (50% clean 28-36 dB + 50% noisy 8-16 dB) on:
- SUBESCO unseen 4 South Asian speakers (2F+2M): 4-class UAR, binary distress AUROC/PR-AUC, gender parity
- MELD official `test` dialogue clips: binary distress AUROC/PR-AUC, negative vs calm AUROC,
  Arousal/Valence CCC against MSP-Podcast teacher regression outputs
- URDU unseen speakers: 3-class UAR (`calm_cooperative`, `angry`) and non-distress calm/angry separation.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.degrade import degrade_g711_alaw_50_50
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _load_wav_8k


def _load_deployed_tau(root: Path, models_dir: Path | None = None) -> float:
    return float(
        load_runtime_gate_config(
            models_dir or (root / "models"),
            fallback_sweep_json=root / "eval" / "operating_point_sweep.json",
        ).tau_distress
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = root / "data" / "processed"
    models = root / "models"
    deployed_tau = _load_deployed_tau(root)

    with (proc / "manifest_stage_c_ext.csv").open("r", encoding="utf-8") as f:
        ext_rows = {r["clip_id"]: r for r in csv.DictReader(f) if r["split"] == "ext_test"}

    eval_npz = np.load(proc / "stage_c_ext_eval.npz", allow_pickle=False)
    clip_ids = [str(x) for x in eval_npz["clip_ids"].tolist()]
    X_raw = eval_npz["X_raw"].astype(np.float32)
    M_all = eval_npz["M_all"].astype(np.float32)

    teacher_map: dict[str, np.ndarray] = {}
    t_path = proc / "stage_c_teacher_probes.npz"
    if t_path.exists():
        td = np.load(t_path, allow_pickle=False)
        t_ids = td["clip_ids"].tolist()
        t_adv = td["adv_scaled"]
        for i, cid in enumerate(t_ids):
            teacher_map[str(cid)] = t_adv[i]

    if (models / "dual_branch_fp32.onnx").exists() and (models / "ensemble_config.json").exists():
        stack = load_runtime_stack(models, n_threads=2)
        priors = stack.priors
        pred = stack.predictor
        ext = stack.egemaps_extractor
    else:
        priors_d = np.load(models / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = OnnxDualBranchPredictor(models / "dual_branch_fp32.onnx", n_threads=2)
        ext = OpenSmileEGemapsExtractor(SR_8K)

    probs_5 = np.zeros((len(clip_ids), 5), dtype=np.float32)
    p_bin = np.zeros(len(clip_ids), dtype=np.float32)
    pred_av = np.zeros((len(clip_ids), 2), dtype=np.float32)
    use_ssl = bool(getattr(pred, "has_ssl_specialist", False))
    rng_ssl = np.random.default_rng(5026)
    aligned_ssl = False
    for i in range(len(clip_ids)):
        wav_path = ext_rows[clip_ids[i]]["wav_path"]
        if use_ssl and Path(wav_path).exists():
            aligned_ssl = True
            w8_s, w16_s = degrade_g711_alaw_50_50(
                _load_wav_8k(wav_path, apply_peak_norm=False),
                is_clean=(i % 2 == 0),
                rng=rng_ssl,
            )
            f88_s = np.nan_to_num(ext.extract(w8_s), nan=0.0)
            n93 = PriorClampedNormaliser(priors).transform(f88_s, is_voiced=True)
            a, v, pr, pb = pred.predict(w8_s, w16_s, n93)
        else:
            n93 = PriorClampedNormaliser(priors).transform(X_raw[i], is_voiced=True)
            a, v, pr, pb = pred.predict_from_features(n93, M_all[i])
        pred_av[i, 0] = a
        pred_av[i, 1] = v
        probs_5[i] = pr
        p_bin[i] = pb

    corpora = np.array([ext_rows[c]["corpus"] for c in clip_ids])
    raw_emos = np.array([str(ext_rows[c]["raw_emotion"]).lower() for c in clip_ids])
    spks = np.array([ext_rows[c]["speaker_id"] for c in clip_ids])
    genders = np.array([ext_rows[c]["gender"] for c in clip_ids])

    out: dict = {
        "deployed_tau": round(deployed_tau, 4),
        "branch_noise_alignment": "shared_waveform_aligned" if aligned_ssl else "cached_features_no_ssl",
        "corpora": {},
    }

    # 1. SUBESCO 4-class leak-free + binary distress + gender parity
    m_sub = corpora == "SUBESCO"
    if np.any(m_sub):
        pr = probs_5[m_sub]
        p4 = np.stack([pr[:, 0], pr[:, 2], pr[:, 1], pr[:, 3] + pr[:, 4]], axis=-1).argmax(-1)
        emo_sub = raw_emos[m_sub]
        gt4_map = {"neutral": 0, "happy": 0, "angry": 1, "disgust": 1, "fearful": 2, "sad": 3}
        gt4 = np.array([gt4_map[e] for e in emo_sub], dtype=np.int64)
        uar4, uar4_lo, uar4_hi = speaker_bootstrap_ci(
            gt4, p4, spks[m_sub], lambda yt, yp: unweighted_average_recall(yt, yp, 4)[0], n_boot=300
        )
        valid_b = np.isin(emo_sub, ["neutral", "happy", "angry", "disgust", "sad"])
        y_b = (emo_sub[valid_b] == "sad").astype(np.int64)
        pb_s = p_bin[m_sub]
        auroc_s = float(roc_auc_score(y_b, pb_s[valid_b]))
        prauc_s = float(average_precision_score(y_b, pb_s[valid_b]))
        f_m = (genders[m_sub] == "female") & (emo_sub == "sad")
        m_m = (genders[m_sub] == "male") & (emo_sub == "sad")
        f_rec = float(np.mean(pb_s[f_m] >= deployed_tau)) if np.any(f_m) else 0.0
        m_rec = float(np.mean(pb_s[m_m] >= deployed_tau)) if np.any(m_m) else 0.0
        out["corpora"]["SUBESCO_ext_test"] = {
            "n_clips": int(m_sub.sum()),
            "n_speakers": int(len(np.unique(spks[m_sub]))),
            "uar_4class_leakfree": round(uar4, 4),
            "uar_4class_ci95": [round(uar4_lo, 4), round(uar4_hi, 4)],
            "binary_distress_auroc": round(auroc_s, 4),
            "binary_distress_pr_auc": round(prauc_s, 4),
            "female_sad_recall_at_tau": round(f_rec, 4),
            "male_sad_recall_at_tau": round(m_rec, 4),
            "gender_distress_recall_delta": round(abs(f_rec - m_rec), 4),
        }

    # 2. MELD conversational test
    m_meld = corpora == "MELD"
    if np.any(m_meld):
        emo_m = raw_emos[m_meld]
        pb_m = p_bin[m_meld]
        pr_m = probs_5[m_meld]
        valid_bm = np.isin(emo_m, ["neutral", "happy", "angry", "disgust", "sad"])
        y_bm = (emo_m[valid_bm] == "sad").astype(np.int64)
        auroc_m = float(roc_auc_score(y_bm, pb_m[valid_bm]))
        prauc_m = float(average_precision_score(y_bm, pb_m[valid_bm]))
        # Negative-affect (anger/disgust/fear/sad) vs calm/joy score using 1 - p_calm
        neg_y = np.isin(emo_m, ["angry", "disgust", "fearful", "sad"]).astype(np.int64)
        neg_auroc = float(roc_auc_score(neg_y, 1.0 - pr_m[:, 0]))
        av_sub_i = [i for i in np.flatnonzero(m_meld) if clip_ids[i] in teacher_map]
        ccc_a = ccc_v = None
        if av_sub_i:
            t_arr = np.stack([teacher_map[clip_ids[i]] for i in av_sub_i], axis=0)
            ccc_a = round(concordance_correlation_coefficient(t_arr[:, 0], pred_av[av_sub_i, 0]), 4)
            ccc_v = round(concordance_correlation_coefficient(t_arr[:, 2], pred_av[av_sub_i, 1]), 4)
        out["corpora"]["MELD_ext_test"] = {
            "n_clips": int(m_meld.sum()),
            "binary_distress_auroc_sad": round(auroc_m, 4),
            "binary_distress_pr_auc_sad": round(prauc_m, 4),
            "neg_vs_calm_auroc": round(neg_auroc, 4),
            "teacher_arousal_ccc": ccc_a,
            "teacher_valence_ccc": ccc_v,
        }

    # 3. URDU unseen speakers (Neutral/Happy vs Angry)
    m_urdu = corpora == "URDU"
    if np.any(m_urdu):
        emo_u = raw_emos[m_urdu]
        pr_u = probs_5[m_urdu]
        y_ang = (emo_u == "angry").astype(np.int64)
        ang_auroc = float(roc_auc_score(y_ang, pr_u[:, 2] + pr_u[:, 1])) if len(np.unique(y_ang)) > 1 else 0.0
        calm_rec = float(np.mean(pr_u[emo_u != "angry"].argmax(-1) == 0)) if np.any(emo_u != "angry") else None
        ang_rec = float(np.mean(np.isin(pr_u[emo_u == "angry"].argmax(-1), [1, 2]))) if np.any(emo_u == "angry") else None
        out["corpora"]["URDU_ext_test"] = {
            "n_clips": int(m_urdu.sum()),
            "n_speakers": int(len(np.unique(spks[m_urdu]))),
            "angry_vs_calm_auroc": round(ang_auroc, 4) if len(np.unique(y_ang)) > 1 else None,
            "calm_recall": round(calm_rec, 4) if calm_rec is not None else None,
            "angry_stressed_recall": round(ang_rec, 4) if ang_rec is not None else None,
        }

    out_p = root / "eval" / "stage_c_external_eval.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
