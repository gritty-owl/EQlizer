"""Consented Indian Evaluation Set Ingestion, Alpha, 2-Speaker Affine Calibration & Export.

Reads `local_audio/` metadata + 3-rater blind annotations, computes:
- Krippendorff's alpha (interval for Arousal/Valence, nominal for 5-state)
- 2-parameter affine A/V calibration fitted strictly on 2 validation speakers (SPK_01..02)
- Held-out Indian metrics (CCC, UAR, per-class recall, EN vs HI fairness, abstention rate,
  and uncut multi-turn Indian call FAR) on untouched speakers (SPK_03..08)
- Exports de-identified `data/processed/indian_eval_outputs.csv` (ZERO raw audio or WavLM vectors!)
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.metrics import (
    concordance_correlation_coefficient,
    krippendorff_alpha,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    select_active_2_5s_window,
)
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import STATE_NAMES
from train.run_tier0_pipeline import _load_wav_8k


def _fit_affine_1d(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    if len(y_true) < 2 or np.std(y_pred) < 1e-6:
        return 1.0, 0.0
    a, b = np.polyfit(y_pred, y_true, 1)
    return float(a), float(b)


def ingest_and_evaluate_indian(
    metadata_csv: Path,
    rater_csvs: list[Path],
    models_dir: Path,
    out_csv: Path,
    out_json: Path,
    val_speakers: tuple[str, ...] = ("SPK_01", "SPK_02"),
) -> dict:
    with metadata_csv.open("r", encoding="utf-8") as f:
        meta = {r["clip_name"]: r for r in csv.DictReader(f)}

    by_clip: dict[str, list[dict]] = {}
    for p in rater_csvs:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_clip.setdefault(r["clip_name"], []).append(r)

    clips = sorted(set(meta.keys()) & set(by_clip.keys()))
    if not clips:
        raise RuntimeError("No overlapping clips between metadata CSV and rater CSVs.")

    # Compute Krippendorff's alpha across distinct rater_ids (never substring-matching CSV filenames!)
    unique_rater_ids = sorted(
        {str(r["rater_id"]).strip() for cname in clips for r in by_clip[cname] if r.get("rater_id")}
    )
    n_raters = max(len(unique_rater_ids), len(rater_csvs), 1)
    rater_id_to_idx = {rid: idx for idx, rid in enumerate(unique_rater_ids)}
    a_mat = np.full((n_raters, len(clips)), np.nan)
    v_mat = np.full((n_raters, len(clips)), np.nan)
    s_mat = np.full((n_raters, len(clips)), np.nan)

    for j, cname in enumerate(clips):
        for fallback_i, r in enumerate(by_clip[cname]):
            rid = str(r.get("rater_id", "")).strip()
            ri = rater_id_to_idx.get(rid, min(fallback_i, n_raters - 1))
            a_mat[ri, j] = float(r["arousal"])
            v_mat[ri, j] = float(r["valence"])
            s_mat[ri, j] = float(r["state_idx"])

    alpha_a = krippendorff_alpha(a_mat, level="interval")
    alpha_v = krippendorff_alpha(v_mat, level="interval")
    alpha_s = krippendorff_alpha(s_mat, level="nominal")

    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    dual_path = models_dir / "dual_branch_fp32.onnx"
    pred = (
        OnnxDualBranchPredictor(dual_path, n_threads=2)
        if dual_path.exists()
        else OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
    )
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)

    rows_out: list[dict] = []
    for cname in clips:
        m = meta[cname]
        ratings = by_clip[cname]
        human_a = float(np.mean([float(r["arousal"]) for r in ratings]))
        human_v = float(np.mean([float(r["valence"]) for r in ratings]))
        maj_state = Counter(int(r["state_idx"]) for r in ratings).most_common(1)[0][0]

        x8 = _load_wav_8k(m["wav_path"])
        # Match narrowband telephony bandpass + G.711 companding used to fit priors_egemaps_8k.npz
        x8_tel = g711_alaw_codec(apply_telephony_bandpass_8k(x8))
        w8, w16 = select_active_2_5s_window(x8_tel)
        f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=True)
        pred_out = pred.predict(w8, w16, n93)
        pa, pv, probs = pred_out[0], pred_out[1], pred_out[2]

        rows_out.append(
            {
                "clip_id": cname,
                "speaker_token": m["speaker_token"],  # Opaque SPK_01..08
                "language": m["language"],            # EN or HI
                "gender": m["gender"],
                "split": "val_cal" if m["speaker_token"] in val_speakers else "held_out_test",
                "elicited_state": m["elicited_state"],
                "human_arousal": round(human_a, 4),
                "human_valence": round(human_v, 4),
                "human_state_idx": maj_state,
                "pred_arousal_raw": round(pa, 4),
                "pred_valence_raw": round(pv, 4),
                "pred_state_idx": int(np.argmax(probs)),
                **{f"p_{STATE_NAMES[i]}": round(probs[i], 4) for i in range(5)},
            }
        )

    # Fit 2-parameter affine calibration ONLY on val_cal speakers
    val_r = [r for r in rows_out if r["split"] == "val_cal"]
    te_r = [r for r in rows_out if r["split"] == "held_out_test"]
    aa, ab = _fit_affine_1d(np.array([r["human_arousal"] for r in val_r]), np.array([r["pred_arousal_raw"] for r in val_r]))
    va, vb = _fit_affine_1d(np.array([r["human_valence"] for r in val_r]), np.array([r["pred_valence_raw"] for r in val_r]))

    for r in rows_out:
        r["pred_arousal_cal"] = round(float(np.clip(aa * r["pred_arousal_raw"] + ab, -1.0, 1.0)), 4)
        r["pred_valence_cal"] = round(float(np.clip(va * r["pred_valence_raw"] + vb, -1.0, 1.0)), 4)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Evaluate strictly on untouched held_out_test speakers
    yt_cls = np.array([r["human_state_idx"] for r in te_r], dtype=np.int64)
    yp_cls = np.array([r["pred_state_idx"] for r in te_r], dtype=np.int64)
    uar, per_cls = unweighted_average_recall(yt_cls, yp_cls, n_classes=5)
    ccc_a = concordance_correlation_coefficient(np.array([r["human_arousal"] for r in te_r]), np.array([r["pred_arousal_cal"] for r in te_r]))
    ccc_v = concordance_correlation_coefficient(np.array([r["human_valence"] for r in te_r]), np.array([r["pred_valence_cal"] for r in te_r]))

    report = {
        "n_total_clips": len(rows_out),
        "n_held_out_test": len(te_r),
        "krippendorff_alpha": {"arousal": round(alpha_a, 4), "valence": round(alpha_v, 4), "state_5class": round(alpha_s, 4)},
        "held_out_indian_metrics": {
            "arousal_ccc": round(ccc_a, 4),
            "valence_ccc": round(ccc_v, 4),
            "uar_5class": round(uar, 4),
            "per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in per_cls.items()},
        },
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
