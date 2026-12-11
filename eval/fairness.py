"""Speaker-Level Bootstrap Demographic Fairness Evaluator (constraints.md §3.2 & §5 #6).

Computes Arousal CCC, Valence CCC, 5-class UAR, and Distress Recall stratified by
gender, age_band, and corpus/language with speaker-cluster bootstrap 95% CIs and Delta_max.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval.call_sim import load_predictor
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import SR_8K, prepare_2_5s_window
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def run_fairness_audit(
    manifest_csv: Path,
    models_dir: Path,
    out_json: Path,
    model_type: str = "dual_branch",
) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    te_idx = [i for i, r in enumerate(all_rows) if r["split"] == "test"]
    te_rows = [all_rows[i] for i in te_idx]

    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = load_predictor(models_dir, model_type=model_type, n_threads=2)

    cache_file = manifest_csv.parent / "features_cache_8k.npz"
    cached_X = np.load(cache_file)["X_raw"] if (model_type == "tier0" and cache_file.exists()) else None
    ext = None if (cached_X is not None and len(cached_X) == len(all_rows)) else OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(999)
    dummy_w8 = np.zeros(20_000, dtype=np.float32)
    dummy_w16 = np.zeros(40_000, dtype=np.float32)

    y_cls, y_a, y_v, p_cls, p_a, p_v = [], [], [], [], [], []
    spks, genders, ages, corpora = [], [], [], []

    for orig_i, r in zip(te_idx, te_rows):
        if ext is None:
            f88 = cached_X[orig_i]
            w8, w16 = dummy_w8, dummy_w16
        else:
            w8, w16 = prepare_2_5s_window(_degrade_8k(_load_wav_8k(r["wav_path"]), "test", rng))
            f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=True)
        a, v, probs = pred.predict(w8, w16, n93)

        y_cls.append(int(r["state_idx"]))
        y_a.append(float(r["arousal_proxy"]))
        y_v.append(float(r["valence_proxy"]))
        p_cls.append(int(np.argmax(probs)))
        p_a.append(a)
        p_v.append(v)
        spks.append(r["speaker_id"])
        genders.append(r["gender"])
        ages.append(r["age_band"])
        corpora.append(r["corpus"])

    y_cls_a = np.array(y_cls, dtype=np.int64)
    p_cls_a = np.array(p_cls, dtype=np.int64)
    y_a_a, p_a_a = np.array(y_a), np.array(p_a)
    y_v_a, p_v_a = np.array(y_v), np.array(p_v)
    spks_a = np.array(spks)

    def _eval_slice(mask: np.ndarray) -> dict:
        n_spk = len(np.unique(spks_a[mask]))
        uar_pt, uar_lo, uar_hi = speaker_bootstrap_ci(
            y_cls_a[mask], p_cls_a[mask], spks_a[mask],
            lambda yt, yp: unweighted_average_recall(yt, yp, 5)[0], n_boot=300
        )
        ccc_a = concordance_correlation_coefficient(y_a_a[mask], p_a_a[mask])
        ccc_v = concordance_correlation_coefficient(y_v_a[mask], p_v_a[mask])
        d_mask = y_cls_a[mask] == 4
        d_rec = float(np.mean(p_cls_a[mask][d_mask] == 4)) if np.any(d_mask) else 0.0
        return {
            "n_clips": int(mask.sum()),
            "n_speakers": int(n_spk),
            "uar_5class": round(uar_pt, 4),
            "uar_ci95": [round(uar_lo, 4), round(uar_hi, 4)],
            "arousal_ccc": round(ccc_a, 4),
            "valence_ccc": round(ccc_v, 4),
            "distress_recall": round(d_rec, 4),
        }

    report: dict[str, dict] = {"model_type": model_type}
    for group_name, arr in [("gender", np.array(genders)), ("age_band", np.array(ages)), ("corpus", np.array(corpora))]:
        sub: dict[str, dict] = {}
        uars = []
        for val in sorted(np.unique(arr)):
            m = arr == val
            if m.sum() >= 5:
                sub[str(val)] = _eval_slice(m)
                uars.append(sub[str(val)]["uar_5class"])
        delta_max = round(max(uars) - min(uars), 4) if len(uars) >= 2 else 0.0
        report[group_name] = {"subgroups": sub, "uar_delta_max": delta_max}

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run demographic fairness audit.")
    parser.add_argument("--model", choices=("dual_branch", "tier0"), default="dual_branch")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_fairness_audit(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "fairness_results.json",
        model_type=args.model,
    )
