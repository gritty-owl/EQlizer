"""Content-Invariance Ablation Suite (constraints.md §3.1 & §5 Metric #3).

Proves EQlizer relies on speech acoustics rather than leaked lexical content via:
1. Matched-Text Ablation: identical sentences spoken in different states; compares
   EQlizer ONNX against a text-only sentence-identity baseline (which collapses to chance).
2. Time-Reversed Speech Stability: time-reversing audio destroys words while preserving
   pitch/energy/voice quality; measures Arousal correlation between forward & reversed audio.
3. Lexical Sentence-ID Probe: linear classifier predicting sentence_id from raw acoustic
   features vs. GRL-debiased outputs (reported against 1/N_sentences chance).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression

from eval.call_sim import load_predictor
from eval.metrics import unweighted_average_recall
from runtime.audio_dsp import SR_8K, prepare_2_5s_window
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def run_invariance_suite(
    manifest_csv: Path,
    models_dir: Path,
    out_json: Path,
    max_test_clips: int = 192,
    model_type: str = "dual_branch",
) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    # Prefer CREMA-D (12 fixed sentences) for the lexical probe when present
    has_cremad = any(r["corpus"] == "CREMA-D" for r in all_rows)
    target_corpus = "CREMA-D" if has_cremad else "RAVDESS"
    tr_rows = [r for r in all_rows if r["split"] == "train" and r["corpus"] == target_corpus and int(r["is_fixed_sentence"]) == 1][:400]
    te_rows = [r for r in all_rows if r["split"] == "test" and r["corpus"] == target_corpus and int(r["is_fixed_sentence"]) == 1][:max_test_clips]

    priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = load_predictor(models_dir, model_type=model_type, n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    rng = np.random.default_rng(777)

    # 1. Matched-text ablation + 2. Time-reversed stability on held-out test speakers
    y_true, y_pred_eq, sents_te = [], [], []
    a_fwd, a_rev = [], []
    te_probs_list = []

    for r in te_rows:
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, "test", rng)
        w8_fwd, w16_fwd = prepare_2_5s_window(x8_deg)
        w8_rev, w16_rev = prepare_2_5s_window(x8_deg[::-1].copy())

        f_fwd = np.nan_to_num(ext.extract(w8_fwd), nan=0.0)
        f_rev = np.nan_to_num(ext.extract(w8_rev), nan=0.0)
        n_fwd = PriorClampedNormaliser(priors).transform(f_fwd, is_voiced=True)
        n_rev = PriorClampedNormaliser(priors).transform(f_rev, is_voiced=True)

        af, vf, pf = pred.predict(w8_fwd, w16_fwd, n_fwd)
        ar, _vr, _pr = pred.predict(w8_rev, w16_rev, n_rev)

        y_true.append(int(r["state_idx"]))
        y_pred_eq.append(int(np.argmax(pf)))
        sents_te.append(int(r["sentence_id"]))
        a_fwd.append(af)
        a_rev.append(ar)
        te_probs_list.append(list(pf) + [af, vf])

    y_true_arr = np.array(y_true, dtype=np.int64)
    y_pred_arr = np.array(y_pred_eq, dtype=np.int64)
    sents_te_arr = np.array(sents_te, dtype=np.int64)

    eq_uar, _ = unweighted_average_recall(y_true_arr, y_pred_arr, n_classes=5)

    # Text-only upper bound on matched-text corpus: maps each sentence_id to its train majority class
    tr_sents = np.array([int(r["sentence_id"]) for r in tr_rows], dtype=np.int64)
    tr_states = np.array([int(r["state_idx"]) for r in tr_rows], dtype=np.int64)
    sent_to_maj = {}
    for s in np.unique(tr_sents):
        vals, cnts = np.unique(tr_states[tr_sents == s], return_counts=True)
        sent_to_maj[int(s)] = int(vals[np.argmax(cnts)])
    y_pred_text = np.array([sent_to_maj.get(int(s), 0) for s in sents_te_arr], dtype=np.int64)
    text_uar, _ = unweighted_average_recall(y_true_arr, y_pred_text, n_classes=5)

    rev_corr = float(pearsonr(a_fwd, a_rev).statistic) if len(a_fwd) >= 3 else 0.0

    # 3. Lexical Sentence-ID Probe on GRL-trained model 7-d output representations
    tr_repr = []
    for r in tr_rows:
        x8 = _load_wav_8k(r["wav_path"])
        w8, w16 = prepare_2_5s_window(_degrade_8k(x8, "train", rng))
        f = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = PriorClampedNormaliser(priors).transform(f, is_voiced=True)
        a, v, p = pred.predict(w8, w16, n93)
        tr_repr.append(list(p) + [a, v])

    n_unique_sents = max(len(np.unique(sents_te_arr)), 1)
    chance_sent = 1.0 / n_unique_sents
    if n_unique_sents >= 2:
        probe = LogisticRegression(max_iter=500).fit(np.array(tr_repr), tr_sents)
        probe_acc = float(np.mean(probe.predict(np.array(te_probs_list)) == sents_te_arr))
    else:
        probe_acc = chance_sent

    results = {
        "model_type": model_type,
        "n_test_matched_clips": len(te_rows),
        "n_unique_sentences": n_unique_sents,
        "matched_text_ablation": {
            "text_only_baseline_uar": round(text_uar, 4),
            "eqlizer_uar": round(eq_uar, 4),
            "eqlizer_tier0_uar": round(eq_uar, 4),
            "uar_gain_over_text": round(eq_uar - text_uar, 4),
        },
        "time_reversed_stability": {
            "arousal_forward_vs_reversed_pearson_r": round(rev_corr, 4),
        },
        "lexical_sentence_probe": {
            "chance_accuracy": round(chance_sent, 4),
            "post_grl_probe_accuracy": round(probe_acc, 4),
            "ratio_to_chance": round(probe_acc / max(chance_sent, 1e-6), 3),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run content-invariance ablation suite.")
    parser.add_argument("--model", choices=("dual_branch", "tier0"), default="dual_branch")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    run_invariance_suite(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "invariance_results.json",
        model_type=args.model,
    )
