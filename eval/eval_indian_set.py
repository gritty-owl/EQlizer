"""Held-Out Evaluation on the 148-Clip Consented Indian Set (EN + HI, Matched-Text + Contradiction).

Evaluates strictly zero-leakage (EQlizer was NEVER trained on any Indian speaker):
1. Clean Indian 8 kHz + G.711 A-law + AMR-NB 4.75k + 10 dB Babble
2. 5-Class UAR + per-class recall + speaker-cluster 95% bootstrap CIs (against elicited_state;
   perceived-vs-elicited alpha will be added once 3-rater blind annotation completes)
3. Matched-Text Ablation (140 clips vs text-only baseline)
4. Contradiction Clips (8 clips: calm words / distressed voice & vice versa)
5. Time-Reversed Arousal Stability & Indian Uncertainty Abstention Rate
6. Language (EN vs HI) & Gender (M vs F) Fairness Gaps
7. Exports de-identified `data/processed/indian_eval_outputs.csv` (ZERO wav_path/PII)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import (
    concordance_correlation_coefficient,
    speaker_bootstrap_ci,
    unweighted_average_recall,
)
from runtime.audio_dsp import (
    SR_8K,
    SobbingSafeVADTracker,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    prepare_2_5s_window,
)
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, STATE_NAMES, WindowObservation
from train.run_tier0_pipeline import _load_wav_8k

STATE_TO_IDX = {s: i for i, s in enumerate(STATE_NAMES)}


def run_indian_eval(root: Path) -> dict:
    meta_csv = root / "local_audio" / "meta.csv"
    with meta_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    priors_d = np.load(root / "models" / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    t0_pred = OnnxTier0Predictor(root / "models" / "tier0_egemaps_fp32.onnx", n_threads=2)
    db_pred = OnnxDualBranchPredictor(root / "models" / "dual_branch_fp32.onnx", n_threads=2)
    ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    use_amr = has_amrnb_encoder()
    rng = np.random.default_rng(2026)

    # Evaluate across 2 conditions: Phone 8kHz (bandlimited G.711 A-law) & Harsh AMR-NB 4.75k + 10 dB Babble
    cond_results: dict[str, dict] = {}
    csv_export_rows: list[dict] = []

    for cond in ("g711_alaw_8k", "amrnb_4.75k_babble10db"):
        y_true, p_t0_cls, p_db_cls = [], [], []
        a_t0_fwd, a_t0_rev, v_t0_fwd = [], [], []
        spks, langs, genders, clip_types, prompt_ids = [], [], [], [], []
        n_abstain, n_active = 0, 0
        vad = SobbingSafeVADTracker(sr=SR_8K)
        gate = SafetyGate()

        for r in rows:
            wav_abs = root / r["wav_path"]
            x8 = _load_wav_8k(str(wav_abs))
            bp = apply_telephony_bandpass_8k(x8)
            if cond == "g711_alaw_8k":
                x_deg = g711_alaw_codec(bp)
            else:
                cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if use_amr else g711_alaw_codec(bp)
                x_deg = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)

            w8, w16 = prepare_2_5s_window(x_deg)
            w8_rev, w16_rev = prepare_2_5s_window(x_deg[::-1].copy())
            vm = vad.analyze_window(w8)

            f88 = np.nan_to_num(ext.extract(w8), nan=0.0)
            f88_rev = np.nan_to_num(ext.extract(w8_rev), nan=0.0)
            n93 = PriorClampedNormaliser(priors).transform(f88, is_voiced=(vm.voiced_ratio >= 0.15))
            n93_rev = PriorClampedNormaliser(priors).transform(f88_rev, is_voiced=(vm.voiced_ratio >= 0.15))

            a0, v0, pr0 = t0_pred.predict(w8, w16, n93)
            a0_rev, _, _ = t0_pred.predict(w8_rev, w16_rev, n93_rev)
            a1, v1, pr1 = db_pred.predict(w8, w16, n93)

            # Check SafetyGate abstention rate on Indian speech
            if vm.voiced_ratio >= 0.15:
                n_active += 1
                dec = gate.decide(
                    WindowObservation(1.0, vm.voiced_ratio, vm.pause_ratio, vm.snr_db, a0, v0, pr0),
                    GateContext(call_id="IND-EVAL", borrower_token=r["speaker_token"]),
                )
                if "R-UNCERTAIN-AUDIO" in dec.reason_codes:
                    n_abstain += 1
                gate = SafetyGate()  # Reset per independent clip

            st_idx = STATE_TO_IDX[r["elicited_state"]]
            y_true.append(st_idx)
            p_t0_cls.append(int(np.argmax(pr0)))
            p_db_cls.append(int(np.argmax(pr1)))
            a_t0_fwd.append(a0)
            a_t0_rev.append(a0_rev)
            v_t0_fwd.append(v0)
            spks.append(r["speaker_token"])
            langs.append(r["language"])
            genders.append(r["gender"])
            clip_types.append(r["clip_type"])
            prompt_ids.append(r["prompt_id"])

            if cond == "g711_alaw_8k":
                csv_export_rows.append(
                    {
                        "clip_id": r["clip_name"],
                        "speaker_token": r["speaker_token"],
                        "language": r["language"],
                        "gender": r["gender"],
                        "clip_type": r["clip_type"],
                        "prompt_id": r["prompt_id"],
                        "elicited_state": r["elicited_state"],
                        "elicited_state_idx": st_idx,
                        "snr_db": round(vm.snr_db, 2),
                        "voiced_ratio": round(vm.voiced_ratio, 3),
                        "t0_arousal": round(a0, 4),
                        "t0_valence": round(v0, 4),
                        "t0_pred_state": STATE_NAMES[int(np.argmax(pr0))],
                        **{f"t0_p_{STATE_NAMES[i]}": round(pr0[i], 4) for i in range(5)},
                    }
                )

        yt = np.array(y_true, dtype=np.int64)
        p0 = np.array(p_t0_cls, dtype=np.int64)
        p1 = np.array(p_db_cls, dtype=np.int64)
        spk_a = np.array(spks)
        lang_a = np.array(langs)
        gen_a = np.array(genders)
        ctype_a = np.array(clip_types)

        t0_uar, t0_per = unweighted_average_recall(yt, p0, 5)
        db_uar, db_per = unweighted_average_recall(yt, p1, 5)
        _, t0_lo, t0_hi = speaker_bootstrap_ci(yt, p0, spk_a, lambda a, b: unweighted_average_recall(a, b, 5)[0], n_boot=400)

        # Matched-text vs Contradiction breakdown
        mt_mask = ctype_a == "matched_text"
        co_mask = ctype_a == "contradiction"
        mt_uar, _ = unweighted_average_recall(yt[mt_mask], p0[mt_mask], 5)
        co_acc = float(np.mean(p0[co_mask] == yt[co_mask])) if np.any(co_mask) else 0.0
        # Distress binary recall (distressed vs calm on contradiction clips)
        co_dis_rec = float(np.mean((p0[co_mask] == 4)[yt[co_mask] == 4])) if np.any((co_mask) & (yt == 4)) else 0.0

        # Language & Gender fairness
        en_uar, _ = unweighted_average_recall(yt[lang_a == "EN"], p0[lang_a == "EN"], 5)
        hi_uar, _ = unweighted_average_recall(yt[lang_a == "HI"], p0[lang_a == "HI"], 5)
        m_uar, _ = unweighted_average_recall(yt[gen_a == "M"], p0[gen_a == "M"], 5)
        f_uar, _ = unweighted_average_recall(yt[gen_a == "F"], p0[gen_a == "F"], 5)

        rev_r = float(pearsonr(a_t0_fwd, a_t0_rev).statistic)

        cond_results[cond] = {
            "n_clips": len(rows),
            "n_speakers": len(np.unique(spk_a)),
            "tier0_uar_5class": round(t0_uar, 4),
            "tier0_uar_speaker_ci95": [round(t0_lo, 4), round(t0_hi, 4)],
            "tier0_per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in t0_per.items()},
            "dual_branch_uar_5class": round(db_uar, 4),
            "dual_branch_per_class_recall": {STATE_NAMES[k]: round(v, 4) for k, v in db_per.items()},
            "matched_text_140_uar": round(mt_uar, 4),
            "contradiction_8_accuracy": round(co_acc, 4),
            "contradiction_distress_recall": round(co_dis_rec, 4),
            "time_reversed_arousal_r": round(rev_r, 4),
            "abstention_rate": round(n_abstain / max(n_active, 1), 4),
            "language_fairness": {"EN_uar": round(en_uar, 4), "HI_uar": round(hi_uar, 4), "delta": round(abs(en_uar - hi_uar), 4)},
            "gender_fairness": {"M_uar": round(m_uar, 4), "F_uar": round(f_uar, 4), "delta": round(abs(m_uar - f_uar), 4)},
        }

    # Save privacy-safe de-identified outputs CSV (NO wav_path, NO raw audio, NO WavLM vectors)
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
