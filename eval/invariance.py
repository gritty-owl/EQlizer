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

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression

from eval.metrics import unweighted_average_recall
from runtime.audio_dsp import SR_8K, select_active_2_5s_window
from runtime.loader import load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors, PriorClampedNormaliser
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from train.run_tier0_pipeline import _degrade_8k, _load_wav_8k


def _stratified_speaker_sample(rows: list[dict], limit: int, seed: int = 42) -> list[dict]:
    """Round-robin sample across all speakers with per-speaker deterministic shuffle (covers all sentences)."""
    if len(rows) <= limit:
        return rows
    import random

    rng = random.Random(seed)
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"]].append(r)
    spk_keys = sorted(by_spk.keys())
    for s in spk_keys:
        rng.shuffle(by_spk[s])
    sampled: list[dict] = []
    pos = 0
    while len(sampled) < limit:
        added_any = False
        for s in spk_keys:
            if pos < len(by_spk[s]):
                sampled.append(by_spk[s][pos])
                added_any = True
                if len(sampled) >= limit:
                    break
        if not added_any:
            break
        pos += 1
    return sampled


def run_grl_bottleneck_ablation(
    manifest_csv: Path,
    models_dir: Path,
    epochs: int = 25,
) -> dict | None:
    """Controlled 128-d bottleneck `z` lexical-probe ablation: No-GRL (lambda=0) vs Masked GRL (max_lam=0.40)."""
    cache_path = manifest_csv.parent / "features_cache_8k.npz"
    priors_path = models_dir / "priors_egemaps_8k.npz"
    if not cache_path.exists() or not priors_path.exists():
        return None
    try:
        import torch
        from runtime.normaliser import transform_speaker_corpus
        from train.train_fusion import (
            HindiEmotionAuxHead,
            MaskedSentenceAdversary,
            Tier0EGemapsMLP,
            balanced_masked_ce_loss,
            binary_distress_loss,
            ccc_loss,
            ganin_lambda,
        )
    except Exception:
        return None

    with manifest_csv.open("r", encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    d = np.load(cache_path)
    X_raw = d["X_raw"].astype(np.float32)
    if "manifest_indices" in d and int(d.get("schema_v", 0)) >= 4:
        rows = [base_rows[int(i)] for i in d["manifest_indices"]]
    elif len(X_raw) != len(base_rows):
        rows = []
        for r in base_rows:
            if r["split"] == "train" and r["corpus"] != "IITKGP-SEHSC":
                rows.append(r)
                rows.append(r)
            else:
                rows.append(r)
        if len(rows) != len(X_raw):
            rows = []
            for r in base_rows:
                if r["split"] == "train":
                    rows.append(r)
                    rows.append(r)
                else:
                    rows.append(r)
        if len(rows) != len(X_raw):
            return None
    else:
        rows = base_rows

    splits = np.array([r["split"] for r in rows])
    corpora = np.array([r["corpus"] for r in rows])
    spks = np.array([r["speaker_id"] for r in rows])
    y_cls = np.array([int(r["state_idx"]) for r in rows], dtype=np.int64)
    y_av = np.array([[float(r["arousal_proxy"]), float(r["valence_proxy"])] for r in rows], dtype=np.float32)
    y_sent = np.array([max(int(r["sentence_id"]), 0) for r in rows], dtype=np.int64)
    is_fixed = np.array([int(r["is_fixed_sentence"]) for r in rows])
    m_crema = ((corpora == "CREMA-D") & (is_fixed == 1)).astype(np.float32)
    m_iitkgp = ((corpora == "IITKGP-SEHSC") & (is_fixed == 1)).astype(np.float32)
    y_sent_en = np.where(m_crema == 1.0, np.clip(y_sent, 0, 11), 0).astype(np.int64)
    y_sent_hi = np.where(m_iitkgp == 1.0, np.clip(y_sent, 0, 14), 0).astype(np.int64)

    tr = splits == "train"
    te = splits == "test"
    crema_tr = tr & (m_crema == 1.0)
    crema_te = te & (m_crema == 1.0)
    if int(crema_tr.sum()) < 50 or int(crema_te.sum()) < 20:
        return None

    pd_np = np.load(priors_path)
    priors = NormaliserPriors(mu_pop=pd_np["mu_pop"], sigma_pop=pd_np["sigma_pop"])
    X_93 = np.stack([PriorClampedNormaliser(priors).transform(x, is_voiced=True) for x in X_raw], axis=0)
    X_93[tr] = transform_speaker_corpus(X_raw[tr], spks[tr], priors, simulate_call_resets=True, seed=42)
    X_93[te] = transform_speaker_corpus(X_raw[te], spks[te], priors, simulate_call_resets=False, seed=42)

    raw_emos = np.array([str(r.get("raw_emotion", "")).lower() for r in rows])
    hi_emo_map = {"neutral": 0, "happy": 1, "angry": 2, "disgust": 3, "fearful": 4, "sad": 5}
    y_hi_raw = np.array([hi_emo_map.get(e, 0) for e in raw_emos], dtype=np.int64)
    y_bin_clean = np.where(
        corpora == "IITKGP-SEHSC",
        np.where(raw_emos == "sad", 1.0, np.where(raw_emos == "fearful", -1.0, 0.0)),
        np.where(y_cls == 4, 1.0, 0.0),
    ).astype(np.float32)

    en_tr = tr & (corpora != "IITKGP-SEHSC")
    en_te = te & (corpora != "IITKGP-SEHSC")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = np.bincount(y_cls[en_tr], minlength=5).astype(np.float32)
    w_np = np.clip((counts.sum() / np.maximum(counts, 1.0)) ** 0.65, 0.50, 2.80)
    w_np = w_np / float(np.mean(w_np))
    cls_w = torch.tensor(w_np, dtype=torch.float32, device=device)

    X_tr_t = torch.from_numpy(X_93[tr]).to(device)
    y_av_tr_t = torch.from_numpy(y_av[tr]).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls[tr]).to(device)
    y_bin_tr_t = torch.from_numpy(y_bin_clean[tr]).to(device)
    y_hi_tr_t = torch.from_numpy(y_hi_raw[tr]).to(device)
    cls5_m_tr_t = torch.from_numpy((corpora[tr] != "IITKGP-SEHSC").astype(np.float32)).to(device)
    hi_m_tr_t = torch.from_numpy((corpora[tr] == "IITKGP-SEHSC").astype(np.float32)).to(device)
    y_sent_en_tr_t = torch.from_numpy(y_sent_en[tr]).to(device)
    y_sent_hi_tr_t = torch.from_numpy(y_sent_hi[tr]).to(device)
    m_crema_tr_t = torch.from_numpy(m_crema[tr]).to(device)
    m_iitkgp_tr_t = torch.from_numpy(m_iitkgp[tr]).to(device)

    def _train_and_probe(max_lam: float) -> tuple[float, float]:
        torch.manual_seed(42)
        m = Tier0EGemapsMLP(in_dim=93, bottleneck_dim=128, n_classes=5).to(device)
        hi_aux = HindiEmotionAuxHead(bottleneck_dim=128, n_classes=6).to(device)
        adv_en = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=12).to(device)
        adv_hi = MaskedSentenceAdversary(bottleneck_dim=128, n_sentences=15).to(device)
        opt = torch.optim.AdamW(
            list(m.parameters()) + list(hi_aux.parameters()) + list(adv_en.parameters()) + list(adv_hi.parameters()),
            lr=1.2e-3,
            weight_decay=1.5e-2,
        )
        for ep in range(epochs):
            m.train()
            hi_aux.train()
            adv_en.train()
            adv_hi.train()
            lam = ganin_lambda(ep / max(epochs - 1, 1), max_lam=max_lam) if max_lam > 0.0 else 0.0
            perm = torch.randperm(len(X_tr_t), device=device)
            for i in range(0, len(X_tr_t), 128):
                idx = perm[i : i + 128]
                if len(idx) < 4:
                    continue
                av_p, logits, bin_log, z = m.forward_with_bottleneck(X_tr_t[idx])
                en_m = cls5_m_tr_t[idx] > 0.5
                l_av = ccc_loss(av_p[en_m], y_av_tr_t[idx][en_m]) if int(en_m.sum().item()) >= 4 else ccc_loss(av_p, y_av_tr_t[idx])
                l_cls = balanced_masked_ce_loss(logits, y_cls_tr_t[idx], cls5_m_tr_t[idx], class_weights=cls_w)
                l_hi = balanced_masked_ce_loss(hi_aux(z), y_hi_tr_t[idx], hi_m_tr_t[idx])
                l_bin = binary_distress_loss(bin_log, y_bin_tr_t[idx], pos_weight=2.2)
                loss = l_av + 1.15 * l_cls + 0.55 * l_hi + 1.20 * l_bin
                if max_lam > 0.0:
                    ce_en = torch.nn.functional.cross_entropy(adv_en(z, lam), y_sent_en_tr_t[idx], reduction="none")
                    loss = loss + 0.20 * (ce_en * m_crema_tr_t[idx]).sum() / m_crema_tr_t[idx].sum().clamp(min=1.0)
                    if float(m_iitkgp_tr_t[idx].sum().item()) > 0.0:
                        ce_hi = torch.nn.functional.cross_entropy(adv_hi(z, lam), y_sent_hi_tr_t[idx], reduction="none")
                        loss = loss + 0.20 * (ce_hi * m_iitkgp_tr_t[idx]).sum() / m_iitkgp_tr_t[idx].sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            _, _, _, z_tr = m.forward_with_bottleneck(torch.from_numpy(X_93[crema_tr]).to(device))
            _, _, _, z_te = m.forward_with_bottleneck(torch.from_numpy(X_93[crema_te]).to(device))
            _, log_en_te, _, _ = m.forward_with_bottleneck(torch.from_numpy(X_93[en_te]).to(device))
        probe = LogisticRegression(max_iter=800).fit(z_tr.cpu().numpy(), y_sent[crema_tr])
        p_acc = float(np.mean(probe.predict(z_te.cpu().numpy()) == y_sent[crema_te]))
        uar_te, _ = unweighted_average_recall(y_cls[en_te], log_en_te.argmax(-1).cpu().numpy(), 5)
        return p_acc, uar_te

    no_grl_acc, no_grl_uar = _train_and_probe(max_lam=0.0)
    with_grl_acc, with_grl_uar = _train_and_probe(max_lam=0.35)
    chance = 1.0 / 12.0
    ex_no = max(no_grl_acc - chance, 1e-6)
    ex_with = max(with_grl_acc - chance, 0.0)
    return {
        "bottleneck_dim": 128,
        "ablation_architecture": "Tier0EGemapsMLP_128d_bottleneck",
        "chance_accuracy": round(chance, 4),
        "no_grl_lambda0_probe_accuracy": round(no_grl_acc, 4),
        "with_grl_probe_accuracy": round(with_grl_acc, 4),
        "bottleneck_excess_leakage_reduction_pct": round(100.0 * (1.0 - ex_with / ex_no), 2),
        "no_grl_test_uar": round(no_grl_uar, 4),
        "with_grl_test_uar": round(with_grl_uar, 4),
        "note": (
            "Controlled lambda=0 vs lambda=0.35 GRL ablation on the standalone Tier-0 128-d neural "
            "bottleneck; the promoted runtime ensemble combines Dual-Branch NN with HistGBDT ONNX heads."
        ),
    }


def run_invariance_suite(
    manifest_csv: Path,
    models_dir: Path,
    out_json: Path,
    max_test_clips: int = 192,
) -> dict:
    with manifest_csv.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    # Prefer CREMA-D (12 fixed sentences) for the lexical probe when present
    has_cremad = any(r["corpus"] == "CREMA-D" for r in all_rows)
    target_corpus = "CREMA-D" if has_cremad else "RAVDESS"
    tr_pool = [r for r in all_rows if r["split"] == "train" and r["corpus"] == target_corpus and int(r["is_fixed_sentence"]) == 1]
    te_pool = [r for r in all_rows if r["split"] == "test" and r["corpus"] == target_corpus and int(r["is_fixed_sentence"]) == 1]
    tr_rows = _stratified_speaker_sample(tr_pool, limit=480)
    te_rows = _stratified_speaker_sample(te_pool, limit=max_test_clips)

    dual_path = models_dir / "dual_branch_fp32.onnx"
    tier0_path = models_dir / "tier0_egemaps_fp32.onnx"
    if dual_path.exists() and (models_dir / "ensemble_config.json").exists():
        stack = load_runtime_stack(models_dir, n_threads=2)
        priors = stack.priors
        pred = stack.predictor
        ext = stack.egemaps_extractor
    else:
        priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = (
            OnnxDualBranchPredictor(dual_path, n_threads=2)
            if dual_path.exists()
            else OnnxTier0Predictor(tier0_path, n_threads=2)
        )
        ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    tier0_pred = OnnxTier0Predictor(tier0_path, n_threads=2) if (dual_path.exists() and tier0_path.exists()) else None
    rng = np.random.default_rng(777)

    # 1. Matched-text ablation + 2. Time-reversed stability on speaker-stratified held-out test clips
    y_true, y_pred_eq, y_pred_tier0, sents_te = [], [], [], []
    a_fwd, a_rev = [], []
    te_raw_93_list = []
    te_probs_list = []

    for r in te_rows:
        x8 = _load_wav_8k(r["wav_path"])
        x8_deg = _degrade_8k(x8, "test", rng)
        w8_fwd, w16_fwd = select_active_2_5s_window(x8_deg)
        w8_rev, w16_rev = select_active_2_5s_window(x8_deg[::-1].copy())

        f_fwd = np.nan_to_num(ext.extract(w8_fwd), nan=0.0)
        f_rev = np.nan_to_num(ext.extract(w8_rev), nan=0.0)
        n_fwd = PriorClampedNormaliser(priors).transform(f_fwd, is_voiced=True)
        n_rev = PriorClampedNormaliser(priors).transform(f_rev, is_voiced=True)

        out_f = pred.predict(w8_fwd, w16_fwd, n_fwd)
        af, vf, pf = out_f[0], out_f[1], out_f[2]
        out_r = pred.predict(w8_rev, w16_rev, n_rev)
        ar = out_r[0]
        if tier0_pred is not None:
            t0_out = tier0_pred.predict(w8_fwd, w16_fwd, n_fwd)
            y_pred_tier0.append(int(np.argmax(t0_out[2])))
        else:
            y_pred_tier0.append(int(np.argmax(pf)))

        y_true.append(int(r["state_idx"]))
        y_pred_eq.append(int(np.argmax(pf)))
        sents_te.append(int(r["sentence_id"]))
        a_fwd.append(af)
        a_rev.append(ar)
        te_raw_93_list.append(n_fwd)
        te_probs_list.append(list(pf) + [af, vf])

    y_true_arr = np.array(y_true, dtype=np.int64)
    y_pred_arr = np.array(y_pred_eq, dtype=np.int64)
    y_pred_t0_arr = np.array(y_pred_tier0, dtype=np.int64)
    sents_te_arr = np.array(sents_te, dtype=np.int64)

    eq_uar, _ = unweighted_average_recall(y_true_arr, y_pred_arr, n_classes=5)
    tier0_uar, _ = unweighted_average_recall(y_true_arr, y_pred_t0_arr, n_classes=5)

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

    # 3. Lexical Sentence-ID Probe: Pre-GRL raw 93-d acoustic features vs Post-GRL representations
    tr_raw_93 = []
    tr_repr = []
    for r in tr_rows:
        x8 = _load_wav_8k(r["wav_path"])
        w8, w16 = select_active_2_5s_window(_degrade_8k(x8, "train", rng))
        f = np.nan_to_num(ext.extract(w8), nan=0.0)
        n93 = PriorClampedNormaliser(priors).transform(f, is_voiced=True)
        out_t = pred.predict(w8, w16, n93)
        a, v, p = out_t[0], out_t[1], out_t[2]
        tr_raw_93.append(n93)
        tr_repr.append(list(p) + [a, v])

    n_unique_sents = max(len(np.unique(sents_te_arr)), 1)
    chance_sent = 1.0 / n_unique_sents
    if n_unique_sents >= 2:
        raw_probe = LogisticRegression(max_iter=800).fit(np.array(tr_raw_93), tr_sents)
        raw_probe_acc = float(np.mean(raw_probe.predict(np.array(te_raw_93_list)) == sents_te_arr))
        probe = LogisticRegression(max_iter=800).fit(np.array(tr_repr), tr_sents)
        probe_acc = float(np.mean(probe.predict(np.array(te_probs_list)) == sents_te_arr))
    else:
        raw_probe_acc = chance_sent
        probe_acc = chance_sent

    raw_excess = max(raw_probe_acc - chance_sent, 1e-6)
    post_excess = max(probe_acc - chance_sent, 0.0)
    leak_reduction_pct = round(100.0 * (1.0 - min(post_excess / raw_excess, 2.0)), 2)

    bottleneck_ablation = run_grl_bottleneck_ablation(manifest_csv, models_dir)

    ssl_name = getattr(pred, "ssl_onnx_name", None) or "ssl_pstn_6l_fp32.onnx"
    aux_name = getattr(pred, "aux_db_onnx_name", None) or "dual_branch_stage_c_fp32.onnx"
    if dual_path.exists() and getattr(pred, "has_ssl_specialist", False) and getattr(pred, "has_gbdt_ensemble", False):
        model_used = f"dual_branch_fp32.onnx + {ssl_name} + egemaps_gbdt_onnx_ensemble"
    elif dual_path.exists() and getattr(pred, "has_ssl_specialist", False):
        model_used = f"dual_branch_fp32.onnx + {ssl_name}"
    elif dual_path.exists() and getattr(pred, "has_aux_dual_branch", False) and getattr(pred, "has_gbdt_ensemble", False):
        model_used = f"dual_branch_fp32.onnx + {aux_name} + egemaps_gbdt_onnx_ensemble"
    elif dual_path.exists() and getattr(pred, "has_gbdt_ensemble", False):
        model_used = "dual_branch_fp32.onnx + egemaps_gbdt_onnx_ensemble"
    else:
        model_used = "dual_branch_fp32.onnx" if dual_path.exists() else "tier0_egemaps_fp32.onnx"
    results = {
        "model_used": model_used,
        "n_test_matched_clips": len(te_rows),
        "n_test_speakers": len({r["speaker_id"] for r in te_rows}),
        "n_unique_sentences": n_unique_sents,
        "matched_text_ablation": {
            "text_only_baseline_uar": round(text_uar, 4),
            "eqlizer_promoted_uar": round(eq_uar, 4),
            "eqlizer_tier0_uar": round(tier0_uar, 4),
            "uar_gain_over_text": round(eq_uar - text_uar, 4),
        },
        "time_reversed_stability": {
            "arousal_forward_vs_reversed_pearson_r": round(rev_corr, 4),
        },
        "lexical_sentence_probe": {
            "chance_accuracy": round(chance_sent, 4),
            "pre_grl_raw_egemaps93_accuracy": round(raw_probe_acc, 4),
            "post_grl_probe_accuracy": round(probe_acc, 4),
            "ratio_to_chance": round(probe_acc / max(chance_sent, 1e-6), 3),
            "relative_excess_leakage_reduction_pct": leak_reduction_pct,
        },
        "bottleneck_128d_grl_ablation": bottleneck_ablation,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    run_invariance_suite(
        root / "data" / "processed" / "manifest_frozen.csv",
        root / "models",
        root / "eval" / "invariance_results.json",
    )
