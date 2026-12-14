"""Fast 1-Pass Recall-Constrained Validation Operating-Point Sweep for SafetyGate (constraints.md §10).

Streams 34 validation crossfaded calls per class (exact 2 calls x 17 unseen val speakers,
50/50 clean+noisy G.711 A-law) ONCE through the real ONNX ensemble pipeline, caches 1 Hz
WindowObservation traces, sweeps (tau_distress, tau_hi, k_hits, n_window) using Stage 1
entropy guard (max_norm_entropy=0.90, entropy_abstain_floor=0.03) to maximize recall
subject to FAR <= 12%, then evaluates the frozen operating point ONCE on `split == 'test'`.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from eval.call_sim import (
    crossfade_concat,
    degrade_pstn_mix_8k,
    is_unambiguous_distress_row,
    simulate_calls_and_eval,
)
from eval.metrics import compute_bfsi_roi_economics
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.loader import load_runtime_stack
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def _collect_val_traces(manifest_csv: Path, models_dir: Path, n_calls_per_class: int = 24, clips_per_call: int = 8):
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"non_distress": [], "distress": []})
    for r in rows:
        flag = is_unambiguous_distress_row(r)
        if flag is None:
            continue
        by_spk[r["speaker_id"]]["distress" if flag else "non_distress"].append(r)

    speakers = sorted(s for s, d in by_spk.items() if d["non_distress"] and d["distress"])
    dual_path = models_dir / "dual_branch_fp32.onnx"
    if dual_path.exists() and (models_dir / "ensemble_config.json").exists():
        stack = load_runtime_stack(models_dir, n_threads=2)
        pred = stack.predictor
        ext = stack.egemaps_extractor
        priors = stack.priors
    else:
        priors_d = np.load(models_dir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = (
            OnnxDualBranchPredictor(dual_path, n_threads=2)
            if dual_path.exists()
            else OnnxTier0Predictor(models_dir / "tier0_egemaps_fp32.onnx", n_threads=2)
        )
        ext = OpenSmileEGemapsExtractor(sample_rate=SR_8K)
    prev_cb_rho = getattr(pred, "causal_baseline_rho", None)
    if prev_cb_rho is not None:
        pred.causal_baseline_rho = 0.0  # Collect raw unshifted distress_prob so sweep evaluates rho cleanly on val
    rng = np.random.default_rng(101)
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)

    traces: list[tuple[str, float | None, list[WindowObservation]]] = []
    try:
        for call_type in ("non_distress", "distress"):
            for c_idx in range(n_calls_per_class):
                spk = speakers[c_idx % len(speakers)]
                nd_pool = by_spk[spk]["non_distress"]
                d_pool = by_spk[spk]["distress"]
                is_clean_call = (c_idx % 2 == 0)
                clips = []
                onset_sec: float | None = None
                cur_samples = 0
                for k in range(clips_per_call):
                    use_d = (call_type == "distress") and (k >= clips_per_call // 2)
                    row = d_pool[int(rng.integers(0, len(d_pool)))] if use_d else nd_pool[int(rng.integers(0, len(nd_pool)))]
                    wav = degrade_pstn_mix_8k(_load_wav_8k(row["wav_path"], apply_peak_norm=False), is_clean=is_clean_call, rng=rng)
                    if k == 0:
                        onset_samples = 0
                        cur_samples = len(wav)
                    else:
                        overlap = min(fade_n, cur_samples // 2, len(wav) // 2)
                        onset_samples = cur_samples - overlap
                        cur_samples = cur_samples + len(wav) - overlap
                    if use_d and onset_sec is None:
                        onset_sec = onset_samples / float(SR_8K)
                    clips.append(wav)

                pcm = crossfade_concat(clips, fade_ms=fade_ms, sr=SR_8K)
                store = DPDPAuditStore(":memory:")
                ctx = GateContext(call_id=f"VAL-{call_type}-{c_idx}", borrower_token=f"{spk}_{c_idx}")
                sess = StreamingSession(
                    ctx=ctx,
                    audit_store=store,
                    predictor=pred,
                    egemaps_extractor=ext,
                    normaliser_priors=priors,
                    ema_alpha_distress=1.0,  # Capture raw per-window distress_prob so sweep can tune alpha_d on val!
                    apply_dsp=False,
                    skip_inference_after_terminal_latch=False,
                )
                obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
                store.close()
                sess.close()
                traces.append((call_type, onset_sec, obs_seq))
    finally:
        if prev_cb_rho is not None:
            pred.causal_baseline_rho = prev_cb_rho
    return traces


def _collect_ears_val_traces(root: Path, models_dir: Path, n_calls_per_class: int = 16):
    """Collect 50-60 s validation calls strictly from EARS_p080..p087 (0 overlap with held-out p088..p107)."""
    import soundfile as sf

    proc = root / "data" / "processed"
    ears_eval_man = proc / "manifest_ears_eval.csv"
    if ears_eval_man.exists():
        with ears_eval_man.open("r", encoding="utf-8") as f:
            held_spks = {r["speaker_id"] for r in csv.DictReader(f)}
    else:
        held_spks = set()

    with (proc / "manifest_ears_train.csv").open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    assert not ({r["speaker_id"] for r in rows} & held_spks), "EARS val overlaps held-out p088..p107!"

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    wav_cache: dict[str, np.ndarray] = {}
    for r in rows:
        by_spk[r["speaker_id"]][r["style"]].append(r)
        x, _ = sf.read(r["wav_path"], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = np.mean(x, axis=1).astype(np.float32)
        wav_cache[r["wav_path"]] = np.clip(x, -1.0, 1.0).astype(np.float32)

    distress_cycle = [
        "emo_distress_freeform",
        "emo_fear_freeform",
        "emo_pain_freeform",
        "emo_sadness_freeform",
    ]
    speakers = sorted(
        sp
        for sp, d in by_spk.items()
        if (d["emo_neutral_freeform"] or d["freeform_speech"]) and any(d[s] for s in distress_cycle)
    )
    stack = load_runtime_stack(models_dir, n_threads=2)
    pred = stack.predictor
    ext = stack.egemaps_extractor
    priors = stack.priors
    prev_cb_rho = getattr(pred, "causal_baseline_rho", None)
    if prev_cb_rho is not None:
        pred.causal_baseline_rho = 0.0

    def _slice_w(arr: np.ndarray, dur: float, rng_s: np.random.Generator) -> np.ndarray:
        n_req = int(round(dur * SR_8K))
        if len(arr) <= n_req:
            return arr.copy()
        st = int(rng_s.integers(0, len(arr) - n_req + 1))
        return arr[st : st + n_req].copy()

    rng = np.random.default_rng(707)
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)
    traces: list[tuple[str, float | None, list[WindowObservation]]] = []
    try:
        for call_type in ("non_distress", "distress"):
            for c_idx in range(n_calls_per_class):
                spk = speakers[c_idx % len(speakers)]
                sd = by_spk[spk]
                is_clean = (c_idx % 2 == 0)
                calm_pool = sd["freeform_speech"] + sd["emo_neutral_freeform"]
                if call_type == "distress":
                    pref = distress_cycle[c_idx % len(distress_cycle)]
                    avail = [s for s in distress_cycle if sd[s]]
                    st1 = pref if pref in avail else avail[0]
                    st2 = ([s for s in avail if s != st1] or [st1])[(c_idx // len(distress_cycle)) % max(len(avail) - 1, 1)]
                    c_row = sd["emo_neutral_freeform"][0] if (c_idx % 3 == 0 and sd["emo_neutral_freeform"]) else calm_pool[int(rng.integers(0, len(calm_pool)))]
                    w_calm = _slice_w(wav_cache[c_row["wav_path"]], float(rng.uniform(15.0, 20.0)), rng)
                    w_d1 = wav_cache[sd[st1][int(rng.integers(0, len(sd[st1])))]["wav_path"]]
                    if len(w_d1) / SR_8K < 24.0:
                        w_d2 = wav_cache[sd[st2][int(rng.integers(0, len(sd[st2])))]["wav_path"]]
                        w_dis = crossfade_concat([w_d1, w_d2], fade_ms=fade_ms, sr=SR_8K)
                    else:
                        w_dis = w_d1
                    w_dis = _slice_w(w_dis, float(rng.uniform(25.0, 32.0)), rng)
                    w_c_d = degrade_pstn_mix_8k(w_calm, is_clean=is_clean, rng=rng)
                    w_d_d = degrade_pstn_mix_8k(w_dis, is_clean=is_clean, rng=rng)
                    ov = min(fade_n, len(w_c_d) // 2, len(w_d_d) // 2)
                    onset_sec = (len(w_c_d) - ov) / float(SR_8K)
                    pcm = crossfade_concat([w_c_d, w_d_d], fade_ms=fade_ms, sr=SR_8K)
                else:
                    onset_sec = None
                    if (c_idx % 4 == 3) and sd["emo_anger_freeform"]:
                        c1 = _slice_w(wav_cache[calm_pool[int(rng.integers(0, len(calm_pool)))]["wav_path"]], float(rng.uniform(16.0, 22.0)), rng)
                        a1 = _slice_w(wav_cache[sd["emo_anger_freeform"][0]["wav_path"]], float(rng.uniform(13.0, 16.0)), rng)
                        c2 = _slice_w(wav_cache[calm_pool[int(rng.integers(0, len(calm_pool)))]["wav_path"]], float(rng.uniform(16.0, 22.0)), rng)
                        pcm = crossfade_concat(
                            [degrade_pstn_mix_8k(c1, is_clean=is_clean, rng=rng), degrade_pstn_mix_8k(a1, is_clean=is_clean, rng=rng), degrade_pstn_mix_8k(c2, is_clean=is_clean, rng=rng)],
                            fade_ms=fade_ms,
                            sr=SR_8K,
                        )
                    else:
                        c_row = sd["emo_neutral_freeform"][0] if (c_idx % 5 == 0 and sd["emo_neutral_freeform"]) else calm_pool[int(rng.integers(0, len(calm_pool)))]
                        w_c = _slice_w(wav_cache[c_row["wav_path"]], float(rng.uniform(48.0, 58.0)), rng)
                        if len(w_c) / SR_8K < 45.0:
                            w_c2 = _slice_w(wav_cache[calm_pool[int(rng.integers(0, len(calm_pool)))]["wav_path"]], 40.0, rng)
                            w_c = crossfade_concat([w_c, w_c2], fade_ms=fade_ms, sr=SR_8K)[: int(54.0 * SR_8K)]
                        pcm = degrade_pstn_mix_8k(w_c, is_clean=is_clean, rng=rng)

                store = DPDPAuditStore(":memory:")
                ctx = GateContext(call_id=f"EARSV-{call_type}-{c_idx}", borrower_token=spk)
                sess = StreamingSession(
                    ctx=ctx,
                    audit_store=store,
                    predictor=pred,
                    egemaps_extractor=ext,
                    normaliser_priors=priors,
                    ema_alpha_distress=1.0,
                    apply_dsp=False,
                    skip_inference_after_terminal_latch=False,
                )
                obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
                store.close()
                sess.close()
                traces.append((call_type, onset_sec, obs_seq))
    finally:
        if prev_cb_rho is not None:
            pred.causal_baseline_rho = prev_cb_rho
    return traces


def run_operating_point_sweep(root: Path, max_far_cap: float = 0.10, write_config: bool = False) -> dict:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    models = root / "models"
    cfg_path = models / "ensemble_config.json"
    ens_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cal_floor = float(ens_cfg.get("stage1_calibrated_entropy_abstain_floor", 0.03))
    cal_max_ent = float(ens_cfg.get("stage1_calibrated_max_norm_entropy", 0.90))

    n_val_per_cls = 51
    n_ears_val_per_cls = 32
    raw_traces = _collect_val_traces(manifest, models, n_calls_per_class=n_val_per_cls, clips_per_call=8)
    ears_raw_traces = _collect_ears_val_traces(root, models, n_calls_per_class=n_ears_val_per_cls)

    cb_mu_pop = float(ens_cfg.get("causal_baseline_mu_pop", -3.5))
    cb_gate_p = float(ens_cfg.get("causal_baseline_gate_p", 0.25))
    cb_clip = float(ens_cfg.get("causal_baseline_clip", 0.80))
    cb_one_sided = bool(ens_cfg.get("causal_baseline_one_sided", True))
    cb_max_win = max(int(ens_cfg.get("causal_baseline_max_window", 30)), 1)
    cb_warmup = bool(ens_cfg.get("causal_baseline_warmup_full_window", True))

    def _apply_causal_baseline(seq: list[WindowObservation], rho: float) -> list[WindowObservation]:
        from collections import deque

        if rho <= 0.0:
            return seq
        out_seq: list[WindowObservation] = []
        cb_win: deque[float] = deque(maxlen=cb_max_win)
        for o in seq:
            d_orig = o.distress_prob
            if d_orig is None or o.voiced_ratio < 0.15:
                out_seq.append(o)
                continue
            d_f = float(d_orig)
            cp = min(max(d_f, 1e-6), 1.0 - 1e-6)
            lg = float(np.log(cp / (1.0 - cp)))
            cb_cnt = len(cb_win)
            if cb_cnt > 0:
                mean_c = sum(cb_win) / float(cb_cnt)
                w_eb = (rho * cb_cnt) / (1.0 + rho * (cb_cnt - 1.0))
                lo_lim = 0.0 if cb_one_sided else -cb_clip
                delta = float(np.clip(mean_c - cb_mu_pop, lo_lim, cb_clip))
                d_adj = float(1.0 / (1.0 + np.exp(-np.clip(lg - w_eb * delta, -20.0, 20.0))))
            else:
                d_adj = d_f
            if d_f < cb_gate_p and (o.t_sec >= 3.0 or not cb_warmup):
                cb_win.append(lg)
            out_seq.append(replace(o, distress_prob=float(np.clip(d_adj, 0.0, 1.0))))
        return out_seq

    def _apply_distress_ema(seq: list[WindowObservation], alpha_d: float) -> list[WindowObservation]:
        out_seq: list[WindowObservation] = []
        ema_d: float | None = None
        for o in seq:
            d_raw = o.distress_prob
            if d_raw is None:
                out_seq.append(o)
                continue
            if o.voiced_ratio < 0.15:
                d_val = ema_d if ema_d is not None else d_raw
            elif ema_d is None:
                ema_d = float(d_raw)
                d_val = ema_d
            else:
                ema_d = float(alpha_d) * float(d_raw) + (1.0 - float(alpha_d)) * ema_d
                d_val = ema_d
            out_seq.append(replace(o, distress_prob=float(np.clip(d_val, 0.0, 1.0))))
        return out_seq

    rho_grid = (0.28,)
    alpha_grid = (0.65, 0.85, 1.0)
    traces_by_combo = {
        (rho, al): [(ct, ons, _apply_distress_ema(_apply_causal_baseline(seq, rho), al)) for ct, ons, seq in raw_traces]
        for rho in rho_grid
        for al in alpha_grid
    }
    ears_traces_by_combo = {
        (rho, al): [(ct, ons, _apply_distress_ema(_apply_causal_baseline(seq, rho), al)) for ct, ons, seq in ears_raw_traces]
        for rho in rho_grid
        for al in alpha_grid
    }

    # Duration-robust sustained classic SafetyGate search only (CUSUM disabled; k>=5 sustained distress)
    tau_grid = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
    candidates: list[tuple[float, float, str, float, float, int, int, float, float, float]] = [
        (rho, al, "classic", tau, tau_hi, k, n, 0.0, 0.35, 0.12)
        for rho in rho_grid
        for al in alpha_grid
        for tau in tau_grid
        for tau_hi in (0.85, 0.95)
        if tau_hi >= tau + 0.08
        for (k, n) in ((5, 7),)
    ]

    def _eval_trace_set(seq_list: list[tuple[str, float | None, list[WindowObservation]]], gcfg: GateConfig, n_cls: int):
        tp = fp = prem_fp = 0
        for call_type, onset_sec, obs_seq in seq_list:
            g = SafetyGate(cfg=gcfg)
            ctx = GateContext(call_id="SWEEP", borrower_token="SPK_SWEEP")
            first_dis_t: float | None = None
            first_other_lock = False
            for o in obs_seq:
                dec = g.decide(o, ctx)
                if dec.latched_in_call:
                    if "R-DISTRESS" in dec.reason_codes:
                        if first_dis_t is None:
                            first_dis_t = o.t_sec
                            first_other_lock = False
                        break
                    if first_dis_t is None and not first_other_lock:
                        first_other_lock = True
            if call_type == "distress":
                if first_dis_t is not None:
                    if onset_sec is not None and first_dis_t <= onset_sec:
                        prem_fp += 1
                    else:
                        tp += 1
            elif first_dis_t is not None or first_other_lock:
                fp += 1
        rec_s = tp / float(n_cls)
        far_s = fp / float(n_cls)
        prem_s = prem_fp / float(n_cls)
        exp_far_s = (fp + prem_fp) / float(2 * n_cls)
        return rec_s, far_s, prem_s, exp_far_s

    sweep_rows = []
    for cb_rho, al_d, mode, tau, tau_hi, k, n, c_thr, c_drf, c_pri in candidates:
        q_min = max(tau, 0.25)
        gcfg = GateConfig(
            tau_distress=tau,
            tau_hi=tau_hi,
            k_hits=k,
            n_window=n,
            quad_min_p_distress=q_min,
            entropy_abstain_floor=cal_floor,
            max_norm_entropy=cal_max_ent,
            cusum_threshold=c_thr,
            cusum_drift=c_drf,
            cusum_prior=c_pri,
        )
        rec, non_dis_far, prem_rate, combined_far = _eval_trace_set(traces_by_combo[(cb_rho, al_d)], gcfg, n_val_per_cls)
        e_rec, e_far, e_prem, e_exp_far = _eval_trace_set(ears_traces_by_combo[(cb_rho, al_d)], gcfg, n_ears_val_per_cls)

        roi = compute_bfsi_roi_economics(
            recall=rec,
            call_far=combined_far,
            false_freeze_slippage_cost_inr=0.0,
        )
        entry = {
            "causal_baseline_rho": cb_rho,
            "ema_alpha_distress": al_d,
            "mode": mode,
            "tau": tau,
            "tau_hi": tau_hi,
            "k": k,
            "n": n,
            "quad_min_p_distress": round(q_min, 4),
            "cusum_threshold": c_thr,
            "cusum_drift": c_drf,
            "cusum_prior": c_pri,
            "entropy_abstain_floor": cal_floor,
            "max_norm_entropy": cal_max_ent,
            "val_recall": round(rec, 4),
            "val_far": round(non_dis_far, 4),
            "val_premature_fp_rate": round(prem_rate, 4),
            "val_combined_exposure_far": round(combined_far, 4),
            "ears_val_recall": round(e_rec, 4),
            "ears_val_far": round(e_far, 4),
            "ears_val_premature_fp_rate": round(e_prem, 4),
            "ears_val_exp_far": round(e_exp_far, 4),
            "val_alert_precision_pct": roi["alert_precision_pct"],
            "val_phase2_3_routing_net_inr_per_10k": roi["phase2_3_distress_routing_net_value_inr"],
            "val_net_value_inr_per_10k": roi["net_value_inr"],
        }
        sweep_rows.append(entry)

    # Poisson duration-scaled two-tier val FAR constraint across BOTH short (20s) and long (50s) calls
    feasible_tier1 = [
        r for r in sweep_rows
        if r["val_far"] <= 0.06 + 1e-9
        and r["val_combined_exposure_far"] <= 0.05 + 1e-9
        and r["ears_val_far"] <= 0.03125 + 1e-9
        and r["ears_val_exp_far"] <= 0.03125 + 1e-9
    ]
    feasible_tier2 = [
        r for r in sweep_rows
        if r["val_far"] <= 0.08 + 1e-9
        and r["val_combined_exposure_far"] <= 0.06 + 1e-9
        and r["ears_val_far"] <= 0.03125 + 1e-9
        and r["ears_val_exp_far"] <= 0.03125 + 1e-9
    ]
    feasible = feasible_tier1 if feasible_tier1 else feasible_tier2
    if feasible:
        feasible.sort(
            key=lambda r: (
                -(0.50 * r["val_recall"] + 0.50 * r["ears_val_recall"]),
                r["ears_val_exp_far"],
                r["val_combined_exposure_far"],
                -r["tau_hi"],
                -r["tau"],
            )
        )
        best_cfg = feasible[0]
        top5 = feasible[:5]
        selection_mode = "poisson_duration_scaled_k5of7_val_far_cap"
    else:
        sweep_rows.sort(
            key=lambda r: (
                r["ears_val_far"] + r["val_combined_exposure_far"],
                -(0.50 * r["val_recall"] + 0.50 * r["ears_val_recall"]),
            )
        )
        best_cfg = sweep_rows[0]
        top5 = sweep_rows[:5]
        selection_mode = "fallback_min_combined_short_long_far"

    # Sync val-selected operating point + ema_alpha_distress + causal_baseline_rho into ensemble_config.json ONLY when write_config=True
    if write_config and cfg_path.exists():
        ens_cfg["causal_baseline_rho"] = float(best_cfg["causal_baseline_rho"])
        ens_cfg["ema_alpha_distress"] = float(best_cfg["ema_alpha_distress"])
        ens_cfg["gate_operating_point"] = {
            "tau_distress": float(best_cfg["tau"]),
            "tau_hi": float(best_cfg["tau_hi"]),
            "k_hits": int(best_cfg["k"]),
            "n_window": int(best_cfg["n"]),
            "quad_min_p_distress": float(best_cfg["quad_min_p_distress"]),
            "max_norm_entropy": cal_max_ent,
            "entropy_abstain_floor": cal_floor,
            "cusum_threshold": float(best_cfg["cusum_threshold"]),
            "cusum_drift": float(best_cfg["cusum_drift"]),
            "cusum_prior": float(best_cfg["cusum_prior"]),
        }
        cfg_path.write_text(json.dumps(ens_cfg, indent=2), encoding="utf-8")
        db_json_p = root / "eval" / "dual_branch_results.json"
        if db_json_p.exists():
            db_doc = json.loads(db_json_p.read_text(encoding="utf-8"))
            db_doc["ensemble_config"] = ens_cfg
            db_json_p.write_text(json.dumps(db_doc, indent=2), encoding="utf-8")

    test_res = simulate_calls_and_eval(
        manifest,
        models,
        root / "eval" / "call_sim_results.json",
        split="test",
        n_calls_per_class=30,
        clips_per_call=8,
        tau_distress=float(best_cfg["tau"]),
        tau_hi=float(best_cfg["tau_hi"]),
        k_hits=int(best_cfg["k"]),
        n_window=int(best_cfg["n"]),
        quad_min_p_distress=float(best_cfg["quad_min_p_distress"]),
        cusum_threshold=float(best_cfg["cusum_threshold"]),
        cusum_drift=float(best_cfg["cusum_drift"]),
        cusum_prior=float(best_cfg["cusum_prior"]),
        max_norm_entropy=cal_max_ent,
        entropy_abstain_floor=cal_floor,
    )
    test_res_100 = simulate_calls_and_eval(
        manifest,
        models,
        root / "eval" / "call_sim_results_100.json",
        split="test",
        n_calls_per_class=100,
        clips_per_call=8,
        tau_distress=float(best_cfg["tau"]),
        tau_hi=float(best_cfg["tau_hi"]),
        k_hits=int(best_cfg["k"]),
        n_window=int(best_cfg["n"]),
        quad_min_p_distress=float(best_cfg["quad_min_p_distress"]),
        cusum_threshold=float(best_cfg["cusum_threshold"]),
        cusum_drift=float(best_cfg["cusum_drift"]),
        cusum_prior=float(best_cfg["cusum_prior"]),
        max_norm_entropy=cal_max_ent,
        entropy_abstain_floor=cal_floor,
    )
    test_res["held_out_test_n100_tight_ci"] = {
        "n_calls_per_class": 100,
        "call_level_distress_recall": test_res_100["call_level_distress_recall"],
        "call_level_distress_recall_ci95": test_res_100["call_level_distress_recall_ci95"],
        "call_level_false_handoff_rate": test_res_100["call_level_false_handoff_rate"],
        "call_level_false_handoff_rate_ci95": test_res_100["call_level_false_handoff_rate_ci95"],
        "combined_non_distress_exposure_far": test_res_100["combined_non_distress_exposure_far"],
        "combined_non_distress_exposure_far_ci95": test_res_100["combined_non_distress_exposure_far_ci95"],
        "median_time_to_latch_sec": test_res_100["median_time_to_latch_sec"],
    }
    comb_test_far = float(test_res["combined_non_distress_exposure_far"])
    full_test_far = float(test_res["call_level_false_handoff_rate"])
    rec_test = float(test_res["call_level_distress_recall"])
    test_roi_0 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=0.0,
    )
    test_roi_250 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=250.0,
    )
    test_roi_500 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=comb_test_far,
        false_freeze_slippage_cost_inr=500.0,
    )
    full_roi_0 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=0.0,
    )
    full_roi_250 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=250.0,
    )
    full_roi_500 = compute_bfsi_roi_economics(
        recall=rec_test,
        call_far=full_test_far,
        false_freeze_slippage_cost_inr=500.0,
    )
    be_far_pct = round(min(100.0, 100.0 * test_roi_0["true_catches"] * (0.10 * 20000.0 - 48.0) / (9850.0 * 48.0)), 2)
    test_res["prevalence_assumption"] = 0.015
    test_res["break_even_far_at_zero_slippage_pct"] = be_far_pct
    test_res["held_out_bfsi_roi_10k"] = test_roi_0
    test_res["held_out_bfsi_roi_full_call_far_10k"] = full_roi_0
    test_res["held_out_bfsi_roi_slippage_sensitivity_10k"] = {
        "slippage_0_inr": test_roi_0["phase2_3_distress_routing_net_value_inr"],
        "slippage_250_inr": test_roi_250["phase2_3_distress_routing_net_value_inr"],
        "slippage_500_inr": test_roi_500["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_0_inr": full_roi_0["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_250_inr": full_roi_250["phase2_3_distress_routing_net_value_inr"],
        "full_call_far_slippage_500_inr": full_roi_500["phase2_3_distress_routing_net_value_inr"],
        "phase1_batch_qa_savings_inr": test_roi_0["phase1_batch_qa_savings_inr"],
    }

    out = {
        "selection_objective": selection_mode,
        "deployed_tau_distress": float(best_cfg["tau"]),
        "ema_alpha_distress": float(best_cfg["ema_alpha_distress"]),
        "entropy_abstain_floor": cal_floor,
        "max_norm_entropy": cal_max_ent,
        "n_val_calls_per_class": n_val_per_cls,
        "val_sweep_top5": top5,
        "selected_val_operating_point": best_cfg,
        "held_out_test_result": test_res,
    }
    (root / "eval" / "operating_point_sweep.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="EQlizer val operating-point sweep")
    ap.add_argument("--write-config", action="store_true", help="Write selected operating point into models/ensemble_config.json")
    args = ap.parse_args()
    run_operating_point_sweep(Path(__file__).resolve().parents[1], write_config=args.write_config)
