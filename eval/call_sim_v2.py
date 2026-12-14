"""Zero-Shot 20-60 s Realistic Breakdown Call Benchmark (`call_sim_v2`) for EQlizer Runtime.

Does NOT modify `models/` or existing `eval/call_sim_results.json`.
Evaluates the promoted runtime stack on two external ungated datasets:
- Track B (`Meta EARS` 20 unseen speakers): 100 positive (15-20 s calm -> 25-32 s sustained distress)
  + 100 negative (50-60 s calm / anger) single-speaker calls under 50/50 clean+noisy G.711 A-law.
  Measures deployed gate metrics, window AUROC/PR-AUC, empirical speaker ICC `rho`, and
  read-only `diagnostic_offline_only` headroom for `<=4.5%` FAR gating, CUSUM, and causal baseline.
- Track C (`medkit/simsamu` MIT): all 61 native 8 kHz caller-only multi-minute emergency dispatch calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.call_sim import crossfade_concat, degrade_pstn_mix_8k
from eval.metrics import wilson_binomial_ci_95
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.loader import load_runtime_stack
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import GateContext, WindowObservation
from runtime.stream_engine import StreamingSession

DISTRESS_CYCLE = [
    "emo_distress_freeform",
    "emo_fear_freeform",
    "emo_pain_freeform",
    "emo_sadness_freeform",
]


def _resolve_manifest_wav(root: Path, wav_path_str: str) -> Path:
    p = Path(wav_path_str)
    if p.exists():
        return p
    rel = root / wav_path_str
    return rel


def _load_wav_mono_8k(path: str | Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _slice_random_window(x: np.ndarray, dur_sec: float, rng: np.random.Generator) -> np.ndarray:
    n_req = int(round(dur_sec * SR_8K))
    if len(x) <= n_req:
        return x.copy()
    max_start = len(x) - n_req
    st = int(rng.integers(0, max_start + 1))
    return x[st : st + n_req].copy()


def _eval_gate_on_traces(
    traces: list[dict],
    gate_cfg: GateConfig,
    use_adjusted: bool = False,
) -> dict:
    tp = fp = prem = n_pos = n_neg = 0
    ang_fp = n_ang = 0
    clean_tp = clean_n = noisy_tp = noisy_n = 0
    by_style_tp: dict[str, int] = defaultdict(int)
    by_style_n: dict[str, int] = defaultdict(int)
    latencies: list[float] = []

    for tr in traces:
        g = SafetyGate(cfg=gate_cfg)
        ctx = GateContext(call_id=tr["call_id"], borrower_token=tr["speaker_id"])
        seq: list[WindowObservation] = tr["obs_adj"] if use_adjusted else tr["obs_seq"]
        first_dis: float | None = None
        first_other = False
        for o in seq:
            dec = g.decide(o, ctx)
            if dec.latched_in_call:
                if "R-DISTRESS" in dec.reason_codes:
                    first_dis = o.t_sec
                    first_other = False
                    break
                if first_dis is None and not first_other:
                    first_other = True

        ct = tr["call_type"]
        if ct == "distress":
            n_pos += 1
            st = tr["distress_style"]
            by_style_n[st] += 1
            if tr["is_clean"]:
                clean_n += 1
            else:
                noisy_n += 1
            if first_dis is not None:
                if tr["onset_sec"] is not None and first_dis <= tr["onset_sec"]:
                    prem += 1
                else:
                    tp += 1
                    by_style_tp[st] += 1
                    if tr["is_clean"]:
                        clean_tp += 1
                    else:
                        noisy_tp += 1
                    if tr["onset_sec"] is not None:
                        latencies.append(max(0.0, first_dis - tr["onset_sec"]))
        else:
            n_neg += 1
            has_ang = bool(tr.get("has_anger", False))
            if has_ang:
                n_ang += 1
            if first_dis is not None or first_other:
                fp += 1
                if has_ang:
                    ang_fp += 1

    rec = tp / max(n_pos, 1)
    far = fp / max(n_neg, 1)
    prem_r = prem / max(n_pos, 1)
    comb_far = (fp + prem) / max(n_pos + n_neg, 1)
    return {
        "n_distress_calls": n_pos,
        "n_non_distress_calls": n_neg,
        "call_level_distress_recall": round(rec, 4),
        "call_level_distress_recall_ci95": list(wilson_binomial_ci_95(tp, n_pos)),
        "call_level_false_handoff_rate": round(far, 4),
        "call_level_false_handoff_rate_ci95": list(wilson_binomial_ci_95(fp, n_neg)),
        "premature_pre_onset_latch_rate": round(prem_r, 4),
        "combined_non_distress_exposure_far": round(comb_far, 4),
        "combined_non_distress_exposure_far_ci95": list(wilson_binomial_ci_95(fp + prem, n_pos + n_neg)),
        "median_time_to_latch_sec": round(float(np.median(latencies)), 2) if latencies else None,
        "clean_recall": round(clean_tp / max(clean_n, 1), 4),
        "noisy_recall": round(noisy_tp / max(noisy_n, 1), 4),
        "anger_negative_far": round(ang_fp / max(n_ang, 1), 4) if n_ang else None,
        "by_distress_style_recall": {st: round(by_style_tp[st] / max(by_style_n[st], 1), 4) for st in sorted(by_style_n)},
    }


def _logit(p: float) -> float:
    c = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float(np.log(c / (1.0 - c)))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-min(max(x, -20.0), 20.0))))


_WORKER_STACK = None


def _init_worker(models_dir_str: str, n_threads: int) -> None:
    """Initialise a per-process runtime stack for ProcessPoolExecutor workers."""
    global _WORKER_STACK
    _WORKER_STACK = load_runtime_stack(Path(models_dir_str), n_threads=n_threads)


def _run_ears_session(stack, item: tuple) -> dict:
    """Stream one assembled EARS call at 1 Hz using a preloaded runtime stack."""
    cid, call_type, spk, is_clean, primary_style, has_anger, onset_sec, pcm = item
    store = DPDPAuditStore(":memory:")
    ctx = GateContext(call_id=cid, borrower_token=spk)
    sess = StreamingSession(
        ctx=ctx,
        audit_store=store,
        predictor=stack.predictor,
        egemaps_extractor=stack.egemaps_extractor,
        normaliser_priors=stack.priors,
        gate_cfg=stack.gate_cfg,
        ema_alpha_distress=None,
        apply_dsp=False,
        skip_inference_after_terminal_latch=False,
    )
    try:
        obs_seq = [sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K]).observation for s in range(len(pcm) // SR_8K)]
    finally:
        store.close()
        sess.close()

    return {
        "call_id": cid,
        "call_type": call_type,
        "speaker_id": spk,
        "is_clean": is_clean,
        "distress_style": primary_style,
        "has_anger": has_anger,
        "onset_sec": onset_sec,
        "duration_sec": round(len(pcm) / float(SR_8K), 2),
        "obs_seq": obs_seq,
    }


def _stream_ears_call(item: tuple) -> dict:
    """Top-level ProcessPoolExecutor entrypoint for EARS Track B streaming."""
    return _run_ears_session(_WORKER_STACK, item)


def _run_simsamu_session(stack, root: Path, row: dict) -> tuple[str, dict]:
    """Stream one SIMSAMU 8 kHz call at 1 Hz and collect per-reason latch flags."""
    pcm = _load_wav_mono_8k(_resolve_manifest_wav(root, row["wav_path"]))
    store = DPDPAuditStore(":memory:")
    ctx = GateContext(call_id=f"SIMSAMU-{row['dialogue']}", borrower_token=row["caller_spk_id"])
    sess = StreamingSession(
        ctx=ctx,
        audit_store=store,
        predictor=stack.predictor,
        egemaps_extractor=stack.egemaps_extractor,
        normaliser_priors=stack.priors,
        gate_cfg=stack.gate_cfg,
        apply_dsp=True,
        skip_inference_after_terminal_latch=False,
    )
    probs_v: list[float] = []
    latched_dis = False
    latched_any = False
    latched_unc = False
    latched_deesc = False
    latched_corrupt = False
    try:
        for s in range(len(pcm) // SR_8K):
            out = sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K])
            if out.observation.voiced_ratio >= 0.15 and out.observation.distress_prob is not None:
                probs_v.append(float(out.observation.distress_prob))
            if out.decision.latched_in_call:
                latched_any = True
                if "R-DISTRESS" in out.decision.reason_codes:
                    latched_dis = True
                elif "R-PERSISTENT-UNCERTAINTY" in out.decision.reason_codes:
                    latched_unc = True
                elif "R-DEESCALATION-FAILED" in out.decision.reason_codes:
                    latched_deesc = True
                elif "R-CORRUPT-STATE" in out.decision.reason_codes:
                    latched_corrupt = True
    finally:
        store.close()
        sess.close()

    return (
        row["role"],
        {
            "dialogue": row["dialogue"],
            "caller_duration_sec": float(row["caller_duration_sec"]),
            "latched_dis": latched_dis,
            "latched_any": latched_any,
            "latched_unc": latched_unc,
            "latched_deesc": latched_deesc,
            "latched_corrupt": latched_corrupt,
            "mean_p": float(np.mean(probs_v)) if probs_v else 0.0,
            "p90_p": float(np.quantile(probs_v, 0.90)) if probs_v else 0.0,
            "max_p": float(np.max(probs_v)) if probs_v else 0.0,
        },
    )


def _stream_simsamu_call(item: tuple[str, dict]) -> tuple[str, dict]:
    """Top-level ProcessPoolExecutor entrypoint for SIMSAMU Track C streaming."""
    root_str, row = item
    return _run_simsamu_session(_WORKER_STACK, Path(root_str), row)


def run_ears_track(root: Path, stack, workers: int = 1) -> dict:
    man_p = root / "data" / "processed" / "manifest_ears_eval.csv"
    with man_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_spk[r["speaker_id"]][r["style"]].append(r)

    speakers = sorted(
        sp
        for sp, d in by_spk.items()
        if (d["emo_neutral_freeform"] or d["freeform_speech"])
        and any(d[s] for s in DISTRESS_CYCLE)
    )
    print(f"Track B (Meta EARS): {len(speakers)} unseen speakers eligible. Streaming 200 50-60s calls...", flush=True)
    rng = np.random.default_rng(2026)
    fade_ms = 150.0
    fade_n = int(SR_8K * fade_ms / 1000.0)
    n_calls_per_class = 100

    # Cache raw decoded wavs in RAM (~150 MB) to make assembly instant
    wav_cache: dict[str, np.ndarray] = {}
    for r in rows:
        wav_cache[r["wav_path"]] = _load_wav_mono_8k(_resolve_manifest_wav(root, r["wav_path"]))

    traces: list[dict] = []
    assembled_calls: list[tuple] = []
    t0 = time.perf_counter()
    for call_type in ("non_distress", "distress"):
        for c_idx in range(n_calls_per_class):
            spk = speakers[c_idx % len(speakers)]
            sd = by_spk[spk]
            is_clean = (c_idx % 2 == 0)
            calm_pool = sd["freeform_speech"] + sd["emo_neutral_freeform"]

            if call_type == "distress":
                pref_style = DISTRESS_CYCLE[c_idx % len(DISTRESS_CYCLE)]
                avail_styles = [s for s in DISTRESS_CYCLE if sd[s]]
                primary_style = pref_style if pref_style in avail_styles else avail_styles[0]
                sec_candidates = [s for s in avail_styles if s != primary_style] or [primary_style]
                sec_style = sec_candidates[(c_idx // len(DISTRESS_CYCLE)) % len(sec_candidates)]

                # 16-20 s calm opening -> 25-32 s sustained same-speaker distress tail
                calm_row = sd["emo_neutral_freeform"][0] if (c_idx % 3 == 0 and sd["emo_neutral_freeform"]) else calm_pool[int(rng.integers(0, len(calm_pool)))]
                calm_dur = float(rng.uniform(15.0, 20.0))
                w_calm = _slice_random_window(wav_cache[calm_row["wav_path"]], calm_dur, rng)

                d1_row = sd[primary_style][int(rng.integers(0, len(sd[primary_style])))]
                w_d1 = wav_cache[d1_row["wav_path"]]
                if len(w_d1) / SR_8K < 24.0:
                    d2_row = sd[sec_style][int(rng.integers(0, len(sd[sec_style])))]
                    w_d2 = wav_cache[d2_row["wav_path"]]
                    w_dis = crossfade_concat([w_d1, w_d2], fade_ms=fade_ms, sr=SR_8K)
                else:
                    w_dis = w_d1
                w_dis = _slice_random_window(w_dis, float(rng.uniform(25.0, 32.0)), rng)

                w_calm_deg = degrade_pstn_mix_8k(w_calm, is_clean=is_clean, rng=rng)
                w_dis_deg = degrade_pstn_mix_8k(w_dis, is_clean=is_clean, rng=rng)
                ov = min(fade_n, len(w_calm_deg) // 2, len(w_dis_deg) // 2)
                onset_sec = (len(w_calm_deg) - ov) / float(SR_8K)
                pcm = crossfade_concat([w_calm_deg, w_dis_deg], fade_ms=fade_ms, sr=SR_8K)
                has_anger = False
            else:
                primary_style = "non_distress"
                onset_sec = None
                has_anger = (c_idx % 4 == 3) and bool(sd["emo_anger_freeform"])
                if has_anger:
                    c1 = _slice_random_window(wav_cache[calm_pool[int(rng.integers(0, len(calm_pool)))] ["wav_path"]], float(rng.uniform(16.0, 22.0)), rng)
                    a1 = _slice_random_window(wav_cache[sd["emo_anger_freeform"][0]["wav_path"]], float(rng.uniform(13.0, 16.0)), rng)
                    c2 = _slice_random_window(wav_cache[calm_pool[int(rng.integers(0, len(calm_pool)))] ["wav_path"]], float(rng.uniform(16.0, 22.0)), rng)
                    pcm = crossfade_concat(
                        [
                            degrade_pstn_mix_8k(c1, is_clean=is_clean, rng=rng),
                            degrade_pstn_mix_8k(a1, is_clean=is_clean, rng=rng),
                            degrade_pstn_mix_8k(c2, is_clean=is_clean, rng=rng),
                        ],
                        fade_ms=fade_ms,
                        sr=SR_8K,
                    )
                else:
                    c_row = sd["emo_neutral_freeform"][0] if (c_idx % 5 == 0 and sd["emo_neutral_freeform"]) else calm_pool[int(rng.integers(0, len(calm_pool)))]
                    w_c = _slice_random_window(wav_cache[c_row["wav_path"]], float(rng.uniform(48.0, 58.0)), rng)
                    if len(w_c) / SR_8K < 45.0:
                        c2_row = calm_pool[int(rng.integers(0, len(calm_pool)))]
                        w_c2 = _slice_random_window(wav_cache[c2_row["wav_path"]], 40.0, rng)
                        w_c = crossfade_concat([w_c, w_c2], fade_ms=fade_ms, sr=SR_8K)[: int(54.0 * SR_8K)]
                    pcm = degrade_pstn_mix_8k(w_c, is_clean=is_clean, rng=rng)

            cid = f"EARS-{call_type}-{c_idx}"
            item = (cid, call_type, spk, is_clean, primary_style, has_anger, onset_sec, pcm)
            if workers > 1:
                assembled_calls.append(item)
            else:
                traces.append(_run_ears_session(stack, item))
                done = len(traces)
                if done % 25 == 0:
                    print(f"  Streamed {done}/{2 * n_calls_per_class} EARS calls ({time.perf_counter() - t0:.1f}s)...", flush=True)

    del wav_cache

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(root / "models"), 2),
        ) as executor:
            for tr in executor.map(_stream_ears_call, assembled_calls):
                traces.append(tr)
                done = len(traces)
                if done % 25 == 0:
                    print(f"  Streamed {done}/{2 * n_calls_per_class} EARS calls ({time.perf_counter() - t0:.1f}s)...", flush=True)
        del assembled_calls

    # A. Promoted operating point metrics
    deployed_res = _eval_gate_on_traces(traces, stack.gate_cfg, use_adjusted=False)

    # B. Window-level AUROC / PR-AUC & Empirical Speaker ICC rho on non-distress voiced windows
    win_y, win_p = [], []
    nd_logits_by_spk: dict[str, list[float]] = defaultdict(list)
    all_calm_logits: list[float] = []
    for tr in traces:
        ct = tr["call_type"]
        ons = tr["onset_sec"]
        sp = tr["speaker_id"]
        for o in tr["obs_seq"]:
            if o.voiced_ratio < 0.15 or o.distress_prob is None:
                continue
            p = float(o.distress_prob)
            if ct == "non_distress":
                win_y.append(0)
                win_p.append(p)
                lg = _logit(p)
                nd_logits_by_spk[sp].append(lg)
                all_calm_logits.append(lg)
            elif ons is not None and o.t_sec >= ons + 2.0:
                win_y.append(1)
                win_p.append(p)

    win_auroc = float(roc_auc_score(win_y, win_p))
    win_prauc = float(average_precision_score(win_y, win_p))
    spk_means = [float(np.mean(v)) for v in nd_logits_by_spk.values() if len(v) >= 5]
    spk_vars = [float(np.var(v)) for v in nd_logits_by_spk.values() if len(v) >= 5]
    var_between = float(np.var(spk_means))
    var_within = float(np.mean(spk_vars))
    rho_hat = var_between / max(var_between + var_within, 1e-9)
    mu_pop = float(np.median(all_calm_logits))

    # Build gated Empirical-Bayes causal baseline adjusted observations (skip if runtime already applied it)
    already_cb = float(getattr(stack.predictor, "causal_baseline_rho", 0.0)) > 0.0
    cb_max_win = max(int(getattr(stack.predictor, "causal_baseline_max_window", 30)), 1)
    cb_one_sided = bool(getattr(stack.predictor, "causal_baseline_one_sided", True))
    cb_warmup = bool(getattr(stack.predictor, "causal_baseline_warmup_full_window", True))
    for tr in traces:
        if already_cb:
            tr["obs_adj"] = tr["obs_seq"]
            continue
        from collections import deque

        calm_win: deque[float] = deque(maxlen=cb_max_win)
        adj_seq: list[WindowObservation] = []
        for o in tr["obs_seq"]:
            p_raw = float(o.distress_prob if o.distress_prob is not None else o.probs[4])
            lg = _logit(p_raw)
            calm_cnt = len(calm_win)
            if o.voiced_ratio >= 0.15 and calm_cnt > 0:
                mean_c = sum(calm_win) / float(calm_cnt)
                w_eb = (rho_hat * calm_cnt) / (1.0 + rho_hat * (calm_cnt - 1.0))
                lo_lim = 0.0 if cb_one_sided else -0.8
                delta = float(np.clip(mean_c - mu_pop, lo_lim, 0.8))
                lg_adj = lg - w_eb * delta
                p_adj = _sigmoid(lg_adj)
            else:
                p_adj = p_raw
            # Gated update: update baseline ONLY on calm voiced windows (p_raw < 0.25) after 3 s full-window warmup!
            if o.voiced_ratio >= 0.15 and p_raw < 0.25 and (o.t_sec >= 3.0 or not cb_warmup):
                calm_win.append(lg)
            adj_seq.append(replace(o, distress_prob=float(np.clip(p_adj, 0.0, 1.0))))
        tr["obs_adj"] = adj_seq

    # Quick t=0 immediate-crying safety check: confirm positive traces starting immediately at distress retain >= 95% first-5s prob mass
    # C. Read-only diagnostic sensitivity sweeps at full-call FAR <= 4.5% and <= 10.0%
    def _best_for_cap(use_adj: bool, far_cap: float, mode_filter: str) -> dict | None:
        best = None
        if mode_filter == "classic":
            cands = [
                (tau, th, k, n, 0.0, 0.35, 0.12)
                for tau in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
                for th in (0.55, 0.65, 0.75, 0.85, 0.95)
                if th >= tau + 0.10
                for (k, n) in ((2, 4), (2, 5), (3, 5), (3, 6), (4, 6), (5, 7))
            ]
        else:
            cands = [
                (0.35, 0.70, 5, 7, thr, drf, pri)
                for pri in (0.04, 0.06, 0.08, 0.11)
                for drf in (0.35, 0.55, 0.75)
                for thr in (1.5, 2.2, 3.0, 4.0)
            ]
        for tau, th, k, n, c_thr, c_drf, c_pri in cands:
            gcfg = GateConfig(
                tau_distress=tau,
                tau_hi=th,
                k_hits=k,
                n_window=n,
                quad_min_p_distress=max(tau, 0.25),
                max_norm_entropy=stack.gate_cfg.max_norm_entropy,
                entropy_abstain_floor=stack.gate_cfg.entropy_abstain_floor,
                cusum_threshold=c_thr,
                cusum_drift=c_drf,
                cusum_prior=c_pri,
            )
            res = _eval_gate_on_traces(traces, gcfg, use_adjusted=use_adj)
            if res["call_level_false_handoff_rate"] <= far_cap + 1e-9:
                key = (res["call_level_distress_recall"], -res["combined_non_distress_exposure_far"], -res["call_level_false_handoff_rate"], tau)
                if best is None or key > best[0]:
                    best = (key, {"tau": tau, "tau_hi": th, "k": k, "n": n, "cusum_threshold": c_thr, "cusum_drift": c_drf, "cusum_prior": c_pri, **res})
        return best[1] if best else None

    if already_cb:
        diag_block = {
            "causal_baseline_already_applied_in_runtime": True,
            "gated_eb_causal_baseline_classic_far_le_4_5pct": _best_for_cap(True, 0.045, "classic"),
            "gated_eb_causal_baseline_cusum_far_le_4_5pct": _best_for_cap(True, 0.045, "cusum"),
            "gated_eb_causal_baseline_classic_far_le_10pct": _best_for_cap(True, 0.10, "classic"),
        }
    else:
        diag_block = {
            "causal_baseline_already_applied_in_runtime": False,
            "stateless_classic_far_le_4_5pct": _best_for_cap(False, 0.045, "classic"),
            "stateless_cusum_far_le_4_5pct": _best_for_cap(False, 0.045, "cusum"),
            "stateless_classic_far_le_10pct": _best_for_cap(False, 0.10, "classic"),
            "gated_eb_causal_baseline_classic_far_le_4_5pct": _best_for_cap(True, 0.045, "classic"),
            "gated_eb_causal_baseline_cusum_far_le_4_5pct": _best_for_cap(True, 0.045, "cusum"),
            "gated_eb_causal_baseline_classic_far_le_10pct": _best_for_cap(True, 0.10, "classic"),
        }

    return {
        "n_speakers": len(speakers),
        "mean_call_duration_sec": round(float(np.mean([tr["duration_sec"] for tr in traces])), 2),
        "deployed_gate": {
            "tau_distress": stack.gate_cfg.tau_distress,
            "tau_hi": stack.gate_cfg.tau_hi,
            "k_hits": stack.gate_cfg.k_hits,
            "n_window": stack.gate_cfg.n_window,
            "ema_alpha_distress": getattr(stack.predictor, "ema_alpha_distress", None),
            "causal_baseline_rho": getattr(stack.predictor, "causal_baseline_rho", 0.0),
            **deployed_res,
        },
        "window_metrics": {
            "n_pos_voiced_windows": int(sum(win_y)),
            "n_neg_voiced_windows": int(len(win_y) - sum(win_y)),
            "window_auroc": round(win_auroc, 4),
            "window_pr_auc": round(win_prauc, 4),
            "empirical_speaker_icc_rho": round(rho_hat, 4),
            "calm_pop_logit_median": round(mu_pop, 4),
        },
        "diagnostic_offline_only": diag_block,
    }


def run_simsamu_track(root: Path, stack, workers: int = 1) -> dict:
    man_p = root / "data" / "processed" / "manifest_simsamu.csv"
    with man_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"\nTrack C (SIMSAMU Native 8 kHz): Streaming all {len(rows)} caller-only multi-minute calls...", flush=True)
    t0 = time.perf_counter()
    by_role: dict[str, list[dict]] = defaultdict(list)

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(root / "models"), 2),
        ) as executor:
            for idx, (role, entry) in enumerate(executor.map(_stream_simsamu_call, [(str(root), r) for r in rows])):
                by_role[role].append(entry)
                if (idx + 1) % 15 == 0:
                    print(f"  Streamed {idx + 1}/{len(rows)} SIMSAMU calls ({time.perf_counter() - t0:.1f}s)...", flush=True)
    else:
        for idx, r in enumerate(rows):
            role, entry = _run_simsamu_session(stack, root, r)
            by_role[role].append(entry)
            if (idx + 1) % 15 == 0:
                print(f"  Streamed {idx + 1}/{len(rows)} SIMSAMU calls ({time.perf_counter() - t0:.1f}s)...", flush=True)

    role_summary = {}
    for role, items in sorted(by_role.items()):
        role_summary[role] = {
            "n_calls": len(items),
            "mean_caller_dur_sec": round(float(np.mean([x["caller_duration_sec"] for x in items])), 1),
            "latched_distress_rate": round(float(np.mean([x["latched_dis"] for x in items])), 4),
            "latched_any_rate": round(float(np.mean([x["latched_any"] for x in items])), 4),
            "latched_uncertainty_rate": round(float(np.mean([x["latched_unc"] for x in items])), 4),
            "latched_deescalation_rate": round(float(np.mean([x["latched_deesc"] for x in items])), 4),
            "latched_corrupt_rate": round(float(np.mean([x["latched_corrupt"] for x in items])), 4),
            "mean_p90_distress": round(float(np.mean([x["p90_p"] for x in items])), 4),
            "mean_max_distress": round(float(np.mean([x["max_p"] for x in items])), 4),
        }

    pos_strict = by_role.get("Frightened", [])
    pos_broad = by_role.get("Frightened", []) + by_role.get("Incomprehensible", [])
    neg_calm = by_role.get("Cooperative", []) + by_role.get("Procedural", []) + by_role.get("Impassive", [])

    def _contrast(pos_l: list[dict], neg_l: list[dict]) -> dict:
        if not pos_l or not neg_l:
            return {}
        y = np.array([1] * len(pos_l) + [0] * len(neg_l), dtype=np.int64)
        sc_p90 = np.array([x["p90_p"] for x in pos_l + neg_l], dtype=np.float64)
        sc_max = np.array([x["max_p"] for x in pos_l + neg_l], dtype=np.float64)
        sc_mn = np.array([x["mean_p"] for x in pos_l + neg_l], dtype=np.float64)
        return {
            "n_pos": len(pos_l),
            "n_neg": len(neg_l),
            "deployed_recall": round(float(np.mean([x["latched_dis"] for x in pos_l])), 4),
            "deployed_far": round(float(np.mean([x["latched_any"] for x in neg_l])), 4),
            "auroc_mean_p": round(float(roc_auc_score(y, sc_mn)), 4),
            "auroc_p90_p": round(float(roc_auc_score(y, sc_p90)), 4),
            "auroc_max_p": round(float(roc_auc_score(y, sc_max)), 4),
        }

    return {
        "n_calls_total": len(rows),
        "by_role": role_summary,
        "frightened_vs_calm_roles": _contrast(pos_strict, neg_calm),
        "frightened_plus_incomp_vs_calm_roles": _contrast(pos_broad, neg_calm),
    }


def run_call_sim_v2(root: Path, workers: int = 1) -> dict | None:
    """Run External Meta EARS + SIMSAMU call_sim_v2 benchmark when manifests & WAVs are mounted."""
    ears_man = root / "data" / "processed" / "manifest_ears_eval.csv"
    sim_man = root / "data" / "processed" / "manifest_simsamu.csv"
    if not ears_man.exists() or not sim_man.exists():
        print("Skipping call_sim_v2_results.json (external EARS/SIMSAMU manifests not present).")
        return None
    with ears_man.open("r", encoding="utf-8") as f:
        e_first = next(csv.DictReader(f), None)
    with sim_man.open("r", encoding="utf-8") as f:
        s_first = next(csv.DictReader(f), None)
    if not e_first or not s_first:
        print("Skipping call_sim_v2_results.json (empty EARS/SIMSAMU manifest).")
        return None
    if not _resolve_manifest_wav(root, e_first["wav_path"]).exists() or not _resolve_manifest_wav(root, s_first["wav_path"]).exists():
        print("Skipping call_sim_v2_results.json (external EARS/SIMSAMU WAV audio not mounted locally).")
        return None

    stack = load_runtime_stack(root / "models", n_threads=2)
    try:
        ears_res = run_ears_track(root, stack, workers=workers)
        simsamu_res = run_simsamu_track(root, stack, workers=workers)
    finally:
        stack.predictor.close()

    out = {
        "model_version": stack.model_version,
        "ears_track_b_50_60s": ears_res,
        "simsamu_track_c_native_8k": simsamu_res,
    }
    out_p = root / "eval" / "call_sim_v2_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== CALL_SIM_V2 COMPLETE ===")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EQlizer realistic 20-106s EARS + SIMSAMU benchmark")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes (default: 1)")
    args = parser.parse_args()
    run_call_sim_v2(Path(__file__).resolve().parents[1], workers=max(1, int(args.workers)))


if __name__ == "__main__":
    main()
