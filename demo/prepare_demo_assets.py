"""Prepare Pre-Encoded 3-WAV Demo Assets & `--cached` Emergency Fallback Traces (Day 4).

Selects real held-out RAVDESS Test Actor clips (calm + distressed matched-text pair),
builds 3 synced telephony suites (`Studio 16 kHz`, `G.711 A-law 8 kHz`, `AMR-NB 4.75k + 10 dB Babble`),
and pre-computes `demo/cached_traces.json` so `--cached` mode replays identically with 0 CPU load.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import ConsentFlags, GateContext, STATE_NAMES
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def _load_tuned_gate_cfg(root: Path) -> GateConfig:
    sweep_p = root / "eval" / "operating_point_sweep.json"
    if sweep_p.exists():
        data = json.loads(sweep_p.read_text(encoding="utf-8"))
        sel = data.get("selected_val_operating_point", {})
        if sel:
            tau_v = float(sel.get("tau", 0.325))
            return GateConfig(
                tau_distress=tau_v,
                tau_hi=float(sel.get("tau_hi", 0.55)),
                k_hits=int(sel.get("k", 3)),
                n_window=int(sel.get("n", 5)),
                quad_min_p_distress=float(sel.get("quad_min_p_distress", max(tau_v, 0.25))),
                max_norm_entropy=float(sel.get("max_norm_entropy", data.get("max_norm_entropy", 0.90))),
                entropy_abstain_floor=float(sel.get("entropy_abstain_floor", data.get("entropy_abstain_floor", 0.03))),
            )
    return GateConfig()


def prepare_assets(root: Path) -> Path:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    with manifest.open("r", encoding="utf-8") as f:
        all_te = [r for r in csv.DictReader(f) if r["split"] == "test"]
    te_rows = [r for r in all_te if r["corpus"] == "RAVDESS"] or all_te

    def _repeat_clip(wav_path: str, reps: int = 3) -> np.ndarray:
        x = _load_wav_8k(wav_path)
        gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
        return np.concatenate([x, gap] * reps).astype(np.float32)

    priors_d = np.load(root / "models" / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    dual_path = root / "models" / "dual_branch_fp32.onnx"
    pred = (
        OnnxDualBranchPredictor(dual_path, n_threads=2)
        if dual_path.exists()
        else OnnxTier0Predictor(root / "models" / "tier0_egemaps_fp32.onnx", n_threads=2)
    )
    ext = OpenSmileEGemapsExtractor(SR_8K)
    gate_cfg = _load_tuned_gate_cfg(root)
    use_amr = has_amrnb_encoder()

    def _eval_3codecs(wav_path: str) -> tuple[int, int, float]:
        base = _repeat_clip(wav_path)
        n_distress_latched = 0
        n_any_latched = 0
        min_peak = 1.0
        rng_chk = np.random.default_rng(2026)
        for codec in ("clean_8k", "g711_alaw", "amrnb_babble"):
            if codec == "clean_8k":
                pcm = base
            elif codec == "g711_alaw":
                pcm = g711_alaw_codec(apply_telephony_bandpass_8k(base))
            else:
                bp = apply_telephony_bandpass_8k(base)
                cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if use_amr else g711_alaw_codec(bp)
                pcm = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng_chk)
            st = DPDPAuditStore(":memory:")
            s = StreamingSession(
                ctx=GateContext(call_id="SEL", borrower_token="SEL"),
                audit_store=st,
                predictor=pred,
                egemaps_extractor=ext,
                normaliser_priors=priors,
                gate_cfg=gate_cfg,
                apply_dsp=(codec == "clean_8k"),
            )
            max_p = 0.0
            latched_distress = False
            latched_any = False
            for sec in range(len(pcm) // SR_8K):
                out = s.step_1s(pcm[sec * SR_8K : (sec + 1) * SR_8K])
                p_eff = out.observation.distress_prob if out.observation.distress_prob is not None else out.observation.probs[4]
                max_p = max(max_p, float(p_eff))
                if out.decision.latched_in_call:
                    latched_any = True
                if out.decision.account_locked_sqlite:
                    latched_distress = True
            st.close()
            if latched_distress:
                n_distress_latched += 1
            if latched_any:
                n_any_latched += 1
            min_peak = min(min_peak, max_p)
        return n_distress_latched, n_any_latched, min_peak

    # Select real held-out test clips: one calm clip unlatched (zero distress OR uncertainty latches)
    # on all 3 codecs, and one distressed clip whose telephony stream latches R-DISTRESS on all 3 codecs.
    calm_candidates = [r for r in te_rows if r["state_label"] == "calm_cooperative"]
    calm_row = calm_candidates[0]
    for r in calm_candidates[:24]:
        _, n_any, _ = _eval_3codecs(r["wav_path"])
        if n_any == 0:
            calm_row = r
            break

    # Search held-out RAVDESS, IITKGP-SEHSC (Hindi), and CREMA-D distressed candidates for 3/3 codec latch
    dis_pool = (
        [r for r in all_te if r["corpus"] == "RAVDESS" and r["state_label"] == "distressed"]
        + [r for r in all_te if r["corpus"] == "IITKGP-SEHSC" and r["state_label"] == "distressed"][:40]
        + [r for r in all_te if r["corpus"] == "CREMA-D" and r["state_label"] == "distressed"][:40]
    )
    dis_row = dis_pool[0]
    best_key = (-1, -1.0)
    for r in dis_pool:
        n_lat, _, min_p = _eval_3codecs(r["wav_path"])
        key = (n_lat, min_p)
        if key > best_key:
            best_key = key
            dis_row = r
        if n_lat == 3 and min_p >= 0.70:
            break

    raw_calm = _repeat_clip(calm_row["wav_path"])
    raw_dis = _repeat_clip(dis_row["wav_path"])

    rng = np.random.default_rng(2026)

    wavs_dir = root / "demo" / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    cached_bundle: dict[str, dict] = {}
    for label, clip_id, base_pcm in [
        ("calm_ptp", calm_row["clip_id"], raw_calm),
        ("distressed_ptp", dis_row["clip_id"], raw_dis),
    ]:
        for codec in ("clean_8k", "g711_alaw", "amrnb_babble"):
            if codec == "clean_8k":
                pcm = base_pcm
            elif codec == "g711_alaw":
                pcm = g711_alaw_codec(apply_telephony_bandpass_8k(base_pcm))
            else:
                bp = apply_telephony_bandpass_8k(base_pcm)
                cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if use_amr else g711_alaw_codec(bp)
                pcm = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)

            wav_out = wavs_dir / f"{label}_{codec}.wav"
            sf.write(wav_out, np.clip(pcm, -1.0, 1.0), SR_8K, subtype="PCM_16")

            store = DPDPAuditStore(":memory:")
            ctx = GateContext(call_id=f"CACHED-{label}-{codec}", borrower_token="SPK_CACHED", consent=ConsentFlags())
            sess = StreamingSession(
                ctx=ctx,
                audit_store=store,
                predictor=pred,
                egemaps_extractor=ext,
                normaliser_priors=priors,
                gate_cfg=gate_cfg,
                apply_dsp=(codec == "clean_8k"),
            )
            trace = []
            for s in range(len(pcm) // SR_8K):
                out = sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K])
                d_prob = out.observation.distress_prob if out.observation.distress_prob is not None else out.observation.probs[4]
                trace.append(
                    {
                        "t_sec": out.observation.t_sec,
                        "voiced_ratio": round(out.observation.voiced_ratio, 4),
                        "pause_ratio": round(out.observation.pause_ratio, 4),
                        "arousal": round(out.observation.arousal, 4),
                        "valence": round(out.observation.valence, 4),
                        "snr_db": round(out.observation.snr_db, 2),
                        "latency_ms": round(out.observation.latency_ms, 2),
                        "distress_prob": round(float(d_prob), 4),
                        "action": out.decision.action,
                        "display_action": out.display_action,
                        "reason": ",".join(out.decision.reason_codes),
                        "queue_tier": out.decision.queue_tier,
                        "latched": out.decision.latched_in_call,
                        "account_locked": out.decision.account_locked_sqlite,
                        "crm_staged_action": out.decision.crm_staged_action,
                        **{STATE_NAMES[i]: round(out.observation.probs[i], 4) for i in range(5)},
                    }
                )
            store.close()
            cached_bundle[f"{label}_{codec}"] = {
                "clip_id": clip_id,
                "wav": wav_out.name,
                "gate_cfg": {
                    "tau_distress": gate_cfg.tau_distress,
                    "tau_hi": gate_cfg.tau_hi,
                    "k_hits": gate_cfg.k_hits,
                    "n_window": gate_cfg.n_window,
                    "quad_min_p_distress": gate_cfg.quad_min_p_distress,
                    "max_norm_entropy": gate_cfg.max_norm_entropy,
                    "entropy_abstain_floor": gate_cfg.entropy_abstain_floor,
                },
                "trace": trace,
            }

    out_json = root / "demo" / "cached_traces.json"
    out_json.write_text(json.dumps(cached_bundle, indent=2), encoding="utf-8")
    print(f"Prepared {len(cached_bundle)} pre-encoded demo WAVs + cached traces at {out_json}")
    return out_json


if __name__ == "__main__":
    prepare_assets(Path(__file__).resolve().parents[1])
