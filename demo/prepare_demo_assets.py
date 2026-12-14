"""Prepare Pre-Encoded 3-WAV Demo Assets & `--cached` Emergency Fallback Traces (v7.0).

Selects a real held-out matched-text Test pair (identical corpus & sentence_id: calm vs. distressed),
builds 3 synced telephony suites (`Clean 8 kHz PCM`, `G.711 A-law 8 kHz`, `AMR-NB 4.75k + 10 dB Babble`),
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
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import ConsentFlags, DEFAULT_MODEL_VERSION, GateContext, STATE_NAMES
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


MATCHED_SENTENCE_TEXT: dict[tuple[str, int], str] = {
    ("RAVDESS", 0): "Kids are talking by the door.",
    ("RAVDESS", 1): "Dogs are sitting by the door.",
    ("CREMA-D", 0): "It's eleven o'clock.",
    ("CREMA-D", 1): "That is exactly what happened.",
    ("CREMA-D", 2): "I'm on my way to the meeting.",
    ("CREMA-D", 3): "I wonder what this is about.",
    ("CREMA-D", 4): "The airplane is almost full.",
    ("CREMA-D", 5): "Maybe tomorrow it will be cold.",
    ("CREMA-D", 6): "I would like a new alarm clock.",
    ("CREMA-D", 7): "I think I have a doctor's appointment.",
    ("CREMA-D", 8): "Don't forget a jacket.",
    ("CREMA-D", 9): "I think I've seen this before.",
    ("CREMA-D", 10): "The surface is slick.",
    ("CREMA-D", 11): "We'll stop in a couple of minutes.",
}


def prepare_assets(root: Path) -> Path:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    with manifest.open("r", encoding="utf-8") as f:
        all_te = [r for r in csv.DictReader(f) if r["split"] == "test"]

    def _repeat_clip(wav_path: str, reps: int = 3) -> np.ndarray:
        x = _load_wav_8k(wav_path)
        gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
        return np.concatenate([x, gap] * reps).astype(np.float32)

    mdir = root / "models"
    if (mdir / "dual_branch_fp32.onnx").exists() and (mdir / "ensemble_config.json").exists():
        stack = load_runtime_stack(mdir, n_threads=2)
        pred = stack.predictor
        ext = stack.egemaps_extractor
        priors = stack.priors
        gate_cfg = stack.gate_cfg
    else:
        priors_d = np.load(mdir / "priors_egemaps_8k.npz")
        priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
        pred = OnnxTier0Predictor(mdir / "tier0_egemaps_fp32.onnx", n_threads=2)
        ext = OpenSmileEGemapsExtractor(SR_8K)
        gate_cfg = load_runtime_gate_config(mdir, fallback_sweep_json=root / "eval" / "operating_point_sweep.json")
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
                skip_inference_after_terminal_latch=False,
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
            s.close()
            if latched_distress:
                n_distress_latched += 1
            if latched_any:
                n_any_latched += 1
            min_peak = min(min_peak, max_p)
        return n_distress_latched, n_any_latched, min_peak

    # Select a TRUE held-out matched-text pair sharing (corpus, sentence_id):
    # one calm clip unlatched (0 distress & 0 uncertainty latches across all 3 codecs)
    # and one distressed clip that latches R-DISTRESS on all 3 codecs.
    calm_row = None
    dis_row = None
    search_corpora = ["RAVDESS", "CREMA-D"]
    best_pair_score = (-1, -1.0)
    for corp in search_corpora:
        sent_ids = sorted(
            {
                int(r["sentence_id"])
                for r in all_te
                if r["corpus"] == corp and int(r["sentence_id"]) >= 0
            }
        )
        for sid in sent_ids:
            calm_pool = [
                r
                for r in all_te
                if r["corpus"] == corp and int(r["sentence_id"]) == sid and r["state_label"] == "calm_cooperative"
            ]
            dis_pool = [
                r
                for r in all_te
                if r["corpus"] == corp and int(r["sentence_id"]) == sid and r["state_label"] == "distressed"
            ]
            if not calm_pool or not dis_pool:
                continue
            cand_calm = None
            for r in calm_pool[:16]:
                _, n_any, _ = _eval_3codecs(r["wav_path"])
                if n_any == 0:
                    cand_calm = r
                    break
            if cand_calm is None:
                continue
            cand_dis = None
            best_dis_key = (-1, -1.0)
            for r in dis_pool[:16]:
                n_lat, _, min_p = _eval_3codecs(r["wav_path"])
                key = (n_lat, min_p)
                if key > best_dis_key:
                    best_dis_key = key
                    cand_dis = r
                if n_lat == 3 and min_p >= 0.50:
                    break
            if cand_dis is not None and best_dis_key[0] == 3 and best_dis_key > best_pair_score:
                best_pair_score = best_dis_key
                calm_row = cand_calm
                dis_row = cand_dis
                if best_dis_key[1] >= 0.50:
                    break
        if calm_row is not None and dis_row is not None and best_pair_score[0] == 3:
            break

    if calm_row is None or dis_row is None:
        raise RuntimeError(
            "No held-out matched-text (corpus, sentence_id) pair passed 0/3 calm + 3/3 distress across all 3 codecs."
        )

    raw_calm = _repeat_clip(calm_row["wav_path"])
    raw_dis = _repeat_clip(dis_row["wav_path"])

    wavs_dir = root / "demo" / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    cached_bundle: dict[str, dict] = {}
    for label, row_sel, base_pcm in [
        ("calm_ptp", calm_row, raw_calm),
        ("distressed_ptp", dis_row, raw_dis),
    ]:
        clip_id = row_sel["clip_id"]
        corp = row_sel["corpus"]
        sent_id = int(row_sel["sentence_id"])
        sent_text = MATCHED_SENTENCE_TEXT.get((corp, sent_id), "")
        for codec in ("clean_8k", "g711_alaw", "amrnb_babble"):
            rng = np.random.default_rng(2026)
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
                skip_inference_after_terminal_latch=False,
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
            sess.close()
            cached_bundle[f"{label}_{codec}"] = {
                "clip_id": clip_id,
                "corpus": corp,
                "sentence_id": sent_id,
                "matched_text_sentence": sent_text,
                "wav": wav_out.name,
                "model_version": getattr(pred, "model_version", DEFAULT_MODEL_VERSION),
                "gate_cfg": {
                    "tau_distress": gate_cfg.tau_distress,
                    "tau_hi": gate_cfg.tau_hi,
                    "k_hits": gate_cfg.k_hits,
                    "n_window": gate_cfg.n_window,
                    "quad_min_p_distress": gate_cfg.quad_min_p_distress,
                    "max_norm_entropy": gate_cfg.max_norm_entropy,
                    "entropy_abstain_floor": gate_cfg.entropy_abstain_floor,
                    "cusum_threshold": gate_cfg.cusum_threshold,
                    "cusum_drift": gate_cfg.cusum_drift,
                    "cusum_prior": gate_cfg.cusum_prior,
                },
                "trace": trace,
            }

    out_json = root / "demo" / "cached_traces.json"
    out_json.write_text(json.dumps(cached_bundle, indent=2), encoding="utf-8")
    print(f"Prepared {len(cached_bundle)} pre-encoded demo WAVs + cached traces at {out_json}")
    return out_json


if __name__ == "__main__":
    prepare_assets(Path(__file__).resolve().parents[1])
