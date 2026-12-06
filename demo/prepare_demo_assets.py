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
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext, STATE_NAMES
from runtime.stream_engine import StreamingSession
from train.run_tier0_pipeline import _load_wav_8k


def prepare_assets(root: Path) -> Path:
    manifest = root / "data" / "processed" / "manifest_frozen.csv"
    with manifest.open("r", encoding="utf-8") as f:
        te_rows = [r for r in csv.DictReader(f) if r["split"] == "test" and r["corpus"] == "RAVDESS"]

    calm_row = next(r for r in te_rows if r["state_label"] == "calm_cooperative")
    dis_row = next(r for r in te_rows if r["state_label"] == "distressed")

    def _repeat_clip(wav_path: str, reps: int = 3) -> np.ndarray:
        x = _load_wav_8k(wav_path)
        gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
        return np.concatenate([x, gap] * reps).astype(np.float32)

    raw_calm = _repeat_clip(calm_row["wav_path"])
    raw_dis = _repeat_clip(dis_row["wav_path"])

    rng = np.random.default_rng(2026)
    use_amr = has_amrnb_encoder()

    wavs_dir = root / "demo" / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    priors_d = np.load(root / "models" / "priors_egemaps_8k.npz")
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])
    pred = OnnxTier0Predictor(root / "models" / "tier0_egemaps_fp32.onnx", n_threads=2)
    ext = OpenSmileEGemapsExtractor(SR_8K)

    cached_bundle: dict[str, dict] = {}
    for label, base_pcm in [("calm_ptp", raw_calm), ("distressed_ptp", raw_dis)]:
        for codec in ("studio", "g711_alaw", "amrnb_babble"):
            if codec == "studio":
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
            sess = StreamingSession(ctx=ctx, audit_store=store, predictor=pred, egemaps_extractor=ext, normaliser_priors=priors)
            trace = []
            for s in range(len(pcm) // SR_8K):
                out = sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K])
                trace.append(
                    {
                        "t_sec": out.observation.t_sec,
                        "arousal": round(out.observation.arousal, 4),
                        "valence": round(out.observation.valence, 4),
                        "snr_db": round(out.observation.snr_db, 2),
                        "latency_ms": round(out.observation.latency_ms, 2),
                        "action": out.decision.action,
                        "display_action": out.display_action,
                        "reason": ",".join(out.decision.reason_codes),
                        "latched": out.decision.latched_in_call,
                        **{STATE_NAMES[i]: round(out.observation.probs[i], 4) for i in range(5)},
                    }
                )
            store.close()
            cached_bundle[f"{label}_{codec}"] = {"wav": wav_out.name, "trace": trace}

    out_json = root / "demo" / "cached_traces.json"
    out_json.write_text(json.dumps(cached_bundle, indent=2), encoding="utf-8")
    print(f"Prepared {len(cached_bundle)} pre-encoded demo WAVs + cached traces at {out_json}")
    return out_json


if __name__ == "__main__":
    prepare_assets(Path(__file__).resolve().parents[1])
