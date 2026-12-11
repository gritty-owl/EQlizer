"""CLI WAV Inference & SafetyGate Inspection Tool for EQlizer v3.1.

Drop in one or more `.wav` files (or a directory containing `.wav` files) to inspect
predicted Arousal, Valence, 5-class probabilities, CPU latency, and SafetyGate decisions
for `tier0_egemaps_fp32.onnx` and/or `dual_branch_fp32.onnx`.

Examples:
    .venv/Scripts/python.exe demo/predict_wav.py path/to/audio.wav
    .venv/Scripts/python.exe demo/predict_wav.py path/to/wav_folder/ --model both --trace
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext, STATE_NAMES
from runtime.stream_engine import StepOutput, StreamingSession


def load_wav_8k(wav_path: Path, apply_telephony: bool = False) -> np.ndarray:
    """Load a WAV file as mono float32 resampled to 8 kHz."""
    pcm, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sr != SR_8K:
        g = int(np.gcd(sr, SR_8K))
        pcm = sig.resample_poly(pcm, SR_8K // g, sr // g).astype(np.float32)
    if apply_telephony:
        pcm = g711_alaw_codec(apply_telephony_bandpass_8k(pcm))
    return pcm


def collect_wavs(inputs: list[str]) -> list[Path]:
    """Expand file and directory arguments into a sorted list of `.wav` paths."""
    wavs: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            wavs.extend(sorted(p.rglob("*.wav")))
        elif p.is_file():
            wavs.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {item}")
    return wavs


def build_predictors(models_dir: Path, selection: str) -> list[tuple[str, object]]:
    """Instantiate requested ONNX predictor(s) from `models/`."""
    specs = {
        "tier0": ("tier0_egemaps_fp32.onnx", OnnxTier0Predictor),
        "dual_branch": ("dual_branch_fp32.onnx", OnnxDualBranchPredictor),
    }
    keys = ["tier0", "dual_branch"] if selection == "both" else [selection]
    loaded: list[tuple[str, object]] = []
    for key in keys:
        filename, cls = specs[key]
        path = models_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing model artifact: {path}")
        loaded.append((key, cls(path, n_threads=2)))
    return loaded


def run_wav_through_session(
    pcm_8k: np.ndarray,
    predictor: object,
    extractor: OpenSmileEGemapsExtractor,
    priors: NormaliserPriors,
    ctx: GateContext,
) -> list[StepOutput]:
    """Stream `pcm_8k` in 1-second chunks through `StreamingSession`."""
    if len(pcm_8k) < SR_8K:
        padded = np.zeros(SR_8K, dtype=np.float32)
        padded[-len(pcm_8k) :] = pcm_8k
        chunks = [padded]
    else:
        n_full = len(pcm_8k) // SR_8K
        chunks = [pcm_8k[i * SR_8K : (i + 1) * SR_8K] for i in range(n_full)]
        rem = len(pcm_8k) % SR_8K
        if rem >= SR_8K // 4:
            tail = np.zeros(SR_8K, dtype=np.float32)
            tail[:rem] = pcm_8k[n_full * SR_8K :]
            chunks.append(tail)

    store = DPDPAuditStore(":memory:")
    try:
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=predictor,
            egemaps_extractor=extractor,
            normaliser_priors=priors,
        )
        return [sess.step_1s(chunk) for chunk in chunks]
    finally:
        store.close()


def format_step_summary(step: StepOutput) -> str:
    """Format a single 1 Hz `StepOutput` into a readable report block."""
    obs = step.observation
    dec = step.decision
    top_idx = int(np.argmax(obs.probs))
    probs_str = ", ".join(f"{name}={p:.4f}" for name, p in zip(STATE_NAMES, obs.probs))
    lines = [
        f"  t={obs.t_sec:.0f}s | Arousal={obs.arousal:+.4f} | Valence={obs.valence:+.4f} | "
        f"Top={STATE_NAMES[top_idx]} ({obs.probs[top_idx]:.4f}) | "
        f"DistressBin={obs.distress_prob if obs.distress_prob is not None else obs.probs[4]:.4f} | "
        f"SNR={obs.snr_db:.1f} dB | Voiced={obs.voiced_ratio:.2f} | Latency={obs.latency_ms:.2f} ms",
        f"  Probs : {probs_str}",
        f"  Gate  : action={dec.action!r} | reasons={list(dec.reason_codes)} | "
        f"latched={dec.latched_in_call} | queue={dec.queue_tier} | uncertain={dec.uncertainty_badge}",
    ]
    if dec.crm_staged_action:
        lines.append(f"  CRM   : {dec.crm_staged_action}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EQlizer ONNX models + SafetyGate on local .wav files.")
    parser.add_argument("inputs", nargs="+", help="One or more .wav files or directories containing .wav files.")
    parser.add_argument("--model", choices=("tier0", "dual_branch", "both"), default="both", help="Which ONNX model to run.")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models", help="Directory containing ONNX models and priors.")
    parser.add_argument("--trace", action="store_true", help="Print per-second streaming trace instead of only the final summary.")
    parser.add_argument("--telephony", action="store_true", help="Apply 300-3400 Hz bandpass + G.711 A-law degradation before inference.")
    parser.add_argument("--loan-type", choices=("general_recovery", "microfinance_loan"), default="general_recovery")
    parser.add_argument("--ist-hour", type=float, default=11.0, help="IST hour for RBI calling-window check.")
    parser.add_argument("--dpd-bucket", type=int, default=45, help="Days past due bucket for CRM staging.")
    parser.add_argument("--no-consent", action="store_true", help="Simulate withdrawn DPDP affect-analysis consent.")
    args = parser.parse_args()

    wavs = collect_wavs(args.inputs)
    if not wavs:
        print("No .wav files found.", file=sys.stderr)
        return 1

    priors_path = args.models_dir / "priors_egemaps_8k.npz"
    if not priors_path.exists():
        raise FileNotFoundError(f"Missing priors file: {priors_path}")
    priors_d = np.load(priors_path)
    priors = NormaliserPriors(mu_pop=priors_d["mu_pop"], sigma_pop=priors_d["sigma_pop"])

    predictors = build_predictors(args.models_dir, args.model)
    extractor = OpenSmileEGemapsExtractor(SR_8K)

    for wav_path in wavs:
        pcm_8k = load_wav_8k(wav_path, apply_telephony=args.telephony)
        dur_sec = len(pcm_8k) / float(SR_8K)
        print(f"\n=== {wav_path} ({dur_sec:.2f}s @ 8 kHz) ===")
        for model_name, pred in predictors:
            ctx = GateContext(
                call_id=f"CLI-{wav_path.stem}-{model_name}",
                borrower_token=f"CLI-{wav_path.stem}",
                loan_type=args.loan_type,
                ist_hour=args.ist_hour,
                dpd_bucket=args.dpd_bucket,
                consent=ConsentFlags(affect_analysis=not args.no_consent),
            )
            steps = run_wav_through_session(pcm_8k, pred, extractor, priors, ctx)
            print(f"[{model_name}] ({len(steps)} window(s))")
            if args.trace:
                for step in steps:
                    print(format_step_summary(step))
            else:
                print(format_step_summary(steps[-1]))
                avg_lat = float(np.mean([s.observation.latency_ms for s in steps]))
                print(f"  Avg Latency: {avg_lat:.2f} ms/window")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
