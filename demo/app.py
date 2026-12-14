"""EQlizer v7.0 — Two-Tab Live Agent Copilot & Judge Telemetry Dashboard (Streamlit).

Loads the locked v7.0 Hybrid 6L-SSL + Dual-Branch + <1 ms HistGBDT ONNX FP32 ensemble
via canonical `runtime/loader.py` (`models/ssl_pstn_6l_v7_fp32.onnx` + `models/dual_branch_fp32.onnx`
+ `models/egemaps_gbdt_*.onnx`, falling back to Tier-0 or Stub) + codec-matched priors + real
`openSMILE eGeMAPSv02` extractor, or replays zero-CPU pre-computed traces under `--cached`.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import replace as _dc_replace
from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import compute_bfsi_roi_economics
from outbox_relay import OutboxRelayWorker, RelayResult
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec, sanitize_headroom_8k
from runtime.audit_store import DPDPAuditStore
from runtime.crm_policy import POLICY_VERSION, CrmPolicyConfig
from runtime.dispatcher import ActionDispatcher
from runtime.loader import load_runtime_gate_config, load_runtime_stack as load_canonical_runtime_stack
from runtime.model_onnx import OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig
from runtime.schemas import (
    ConsentFlags,
    DEFAULT_MODEL_VERSION,
    GateContext,
    IdempotencyConflictError,
    LockStateConflictError,
    STATE_NAMES,
    WindowObservation,
)
from runtime.stream_engine import StepOutput, StreamingSession

IVR_ENGLISH = (
    "This recovery call is recorded for quality. With your permission, an offline tool will "
    "analyse voice tone—never your words—to ensure respectful service. Press 1 to allow tone "
    "safety, or press 2 or tell the agent anytime to continue normally without it."
)
IVR_HINDI = (
    "यह कॉल गुणवत्ता के लिए रिकॉर्ड की जा रही है। आपकी अनुमति से, विनम्र सेवा सुनिश्चित करने "
    "हेतु एक ऑफ़लाइन सिस्टम केवल आपकी आवाज़ के लहज़े का विश्लेषण करेगा, शब्दों का नहीं। अनुमति "
    "के लिए 1 दबाएँ, या बिना इसके सामान्य बात जारी रखने के लिए 2 दबाएँ अथवा एजेंट को कभी भी बताएँ।"
)


@st.cache_resource
def _load_runtime_stack():
    """Load real ONNX model, codec-matched priors, and openSMILE extractor once per session."""
    models_dir = ROOT / "models"
    priors_file = models_dir / "priors_egemaps_8k.npz"
    dual_file = models_dir / "dual_branch_fp32.onnx"
    cfg_file = models_dir / "ensemble_config.json"
    tier0_file = models_dir / "tier0_egemaps_fp32.onnx"

    if dual_file.exists() and cfg_file.exists():
        stack = load_canonical_runtime_stack(models_dir, n_threads=2)
        return stack.predictor, stack.egemaps_extractor, stack.priors, stack.model_label, stack.license_tier

    priors = None
    if priors_file.exists():
        d = np.load(priors_file)
        priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])

    if tier0_file.exists():
        return (
            OnnxTier0Predictor(tier0_file, n_threads=2),
            OpenSmileEGemapsExtractor(SR_8K),
            priors,
            "Tier-0 ONNX FP32 (eGeMAPS 93-d Residual Gated MLP + GRL)",
            "research_nc",
        )
    return None, None, priors, "Stub Acoustic Predictor (No ONNX model found)", "research_nc"


class _DemoDryRunTransport:
    """In-process dry-run CRM webhook transport for interactive OutboxRelayWorker testing."""

    def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
        del headers
        return RelayResult(ok=True, external_crm_ref=f"CRM-DEMO-{event['id']}")


@st.cache_data
def _load_heldout_test_clips() -> list[dict]:
    manifest = ROOT / "data" / "processed" / "manifest_frozen.csv"
    if not manifest.exists():
        return []
    out = []
    with manifest.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r.get("corpus") != "IITKGP-SEHSC" and Path(r["wav_path"]).exists():
                out.append(r)
    return out


@st.cache_data
def _load_iitkgp_test_clips() -> list[dict]:
    """Load strictly unseen IITKGP-SEHSC Hindi test clips (4 speakers: 2M + 2F)."""
    manifest = ROOT / "data" / "processed" / "manifest_frozen.csv"
    out: list[dict] = []
    if manifest.exists():
        with manifest.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("corpus") == "IITKGP-SEHSC" and r["split"] == "test" and Path(r["wav_path"]).exists():
                    out.append(r)
    if not out:
        iit_root = ROOT / "data" / "raw" / "iitkgp_sehsc"
        if iit_root.exists():
            from dataclasses import asdict
            from data.splits import build_iitkgp_records

            for rec in build_iitkgp_records(iit_root):
                if rec.split == "test" and Path(rec.wav_path).exists():
                    out.append(asdict(rec))
    return out


@st.cache_data
def _load_indian_test_clips() -> list[dict]:
    meta = ROOT / "local_audio" / "meta.csv"
    if not meta.exists():
        return []
    out = []
    with meta.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            wav_p = ROOT / r["wav_path"]
            if wav_p.exists():
                r["abs_wav_path"] = str(wav_p)
                out.append(r)
    return out


@st.cache_data
def _load_cached_traces() -> dict:
    p = ROOT / "demo" / "cached_traces.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def _load_operating_point() -> tuple[GateConfig, dict]:
    p = ROOT / "eval" / "operating_point_sweep.json"
    cfg = load_runtime_gate_config(ROOT / "models", fallback_sweep_json=p)
    test_res = json.loads(p.read_text(encoding="utf-8")).get("held_out_test_result", {}) if p.exists() else {}
    return cfg, test_res


@st.cache_data
def _load_call_sim_v2() -> dict:
    p = ROOT / "eval" / "call_sim_v2_results.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def _amrnb_available() -> bool:
    return has_amrnb_encoder()


def _decision_severity(dec) -> int:
    if dec.account_locked_sqlite:
        return 7
    if dec.latched_in_call:
        return 6
    if dec.action == "offer a restructuring option":
        return 5
    if "R-DISTRESS-CANDIDATE" in dec.reason_codes:
        return 4
    if "R-ELEVATED" in dec.reason_codes:
        return 3
    if dec.reason_codes == ("R-NORMAL",):
        return 2
    if "R-UNCERTAIN-AUDIO" in dec.reason_codes:
        return 1
    return 0


def _apply_codec_mode(x: np.ndarray, codec_mode: str) -> np.ndarray:
    rng = np.random.default_rng(42)
    if codec_mode == "G.711 A-law 8 kHz":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
    elif codec_mode == "AMR-NB 4.75k + 10 dB Babble":
        bp = apply_telephony_bandpass_8k(x)
        cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if _amrnb_available() else g711_alaw_codec(bp)
        x = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)
    return x.astype(np.float32)


@st.cache_data(max_entries=16, show_spinner=False)
def _decode_audio_bytes(raw_bytes: bytes, codec_mode: str, repeat_for_call: int = 1) -> np.ndarray:
    """Decode uploaded WAV/FLAC or live browser mic audio bytes purely in RAM (zero disk writes)."""
    x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    x = sanitize_headroom_8k(x)
    if repeat_for_call > 1 and len(x) < 5 * SR_8K:
        gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
        x = np.concatenate([x, gap] * repeat_for_call)
    return _apply_codec_mode(x, codec_mode)


@st.cache_data(max_entries=32, show_spinner=False)
def _load_and_degrade_wav(wav_path: str, codec_mode: str, repeat_for_call: int = 3) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    x = sanitize_headroom_8k(x)
    # Repeat with brief 0.4s silence pause so 1 Hz hysteresis can be observed live on short clips
    gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
    x = np.concatenate([x, gap] * repeat_for_call)
    return _apply_codec_mode(x, codec_mode)


def _pcm_to_wav_bytes(pcm: np.ndarray, sr: int = SR_8K) -> bytes:
    """Encode float32 PCM array to in-memory 16-bit WAV bytes for browser preview (zero disk writes)."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(pcm, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synth_demo_call(scenario: str, codec_mode: str, n_sec: int = 14) -> np.ndarray:
    """Generate telephony-band (450/520 Hz inside 300-3400 Hz) synthetic demo call."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, n_sec, n_sec * SR_8K, dtype=np.float32)
    if scenario == "Noisy 2G Line (Persistent Uncertainty)":
        sig_x = 0.05 * np.sin(2 * np.pi * 520.0 * t) + rng.normal(0, 0.08, size=len(t))
    else:
        sig_x = 0.08 * np.sin(2 * np.pi * 450.0 * t) + rng.normal(0, 0.006, size=len(t))
    return _apply_codec_mode(sig_x.astype(np.float32), codec_mode)


def _replay_cached_trace(
    trace_rows: list[dict],
    ctx: GateContext,
    store: DPDPAuditStore,
    gate_cfg: GateConfig,
    model_version: str = f"{DEFAULT_MODEL_VERSION}-cached",
) -> tuple[pd.DataFrame, StepOutput, StreamingSession]:
    """Zero-CPU emergency fallback: replays cached observations through live SafetyGate & SQLite."""
    sess = StreamingSession(ctx=ctx, audit_store=store, predictor=None, egemaps_extractor=None, gate_cfg=gate_cfg)
    disp = sess.dispatcher
    gate = sess.gate
    rows = []
    last_out: StepOutput | None = None
    peak_out: StepOutput | None = None
    peak_sev = -1

    for r in trace_rows:
        probs = tuple(float(r[s]) for s in STATE_NAMES)
        d_prob = float(r["distress_prob"]) if "distress_prob" in r and r["distress_prob"] is not None else None
        obs = WindowObservation(
            t_sec=float(r["t_sec"]),
            voiced_ratio=float(r.get("voiced_ratio", 0.85)),
            pause_ratio=float(r.get("pause_ratio", 0.10)),
            snr_db=float(r["snr_db"]),
            arousal=float(r["arousal"]),
            valence=float(r["valence"]),
            probs=probs,
            latency_ms=0.0,
            distress_prob=d_prob,
        )
        sess._t_sec = obs.t_sec
        dec = gate.decide(obs, ctx)
        store.log_decision(ctx, dec, model_version=model_version, legal_hold=dec.account_locked_sqlite)
        pkt = disp.build_handoff_packet(ctx, obs, dec) if (dec.latched_in_call or dec.crm_staged_action is not None) else None
        out = StepOutput(obs, dec, pkt, dec.action)
        last_out = out
        sev = _decision_severity(dec)
        if sev >= peak_sev:
            peak_sev = sev
            peak_out = out
        rows.append(
            {
                "t_sec": obs.t_sec,
                "arousal": obs.arousal,
                "valence": obs.valence,
                "snr_db": obs.snr_db,
                "latency_ms": 0.0,
                "distress_prob": d_prob if d_prob is not None else obs.probs[4],
                "action": dec.action,
                "display_action": dec.action,
                "reason": ",".join(dec.reason_codes),
                **{STATE_NAMES[i]: obs.probs[i] for i in range(5)},
            }
        )
    assert last_out is not None and peak_out is not None
    chosen_out = last_out if last_out.decision.latched_in_call else peak_out
    sess._last_final_out = last_out  # type: ignore[attr-defined]
    return pd.DataFrame(rows), chosen_out, sess


def main() -> None:
    st.set_page_config(page_title="EQlizer v7.0 — Acoustic Guardrail", layout="wide")
    cli_cached = "--cached" in sys.argv
    cached_bundle = _load_cached_traces()
    gate_cfg, heldout_sweep_res = _load_operating_point()
    call_sim_v2 = _load_call_sim_v2()
    predictor, eg_ext, priors, model_label, license_tier = (
        (None, None, None, "Cached Trace Replay (0 ms live inference)", "research_nc")
        if cli_cached
        else _load_runtime_stack()
    )
    heldout_clips = [] if cli_cached else _load_heldout_test_clips()
    indian_clips = [] if cli_cached else _load_indian_test_clips()
    iitkgp_clips = [] if cli_cached else _load_iitkgp_test_clips()

    sample_cached_ver = next(
        (str(v.get("model_version")) for v in cached_bundle.values() if isinstance(v, dict) and v.get("model_version")),
        DEFAULT_MODEL_VERSION,
    )
    active_model_ver = sample_cached_ver if cli_cached else str(getattr(predictor, "model_version", DEFAULT_MODEL_VERSION))
    ver_tag = active_model_ver.replace("eqlizer-", "")
    ema_d_val = getattr(predictor, "ema_alpha_distress", None)
    cb_rho_val = float(getattr(predictor, "causal_baseline_rho", 0.0))
    stream_stats = (
        f" | Stream: `ema_d={ema_d_val:.2f}, cb_rho={cb_rho_val:.2f}`"
        if ema_d_val is not None
        else (f" | Stream: `cb_rho={cb_rho_val:.2f}`" if cb_rho_val > 0.0 else "")
    )

    if "audit_store" not in st.session_state:
        db_path = Path(os.environ.get("EQLIZER_DEMO_DB", str(ROOT / "demo" / "eqlizer_demo.db")))
        st.session_state.audit_store = DPDPAuditStore(db_path)
    if "call_seq" not in st.session_state:
        st.session_state.call_seq = 0
    store: DPDPAuditStore = st.session_state.audit_store

    with st.sidebar:
        st.header("Call & Compliance Controls")
        borrower_token = st.selectbox("Borrower Account Token", ["SPK_01", "SPK_02", "SPK_03"])
        loan_type = st.selectbox("Loan Type (Calling Window)", ["general_recovery", "microfinance_loan"])
        ist_hour = st.slider("Current IST Hour", 0.0, 23.5, 11.5, 0.5)
        dpd_bucket = st.selectbox(
            "Exact DPD Days (Configurable Internal NBFC Policy)",
            [30, 60, 85, 89, 90, 105],
        )
        hardship_eligible = st.checkbox("Borrower Eligible for Restructuring Policy", value=True)
        consent_affect = st.checkbox("Borrower Granted Tone-Safety Consent", value=True)
        with st.expander("NBFC CRM Policy Overrides (Optional)"):
            npa_cliff_in = int(st.number_input("NPA Cliff DPD", min_value=1, max_value=88, value=80, step=1))
            cooloff_days_in = int(st.number_input("Cool-Off Days", min_value=1, max_value=30, value=7, step=1))
            retain_crm_hold = st.checkbox("Retain Non-Lock Confirmed CRM Legal Hold", value=False)
            try:
                active_crm_policy = CrmPolicyConfig(
                    npa_cliff=npa_cliff_in,
                    npa_threshold=90,
                    cooloff_days=cooloff_days_in,
                )
            except ValueError as exc:
                st.error(f"Invalid policy override ({exc}); reverting to default.")
                active_crm_policy = CrmPolicyConfig()

    gate_cfg = _dc_replace(
        gate_cfg,
        dpd_npa_cliff=active_crm_policy.npa_cliff,
        dpd_npa_threshold=active_crm_policy.npa_threshold,
        crm_policy=active_crm_policy,
    )
    active_policy_ver = active_crm_policy.policy_version_tag()

    st.title(f"EQlizer {ver_tag} — Voice-Only Affect & Fail-Closed Distress Guardrail")
    cb_max_win = int(getattr(predictor, "causal_baseline_max_window", 30))
    cb_one_sided = bool(getattr(predictor, "causal_baseline_one_sided", True))
    cb_desc = (
        f"cb_rho={cb_rho_val:.2f} ({'one-sided' if cb_one_sided else '2-sided'}, {cb_max_win}s win)"
        if cb_rho_val > 0.0
        else ""
    )
    if ema_d_val is not None and cb_desc:
        stream_stats = f" | Stream: `ema_d={ema_d_val:.2f}, {cb_desc}`"
    elif ema_d_val is not None:
        stream_stats = f" | Stream: `ema_d={ema_d_val:.2f}`"
    elif cb_desc:
        stream_stats = f" | Stream: `{cb_desc}`"
    else:
        stream_stats = ""
    st.caption(
        f"Active Engine: **{model_label}** | Operating Point: `tau={gate_cfg.tau_distress}, "
        f"tau_hi={gate_cfg.tau_hi}, k={gate_cfg.k_hits}/{gate_cfg.n_window}, "
        f"silence_decay={gate_cfg.silence_decay_windows}s, "
        f"cusum={gate_cfg.cusum_threshold}, ent_floor={gate_cfg.entropy_abstain_floor:.2f} @ {gate_cfg.max_norm_entropy:.2f}`"
        f"{stream_stats} | Policy: `{active_policy_ver}` | License: `{license_tier}` | Zero-ASR Runtime (AST-Enforced)"
    )
    if cli_cached:
        sample_entry = next(iter(cached_bundle.values()), {})
        matched_sentence = sample_entry.get("matched_text_sentence", "")
        sent_note = f' (`"{matched_sentence}"`)' if matched_sentence else ""
        corpora = sorted({str(v.get("corpus", "Held-Out")) for v in cached_bundle.values() if isinstance(v, dict)})
        st.warning(
            f"Running in `--cached` emergency fallback mode — replaying matched-text {' / '.join(corpora)} "
            f"traces{sent_note} from `demo/cached_traces.json` with 0 CPU inference load."
        )

    with st.sidebar:

        selected_clip = None
        uploaded_audio_bytes: bytes | None = None
        selected_cached_key = None
        codec_mode = "G.711 A-law 8 kHz"
        scenario = "Noisy 2G Line (Persistent Uncertainty)"

        if cli_cached and cached_bundle:
            selected_cached_key = st.selectbox("Cached Pre-Computed Trace", list(cached_bundle.keys()))
            wav_name = cached_bundle[selected_cached_key].get("wav", "")
            wav_p = ROOT / "demo" / "wavs" / wav_name
            if wav_p.exists():
                st.markdown("**Preview Pre-Encoded Audio**")
                st.audio(wav_p.read_bytes(), format="audio/wav")
        else:
            source_mode = st.radio(
                "Audio Source",
                [
                    "Upload WAV / Record Live Mic (RAM-Only)",
                    "Consented Indian Set (EN + HI, 148 clips)",
                    "Held-Out IITKGP-SEHSC Hindi Test (2M+2F)",
                    "Held-Out EN Test (CREMA-D + RAVDESS)",
                    "Synthetic Stress Scenario",
                ],
                index=1 if indian_clips else (2 if iitkgp_clips else (3 if heldout_clips else 4)),
            )
            if source_mode == "Upload WAV / Record Live Mic (RAM-Only)":
                up_f = st.file_uploader("Upload WAV/FLAC clip (processed strictly in RAM)", type=["wav", "flac"])
                mic_f = (
                    st.audio_input("Record Live Microphone (Zero Disk Save)")
                    if hasattr(st, "audio_input")
                    else None
                )
                if mic_f is not None:
                    uploaded_audio_bytes = mic_f.getvalue()
                elif up_f is not None:
                    uploaded_audio_bytes = up_f.getvalue()
            elif source_mode == "Consented Indian Set (EN + HI, 148 clips)" and indian_clips:
                target_state = st.selectbox("Filter Indian Elicited State", list(STATE_NAMES))
                matching = [c for c in indian_clips if c["elicited_state"] == target_state][:30]
                clip_labels = [
                    f"{c['speaker_token']} ({c['language']}, {c['clip_type']}) — {c['prompt_id']} [{c['clip_name']}]"
                    for c in matching
                ]
                pick = st.selectbox("Select Indian Clip", clip_labels)
                chosen = matching[clip_labels.index(pick)]
                selected_clip = {"wav_path": chosen["abs_wav_path"]}
            elif source_mode == "Held-Out IITKGP-SEHSC Hindi Test (2M+2F)" and iitkgp_clips:
                avail_emos = sorted({c["raw_emotion"] for c in iitkgp_clips})
                pref_order = [e for e in ("sad", "fearful", "angry", "disgust", "neutral", "happy") if e in avail_emos]
                target_emo = st.selectbox("Filter Hindi Raw Emotion", pref_order or avail_emos)
                emo_matches = [c for c in iitkgp_clips if c["raw_emotion"] == target_emo]
                spk_opts = ["All"] + sorted({f"{c['speaker_id']} ({c['gender']})" for c in emo_matches})
                spk_pick = st.selectbox("Filter Unseen Hindi Speaker", spk_opts)
                if spk_pick != "All":
                    spk_id_filter = spk_pick.split(" ")[0]
                    emo_matches = [c for c in emo_matches if c["speaker_id"] == spk_id_filter]
                matching = emo_matches[:30]
                clip_labels = [
                    f"{c['speaker_id']} ({c['gender']}, HI) — {c['raw_emotion']} [{c['clip_id']}]"
                    for c in matching
                ]
                pick = st.selectbox("Select IITKGP Hindi Clip", clip_labels)
                selected_clip = matching[clip_labels.index(pick)]
            elif source_mode == "Held-Out EN Test (CREMA-D + RAVDESS)" and heldout_clips:
                target_state = st.selectbox("Filter Held-Out Ground-Truth State", list(STATE_NAMES))
                matching = [c for c in heldout_clips if c["state_label"] == target_state][:20]
                clip_labels = [f"{c['speaker_id']} ({c['gender']}) — {c['raw_emotion']} [{c['clip_id']}]" for c in matching]
                pick = st.selectbox("Select Unseen Test Clip", clip_labels)
                selected_clip = matching[clip_labels.index(pick)]
            else:
                scenario = st.selectbox("Scenario", ["Noisy 2G Line (Persistent Uncertainty)", "Calm Synthetic Baseline"])

            codec_mode = st.radio(
                "3-WAV Codec Switcher (8 kHz Narrowband)",
                ["Clean 8 kHz PCM", "G.711 A-law 8 kHz", "AMR-NB 4.75k + 10 dB Babble"],
            )
            if codec_mode == "AMR-NB 4.75k + 10 dB Babble" and not _amrnb_available():
                st.warning("FFmpeg `libopencore_amrnb` not detected; falling back to G.711 A-law + modulated babble.")

            st.markdown("**Preview Audio (Before Evaluating)**")
            if uploaded_audio_bytes is not None:
                preview_pcm = _decode_audio_bytes(uploaded_audio_bytes, codec_mode, repeat_for_call=1)
                st.audio(_pcm_to_wav_bytes(preview_pcm, sr=SR_8K), format="audio/wav")
            elif selected_clip is not None:
                preview_pcm = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=1)
                st.audio(_pcm_to_wav_bytes(preview_pcm, sr=SR_8K), format="audio/wav")
            elif source_mode != "Upload WAV / Record Live Mic (RAM-Only)":
                preview_pcm = _synth_demo_call(scenario, codec_mode, n_sec=5)
                st.audio(_pcm_to_wav_bytes(preview_pcm, sr=SR_8K), format="audio/wav")
            else:
                st.caption("Upload a WAV/FLAC file or record from microphone above to preview & stream.")

        stream_disabled = (
            not cli_cached
            and source_mode == "Upload WAV / Record Live Mic (RAM-Only)"
            and uploaded_audio_bytes is None
        )
        run_call = st.button("Stream Call (1 Hz)", type="primary", disabled=stream_disabled)
        active_lock = store.get_active_lock(borrower_token)
        if active_lock is not None:
            st.error(
                f"SQLite Cross-Call Lock ACTIVE for {borrower_token} "
                f"(`{active_lock['reason_code']}` | `{active_lock.get('lock_mode', 'SOFT_BOT_SUPPRESSION')}`)"
            )
            if st.button("Supervisor Resolve Lock"):
                store.supervisor_resolve_lock(borrower_token, supervisor_id="SUP-DEMO-01")
                st.session_state.pop("last_crm_confirm_msg", None)
                st.rerun()

    tab1, tab2 = st.tabs(["Tab 1: Agent Copilot View", "Tab 2: Judge Telemetry & Proof Lab"])

    if run_call:
        st.session_state.pop("last_crm_confirm_msg", None)
        prev_sess = st.session_state.get("last_sess")
        if prev_sess is not None and hasattr(prev_sess, "close"):
            prev_sess.close()
        st.session_state.call_seq += 1
        ctx = GateContext(
            call_id=f"CALL-{borrower_token}-{int(time.time()) % 100000}-{st.session_state.call_seq}",
            borrower_token=borrower_token,
            loan_type=loan_type,
            ist_hour=ist_hour,
            dpd_bucket=dpd_bucket,
            hardship_eligible=hardship_eligible,
            consent=ConsentFlags(recording=True, affect_analysis=consent_affect),
        )
        if cli_cached and selected_cached_key and selected_cached_key in cached_bundle:
            cached_entry = cached_bundle[selected_cached_key]
            cached_mv = f"{cached_entry.get('model_version', DEFAULT_MODEL_VERSION)}-cached"
            df_run, chosen_out, sess = _replay_cached_trace(
                cached_entry["trace"],
                ctx=ctx,
                store=store,
                gate_cfg=gate_cfg,
                model_version=cached_mv,
            )
            st.session_state.last_trace = df_run
            st.session_state.last_out = chosen_out
            st.session_state.last_final_out = getattr(sess, "_last_final_out", chosen_out)
            st.session_state.last_ctx = ctx
            st.session_state.last_sess = sess
            st.session_state.last_policy_ver = active_policy_ver
        else:
            sess = StreamingSession(
                ctx=ctx,
                audit_store=store,
                predictor=predictor,
                egemaps_extractor=eg_ext,
                normaliser_priors=priors,
                gate_cfg=gate_cfg,
                apply_dsp=(codec_mode == "Clean 8 kHz PCM"),
                skip_inference_after_terminal_latch=False,
            )
            if uploaded_audio_bytes is not None:
                wav = _decode_audio_bytes(uploaded_audio_bytes, codec_mode, repeat_for_call=3)
            elif selected_clip is not None:
                wav = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=3)
            else:
                wav = _synth_demo_call(scenario, codec_mode, n_sec=14)
            if len(wav) < SR_8K:
                wav = np.pad(wav, (0, SR_8K - len(wav)))

            rows = []
            last_out_run: StepOutput | None = None
            peak_out: StepOutput | None = None
            peak_sev = -1
            try:
                for sec in range(len(wav) // SR_8K):
                    out = sess.step_1s(wav[sec * SR_8K : (sec + 1) * SR_8K])
                    last_out_run = out
                    sev = _decision_severity(out.decision)
                    if sev >= peak_sev:
                        peak_sev = sev
                        peak_out = out
                    d_val = (
                        out.observation.distress_prob
                        if out.observation.distress_prob is not None
                        else out.observation.probs[4]
                    )
                    rows.append(
                        {
                            "t_sec": out.observation.t_sec,
                            "arousal": out.observation.arousal,
                            "valence": out.observation.valence,
                            "snr_db": out.observation.snr_db,
                            "latency_ms": out.observation.latency_ms,
                            "distress_prob": d_val,
                            "action": out.decision.action,
                            "display_action": out.display_action,
                            "reason": ",".join(out.decision.reason_codes),
                            **{STATE_NAMES[i]: out.observation.probs[i] for i in range(5)},
                        }
                    )
            finally:
                sess.close()
            chosen_out = last_out_run if (last_out_run is not None and last_out_run.decision.latched_in_call) else peak_out
            st.session_state.last_trace = pd.DataFrame(rows)
            st.session_state.last_out = chosen_out
            st.session_state.last_final_out = last_out_run or chosen_out
            st.session_state.last_ctx = ctx
            st.session_state.last_sess = sess
            st.session_state.last_policy_ver = active_policy_ver

    has_stream = "last_trace" in st.session_state and "last_out" in st.session_state

    with tab1:
        if not has_stream:
            st.info(
                "Ready — choose an audio source (Upload WAV / Live Mic / Indian / Held-Out EN), codec, "
                "and compliance settings in the sidebar, then click **Stream Call (1 Hz)** to evaluate. "
                "(No audit records are auto-written on initial load.)"
            )
            with st.expander("Pre-Call Borrower IVR Disclosure Script (EN + HI)"):
                st.markdown(f"**English:** {IVR_ENGLISH}\n\n**Hindi:** {IVR_HINDI}")
        else:
            df: pd.DataFrame = st.session_state.last_trace
            last_out: StepOutput = st.session_state.last_out
            final_out: StepOutput = st.session_state.get("last_final_out", last_out)
            ctx: GateContext = st.session_state.last_ctx
            sess: StreamingSession = st.session_state.last_sess
            dec = last_out.decision

            ctx_drifted = (
                borrower_token != ctx.borrower_token
                or loan_type != ctx.loan_type
                or abs(float(ist_hour) - float(ctx.ist_hour)) > 1e-6
                or dpd_bucket != ctx.dpd_bucket
                or hardship_eligible != ctx.hardship_eligible
                or st.session_state.get("last_policy_ver", active_policy_ver) != active_policy_ver
            )

            c1, c2 = st.columns([1.3, 1.0])
            with c1:
                st.subheader("Live Agent Guidance Card (5 s Anti-Flicker Hold)")
                if dec.action == "NO_INFERENCE_HUMAN_QUEUE":
                    st.error(f"CONSENT WITHDRAWN — Action: **{dec.action}** (`{', '.join(dec.reason_codes)}`)")
                elif dec.action == "BLOCK_OUTSIDE_CALLING_WINDOW":
                    st.error(f"OUTSIDE RBI CALLING WINDOW — Action: **{dec.action}** (`{', '.join(dec.reason_codes)}`)")
                elif dec.latched_in_call:
                    st.error(f"PROTECTED MODE LATCHED — Action: **{dec.action.upper()}** (`{', '.join(dec.reason_codes)}`)")
                elif dec.uncertainty_badge:
                    st.warning(f"LOW AUDIO CLARITY — Action: **{last_out.display_action}** (`R-UNCERTAIN-AUDIO`)")
                elif dec.action == "offer a restructuring option":
                    st.info(f"HARDSHIP SIGNAL — Action: **{dec.action}** (`{', '.join(dec.reason_codes)}`)")
                elif dec.action == "slow down and empathise":
                    st.warning(f"DE-ESCALATE — Action: **{dec.action}** (`{', '.join(dec.reason_codes)}`)")
                else:
                    st.success(f"NORMAL — Action: **{last_out.display_action}** (`{', '.join(dec.reason_codes)}`)")

                if (
                    not dec.latched_in_call
                    and final_out.observation.t_sec != last_out.observation.t_sec
                ):
                    st.caption(
                        f"Peak Window shown above (`t={last_out.observation.t_sec:.0f}s`, "
                        f"`{', '.join(dec.reason_codes)}`) | Final Call Window: "
                        f"`t={final_out.observation.t_sec:.0f}s` -> **{final_out.decision.action}** "
                        f"(`{', '.join(final_out.decision.reason_codes)}`)"
                    )

                if dec.clarification_cue:
                    st.info(f"Guidance Cue: {dec.clarification_cue}")

                with st.expander("Pre-Call Borrower IVR Disclosure Script (EN + HI)"):
                    st.markdown(f"**English:** {IVR_ENGLISH}\n\n**Hindi:** {IVR_HINDI}")

                if st.button("Withdraw Voice Consent Now (DPDP §6(4) Kill-Switch)"):
                    sess.withdraw_consent_now()
                    out_w = sess.step_1s(np.zeros(SR_8K, dtype=np.float32))
                    st.session_state.last_out = out_w
                    st.session_state.last_final_out = out_w
                    st.session_state.last_ctx = sess.ctx
                    new_row = pd.DataFrame(
                        [
                            {
                                "t_sec": out_w.observation.t_sec,
                                "arousal": 0.0,
                                "valence": 0.0,
                                "snr_db": 0.0,
                                "latency_ms": out_w.observation.latency_ms,
                                "distress_prob": 0.0,
                                "action": out_w.decision.action,
                                "display_action": out_w.display_action,
                                "reason": ",".join(out_w.decision.reason_codes),
                                **{STATE_NAMES[i]: out_w.observation.probs[i] for i in range(5)},
                            }
                        ]
                    )
                    st.session_state.last_trace = pd.concat([df, new_row], ignore_index=True)
                    st.rerun()

            with c2:
                st.subheader("DPD-Aware CRM Staging & Handoff Card")
                if ctx_drifted:
                    st.warning(
                        "Sidebar context changed since the last call stream — click **Stream Call (1 Hz)** "
                        "to re-resolve a fresh CRM spec before confirming."
                    )
                if dec.crm_staged_action and dec.crm_spec is not None:
                    spec = dec.crm_spec
                    pkt = last_out.handoff_packet or ActionDispatcher(store).build_handoff_packet(
                        ctx, last_out.observation, dec
                    )
                    lock_rec = store.get_active_lock(ctx.borrower_token)
                    lock_mode_str = lock_rec["lock_mode"] if lock_rec else "NONE (Call-Scoped Only)"
                    upgrade_info = ""
                    if spec.confirmed_lock_mode:
                        sla_note = (
                            f"{spec.cool_off_days}d cool-off"
                            if spec.cool_off_days is not None
                            else (f"{spec.callback_sla_hours:.0f}h SLA" if spec.callback_sla_hours is not None else "")
                        )
                        upgrade_info = (
                            f" -> Confirm Upgrade: `{spec.confirmed_lock_mode}`"
                            + (f" ({sla_note})" if sla_note else "")
                        )
                    st.markdown(
                        f"**Queue Tier:** `{pkt.queue_tier}` | **Policy:** `{spec.policy_version}`  \n"
                        f"**Trigger Reason:** `{', '.join(pkt.reason_codes)}`  \n"
                        f"**Exact DPD Days:** `{spec.dpd_days}` | **Policy Check Req:** `{spec.policy_eligibility_check_required}`  \n"
                        f"**Cross-Call SQLite Lock:** `{pkt.cross_call_locked}` (`{lock_mode_str}`{upgrade_info})  \n"
                        f"**Staged Code:** `{pkt.staged_crm_action}` (`{spec.endpoint}`)  \n"
                        f"**Suggested Opener:** *{pkt.suggested_opener}*"
                    )
                    b1, b2 = st.columns(2)
                    if b1.button("Confirm Staged CRM Action", disabled=ctx_drifted):
                        try:
                            ev = sess.dispatcher.confirm_crm_action(
                                ctx,
                                dec,
                                agent_id="AGT-01",
                                place_legal_hold=(True if retain_crm_hold else None),
                            )
                            sup_note = (
                                f" | supersedes=`#{ev['supersedes_event_id']}`"
                                if ev.get("supersedes_event_id") is not None
                                else ""
                            )
                            st.session_state["last_crm_confirm_msg"] = (
                                f"Persisted (`{ev['delivery_state']}`, replayed=`{ev['replayed']}`{sup_note}) -> "
                                f"`{ev['endpoint']}` | Key: `{ev['headers']['Idempotency-Key']}`"
                            )
                            st.rerun()
                        except (ValueError, IdempotencyConflictError, LockStateConflictError) as exc:
                            st.session_state.pop("last_crm_confirm_msg", None)
                            st.error(f"CRM confirmation blocked: {exc}")
                    if st.session_state.get("last_crm_confirm_msg"):
                        st.success(st.session_state["last_crm_confirm_msg"])
                    if dec.latched_in_call and b2.button("Dismiss False Latch (Log QA Dispute)"):
                        res = sess.dispatcher.dismiss_false_latch(
                            ctx,
                            dec,
                            dispute_reason="Agent verified borrower calm",
                            agent_id="AGT-01",
                        )
                        st.info(
                            f"Logged `{res['logged_code']}` (`{res['disputed_reason']}` by `{res['disputed_by']}`) | "
                            f"In-call latch immutable: `{res['in_call_latch_immutable']}` | "
                            f"Bot lock intact: `{res['automated_bot_lock_intact']}` | "
                            f"Uncertainty QA flagged: `{res['uncertainty_qa_flagged']}` | "
                            f"Cleared uncertainty hold: `{res['cleared_uncertainty_hold']}`"
                        )
                elif dec.deescalation_windows_active > 0:
                    st.markdown(
                        f"**Active De-Escalation Monitor (`angry`/`stressed`):**  \n"
                        f"Voiced windows without `>= 0.10` arousal drop: **`{dec.deescalation_windows_active} / 25`**"
                    )
                    st.progress(min(dec.deescalation_windows_active / 25.0, 1.0))
                    st.caption(
                        "Escalates in-call to `TIER1_SUPERVISOR_ESCALATION` (no 7d freeze) if borrower does not "
                        "de-escalate by window 25."
                    )
                else:
                    st.caption("No CRM handoff or hardship action staged for this call.")

    with tab2:
        st.subheader("1 Hz Acoustic Affect Trace & Latency Telemetry")
        if not has_stream:
            st.info("Stream a call from the sidebar to populate live 1 Hz affect telemetry.")
        else:
            df_t2: pd.DataFrame = st.session_state.last_trace
            last_out_t2: StepOutput = st.session_state.last_out
            final_out_t2: StepOutput = st.session_state.get("last_final_out", last_out_t2)
            ctx_t2: GateContext = st.session_state.last_ctx
            p_dis_disp = (
                last_out_t2.observation.distress_prob
                if last_out_t2.observation.distress_prob is not None
                else last_out_t2.observation.probs[4]
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("E2E Latency (incl. WAL)", f"{last_out_t2.observation.latency_ms:.1f} ms")
            m2.metric("Estimated SNR", f"{last_out_t2.observation.snr_db:.1f} dB")
            m3.metric("p_distress_bin (vs tau)", f"{p_dis_disp:.2f} / {gate_cfg.tau_distress:.2f}")
            m4.metric("SQLite Account Lock", "LOCKED" if store.is_account_locked(ctx_t2.borrower_token) else "OPEN")
            m5.metric("Zero-ASR Guard", "VERIFIED (AST)")

            trace_cols = ["arousal", "valence"] + (["distress_prob"] if "distress_prob" in df_t2.columns else [])
            st.line_chart(df_t2.set_index("t_sec")[trace_cols])
            active_probs_df = pd.Series({STATE_NAMES[i]: last_out_t2.observation.probs[i] for i in range(5)})
            st.caption(
                f"5-Class Probabilities at Peak/Active Window (t = {last_out_t2.observation.t_sec:.0f}s | "
                f"argmax = `{STATE_NAMES[int(np.argmax(last_out_t2.observation.probs))]}` | "
                f"final t = {final_out_t2.observation.t_sec:.0f}s -> `{final_out_t2.decision.action}`)"
            )
            st.bar_chart(active_probs_df)

        st.subheader("Transparent 10,000-Call BFSI ROI & Break-Even Sensitivity (1.5% Prevalence)")
        meas_rec = float(heldout_sweep_res.get("call_level_distress_recall", 0.30))
        meas_full_far = float(heldout_sweep_res.get("call_level_false_handoff_rate", 0.0))
        meas_exp_far = float(heldout_sweep_res.get("combined_non_distress_exposure_far", 0.0))
        ears_gate = (call_sim_v2.get("ears_track_b_50_60s") or {}).get("deployed_gate") or {}
        n100_res = heldout_sweep_res.get("held_out_test_n100_tight_ci") or {}

        preset_map: dict[str, tuple[str, float, float]] = {}
        if ears_gate:
            e_rec = float(ears_gate.get("call_level_distress_recall", 0.52))
            e_full = float(ears_gate.get("call_level_false_handoff_rate", 0.03))
            e_exp = float(ears_gate.get("combined_non_distress_exposure_far", 0.04))
            preset_map[f"Meta EARS 50-60s — Full FAR ({e_rec:.0%} Recall / {e_full:.2%} FAR)"] = ("ears_full", e_rec, e_full)
            preset_map[f"Meta EARS 50-60s — Exposure FAR ({e_rec:.0%} Recall / {e_exp:.2%} FAR)"] = ("ears_exp", e_rec, e_exp)
        if n100_res:
            n_rec = float(n100_res.get("call_level_distress_recall", 0.38))
            n_far = float(n100_res.get("call_level_false_handoff_rate", 0.02))
            preset_map[f"Call-Sim n=100 ({n_rec:.0%} Recall / {n_far:.2%} FAR)"] = ("cs100", n_rec, n_far)
        preset_map[f"Call-Sim n=30 ({meas_rec:.0%} Recall / {meas_full_far:.2%} FAR)"] = ("cs30", meas_rec, meas_full_far)
        preset_map["Target Production (80% Recall / 8% FAR)"] = ("target", 0.80, 0.08)

        preset_opts = list(preset_map.keys())
        roi_preset = st.radio("Operating Point Preset", preset_opts, index=0, horizontal=True)
        preset_key, default_rec, default_far = preset_map[roi_preset]

        s1, s2, s3, s4 = st.columns(4)
        r_prev = s1.slider(
            "Escalation Prevention Rate (r_prevent)", 0.01, 0.25, 0.10, 0.01, key=f"roi_rprev_{preset_key}"
        )
        rec_val = s2.slider(
            "Call-Level Distress Recall",
            0.05,
            0.95,
            float(round(min(max(default_rec, 0.05), 0.95), 2)),
            0.01,
            key=f"roi_rec_{preset_key}",
        )
        far_val = s3.slider(
            "Call-Level False Handoff Rate (FAR)",
            0.00,
            0.50,
            float(round(min(max(default_far, 0.0), 0.50), 2)),
            0.01,
            key=f"roi_far_{preset_key}",
        )
        slip_val = s4.slider(
            "Wrongful-Freeze Slippage (₹0 = Soft Bot / Copilot)",
            0.0,
            500.0,
            0.0,
            50.0,
            key=f"roi_slip_{preset_key}",
        )
        roi = compute_bfsi_roi_economics(
            recall=rec_val,
            call_far=far_val,
            r_prevent=r_prev,
            false_freeze_slippage_cost_inr=slip_val,
        )
        true_c = roi["true_catches"]
        net_per_tp = r_prev * 20_000.0 - 48.0
        cost_per_fp = 48.0 + slip_val
        be_far_pct = min(100.0, max(0.0, 100.0 * (true_c * net_per_tp) / (9_850.0 * cost_per_fp)))
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Alert Precision / Break-Even FAR", f"{roi['alert_precision_pct']:.2f}% / {be_far_pct:.2f}%")
        rc2.metric("True Catches / False Handoffs", f"{int(roi['true_catches'])} / {int(roi['false_handoffs'])}")
        rc3.metric(
            f"Phase 2/3 Routing ROI (@ ₹{int(slip_val)})",
            f"₹{roi['phase2_3_distress_routing_net_value_inr']:,.0f}",
        )
        rc4.metric(
            "Phase 1 Standalone Batch QA (+₹35k)",
            f"₹{roi['phase1_batch_qa_savings_inr']:,.0f} (Comb: ₹{roi['combined_net_value_with_phase1_qa_inr']:,.0f})",
        )

        st.subheader("Live SQLite Audit Log, Outbox Relay & Legal Holds (Schema v3)")
        a1, a2 = st.columns(2)
        with a1:
            st.caption("Recent `audit_logs` (Zero audio / zero transcript)")
            logs = store.get_recent_logs(limit=8)
            if logs:
                st.dataframe(pd.DataFrame(logs), width="stretch")
            else:
                st.caption("No audit rows recorded yet.")
        with a2:
            st.caption("Persisted `confirmed_crm_events` (Transactional Outbox)")
            crm_evts = store.get_confirmed_crm_events(limit=8)
            if crm_evts:
                st.dataframe(pd.DataFrame(crm_evts), width="stretch")
            else:
                st.caption("No CRM actions confirmed yet.")

        g1, g2 = st.columns(2)
        with g1:
            pending_outbox = store.get_pending_outbox_events(limit=100)
            st.markdown(f"**Transactional Outbox Relay (`outbox_relay`):** `{len(pending_outbox)}` pending event(s)")
            if st.button("Dispatch Pending Outbox (Dry-Run Relay)"):
                relay_stats = OutboxRelayWorker(store, _DemoDryRunTransport()).poll_once()
                st.session_state["last_relay_msg"] = (
                    f"Outbox relay complete: claimed={relay_stats['claimed']}, "
                    f"delivered={relay_stats['delivered']}, retried={relay_stats['retried']}, "
                    f"dead_lettered={relay_stats['dead_lettered']}"
                )
                st.rerun()
            if st.session_state.get("last_relay_msg"):
                st.success(st.session_state["last_relay_msg"])

        with g2:
            active_holds = store.get_active_legal_holds()
            st.markdown(f"**Active `call_legal_holds`:** `{len(active_holds)}` call(s) held")
            if active_holds:
                st.dataframe(pd.DataFrame(active_holds), width="stretch")
            hold_call_choices = list(
                dict.fromkeys(
                    [h["call_id"] for h in active_holds] + [str(r["call_id"]) for r in logs]
                )
            )
            if hold_call_choices:
                sel_erase_call = st.selectbox("Select Call ID for Legal Hold / DPDP `/erase`", hold_call_choices)
                d1, d2 = st.columns(2)
                if d1.button("DPO: Release Legal Hold"):
                    released_n = store.release_legal_hold(
                        sel_erase_call,
                        released_by="DPO-DEMO-01",
                        release_reason="Demo false-positive / retention clearance",
                    )
                    st.session_state["last_dpdp_msg"] = f"Released `{released_n}` legal hold(s) for `{sel_erase_call}`."
                    st.rerun()
                if d2.button("Run DPDP /erase on Selected Call"):
                    er_res = store.erase_call(sel_erase_call)
                    st.session_state["last_dpdp_msg"] = (
                        f"DPDP `/erase` on `{sel_erase_call}`: deleted_rows={er_res['deleted_rows']}, "
                        f"retained_legal_hold={er_res['retained_legal_hold']}"
                    )
                    st.rerun()
            if st.session_state.get("last_dpdp_msg"):
                st.info(st.session_state["last_dpdp_msg"])


if __name__ == "__main__":
    main()
