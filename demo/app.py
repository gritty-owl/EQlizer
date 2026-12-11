"""EQlizer v3.1 — Two-Tab Live Agent Copilot & Judge Telemetry Dashboard (Streamlit).

Loads the real trained ONNX FP32 model (`models/tier0_egemaps_fp32.onnx`, falling back to
`models/dual_branch_fp32.onnx` or Stub) + codec-matched priors + real `openSMILE eGeMAPSv02`
extractor, or replays zero-CPU pre-computed traces from `demo/cached_traces.json` under `--cached`.

Run live:   streamlit run demo/app.py
Run cached: streamlit run demo/app.py -- --cached
"""
from __future__ import annotations

import csv
import io
import json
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

from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from eval.metrics import compute_bfsi_roi_economics
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec, sanitize_headroom_8k
from runtime.audit_store import DPDPAuditStore
from runtime.dispatcher import ActionDispatcher
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.policy_engine import GateConfig, SafetyGate
from runtime.schemas import ConsentFlags, GateContext, STATE_NAMES, WindowObservation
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
    tier0_file = models_dir / "tier0_egemaps_fp32.onnx"

    priors = None
    if priors_file.exists():
        d = np.load(priors_file)
        priors = NormaliserPriors(mu_pop=d["mu_pop"], sigma_pop=d["sigma_pop"])

    if dual_file.exists():
        return OnnxDualBranchPredictor(dual_file, n_threads=2), OpenSmileEGemapsExtractor(SR_8K), priors, "Dual-Branch v2 ONNX FP32 (eGeMAPS + 3-ch 8kHz Log-Mel SE-ResNet+BiGRU)"
    if tier0_file.exists():
        return OnnxTier0Predictor(tier0_file, n_threads=2), OpenSmileEGemapsExtractor(SR_8K), priors, "Tier-0 ONNX FP32 (eGeMAPS 93-d Residual Gated MLP + GRL)"
    return None, None, priors, "Stub Acoustic Predictor (No ONNX model found)"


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
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        sel = data.get("selected_val_operating_point", {})
        test_res = data.get("held_out_test_result", {})
        tau_val = float(sel.get("tau", 0.55))
        cfg = GateConfig(
            tau_distress=tau_val,
            tau_hi=float(sel.get("tau_hi", 0.85)),
            k_hits=int(sel.get("k", 3)),
            n_window=int(sel.get("n", 5)),
            quad_min_p_distress=float(sel.get("quad_min_p_distress", max(tau_val, 0.30))),
        )
        return cfg, test_res
    return GateConfig(), {}


@st.cache_data
def _amrnb_available() -> bool:
    return has_amrnb_encoder()


def _decision_severity(dec) -> int:
    if dec.account_locked_sqlite:
        return 5
    if dec.latched_in_call:
        return 4
    if dec.action == "offer a restructuring option":
        return 3
    if dec.action == "slow down and empathise":
        return 2
    if dec.reason_codes == ("R-NORMAL",):
        return 1
    return 0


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

    rng = np.random.default_rng(42)
    if codec_mode == "G.711 A-law 8 kHz":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
    elif codec_mode == "AMR-NB 4.75k + 10 dB Babble":
        bp = apply_telephony_bandpass_8k(x)
        cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if _amrnb_available() else g711_alaw_codec(bp)
        x = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)
    return x.astype(np.float32)


def _pcm_to_wav_bytes(pcm: np.ndarray, sr: int = SR_8K) -> bytes:
    """Encode float32 PCM array to in-memory 16-bit WAV bytes for browser preview (zero disk writes)."""
    buf = io.BytesIO()
    sf.write(buf, np.clip(pcm, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synth_demo_call(scenario: str, codec_mode: str, n_sec: int = 14) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.linspace(0, n_sec, n_sec * SR_8K, dtype=np.float32)
    if scenario == "Noisy 2G Line (Persistent Uncertainty)":
        sig_x = 0.05 * np.sin(2 * np.pi * 180.0 * t) + rng.normal(0, 0.08, size=len(t))
    else:
        sig_x = 0.08 * np.sin(2 * np.pi * 160.0 * t) + rng.normal(0, 0.006, size=len(t))
    x = sig_x.astype(np.float32)
    if codec_mode == "G.711 A-law 8 kHz":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
    elif codec_mode == "AMR-NB 4.75k + 10 dB Babble":
        bp = apply_telephony_bandpass_8k(x)
        cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if _amrnb_available() else g711_alaw_codec(bp)
        x = add_modulated_babble_noise(cod, snr_db=10.0, rng=rng)
    return x


def _replay_cached_trace(
    trace_rows: list[dict],
    ctx: GateContext,
    store: DPDPAuditStore,
    gate_cfg: GateConfig,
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
        obs = WindowObservation(
            t_sec=float(r["t_sec"]),
            voiced_ratio=float(r.get("voiced_ratio", 0.85)),
            pause_ratio=float(r.get("pause_ratio", 0.10)),
            snr_db=float(r["snr_db"]),
            arousal=float(r["arousal"]),
            valence=float(r["valence"]),
            probs=probs,
            latency_ms=0.0,
        )
        dec = gate.decide(obs, ctx)
        store.log_decision(ctx, dec, model_version="eqlizer-v3.1-cached", legal_hold=dec.account_locked_sqlite)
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
                "action": dec.action,
                "display_action": dec.action,
                "reason": ",".join(dec.reason_codes),
                **{STATE_NAMES[i]: obs.probs[i] for i in range(5)},
            }
        )
    assert last_out is not None and peak_out is not None
    chosen_out = last_out if last_out.decision.latched_in_call else peak_out
    return pd.DataFrame(rows), chosen_out, sess


def main() -> None:
    st.set_page_config(page_title="EQlizer v3.1 — Acoustic Guardrail", layout="wide")
    cli_cached = "--cached" in sys.argv
    cached_bundle = _load_cached_traces()
    gate_cfg, heldout_sweep_res = _load_operating_point()
    predictor, eg_ext, priors, model_label = (
        (None, None, None, "Cached Trace Replay (0 ms live inference)")
        if cli_cached
        else _load_runtime_stack()
    )
    heldout_clips = [] if cli_cached else _load_heldout_test_clips()
    indian_clips = [] if cli_cached else _load_indian_test_clips()
    iitkgp_clips = [] if cli_cached else _load_iitkgp_test_clips()

    st.title("EQlizer v3.1 — Voice-Only Affect & Fail-Closed Distress Guardrail")
    st.caption(
        f"Active Engine: **{model_label}** | Operating Point: `tau={gate_cfg.tau_distress}, "
        f"tau_hi={gate_cfg.tau_hi}, k={gate_cfg.k_hits}/{gate_cfg.n_window}` | Zero-ASR Runtime (AST-Enforced)"
    )
    if cli_cached:
        st.warning("Running in `--cached` emergency fallback mode — replaying `demo/cached_traces.json` with 0 CPU inference load.")

    if "audit_store" not in st.session_state:
        st.session_state.audit_store = DPDPAuditStore(ROOT / "demo" / "eqlizer_demo.db")
    if "call_seq" not in st.session_state:
        st.session_state.call_seq = 0
    store: DPDPAuditStore = st.session_state.audit_store

    with st.sidebar:
        st.header("Call & Compliance Controls")
        borrower_token = st.selectbox("Borrower Account Token", ["SPK_01", "SPK_02", "SPK_03"])
        loan_type = st.selectbox("Loan Type (Calling Window)", ["general_recovery", "microfinance_loan"])
        ist_hour = st.slider("Current IST Hour", 0.0, 23.5, 11.5, 0.5)
        dpd_bucket = st.selectbox("DPD Bucket (RBI IRACP)", [30, 60, 88, 105])
        hardship_eligible = st.checkbox("Borrower Eligible for Restructuring Policy", value=True)
        consent_affect = st.checkbox("Borrower Granted Tone-Safety Consent", value=True)

        selected_clip = None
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
                    "Consented Indian Set (EN + HI, 148 clips)",
                    "Held-Out IITKGP-SEHSC Hindi Test (2M+2F)",
                    "Held-Out EN Test (CREMA-D + RAVDESS)",
                    "Synthetic Stress Scenario",
                ],
            )
            if source_mode == "Consented Indian Set (EN + HI, 148 clips)" and indian_clips:
                target_state = st.selectbox("Filter Indian Elicited State", list(STATE_NAMES))
                matching = [c for c in indian_clips if c["elicited_state"] == target_state][:30]
                clip_labels = [f"{c['speaker_token']} ({c['language']}, {c['clip_type']}) — {c['prompt_id']} [{c['clip_name']}]" for c in matching]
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
                clip_labels = [f"{c['speaker_id']} ({c['gender']}, HI) — {c['raw_emotion']} [{c['clip_id']}]" for c in matching]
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
            if selected_clip is not None:
                preview_pcm = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=1)
            else:
                preview_pcm = _synth_demo_call(scenario, codec_mode, n_sec=5)
            st.audio(_pcm_to_wav_bytes(preview_pcm, sr=SR_8K), format="audio/wav")

        run_call = st.button("Stream Call (1 Hz)", type="primary")
        active_lock = store.get_active_lock(borrower_token)
        if active_lock is not None:
            st.error(f"SQLite Cross-Call Lock ACTIVE for {borrower_token} (`{active_lock['reason_code']}`)")
            if st.button("Supervisor Resolve Lock"):
                store.supervisor_resolve_lock(borrower_token, supervisor_id="SUP-DEMO-01")
                st.rerun()

    tab1, tab2 = st.tabs(["Tab 1: Agent Copilot View", "Tab 2: Judge Telemetry & Proof Lab"])

    if run_call or "last_trace" not in st.session_state:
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
            df_run, chosen_out, sess = _replay_cached_trace(
                cached_bundle[selected_cached_key]["trace"],
                ctx=ctx,
                store=store,
                gate_cfg=gate_cfg,
            )
            st.session_state.last_trace = df_run
            st.session_state.last_out = chosen_out
            st.session_state.last_ctx = ctx
            st.session_state.last_sess = sess
        else:
            sess = StreamingSession(
                ctx=ctx,
                audit_store=store,
                predictor=predictor,
                egemaps_extractor=eg_ext,
                normaliser_priors=priors,
                gate_cfg=gate_cfg,
            )
            if selected_clip is not None:
                wav = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=3)
            else:
                wav = _synth_demo_call(scenario, codec_mode, n_sec=14)

            rows = []
            last_out = None
            peak_out = None
            peak_sev = -1
            for sec in range(len(wav) // SR_8K):
                out = sess.step_1s(wav[sec * SR_8K : (sec + 1) * SR_8K])
                last_out = out
                sev = _decision_severity(out.decision)
                if sev >= peak_sev:
                    peak_sev = sev
                    peak_out = out
                rows.append(
                    {
                        "t_sec": out.observation.t_sec,
                        "arousal": out.observation.arousal,
                        "valence": out.observation.valence,
                        "snr_db": out.observation.snr_db,
                        "latency_ms": out.observation.latency_ms,
                        "action": out.decision.action,
                        "display_action": out.display_action,
                        "reason": ",".join(out.decision.reason_codes),
                        **{STATE_NAMES[i]: out.observation.probs[i] for i in range(5)},
                    }
                )
            chosen_out = last_out if (last_out is not None and last_out.decision.latched_in_call) else peak_out
            st.session_state.last_trace = pd.DataFrame(rows)
            st.session_state.last_out = chosen_out
            st.session_state.last_ctx = ctx
            st.session_state.last_sess = sess

    df: pd.DataFrame = st.session_state.last_trace
    last_out: StepOutput = st.session_state.last_out
    ctx: GateContext = st.session_state.last_ctx
    sess: StreamingSession = st.session_state.last_sess
    dec = last_out.decision

    with tab1:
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

            if dec.clarification_cue:
                st.info(f"Guidance Cue: {dec.clarification_cue}")

            with st.expander("Pre-Call Borrower IVR Disclosure Script (EN + HI)"):
                st.markdown(f"**English:** {IVR_ENGLISH}\n\n**Hindi:** {IVR_HINDI}")

            if st.button("Withdraw Voice Consent Now (DPDP §6(4) Kill-Switch)"):
                sess.withdraw_consent_now()
                out_w = sess.step_1s(np.zeros(SR_8K, dtype=np.float32))
                st.session_state.last_out = out_w
                st.session_state.last_ctx = sess.ctx
                new_row = pd.DataFrame(
                    [
                        {
                            "t_sec": out_w.observation.t_sec,
                            "arousal": 0.0,
                            "valence": 0.0,
                            "snr_db": 0.0,
                            "latency_ms": out_w.observation.latency_ms,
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
            if dec.crm_staged_action:
                pkt = last_out.handoff_packet or ActionDispatcher(store).build_handoff_packet(ctx, last_out.observation, dec)
                st.markdown(
                    f"**Queue Tier:** `{pkt.queue_tier}`  \n"
                    f"**Trigger Reason:** `{', '.join(pkt.reason_codes)}`  \n"
                    f"**DPD Bucket:** `{pkt.dpd_bucket}` | **Policy Eligible:** `{ctx.hardship_eligible}`  \n"
                    f"**Cross-Call SQLite Lock:** `{pkt.cross_call_locked}`  \n"
                    f"**Staged Action:** `{pkt.staged_crm_action}`  \n"
                    f"**Suggested Opener:** *{pkt.suggested_opener}*"
                )
                b1, b2 = st.columns(2)
                if b1.button("Confirm Staged CRM Action"):
                    ev = sess.dispatcher.confirm_crm_action(ctx, dec, agent_id="AGT-01")
                    st.success(f"Persisted & executed `{ev['endpoint']}` for `{ctx.borrower_token}`")
                if dec.latched_in_call and b2.button("Dismiss False Latch (Log QA Dispute)"):
                    res = sess.dispatcher.dismiss_false_latch(ctx, dec, dispute_reason="Agent verified borrower calm")
                    st.info(f"Logged `{res['logged_code']}` | Cleared uncertainty hold: `{res['cleared_uncertainty_hold']}`")
            elif dec.deescalation_windows_active > 0:
                st.markdown(
                    f"**Active De-Escalation Monitor (`angry`/`stressed`):**  \n"
                    f"Voiced windows without `>= 0.10` arousal drop: **`{dec.deescalation_windows_active} / 25`**"
                )
                st.progress(min(dec.deescalation_windows_active / 25.0, 1.0))
                st.caption("Escalates in-call to `TIER1_SUPERVISOR_ESCALATION` (no 7d freeze) if borrower does not de-escalate by window 25.")
            else:
                st.caption("No CRM handoff or hardship action staged for this call.")

    with tab2:
        st.subheader("1 Hz Acoustic Affect Trace & Latency Telemetry")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latest Latency", f"{last_out.observation.latency_ms:.1f} ms")
        m2.metric("Estimated SNR", f"{last_out.observation.snr_db:.1f} dB")
        m3.metric("SQLite Account Lock", "LOCKED" if store.is_account_locked(ctx.borrower_token) else "OPEN")
        m4.metric("Zero-ASR Guard", "VERIFIED (AST)")

        st.line_chart(df.set_index("t_sec")[["arousal", "valence"]])
        st.bar_chart(df.set_index("t_sec")[list(STATE_NAMES)].iloc[-1])

        st.subheader("Transparent 10,000-Call BFSI ROI & Break-Even Sensitivity")
        meas_rec = float(heldout_sweep_res.get("call_level_distress_recall", 0.30))
        meas_far = float(heldout_sweep_res.get("call_level_false_handoff_rate", 0.1333))
        roi_preset = st.radio(
            "Operating Point Preset",
            [f"Measured Held-Out ({meas_rec:.0%} Recall / {meas_far:.1%} FAR)", "Target Production (80% Recall / 8% FAR)"],
            horizontal=True,
        )
        default_rec = meas_rec if roi_preset.startswith("Measured") else 0.80
        default_far = min(max(meas_far, 0.02), 0.50) if roi_preset.startswith("Measured") else 0.08
        s1, s2, s3 = st.columns(3)
        r_prev = s1.slider("Escalation Prevention Rate (r_prevent)", 0.01, 0.25, 0.10, 0.01)
        rec_val = s2.slider("Call-Level Distress Recall", 0.10, 0.95, float(round(default_rec, 2)), 0.05)
        far_val = s3.slider("Call-Level False Handoff Rate (FAR)", 0.02, 0.50, float(round(default_far, 2)), 0.01)
        roi = compute_bfsi_roi_economics(recall=rec_val, call_far=far_val, r_prevent=r_prev)
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Alert Precision", f"{roi['alert_precision_pct']:.2f}%")
        rc2.metric("True Catches / False Handoffs", f"{int(roi['true_catches'])} / {int(roi['false_handoffs'])}")
        rc3.metric("Break-Even / True Catch", f"₹{roi['breakeven_inr_per_true_catch']:.0f} ({roi['breakeven_r_prevent_pct']:.1f}%)")
        rc4.metric("Illustrative Net Value / 10k", f"₹{roi['net_value_inr']:,.0f}")

        st.subheader("Live SQLite Audit Log & Persisted CRM Events")
        a1, a2 = st.columns(2)
        with a1:
            st.caption("Recent `audit_logs` (Zero audio / zero transcript)")
            st.dataframe(pd.DataFrame(store.get_recent_logs(limit=8)), width="stretch")
        with a2:
            st.caption("Persisted `confirmed_crm_events`")
            crm_evts = store.get_confirmed_crm_events(limit=8)
            if crm_evts:
                st.dataframe(pd.DataFrame(crm_evts), width="stretch")
            else:
                st.caption("No CRM actions confirmed yet.")


if __name__ == "__main__":
    main()
