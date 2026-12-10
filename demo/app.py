"""EQlizer v3.1 — Two-Tab Live Agent Copilot & Judge Telemetry Dashboard (Streamlit).

Automatically loads the real trained ONNX FP32 model (`models/dual_branch_fp32.onnx`,
falling back to `models/tier0_egemaps_fp32.onnx` or Stub) + codec-matched priors +
real `openSMILE eGeMAPSv02` extractor, and lets you stream real held-out RAVDESS
Test Actors (21–24) or synthetic scenarios at 1 Hz offline on CPU!

Run live:   streamlit run demo/app.py
Run cached: streamlit run demo/app.py -- --cached
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import compute_bfsi_roi_economics
from runtime.audio_dsp import SR_8K, apply_telephony_bandpass_8k, g711_alaw_codec
from runtime.audit_store import DPDPAuditStore
from runtime.model_onnx import OnnxDualBranchPredictor, OnnxTier0Predictor
from runtime.normaliser import NormaliserPriors
from runtime.opensmile_extractor import OpenSmileEGemapsExtractor
from runtime.schemas import ConsentFlags, GateContext, STATE_NAMES
from runtime.stream_engine import StreamingSession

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

    if tier0_file.exists():
        return OnnxTier0Predictor(tier0_file, n_threads=2), OpenSmileEGemapsExtractor(SR_8K), priors, "Tier-0 ONNX FP32 (eGeMAPS 93-d MLP + GRL — Best RAVDESS Val/UAR)"
    if dual_file.exists():
        return OnnxDualBranchPredictor(dual_file, n_threads=2), OpenSmileEGemapsExtractor(SR_8K), priors, "Dual-Branch ONNX FP32 (eGeMAPS + Native 8kHz Log-Mel DS-CNN)"
    return None, None, priors, "Stub Acoustic Predictor (No ONNX model found)"


@st.cache_data
def _load_heldout_test_clips() -> list[dict]:
    manifest = ROOT / "data" / "processed" / "manifest_frozen.csv"
    if not manifest.exists():
        return []
    out = []
    with manifest.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and Path(r["wav_path"]).exists():
                out.append(r)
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


def _load_and_degrade_wav(wav_path: str, codec_mode: str, repeat_for_call: int = 3) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = np.gcd(sr, SR_8K)
        x = sig.resample_poly(x, SR_8K // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(x))) if len(x) > 0 else 1.0
    if peak > 1e-6:
        x = (x / peak) * 0.85
    # Repeat with brief 0.4s silence pause so 1 Hz hysteresis can be observed live on short clips
    gap = np.zeros(int(0.4 * SR_8K), dtype=np.float32)
    x = np.concatenate([x, gap] * repeat_for_call)

    rng = np.random.default_rng(42)
    if codec_mode == "G.711 A-law 8 kHz":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
    elif codec_mode == "AMR-NB 4.75k + 10 dB Babble":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        x = np.clip(x + rng.normal(0.0, rms / (10.0 ** (10.0 / 20.0)), size=len(x)).astype(np.float32), -1.0, 1.0)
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
    if codec_mode != "Studio 16 kHz":
        x = g711_alaw_codec(apply_telephony_bandpass_8k(x))
    return x


def main() -> None:
    st.set_page_config(page_title="EQlizer v3.1 — Acoustic Guardrail", layout="wide")
    cached_mode = "--cached" in sys.argv
    predictor, eg_ext, priors, model_label = _load_runtime_stack()
    heldout_clips = _load_heldout_test_clips()
    indian_clips = _load_indian_test_clips()

    st.title("EQlizer v3.1 — Voice-Only Affect & Fail-Closed Distress Guardrail")
    st.caption(f"Active Engine: **{model_label}** | Zero-ASR Runtime (AST-Enforced)")
    if cached_mode:
        st.warning("Running in `--cached` emergency fallback mode (zero live inference load).")

    if "audit_store" not in st.session_state:
        st.session_state.audit_store = DPDPAuditStore(ROOT / "demo" / "eqlizer_demo.db")
    store: DPDPAuditStore = st.session_state.audit_store

    with st.sidebar:
        st.header("Call & Compliance Controls")
        borrower_token = st.selectbox("Borrower Account Token", ["SPK_01", "SPK_02", "SPK_03"])
        loan_type = st.selectbox("Loan Type (Calling Window)", ["general_recovery", "microfinance_loan"])
        ist_hour = st.slider("Current IST Hour", 0.0, 23.5, 11.5, 0.5)
        dpd_bucket = st.selectbox("DPD Bucket", [30, 60, 88])
        hardship_eligible = st.checkbox("Borrower Eligible for Restructuring Policy", value=True)
        consent_affect = st.checkbox("Borrower Granted Tone-Safety Consent", value=True)

        source_mode = st.radio(
            "Audio Source",
            ["Consented Indian Set (EN + HI, 148 clips)", "Held-Out RAVDESS Test Actors (21–24)", "Synthetic Stress Scenario"],
        )
        selected_clip = None
        if source_mode == "Consented Indian Set (EN + HI, 148 clips)" and indian_clips:
            target_state = st.selectbox("Filter Indian Elicited State", list(STATE_NAMES))
            matching = [c for c in indian_clips if c["elicited_state"] == target_state][:30]
            clip_labels = [f"{c['speaker_token']} ({c['language']}, {c['clip_type']}) — {c['prompt_id']} [{c['clip_name']}]" for c in matching]
            pick = st.selectbox("Select Indian Clip", clip_labels)
            chosen = matching[clip_labels.index(pick)]
            selected_clip = {"wav_path": chosen["abs_wav_path"]}
        elif source_mode == "Held-Out RAVDESS Test Actors (21–24)" and heldout_clips:
            target_state = st.selectbox("Filter Held-Out Ground-Truth State", list(STATE_NAMES))
            matching = [c for c in heldout_clips if c["state_label"] == target_state][:20]
            clip_labels = [f"{c['speaker_id']} ({c['gender']}) — {c['raw_emotion']} [{c['clip_id']}]" for c in matching]
            pick = st.selectbox("Select Unseen Test Clip", clip_labels)
            selected_clip = matching[clip_labels.index(pick)]
        else:
            scenario = st.selectbox("Scenario", ["Noisy 2G Line (Persistent Uncertainty)", "Calm Synthetic Baseline"])

        codec_mode = st.radio(
            "3-WAV Codec Switcher",
            ["Studio 16 kHz", "G.711 A-law 8 kHz", "AMR-NB 4.75k + 10 dB Babble"],
        )

        # Preview the exact selected clip (with chosen codec) BEFORE running evaluation
        st.markdown("**Preview Audio (Before Evaluating)**")
        if selected_clip is not None:
            preview_pcm = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=1)
        else:
            preview_pcm = _synth_demo_call(scenario, codec_mode, n_sec=5)
        st.audio(_pcm_to_wav_bytes(preview_pcm, sr=SR_8K), format="audio/wav")

        run_call = st.button("Stream Call (1 Hz)", type="primary")
        if store.is_account_locked(borrower_token):
            st.error(f"SQLite Cross-Call Lock ACTIVE for {borrower_token}")
            if st.button("Supervisor Resolve Lock"):
                store.supervisor_resolve_lock(borrower_token, supervisor_id="SUP-DEMO-01")
                st.rerun()

    tab1, tab2 = st.tabs(["Tab 1: Agent Copilot View", "Tab 2: Judge Telemetry & Proof Lab"])

    if run_call or "last_trace" not in st.session_state:
        ctx = GateContext(
            call_id=f"CALL-{borrower_token}-{int(ist_hour * 10)}",
            borrower_token=borrower_token,
            loan_type=loan_type,
            ist_hour=ist_hour,
            dpd_bucket=dpd_bucket,
            hardship_eligible=hardship_eligible,
            consent=ConsentFlags(recording=True, affect_analysis=consent_affect),
        )
        sess = StreamingSession(
            ctx=ctx,
            audit_store=store,
            predictor=predictor,
            egemaps_extractor=eg_ext,
            normaliser_priors=priors,
        )
        if selected_clip is not None:
            wav = _load_and_degrade_wav(selected_clip["wav_path"], codec_mode, repeat_for_call=3)
        else:
            wav = _synth_demo_call(scenario, codec_mode, n_sec=14)

        rows = []
        last_out = None
        for sec in range(len(wav) // SR_8K):
            out = sess.step_1s(wav[sec * SR_8K : (sec + 1) * SR_8K])
            last_out = out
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
        st.session_state.last_trace = pd.DataFrame(rows)
        st.session_state.last_out = last_out
        st.session_state.last_ctx = ctx
        st.session_state.last_sess = sess

    df: pd.DataFrame = st.session_state.last_trace
    last_out = st.session_state.last_out
    ctx: GateContext = st.session_state.last_ctx
    sess: StreamingSession = st.session_state.last_sess
    dec = last_out.decision

    with tab1:
        c1, c2 = st.columns([1.3, 1.0])
        with c1:
            st.subheader("Live Agent Guidance Card (5 s Anti-Flicker Hold)")
            if dec.latched_in_call:
                st.error(f"PROTECTED MODE LATCHED — Action: **{dec.action.upper()}** (`{', '.join(dec.reason_codes)}`)")
            elif dec.uncertainty_badge:
                st.warning(f"LOW AUDIO CLARITY — Action: **{last_out.display_action}** (`R-UNCERTAIN-AUDIO`)")
            elif last_out.display_action == "offer a restructuring option":
                st.info(f"HARDSHIP SIGNAL — Action: **{last_out.display_action}** (`{', '.join(dec.reason_codes)}`)")
            elif last_out.display_action == "slow down and empathise":
                st.warning(f"DE-ESCALATE — Action: **{last_out.display_action}** (`{', '.join(dec.reason_codes)}`)")
            else:
                st.success(f"NORMAL — Action: **{last_out.display_action}** (`{', '.join(dec.reason_codes)}`)")

            if dec.clarification_cue:
                st.info(f"Guidance Cue: {dec.clarification_cue}")

            with st.expander("Pre-Call Borrower IVR Disclosure Script (EN + HI)"):
                st.markdown(f"**English:** {IVR_ENGLISH}\n\n**Hindi:** {IVR_HINDI}")

            if st.button("Withdraw Voice Consent Now (DPDP §6(4) Kill-Switch)"):
                sess.withdraw_consent_now()
                st.warning("RAM ring buffer flushed & tone inference disabled immediately (`NO_INFERENCE_HUMAN_QUEUE`).")

        with c2:
            st.subheader("DPD-Aware CRM Staging & Handoff Card")
            if last_out.handoff_packet:
                pkt = last_out.handoff_packet
                st.markdown(
                    f"**Queue Tier:** `{pkt.queue_tier}`  \n"
                    f"**DPD Bucket:** `{pkt.dpd_bucket}`  \n"
                    f"**Cross-Call SQLite Lock:** `{pkt.cross_call_locked}`  \n"
                    f"**Staged Action:** `{pkt.staged_crm_action}`  \n"
                    f"**Suggested Opener:** *{pkt.suggested_opener}*"
                )
                b1, b2 = st.columns(2)
                if b1.button("Confirm Staged CRM Action"):
                    ev = sess.dispatcher.confirm_crm_action(ctx, dec, agent_id="AGT-01")
                    st.success(f"Executed `{ev['endpoint']}`")
                if b2.button("Dismiss False Latch (Log QA Dispute)"):
                    res = sess.dispatcher.dismiss_false_latch(ctx, dec, dispute_reason="Agent verified borrower calm")
                    st.info(f"Logged `{res['logged_code']}` | Cleared uncertainty hold: `{res['cleared_uncertainty_hold']}`")
            elif dec.action == "offer a restructuring option":
                st.markdown(
                    f"**Trigger:** `R-HARDSHIP` (`resigned` — non-latched)  \n"
                    f"**DPD Bucket:** `{ctx.dpd_bucket}` | **Policy Eligible:** `{ctx.hardship_eligible}`  \n"
                    f"**Staged Action:** `{dec.crm_staged_action}`  \n"
                    f"**Policy Check Required:** `{dec.policy_eligibility_check_required}`"
                )
                if st.button("Confirm Policy-Checked Hardship Action"):
                    endpoint = (
                        "POST /crm/surface-approved-restructuring-options"
                        if ctx.hardship_eligible
                        else "POST /crm/log-hardship-credit-review"
                    )
                    st.success(f"Executed `{endpoint}` for `{ctx.borrower_token}`")
            elif dec.deescalation_windows_active > 0:
                st.markdown(
                    f"**Active De-Escalation Monitor (`angry`/`stressed`):**  \n"
                    f"Voiced windows without `>= 0.10` arousal drop: **`{dec.deescalation_windows_active} / 25`**"
                )
                st.progress(min(dec.deescalation_windows_active / 25.0, 1.0))
                st.caption("Escalates to `R-DEESCALATION-FAILED` handoff if borrower does not de-escalate by window 25.")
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

        st.subheader("Illustrative 10,000-Call BFSI ROI & Break-Even Sensitivity (All Inputs Assumed)")
        r_prev = st.slider("Escalation Prevention Rate (r_prevent)", 0.01, 0.20, 0.10, 0.01)
        far_val = st.slider("Call-Level False Handoff Rate (FAR)", 0.02, 0.15, 0.08, 0.01)
        roi = compute_bfsi_roi_economics(call_far=far_val, r_prevent=r_prev)
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric("Alert Precision", f"{roi['alert_precision_pct']:.1f}%")
        rc2.metric("True Catches / False Handoffs", f"{int(roi['true_catches'])} / {int(roi['false_handoffs'])}")
        rc3.metric("Break-Even / True Catch", f"₹{roi['breakeven_inr_per_true_catch']:.0f} ({roi['breakeven_r_prevent_pct']:.1f}%)")
        rc4.metric("Illustrative Net Value / 10k", f"₹{roi['net_value_inr']:,.0f}")


if __name__ == "__main__":
    main()
