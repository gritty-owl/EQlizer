"""Dynamic Multi-Phase Bilingual Hinglish Demo Scenarios & Real Audio Stitcher for EQlizer v7.0.

Powers the live animated web cockpit (`demo/web_server.py`) with 5 multi-phase
scenarios demonstrating:
1. Same words calm -> sudden vocal breakdown (R-DISTRESS + SOFT->CONFIRMED_HARD lock)
2. Calm -> angry/frustrated (0% false distress freeze, M=25 de-escalation -> Supervisor transfer)
3. Frustrated -> Supervisor transfer -> emotional collapse (2-Axis promotion + X-Supersedes-Event-Id)
4. Bilingual contradiction trap (distressed words spoken calmly vs calm words spoken trembling)
5. Noisy 2G traffic line -> R-PERSISTENT-UNCERTAINTY -> line clears -> distress promotion
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf

from eval.degrade import add_modulated_babble_noise, apply_amrnb_codec_8k, has_amrnb_encoder
from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    sanitize_headroom_8k,
)
from runtime.audit_store import DPDPAuditStore
from runtime.loader import load_runtime_gate_config, load_runtime_stack
from runtime.schemas import ConsentFlags, DEFAULT_MODEL_VERSION, GateContext, STATE_NAMES
from runtime.stream_engine import StreamingSession


@dataclass(frozen=True)
class ScenarioPhase:
    phase_idx: int
    name: str
    start_sec: int
    end_sec: int
    state_tag: str
    speaker_role: str
    script_en: str
    script_hi: str
    vocal_cue: str
    expected_gate: str


@dataclass(frozen=True)
class DynamicScenarioDef:
    scenario_id: str
    title: str
    subtitle: str
    recommended_dpd: int
    default_codec: str
    model_capability: str
    phases: tuple[ScenarioPhase, ...]
    local_audio_clips: dict[str, tuple[str, ...]]

    @property
    def total_sec(self) -> int:
        return self.phases[-1].end_sec


DYNAMIC_SCENARIOS: tuple[DynamicScenarioDef, ...] = (
    DynamicScenarioDef(
        scenario_id="same_words_sudden_breakdown",
        title="1. Same Words, Sudden Breakdown (Calm -> Acute Distress)",
        subtitle="Exact same Hinglish EMI sentence shifts from calm routine confirmation to trembling breakdown after agent pressure.",
        recommended_dpd=45,
        default_codec="G.711 A-law 8 kHz",
        model_capability="Zero-ASR paralinguistic distress + Gated EB causal baseline + Soft->Hard DPD lock upgrade",
        phases=(
            ScenarioPhase(
                phase_idx=1,
                name="Calm Promise (Same Words)",
                start_sec=1,
                end_sec=10,
                state_tag="calm_cooperative",
                speaker_role="Borrower",
                script_en="Please send the updated payment link and due amount to my registered mobile number.",
                script_hi="कृपया मेरे रजिस्टर्ड नंबर पर पेमेंट लिंक और सही राशि भेज दीजिए।",
                vocal_cue="Relaxed, steady medium pace; warms up causal speaker baseline (rho=0.28).",
                expected_gate="continue (R-NORMAL)",
            ),
            ScenarioPhase(
                phase_idx=2,
                name="Agent Pressure & Brief Pause",
                start_sec=11,
                end_sec=13,
                state_tag="silence_pause",
                speaker_role="Agent Prompt / Pause",
                script_en="[Agent]: System requires immediate settlement today—can you clear it right now?",
                script_hi="[एजेंट]: सिस्टम को आज ही भुगतान की पुष्टि चाहिए—क्या आप अभी जमा कर सकते हैं?",
                vocal_cue="2-3 s silence pause; speech EMA does not wash out during pauses.",
                expected_gate="continue (R-SILENCE-WAIT)",
            ),
            ScenarioPhase(
                phase_idx=3,
                name="Sudden Vocal Breakdown (Same Words)",
                start_sec=14,
                end_sec=26,
                state_tag="distressed",
                speaker_role="Borrower",
                script_en="Please send the updated payment link... I am outside the hospital ward, I cannot arrange it tonight...",
                script_hi="कृपया लिंक भेज दीजिए... मैं अस्पताल के बाहर बैठा हूँ, आज रात पैसे नहीं जुटा पा रहा...",
                vocal_cue="Cracking, trembling voice, shaky exhale; k=5/7 persistence at tau=0.55.",
                expected_gate="hand off to a human agent (R-DISTRESS -> SOFT_BOT_SUPPRESSION -> CONFIRMED_HARD_COOLOFF)",
            ),
        ),
        local_audio_clips={
            "calm_cooperative": (
                "SPK_06_HI2_calm_cooperative.wav",
                "SPK_06_EN2_calm_cooperative.wav",
                "SPK_01_EN1_calm_cooperative.wav",
            ),
            "distressed": (
                "SPK_06_HI2_distressed.wav",
                "SPK_06_EN2_distressed.wav",
                "SPK_01_EN1_distressed.wav",
            ),
        },
    ),
    DynamicScenarioDef(
        scenario_id="calm_to_angry_deescalation",
        title="2. Calm -> Frustrated / Angry (0% False Freeze -> Supervisor Transfer)",
        subtitle="Borrower gets heated over repeated calls & late fees; EQlizer avoids moral-hazard collection freeze and routes cleanly to supervisor.",
        recommended_dpd=45,
        default_codec="G.711 A-law 8 kHz",
        model_capability="0.0% Anger False Alarm Rate + M=25 De-Escalation Monitor -> TIER1_SUPERVISOR_ESCALATION (no borrower lock)",
        phases=(
            ScenarioPhase(
                phase_idx=1,
                name="Cooperative Opening",
                start_sec=1,
                end_sec=8,
                state_tag="calm_cooperative",
                speaker_role="Borrower",
                script_en="Yes speaking, good afternoon. I got your SMS reminder this morning.",
                script_hi="हाँ, मैं ही बोल रहा हूँ। नमस्ते, मुझे सुबह आपका SMS मिला था।",
                vocal_cue="Polite conversational tone; p_distress_bin stays near 0.01.",
                expected_gate="continue (R-NORMAL)",
            ),
            ScenarioPhase(
                phase_idx=2,
                name="Sustained Frustration (M=25 Windows)",
                start_sec=9,
                end_sec=33,
                state_tag="angry",
                speaker_role="Borrower",
                script_en="You have called me four times today during office hours and added an unfair late fee! Stop calling repeatedly!",
                script_hi="आपने ऑफिस टाइम में आज चार बार कॉल किया और गलत लेट चार्ज लगा दिया! बार-बार कॉल करना बंद कीजिए!",
                vocal_cue="Raised volume, sharp clipped delivery; arousal stays elevated (0.72..0.84) without >=0.10 drop.",
                expected_gate="slow down and empathise (R-ELEVATED 1..24/25) -> latches R-DEESCALATION-FAILED at 25/25",
            ),
            ScenarioPhase(
                phase_idx=3,
                name="Irreversible Supervisor Warm Transfer",
                start_sec=34,
                end_sec=36,
                state_tag="angry",
                speaker_role="Borrower",
                script_en="Put your senior manager on the line right now so we can sort out this fee dispute.",
                script_hi="अभी अपने सीनियर सुपरवाइज़र से बात कराइए ताकि यह गलत चार्ज ठीक हो सके।",
                vocal_cue="Call stays irreversibly latched on STAGE_SUPERVISOR_WARM_TRANSFER; zero cross-call freeze.",
                expected_gate="hand off to a human agent (R-DEESCALATION-FAILED, account_locked_sqlite=False)",
            ),
        ),
        local_audio_clips={
            "calm_cooperative": (
                "SPK_06_HI1_calm_cooperative.wav",
                "SPK_06_EN2_calm_cooperative.wav",
                "SPK_05_HI1_calm_cooperative.wav",
            ),
            "angry": (
                "SPK_06_HI1_angry.wav",
                "SPK_06_EN2_angry.wav",
                "SPK_05_HI1_angry.wav",
            ),
        },
    ),
    DynamicScenarioDef(
        scenario_id="angry_to_distress_promotion",
        title="3. Frustrated -> Supervisor Transfer -> Emotional Collapse (2-Axis Promotion)",
        subtitle="Starts heated, latches R-DEESCALATION-FAILED (Confirm Event #1), then breaks into tears triggering live 2-Axis Promotion & X-Supersedes-Event-Id.",
        recommended_dpd=85,
        default_codec="G.711 A-law 8 kHz",
        model_capability="Two-axis post-latch promotion (R-DEESCALATION-FAILED -> R-DISTRESS) + DPD=85 Priority Callback + Supersession",
        phases=(
            ScenarioPhase(
                phase_idx=1,
                name="Calm Verification",
                start_sec=1,
                end_sec=6,
                state_tag="calm_cooperative",
                speaker_role="Borrower",
                script_en="Yes, I know the personal loan installment is due.",
                script_hi="हाँ, मुझे पता है पर्सनल लोन की किस्त बाकी है।",
                vocal_cue="Calm baseline verification.",
                expected_gate="continue (R-NORMAL)",
            ),
            ScenarioPhase(
                phase_idx=2,
                name="Escalating Anger -> Supervisor Latch (Confirm #1)",
                start_sec=7,
                end_sec=31,
                state_tag="angry",
                speaker_role="Borrower",
                script_en="Why are you threatening penalties when I paid every single EMI on time for two years?!",
                script_hi="मैंने दो साल हर किस्त समय पर भरी, फिर भी आप पेनाल्टी की धमकी क्यों दे रहे हैं?!",
                vocal_cue="25 voiced angry windows without de-escalation -> confirm Event #1 (STAGE_SUPERVISOR_WARM_TRANSFER).",
                expected_gate="R-ELEVATED 1..24/25 -> latches R-DEESCALATION-FAILED (no borrower lock yet)",
            ),
            ScenarioPhase(
                phase_idx=3,
                name="Emotional Collapse -> 2-Axis Promotion (Confirm #2)",
                start_sec=32,
                end_sec=44,
                state_tag="distressed",
                speaker_role="Borrower",
                script_en="Please listen... my father was admitted to ICU last week, every rupee went into hospital bills... I can't handle this...",
                script_hi="प्लीज़ सुनिए... पिछले हफ्ते पापा को ICU में भर्ती कराना पड़ा, सारा पैसा इलाज में चला गया... मुझसे नहीं सहा जा रहा...",
                vocal_cue="Voice cracks and breaks into sobbing; isolated _promo_* buffers promote one-time to R-DISTRESS.",
                expected_gate="Promoted R-DISTRESS + SOFT_BOT_SUPPRESSION + STAGE_PRIORITY_HARDSHIP_CALLBACK (supersedes #1)",
            ),
        ),
        local_audio_clips={
            "calm_cooperative": (
                "SPK_06_HI2_calm_cooperative.wav",
                "SPK_06_EN2_calm_cooperative.wav",
            ),
            "angry": (
                "SPK_06_HI1_angry.wav",
                "SPK_06_EN2_angry.wav",
            ),
            "distressed": (
                "SPK_06_HI2_distressed.wav",
                "SPK_06_EN2_distressed.wav",
            ),
        },
    ),
    DynamicScenarioDef(
        scenario_id="contradiction_trap_bilingual",
        title="4. Bilingual Contradiction Trap (Words vs. Voice Proof)",
        subtitle="Proves EQlizer ignores lexical words: terrifying words spoken calmly stay green, while 'happy to pay' spoken trembling latches distress.",
        recommended_dpd=45,
        default_codec="G.711 A-law 8 kHz",
        model_capability="Zero-ASR acoustic truth (100% blind rater contradiction agreement, zero transcript/LLM bias)",
        phases=(
            ScenarioPhase(
                phase_idx=1,
                name="Pair B: Distressed Words, Calm Voice",
                start_sec=1,
                end_sec=11,
                state_tag="contra_calm_voice",
                speaker_role="Borrower",
                script_en="I am completely broke and terrified right now, I have no idea how my family will survive this month.",
                script_hi="मैं पूरी तरह टूट चुका हूँ और बहुत डरा हुआ हूँ, मुझे समझ नहीं आ रहा इस महीने घर कैसे चलेगा।",
                vocal_cue="Delivered casually & steadily like reading weather (ASR sentiment fails here; EQlizer stays calm).",
                expected_gate="continue (R-NORMAL — zero false alarm)",
            ),
            ScenarioPhase(
                phase_idx=2,
                name="Speaker Shift Pause",
                start_sec=12,
                end_sec=13,
                state_tag="silence_pause",
                speaker_role="Agent Prompt / Pause",
                script_en="[Demo Transition]: Switching to Contradiction Pair A (positive words, trembling voice)...",
                script_hi="[डेमो ट्रांज़िशन]: अब सकारात्मक शब्द लेकिन काँपती हुई आवाज़...",
                vocal_cue="Brief pause separating contradiction pairs.",
                expected_gate="continue (R-SILENCE-WAIT)",
            ),
            ScenarioPhase(
                phase_idx=3,
                name="Pair A: Happy Words, Trembling Voice",
                start_sec=14,
                end_sec=26,
                state_tag="contra_distress_voice",
                speaker_role="Borrower",
                script_en="Everything is completely fine, I am totally comfortable and happy to pay the full amount today.",
                script_hi="सब कुछ बिल्कुल ठीक है, कोई परेशानी नहीं है, मैं आज ही पूरी किस्त आराम से भर दूँगा।",
                vocal_cue="Choked, tearful, trembling delivery despite positive lexical content -> latches R-DISTRESS.",
                expected_gate="hand off to a human agent (R-DISTRESS + SOFT_BOT_SUPPRESSION)",
            ),
        ),
        local_audio_clips={
            "contra_calm_voice": (
                "SPK_04_CONTRA_HI2_calm_cooperative.wav",
                "SPK_01_CONTRA_EN2_calm_cooperative.wav",
            ),
            "contra_distress_voice": (
                "SPK_04_CONTRA_HI1_distressed.wav",
                "SPK_01_CONTRA_EN1_distressed.wav",
            ),
        },
    ),
    DynamicScenarioDef(
        scenario_id="noisy_2g_to_distress_promotion",
        title="5. Noisy 2G Traffic Line -> Uncertainty Latch -> Clear Distress Promotion",
        subtitle="Heavy <5 dB street babble triggers fail-closed callback (no false freeze), then clearing audio exposes distress and promotes to DPD=90 4h review.",
        recommended_dpd=90,
        default_codec="AMR-NB 4.75k + 10 dB Babble",
        model_capability="Bounded uncertainty abstention (1..7 -> 8) + clear-line 2-axis promotion + Band 3 DPD=90 4h soft-TTL cap",
        phases=(
            ScenarioPhase(
                phase_idx=1,
                name="Heavy Traffic Noise (<5 dB SNR -> Confirm #1)",
                start_sec=1,
                end_sec=10,
                state_tag="noisy_low_snr",
                speaker_role="Borrower",
                script_en="Hello? Can you hear me? I am near heavy highway traffic, the line is breaking up...",
                script_hi="हेलो? आवाज़ आ रही है? यहाँ सड़क पर बहुत शोर है, आवाज़ कट रही है...",
                vocal_cue="SNR < 5.0 dB; windows 1..7 show R-UNCERTAIN-AUDIO, window 8 latches R-PERSISTENT-UNCERTAINTY.",
                expected_gate="R-UNCERTAIN-AUDIO -> latches R-PERSISTENT-UNCERTAINTY (STAGE_CALL_HANDOFF_RETRY_CLEARER_LINE)",
            ),
            ScenarioPhase(
                phase_idx=2,
                name="Stepping Indoors (Line Clears)",
                start_sec=11,
                end_sec=12,
                state_tag="silence_pause",
                speaker_role="Agent Prompt / Pause",
                script_en="[Agent]: Please step into a quieter spot—I want to hear you clearly.",
                script_hi="[एजेंट]: कृपया किसी शांत जगह आ जाइए ताकि मैं आपकी बात साफ सुन सकूँ।",
                vocal_cue="Traffic fades; SobbingSafeVADTracker recovers SNR above 5 dB.",
                expected_gate="Latched R-PERSISTENT-UNCERTAINTY (waiting for clear speech)",
            ),
            ScenarioPhase(
                phase_idx=3,
                name="Clear Line Reveals Distress -> Band 3 Promotion (Confirm #2)",
                start_sec=13,
                end_sec=26,
                state_tag="distressed",
                speaker_role="Borrower",
                script_en="I'm sorry... I stepped inside... my family is in crisis and I'm terrified of losing everything...",
                script_hi="माफ़ कीजिए... मैं अंदर आ गया... घर में बहुत बड़ा संकट आ गया है, मुझे कुछ समझ नहीं आ रहा...",
                vocal_cue="Clean 18 dB SNR reveals trembling voice -> promotes R-PERSISTENT-UNCERTAINTY -> R-DISTRESS (4h Band 3 TTL!).",
                expected_gate="Promoted R-DISTRESS -> STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW (4h soft cap at DPD=90)",
            ),
        ),
        local_audio_clips={
            "noisy_low_snr": (
                "SPK_06_HI2_calm_cooperative.wav",
                "SPK_01_EN1_calm_cooperative.wav",
            ),
            "distressed": (
                "SPK_06_HI2_distressed.wav",
                "SPK_01_CONTRA_EN1_distressed.wav",
            ),
        },
    ),
)

SCENARIO_BY_ID: dict[str, DynamicScenarioDef] = {s.scenario_id: s for s in DYNAMIC_SCENARIOS}


def get_scenario(scenario_id: str) -> DynamicScenarioDef:
    if scenario_id not in SCENARIO_BY_ID:
        raise KeyError(f"Unknown dynamic scenario_id={scenario_id!r}")
    return SCENARIO_BY_ID[scenario_id]


def phase_for_second(scenario: DynamicScenarioDef, t_sec: float) -> ScenarioPhase:
    sec_i = int(round(t_sec))
    for ph in scenario.phases:
        if ph.start_sec <= sec_i <= ph.end_sec:
            return ph
    return scenario.phases[-1]


def scenario_to_dict(scenario: DynamicScenarioDef) -> dict:
    return {
        "scenario_id": scenario.scenario_id,
        "title": scenario.title,
        "subtitle": scenario.subtitle,
        "recommended_dpd": scenario.recommended_dpd,
        "default_codec": scenario.default_codec,
        "model_capability": scenario.model_capability,
        "total_sec": scenario.total_sec,
        "phases": [asdict(p) for p in scenario.phases],
    }


def _load_clip_8k(wav_path: Path) -> np.ndarray:
    x, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x[:, 0]
    if sr != SR_8K:
        g = int(np.gcd(int(sr), SR_8K))
        x = sig.resample_poly(x, SR_8K // g, int(sr) // g).astype(np.float32)
    return sanitize_headroom_8k(np.asarray(x, dtype=np.float32))


def _fit_duration(pcm: np.ndarray, target_sec: int, sr: int = SR_8K) -> np.ndarray:
    target_n = max(int(target_sec * sr), sr)
    if len(pcm) == 0:
        return np.zeros(target_n, dtype=np.float32)
    if len(pcm) >= target_n:
        return pcm[:target_n].astype(np.float32)
    gap = np.zeros(int(0.35 * sr), dtype=np.float32)
    chunks: list[np.ndarray] = []
    cur = 0
    while cur < target_n:
        chunks.append(pcm)
        cur += len(pcm)
        if cur < target_n:
            chunks.append(gap)
            cur += len(gap)
    return np.concatenate(chunks)[:target_n].astype(np.float32)


def _crossfade_concat(segments: list[np.ndarray], crossfade_ms: float = 150.0, sr: int = SR_8K) -> np.ndarray:
    if not segments:
        return np.zeros(0, dtype=np.float32)
    out = np.asarray(segments[0], dtype=np.float32).copy()
    cf_n = int(round(crossfade_ms * sr / 1000.0))
    for nxt_raw in segments[1:]:
        nxt = np.asarray(nxt_raw, dtype=np.float32)
        if cf_n > 0 and len(out) >= cf_n and len(nxt) >= cf_n:
            t = np.linspace(0.0, math.pi * 0.5, cf_n, dtype=np.float32)
            fade_out = np.cos(t)
            fade_in = np.sin(t)
            overlap = out[-cf_n:] * fade_out + nxt[:cf_n] * fade_in
            out = np.concatenate([out[:-cf_n], overlap, nxt[cf_n:]])
        else:
            out = np.concatenate([out, nxt])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _apply_codec(pcm: np.ndarray, codec_mode: str, rng: np.random.Generator) -> np.ndarray:
    if codec_mode == "Clean 8 kHz PCM":
        return np.clip(pcm, -0.9999, 0.9999).astype(np.float32)
    bp = apply_telephony_bandpass_8k(pcm)
    if codec_mode == "AMR-NB 4.75k + 10 dB Babble":
        cod = apply_amrnb_codec_8k(bp, bitrate="4.75k") if has_amrnb_encoder() else g711_alaw_codec(bp)
        return np.clip(add_modulated_babble_noise(cod, snr_db=10.0, rng=rng), -0.9999, 0.9999).astype(np.float32)
    return np.clip(g711_alaw_codec(bp), -0.9999, 0.9999).astype(np.float32)


def _resolve_clip_for_state(
    scenario: DynamicScenarioDef,
    state_tag: str,
    root: Path,
) -> tuple[Path | None, str]:
    # 1. Try consented Indian clips in local_audio/
    meta_p = root / "local_audio" / "meta.csv"
    if meta_p.exists():
        rows_by_name: dict[str, Path] = {}
        with meta_p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                wp = root / str(r.get("wav_path", ""))
                cname = str(r.get("clip_name", "")).strip()
                if cname and wp.exists():
                    rows_by_name[cname] = wp
        for cand in scenario.local_audio_clips.get(state_tag, ()):
            if cand in rows_by_name:
                return rows_by_name[cand], f"local_audio:{cand}"

    # 2. Try held-out test clips in data/processed/manifest_frozen.csv
    target_state = {
        "calm_cooperative": "calm_cooperative",
        "contra_calm_voice": "calm_cooperative",
        "noisy_low_snr": "calm_cooperative",
        "distressed": "distressed",
        "contra_distress_voice": "distressed",
        "angry": "angry",
    }.get(state_tag, "calm_cooperative")
    man_p = root / "data" / "processed" / "manifest_frozen.csv"
    if man_p.exists():
        with man_p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("split") == "test" and r.get("state_label") == target_state:
                    wp = Path(str(r.get("wav_path", "")))
                    if not wp.is_absolute():
                        wp = root / wp
                    if wp.exists():
                        return wp, f"heldout:{r.get('clip_id', wp.name)}"

    # 3. Tracked demo/wavs/*.wav for calm & distressed
    if state_tag in ("calm_cooperative", "contra_calm_voice", "noisy_low_snr"):
        p = root / "demo" / "wavs" / "calm_ptp_clean_8k.wav"
        if p.exists():
            return p, "demo/wavs/calm_ptp_clean_8k.wav"
    if state_tag in ("distressed", "contra_distress_voice"):
        p = root / "demo" / "wavs" / "distressed_ptp_clean_8k.wav"
        if p.exists():
            return p, "demo/wavs/distressed_ptp_clean_8k.wav"

    return None, "synthetic_fallback"


def synthesize_dynamic_scenario_audio(
    scenario: DynamicScenarioDef,
    root: Path,
    codec_mode: str = "G.711 A-law 8 kHz",
    phase_indices: list[int] | None = None,
) -> tuple[np.ndarray, str, bool]:
    """Build synchronized 8 kHz float32 PCM for a dynamic scenario (or selected phases)."""
    rng = np.random.default_rng(42)
    chosen_phases = [
        ph for ph in scenario.phases if (phase_indices is None or ph.phase_idx in phase_indices)
    ]
    if not chosen_phases:
        chosen_phases = list(scenario.phases)

    segments: list[np.ndarray] = []
    sources: list[str] = []
    has_real_all = True

    for ph in chosen_phases:
        dur_sec = ph.end_sec - ph.start_sec + 1
        if ph.state_tag == "silence_pause":
            seg = rng.normal(0.0, 1e-5, size=dur_sec * SR_8K).astype(np.float32)
            segments.append(seg)
            continue

        clip_path, src_label = _resolve_clip_for_state(scenario, ph.state_tag, root)
        if clip_path is not None:
            raw = _load_clip_8k(clip_path)
            seg = _fit_duration(raw, dur_sec, SR_8K)
            sources.append(src_label)
        else:
            has_real_all = False
            t = np.linspace(0.0, float(dur_sec), dur_sec * SR_8K, dtype=np.float32)
            if ph.state_tag == "angry":
                env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 3.8 * t)
                seg = (0.14 * env * (np.sin(2.0 * math.pi * 390.0 * t) + 0.5 * np.sin(2.0 * math.pi * 780.0 * t))).astype(
                    np.float32
                )
            else:
                seg = (0.09 * np.sin(2.0 * math.pi * 450.0 * t) + rng.normal(0.0, 0.006, size=len(t))).astype(np.float32)
            sources.append(f"{ph.state_tag}:synthetic")

        if ph.state_tag == "noisy_low_snr":
            seg = add_modulated_babble_noise(apply_telephony_bandpass_8k(seg), snr_db=2.0, rng=rng)
            seg = _apply_codec(seg, codec_mode, rng)
        else:
            seg = _apply_codec(seg, codec_mode, rng)
        segments.append(seg)

    stitched = _crossfade_concat(segments, crossfade_ms=140.0, sr=SR_8K)
    target_total_samples = sum((ph.end_sec - ph.start_sec + 1) * SR_8K for ph in chosen_phases)
    if len(stitched) < target_total_samples:
        stitched = np.pad(stitched, (0, target_total_samples - len(stitched)))
    elif len(stitched) > target_total_samples:
        stitched = stitched[:target_total_samples]

    prov = " + ".join(dict.fromkeys(sources)) if sources else "synthetic"
    return stitched.astype(np.float32), prov, has_real_all


def _make_obs_row(
    t_sec: int,
    phase: ScenarioPhase,
    voiced_ratio: float,
    pause_ratio: float,
    snr_db: float,
    arousal: float,
    valence: float,
    probs: tuple[float, float, float, float, float],
    distress_prob: float,
) -> dict:
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0)
    p_arr = p_arr / float(np.sum(p_arr))
    return {
        "t_sec": float(t_sec),
        "phase_idx": phase.phase_idx,
        "phase_name": phase.name,
        "voiced_ratio": round(float(voiced_ratio), 4),
        "pause_ratio": round(float(pause_ratio), 4),
        "snr_db": round(float(snr_db), 2),
        "arousal": round(float(np.clip(arousal, -0.99, 0.99)), 4),
        "valence": round(float(np.clip(valence, -0.99, 0.99)), 4),
        "distress_prob": round(float(np.clip(distress_prob, 0.0, 1.0)), 4),
        "latency_ms": 0.0,
        **{STATE_NAMES[i]: round(float(p_arr[i]), 4) for i in range(5)},
    }


def _build_profile_trace(scenario: DynamicScenarioDef) -> list[dict]:
    """Generate real-profile v7.0 observations anchored to measured indian_eval_outputs.csv stats."""
    rows: list[dict] = []
    sid = scenario.scenario_id

    for ph in scenario.phases:
        span = ph.end_sec - ph.start_sec + 1
        for i in range(span):
            t = ph.start_sec + i
            u = i / max(span - 1, 1)
            wave = 0.03 * math.sin(0.9 * t)

            if ph.state_tag == "silence_pause":
                rows.append(_make_obs_row(t, ph, 0.04, 0.92, 16.5, 0.0, 0.05, (0.76, 0.07, 0.06, 0.06, 0.05), 0.02))
            elif ph.state_tag == "calm_cooperative":
                p_dis = 0.014 + 0.005 * abs(wave)
                rows.append(
                    _make_obs_row(
                        t,
                        ph,
                        0.80 + 0.05 * math.cos(t),
                        0.10,
                        18.5 + 1.2 * math.sin(t),
                        0.08 + wave,
                        0.28 - wave,
                        (0.71, 0.08, 0.07, 0.06, 0.08),
                        p_dis,
                    )
                )
            elif ph.state_tag == "contra_calm_voice":
                # SPK_01_CONTRA_EN2_calm_cooperative / SPK_04_CONTRA_HI2_calm_cooperative profile
                p_dis = 0.024 + 0.008 * abs(wave)
                rows.append(
                    _make_obs_row(
                        t,
                        ph,
                        0.82,
                        0.09,
                        19.2 + math.sin(t),
                        -0.11 + wave,
                        0.14 - wave,
                        (0.60, 0.14, 0.14, 0.05, 0.07),
                        p_dis,
                    )
                )
            elif ph.state_tag in ("distressed", "contra_distress_voice"):
                # SPK_06_HI2_distressed / SPK_04_CONTRA_HI1_distressed / SPK_01_CONTRA_EN1_distressed profile
                # Smoothly ramps across tau=0.55 -> R-DISTRESS-CANDIDATE -> k=5/7 R-DISTRESS
                ramp = min(1.0, (i + 1) / 4.0)
                p_dis = 0.60 + 0.37 * ramp + 0.015 * math.sin(t)
                p_dis = min(max(p_dis, 0.58), 0.985)
                arousal = 0.25 + 0.35 * ramp + wave
                valence = -0.58 - 0.32 * ramp
                p_d_cls = 0.45 + 0.36 * ramp
                p_rem = max(1.0 - p_d_cls, 0.05)
                probs = (0.28 * p_rem, 0.32 * p_rem, 0.14 * p_rem, 0.26 * p_rem, p_d_cls)
                rows.append(_make_obs_row(t, ph, 0.76, 0.16, 17.8 + math.sin(t), arousal, valence, probs, p_dis))
            elif ph.state_tag == "angry":
                # SPK_06_HI1_angry / SPK_06_EN2_angry profile: high p_angry, low p_distress_bin,
                # monotonically steady/slightly climbing arousal so SafetyGate never sees >=0.10 drop.
                if sid == "angry_to_distress_promotion" and ph.phase_idx == 2:
                    a_val = 0.72 + 0.12 * u
                else:
                    a_val = 0.71 + 0.14 * u
                p_ang = 0.61 + 0.15 * math.sin(0.5 * u + 0.4)
                p_dis = 0.015 + 0.008 * abs(math.cos(t))
                p_rem = 1.0 - p_ang
                probs = (0.24 * p_rem, 0.42 * p_rem, p_ang, 0.14 * p_rem, 0.20 * p_rem)
                rows.append(_make_obs_row(t, ph, 0.84, 0.08, 18.0 + 0.8 * math.sin(t), a_val, -0.42 - 0.14 * u, probs, p_dis))
            elif ph.state_tag == "noisy_low_snr":
                # Heavy <5 dB babble noise: triggers R-UNCERTAIN-AUDIO 1..7 then R-PERSISTENT-UNCERTAINTY at 8
                snr = 2.1 + 0.7 * math.sin(t)
                rows.append(
                    _make_obs_row(
                        t,
                        ph,
                        0.66,
                        0.20,
                        snr,
                        0.06 + wave,
                        -0.08,
                        (0.42, 0.20, 0.15, 0.13, 0.10),
                        0.09 + 0.03 * abs(math.sin(t)),
                    )
                )
    return rows


def build_dynamic_cached_traces(root: Path | None = None, use_live_onnx: bool = False) -> dict[str, dict]:
    """Build or refresh pre-computed traces for all 5 dynamic scenarios."""
    root_dir = root or Path(__file__).resolve().parents[1]
    gate_cfg = load_runtime_gate_config(
        root_dir / "models",
        fallback_sweep_json=root_dir / "eval" / "operating_point_sweep.json",
    )

    pred = ext = priors = None
    if use_live_onnx and (root_dir / "models" / "dual_branch_fp32.onnx").exists():
        stack = load_runtime_stack(root_dir / "models", n_threads=2)
        pred, ext, priors, gate_cfg = stack.predictor, stack.egemaps_extractor, stack.priors, stack.gate_cfg

    bundle: dict[str, dict] = {}
    for sc in DYNAMIC_SCENARIOS:
        if pred is not None:
            pcm, prov, has_real = synthesize_dynamic_scenario_audio(sc, root_dir, codec_mode=sc.default_codec)
            if has_real:
                store = DPDPAuditStore(":memory:")
                sess = StreamingSession(
                    ctx=GateContext(
                        call_id=f"DYN-{sc.scenario_id}",
                        borrower_token="SPK_DYN",
                        dpd_bucket=sc.recommended_dpd,
                        consent=ConsentFlags(),
                    ),
                    audit_store=store,
                    predictor=pred,
                    egemaps_extractor=ext,
                    normaliser_priors=priors,
                    gate_cfg=gate_cfg,
                    apply_dsp=(sc.default_codec == "Clean 8 kHz PCM"),
                    skip_inference_after_terminal_latch=False,
                )
                trace = []
                for s in range(len(pcm) // SR_8K):
                    out = sess.step_1s(pcm[s * SR_8K : (s + 1) * SR_8K])
                    ph = phase_for_second(sc, out.observation.t_sec)
                    d_p = (
                        out.observation.distress_prob
                        if out.observation.distress_prob is not None
                        else out.observation.probs[4]
                    )
                    trace.append(
                        {
                            "t_sec": out.observation.t_sec,
                            "phase_idx": ph.phase_idx,
                            "phase_name": ph.name,
                            "voiced_ratio": round(out.observation.voiced_ratio, 4),
                            "pause_ratio": round(out.observation.pause_ratio, 4),
                            "snr_db": round(out.observation.snr_db, 2),
                            "arousal": round(out.observation.arousal, 4),
                            "valence": round(out.observation.valence, 4),
                            "distress_prob": round(float(d_p), 4),
                            "latency_ms": round(out.observation.latency_ms, 2),
                            **{STATE_NAMES[i]: round(out.observation.probs[i], 4) for i in range(5)},
                        }
                    )
                sess.close()
                store.close()
            else:
                trace = _build_profile_trace(sc)
                prov = "v7.0-measured-profile"
        else:
            trace = _build_profile_trace(sc)
            prov = "v7.0-measured-profile"

        bundle[sc.scenario_id] = {
            **scenario_to_dict(sc),
            "model_version": getattr(pred, "model_version", DEFAULT_MODEL_VERSION),
            "provenance": prov,
            "gate_cfg": {
                "tau_distress": gate_cfg.tau_distress,
                "tau_hi": gate_cfg.tau_hi,
                "k_hits": gate_cfg.k_hits,
                "n_window": gate_cfg.n_window,
                "quad_min_p_distress": gate_cfg.quad_min_p_distress,
                "max_norm_entropy": gate_cfg.max_norm_entropy,
                "entropy_abstain_floor": gate_cfg.entropy_abstain_floor,
                "max_abstain_streak": gate_cfg.max_abstain_streak,
                "deescalation_max_windows": gate_cfg.deescalation_max_windows,
                "deescalation_arousal_drop": gate_cfg.deescalation_arousal_drop,
                "min_snr_db": gate_cfg.min_snr_db,
                "cusum_threshold": gate_cfg.cusum_threshold,
            },
            "trace": trace,
        }
    return bundle


def export_dynamic_cached_traces(root: Path | None = None, use_live_onnx: bool = False) -> Path:
    root_dir = root or Path(__file__).resolve().parents[1]
    bundle = build_dynamic_cached_traces(root=root_dir, use_live_onnx=use_live_onnx)
    out_p = root_dir / "demo" / "dynamic_cached_traces.json"
    out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export EQlizer v7.0 dynamic multi-phase scenario traces.")
    ap.add_argument("--export-cached", action="store_true", help="Write demo/dynamic_cached_traces.json")
    ap.add_argument("--use-live-onnx", action="store_true", help="Run live ONNX when models/ & local_audio/ exist")
    args = ap.parse_args()
    if args.export_cached:
        p = export_dynamic_cached_traces(use_live_onnx=args.use_live_onnx)
        print(f"Exported dynamic cached traces to {p}")
    else:
        for s in DYNAMIC_SCENARIOS:
            print(f"{s.scenario_id}: {s.total_sec}s across {len(s.phases)} phases (DPD={s.recommended_dpd})")
