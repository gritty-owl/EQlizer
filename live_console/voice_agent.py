"""Ultra-Low-Latency Emotion-Adaptive AI Collections Agent for EQlizer Live Console.

Features:
- Zero-latency browser `speechSynthesis` TTS default (`browser_speech`, 0 ms server overhead)
  with optional local Piper ONNX helper retained for offline WAV synthesis.
- Dynamic 5-emotion system prompt injection + EQlizer v7.0 SafetyGate supremacy.
- Reason-specific handoff handling: distinguishes `R-DISTRESS`/`R-ACCOUNT-LOCK` from
  non-distress handoffs (`R-PERSISTENT-UNCERTAINTY`, `R-DEESCALATION-FAILED`, `R-CORRUPT-STATE`).
- Zero cloud STT/LLM uploads when `R-CONSENT` (DPDP §6(4)) or `R-HOURS` (RBI window) blocks.
- Even after `R-DISTRESS` latches, calls active LLM with conversation history so replies stay
  natural and contextual, while `enforce_distress_guardrail()` guarantees zero EN/HI payment,
  EMI, amount, or urgency words leak.
- Fastest-first STT+LLM router (Groq -> Gemini -> OpenAI -> policy_fallback).
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import sys
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
PIPER_VOICE_DIR = Path(__file__).resolve().parent / "piper_voice"

load_dotenv()
load_dotenv(ENV_PATH, override=True)

TTS_DEFAULT_VOICE = "en-IN-NeerjaNeural"
TTS_DEFAULT_RATE = "+6%"
_TTS_CACHE_MAX = 64
_tts_cache: OrderedDict[tuple[str, str], tuple[str, str]] = OrderedDict()

_piper_voice_obj: Any = None
_piper_voice_checked: bool = False
_piper_model_name: str | None = None

# Strictly forbidden words in any agent reply once latched for distress/handoff (EN + HI/Hinglish).
_FORBIDDEN_DISTRESS_EN_RE = re.compile(
    r"(?:₹|\b(?:emi|emis|payment|payments|pay|paying|paid|repay|repayment|due|overdue|arrears|"
    r"delinquent|ptp|promise[\s-]to[\s-]pay|loan|installment|installments|amount|amounts|"
    r"money|bill|bills|balance|balances|owe|owed|owing|rupee|rupees|rs\.?|inr|"
    r"collection|collections|collect|settle|settlement|immediately|urgent|urgency|"
    r"deadline|penalty|bounce|default|kist|kisht|bhugtan|bakaya|paise|paisa|udhar|udhaar|chukana|rakam)\b)",
    re.IGNORECASE,
)
_FORBIDDEN_DISTRESS_HI_RE = re.compile(
    r"(?:^|[\s,.;:!?।\"'()-])"
    r"(ईएमआई|किस्त|किस्तें|किस्तों|किश्त|किश्तें|किश्तों|भुगतान|बकाया|पैसा|पैसे|पेमेंट|"
    r"लोन|कर्ज|कर्ज़|ऋण|उधार|रकम|राशि|रुपये|रुपए|देय|चुका|चुकाना|चुकाने|चुकाएं|चुकाएँ|चुकाइए|"
    r"कलेक्शन|ब्याज|जुर्माना|तुरंत)"
    r"(?=$|[\s,.;:!?।\"'()-])"
)


class _BilingualForbiddenPattern:
    """Combined EN + HI/Devanagari distress guardrail matcher."""

    def search(self, text: str) -> re.Match[str] | None:
        return _FORBIDDEN_DISTRESS_EN_RE.search(text) or _FORBIDDEN_DISTRESS_HI_RE.search(text)


_FORBIDDEN_DISTRESS_RE = _BilingualForbiddenPattern()

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_URDU_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_INDIC_WHISPER_LANGS = frozenset(
    {
        "hindi",
        "hi",
        "urdu",
        "ur",
        "marathi",
        "mr",
        "nepali",
        "ne",
        "punjabi",
        "pa",
        "gujarati",
        "gu",
        "bengali",
        "bn",
        "sindhi",
        "sd",
        "sanskrit",
        "sa",
    }
)
_HINGLISH_RE = re.compile(
    r"\b(nahi|nahin|kya|hai|hain|hoon|hun|mera|meri|mere|tera|aap|tum|hum|main|mujhe|humko|"
    r"paise|paisa|bhai|yaar|ji|haan|han|theek|thik|achha|acha|bolo|bol|suno|ruko|"
    r"abhi|kal|aaj|kyun|kyu|kaise|kitna|kab|kahan|samajh|madad|kist|kisht|pareshan|"
    r"dikkat|mushkil|batao|karo|karna|chahiye|hoga|gaya|gayi|rahe|raha|rahi|matlab|"
    r"waqt|samay|kuch|thoda|bahut|krpya|kripya|dhanyavad|namaste)\b",
    re.IGNORECASE,
)


def detect_transcript_language(
    transcript: str,
    whisper_lang: str | None = None,
    fallback_lang: str = "en",
) -> str:
    """Constrained 2-language HI/EN detector: returns 'hi' for Hindi/Hinglish or 'en' for English."""
    text = (transcript or "").strip()
    if _DEVANAGARI_RE.search(text) or _URDU_ARABIC_RE.search(text):
        return "hi"
    if whisper_lang:
        wl = whisper_lang.strip().lower()
        if wl in _INDIC_WHISPER_LANGS:
            return "hi"
        if wl not in ("english", "en") and text:
            # Non-English audio misclassified among other Whisper languages (e.g. Spanish/Welsh on short Hindi)
            return "hi"
    if text and _HINGLISH_RE.search(text):
        return "hi"
    if not text and fallback_lang in ("hi", "en"):
        return fallback_lang
    return "en"

_EMOTION_STYLE_MAP: dict[str, str] = {
    "calm_cooperative": (
        "Borrower sounds calm and cooperative. Be polite, crisp, and professional: "
        "verify EMI status or ask for a clear Promise-to-Pay (PTP) date."
    ),
    "stressed": (
        "Borrower sounds stressed. Use a noticeably calmer, slower, reassuring tone; "
        "avoid pressure and offer one manageable next step."
    ),
    "angry": (
        "Borrower sounds angry or frustrated. Stay non-defensive and composed, "
        "validate their frustration immediately, and de-escalate without arguing."
    ),
    "resigned": (
        "Borrower sounds resigned or defeated. Be gentle, supportive, and encouraging "
        "without lecturing or pressuring; mention flexible support if eligible."
    ),
    "distressed": (
        "ELEVATED DISTRESS DETECTED (pre-latch). Pause hard payment demands immediately "
        "and perform an empathetic safety check-in."
    ),
}


def detect_active_llm_provider() -> str:
    """Return active STT/LLM provider in fastest-first order."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    return "policy_fallback"


def _find_piper_model() -> tuple[Path, Path] | None:
    if not PIPER_VOICE_DIR.exists():
        return None
    for onnx_path in sorted(PIPER_VOICE_DIR.glob("*.onnx")):
        cfg_path = Path(str(onnx_path) + ".json")
        if cfg_path.exists():
            return onnx_path, cfg_path
    return None


def _get_piper_voice() -> Any:
    global _piper_voice_obj, _piper_voice_checked, _piper_model_name
    if _piper_voice_checked:
        return _piper_voice_obj
    _piper_voice_checked = True
    pair = _find_piper_model()
    if pair is None:
        return None
    try:
        from piper.voice import PiperVoice  # type: ignore

        onnx_path, cfg_path = pair
        _piper_voice_obj = PiperVoice.load(str(onnx_path), config_path=str(cfg_path))
        _piper_model_name = onnx_path.stem
    except Exception as exc:
        print(f"[voice_agent] Piper load failed: {exc}", file=sys.stderr, flush=True)
        _piper_voice_obj = None
    return _piper_voice_obj


def detect_active_tts_engine() -> str:
    return "browser_speech"


_NON_DISTRESS_LATCH_RULES = frozenset(
    {"R-PERSISTENT-UNCERTAINTY", "R-DEESCALATION-FAILED", "R-CORRUPT-STATE"}
)


def _extract_primary_trigger(gate_state: dict[str, Any]) -> str:
    codes = gate_state.get("reason_codes")
    if isinstance(codes, (list, tuple)):
        for c in codes:
            cs = str(c)
            if cs not in ("R-CONSENT", "R-HOURS"):
                return cs
    return str(gate_state.get("rule_id", "R-NORMAL"))


def _is_any_latched(gate_state: dict[str, Any]) -> bool:
    trigger = _extract_primary_trigger(gate_state)
    return bool(
        gate_state.get("latched", False)
        or trigger in ("R-DISTRESS", "R-ACCOUNT-LOCK", "R-DEESCALATION-FAILED", "R-PERSISTENT-UNCERTAINTY", "R-CORRUPT-STATE")
    )


def _is_distress_latched(gate_state: dict[str, Any]) -> bool:
    trigger = _extract_primary_trigger(gate_state)
    if trigger in _NON_DISTRESS_LATCH_RULES:
        return False
    return bool(
        gate_state.get("latched", False)
        or trigger in ("R-DISTRESS", "R-ACCOUNT-LOCK")
    )


def _is_consent_blocked(gate_state: dict[str, Any]) -> bool:
    rule_id = str(gate_state.get("rule_id", "R-NORMAL"))
    return bool(
        gate_state.get("consent_halted", False)
        or not gate_state.get("consent_granted", True)
        or rule_id == "R-CONSENT"
        or gate_state.get("gate_action") == "NO_INFERENCE_HUMAN_QUEUE"
    )


def _is_hours_blocked(gate_state: dict[str, Any]) -> bool:
    rule_id = str(gate_state.get("rule_id", "R-NORMAL"))
    return bool(
        rule_id == "R-HOURS"
        or gate_state.get("gate_action") == "BLOCK_OUTSIDE_CALLING_WINDOW"
    )


def _resolve_crm_policy_context(
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Build normalized CRM policy context across all 4 DPD bands and loan types."""
    dpd = int(compliance_ctx.get("dpd_bucket", 45))
    eligible_flag = bool(compliance_ctx.get("restructuring_eligible", True))
    loan_type = str(compliance_ctx.get("loan_type", "general_recovery"))
    rbi_window_en = "9 AM to 6 PM IST" if loan_type == "microfinance_loan" else "8 AM to 7 PM IST"
    rbi_window_hi = "सुबह 9 से शाम 6 बजे" if loan_type == "microfinance_loan" else "सुबह 8 से शाम 7 बजे"
    auto_restructure = eligible_flag and dpd <= 90

    summary = gate_state.get("crm_policy_summary") or {}
    crm_spec = gate_state.get("crm_spec") or {}
    trigger = _extract_primary_trigger(gate_state)

    if dpd > 90:
        band_idx = 4
        band_en = "72-hour post-threshold hardship credit review"
        band_hi = "पोस्ट-एनपीए समीक्षा (72 घंटे में विशेषज्ञ कॉल)"
        default_code = "STAGE_POST_THRESHOLD_HARDSHIP_REVIEW"
    elif dpd >= 89:
        band_idx = 3
        band_en = "4-hour same-day specialist review"
        band_hi = "आज ही 4 घंटे के भीतर विशेषज्ञ समीक्षा"
        default_code = "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW"
    elif dpd >= 80:
        band_idx = 2
        band_en = "24-hour priority hardship callback"
        band_hi = "24 घंटे के भीतर प्राथमिकता सहायता कॉल"
        default_code = "STAGE_PRIORITY_HARDSHIP_CALLBACK"
    else:
        band_idx = 1
        band_en = "7-day quiet cooling-off pause and hardship review"
        band_hi = "7 दिन का शांत कूलिंग-ऑफ़ विराम और सहायता टिकट"
        default_code = "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"

    return {
        "dpd": dpd,
        "band_idx": band_idx,
        "band_en": band_en,
        "band_hi": band_hi,
        "loan_type": loan_type,
        "loan_label_en": "microfinance loan" if loan_type == "microfinance_loan" else "retail loan",
        "loan_label_hi": "माइक्रोफ़ाइनेंस खाता" if loan_type == "microfinance_loan" else "लोन सेवा",
        "rbi_window_en": rbi_window_en,
        "rbi_window_hi": rbi_window_hi,
        "eligible_flag": eligible_flag,
        "auto_restructure": auto_restructure,
        "crm_stage_code": str(crm_spec.get("code") or summary.get("crm_stage_code") or default_code),
        "queue_tier": str(crm_spec.get("queue_tier") or gate_state.get("queue_tier") or "NONE"),
        "cool_off_days": crm_spec.get("cool_off_days") if crm_spec.get("cool_off_days") is not None else summary.get("cool_off_days"),
        "callback_sla_hours": crm_spec.get("callback_sla_hours") if crm_spec.get("callback_sla_hours") is not None else summary.get("callback_sla_hours"),
        "lock_mode": str(gate_state.get("lock_mode") or summary.get("lock_mode") or ""),
        "confirmed_lock_mode": str(crm_spec.get("confirmed_lock_mode") or summary.get("confirmed_lock_mode") or ""),
        "crm_confirmed": bool(gate_state.get("crm_confirmed", summary.get("crm_confirmed", False))),
        "trigger": trigger,
    }


_INTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "medical_crisis",
        re.compile(
            r"(hospital|icu|doctor|medical|surgery|sick|illness|medicine|ward|admitted|"
            r"अस्पताल|इलाज|डॉक्टर|तबीयत|बीमार|दवाई|आईसीयू|भर्ती|aspatal|ilaaj|ilaj|dawai|bimar)",
            re.IGNORECASE,
        ),
    ),
    (
        "job_income_loss",
        re.compile(
            r"(lost my job|no job|laid off|unemployed|salary stopped|business closed|no income|lost income|"
            r"नौकरी|बेरोज़गार|काम बंद|सैलरी नहीं|आमदनी|naukri|kaam band)",
            re.IGNORECASE,
        ),
    ),
    (
        "overwhelmed_plea",
        re.compile(
            r"(can't handle|cannot handle|terrified|completely broke|stop pressuring|give me time|breaking down|"
            r"दबाव मत|नहीं सहा|टूट चुका|डरा हुआ|बहुत परेशान|वक्त दे|samajh nahi|dara hua|toot chuka|pareshan|dabav)",
            re.IGNORECASE,
        ),
    ),
    (
        "stop_call_escalate",
        re.compile(
            r"(stop calling|don't call|do not call|supervisor|senior manager|harass|"
            r"कॉल मत|बार-बार कॉल|बंद कीजिए|सुपरवाइज़र|सुपरवाइजर|मैनेजर|baat karaiye|band kijiye|call mat)",
            re.IGNORECASE,
        ),
    ),
    (
        "dispute_fee",
        re.compile(
            r"(already paid|late fee|unfair|wrong charge|upi|pending|reconcil|dispute|complaint|"
            r"लेट चार्ज|गलत चार्ज|पेंडिंग|शिकायत|यूपीआई|जुर्माना|kat gaya|late charge)",
            re.IGNORECASE,
        ),
    ),
    (
        "link_request",
        re.compile(
            r"(payment link|send.*link|sms|registered.*number|updated.*link|due amount|"
            r"पेमेंट लिंक|लिंक भेज|रजिस्टर्ड नंबर|सही राशि|मैसेज|link bhej|rashi)",
            re.IGNORECASE,
        ),
    ),
    (
        "ptp_commit",
        re.compile(
            r"(friday|monday|tuesday|wednesday|thursday|saturday|sunday|tomorrow|next week|month end|"
            r"will pay|will transfer|clear it|by evening|salary|"
            r"शुक्रवार|सोमवार|मंगलवार|कल|शाम तक|जमा कर|भर दूँगा|भर दूंगा|भर दूँगी|ट्रांसफर|तारीख|"
            r"shukravaar|shukravar|jama kar|bhar dunga|kal tak)",
            re.IGNORECASE,
        ),
    ),
    (
        "greeting_ack",
        re.compile(
            r"^(yes|yeah|hello|hi|namaste|good morning|good afternoon|speaking|हाँ|हां|हेलो|नमस्ते|जी|"
            r"मैं ही बोल|bol raha|bol rahi)\b",
            re.IGNORECASE,
        ),
    ),
)


def _classify_borrower_intent(transcript_text: str) -> str:
    txt = (transcript_text or "").strip()
    if not txt:
        return "empty"
    for intent, pat in _INTENT_PATTERNS:
        if pat.search(txt):
            return intent
    return "general"


def _pick_non_repeating(candidates: list[str], history: list[dict[str, str]], turn_idx: int) -> str:
    recent_assistant = [
        (m.get("content") or "").strip()
        for m in history[-6:]
        if m.get("role") == "assistant" and m.get("content")
    ]
    for offset in range(len(candidates)):
        cand = candidates[(turn_idx + offset) % len(candidates)]
        if cand not in recent_assistant:
            return cand
    return candidates[turn_idx % len(candidates)]


def _deterministic_reply(
    transcript_text: str,
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
    history: list[dict[str, str]],
    lang: str = "en",
) -> str:
    """Sophisticated multi-turn CRM-policy-driven fallback responder (EN + HI)."""
    pol = _resolve_crm_policy_context(gate_state, compliance_ctx)
    dpd = pol["dpd"]
    eligible = pol["auto_restructure"]
    turn_idx = sum(1 for m in history if m.get("role") == "assistant")
    rule_id = str(gate_state.get("rule_id", "R-NORMAL"))
    trigger = pol["trigger"]
    emotion = str(gate_state.get("top_class", "calm_cooperative"))
    intent = _classify_borrower_intent(transcript_text)

    if lang == "hi":
        if _is_consent_blocked(gate_state):
            if gate_state.get("latched"):
                return _pick_non_repeating(
                    [
                        "जी समझ गया। डीपीडीपी नियमों के तहत मैंने आवाज़ विश्लेषण रोक दिया है, और आपकी सुरक्षा प्राथमिकताओं के साथ मानव प्रतिनिधि से जोड़ रहा हूँ।",
                        "आपकी सहमति के अनुसार विश्लेषण तुरंत बंद कर दिया गया है। हमारे मानव सहायता विशेषज्ञ अब बिना किसी स्वचालित जांच के आपसे जुड़ेंगे।",
                    ],
                    history,
                    turn_idx,
                )
            return _pick_non_repeating(
                [
                    "जी समझ गया। डीपीडीपी धारा 6(4) के तहत मैंने आवाज़ विश्लेषण रोक दिया है और आपको सामान्य मानव सहायता कतार से जोड़ रहा हूँ।",
                    "बिल्कुल, आपकी सहमति के बिना विश्लेषण नहीं किया जाएगा। मैं आपकी कॉल हमारे मानव प्रतिनिधि को स्थानांतरित कर रहा हूँ।",
                ],
                history,
                turn_idx,
            )
        if _is_hours_blocked(gate_state):
            return (
                f"आरबीआई दिशानिर्देशों के अनुसार अनुमत समय ({pol['rbi_window_hi']}) के बाहर कॉल करने के लिए क्षमा चाहता हूँ। "
                "हम यह कॉल अभी समाप्त कर रहे हैं और निर्धारित समय में ही संपर्क करेंगे।"
            )
        if trigger == "R-PERSISTENT-UNCERTAINTY":
            return _pick_non_repeating(
                [
                    "फोन लाइन पर लगातार शोर के कारण आवाज़ साफ़ नहीं आ रही है। क्या मैं हमारे प्रतिनिधि से साफ़ लाइन पर आपको वापस कॉल करने के लिए कह दूँ?",
                    "नेटवर्क में रुकावट के कारण हम आपकी बात साफ़ नहीं सुन पा रहे हैं। मैं इसे गुणवत्ता जांच के लिए चिह्नित कर रहा हूँ ताकि कोई प्रतिनिधि स्पष्ट लाइन पर बात कर सके।",
                ],
                history,
                turn_idx,
            )
        if trigger == "R-CORRUPT-STATE":
            return (
                "तकनीकी जांच की समस्या के कारण मैं स्वचालित प्रणाली रोक रहा हूँ और आपको सीधे हमारे मानव प्रतिनिधि से जोड़ रहा हूँ।"
            )
        if trigger == "R-DEESCALATION-FAILED":
            return _pick_non_repeating(
                [
                    "मैं आपकी नाराज़गी पूरी तरह समझता हूँ और इसे ठीक से सुलझाना चाहता हूँ। मैं अभी आपकी कॉल हमारे वरिष्ठ पर्यवेक्षक को स्थानांतरित कर रहा हूँ।",
                    "आपका अनुभव हमारे लिए महत्वपूर्ण है। बिना किसी अतिरिक्त प्रतीक्षा के, मैं आपको सीधे हमारे वरिष्ठ पर्यवेक्षक से जोड़ रहा हूँ।",
                ],
                history,
                turn_idx,
            )
        if _is_distress_latched(gate_state):
            if gate_state.get("prior_lock_reason") or trigger == "R-ACCOUNT-LOCK":
                return _pick_non_repeating(
                    [
                        f"मैं समझता हूँ कि परिस्थिति कठिन है। आपका खाता पहले से सुरक्षा देखभाल रोक पर है ({pol['band_hi']}), इसलिए हमारे वरिष्ठ देखभाल विशेषज्ञ ही शांति से आपसे जुड़ेंगे।",
                        "आपका खाता पहले से प्राथमिकता देखभाल सुरक्षा के अंतर्गत है। कृपया निश्चिंत रहें, हमारे प्रशिक्षित देखभाल विशेषज्ञ विनम्रता से आपसे बात करेंगे।",
                    ],
                    history,
                    turn_idx,
                )
            empathy_prefix_hi = {
                "medical_crisis": "आपके परिवार की स्वास्थ्य स्थिति सुनकर मुझे सचमुच दुख हुआ।",
                "job_income_loss": "काम और आमदनी की इस कठिनाई को मैं पूरी तरह समझ सकता हूँ।",
                "overwhelmed_plea": "कृपया घबराएं नहीं, आपकी मानसिक शांति सबसे पहले आती है।",
                "link_request": "भले ही आपके शब्द शांत हैं, आपकी आवाज़ में तनाव साफ़ महसूस हो रहा है।",
                "ptp_commit": "भले ही आप आगे बढ़ने की कोशिश कर रहे हैं, आपकी आवाज़ में भारी तनाव महसूस हो रहा है।",
            }.get(intent, "मैं आपकी परेशानी समझ सकता हूँ और आपकी भलाई सबसे ज़रूरी है।")
            confirm_note_hi = (
                "यह देखभाल टिकट और सुरक्षा रोक पहले ही दर्ज की जा चुकी है।"
                if pol["crm_confirmed"]
                else f"मैंने इस कॉल को अभी रोककर आपके लिए {pol['band_hi']} का टिकट तैयार कर दिया है।"
            )
            support_tail_hi = (
                "जब आप सहज हों, हमारे देखभाल विशेषज्ञ नीति-अनुमोदित राहत पुनर्गठन विकल्पों पर शांति से चर्चा करेंगे।"
                if eligible
                else "हमारे प्रशिक्षित देखभाल विशेषज्ञ बिना किसी दबाव के आगे के सहायता विकल्पों पर शांति से बात करेंगे।"
            )
            return f"{empathy_prefix_hi} {confirm_note_hi} {support_tail_hi}"

        if rule_id == "R-DISTRESS-CANDIDATE" or emotion == "distressed":
            return _pick_non_repeating(
                [
                    "आपकी आवाज़ से लग रहा है कि आप काफी तनाव में हैं। कृपया आराम से सांस लें, कोई जल्दी नहीं है—क्या आप अभी बात करने में सहज हैं?",
                    "कृपया कोई दबाव न महसूस करें। अगर यह समय बात करने के लिए ठीक नहीं है, तो आप मुझे बता सकते हैं।",
                ],
                history,
                turn_idx,
            )
        if rule_id == "R-UNCERTAIN-AUDIO":
            return _pick_non_repeating(
                [
                    "लाइन पर थोड़ा शोर है और आवाज़ साफ़ नहीं आ रही है। क्या आप कृपया दोबारा संक्षेप में दोहरा सकते हैं?",
                    "नेटवर्क स्पष्ट नहीं होने से अंतिम बात ठीक से सुनाई नहीं दी। क्या आप थोड़ा धीरे और साफ़ बोल सकते हैं?",
                ],
                history,
                turn_idx,
            )
        if emotion == "angry" or rule_id == "R-ELEVATED":
            if intent == "dispute_fee":
                return (
                    "मैं गलत शुल्क या बार-बार कॉल से हुई आपकी नाराज़गी समझता हूँ। "
                    "मैं आपके खाते पर शुल्क समीक्षा और कॉल-फ़्रीक्वेंसी नोट दर्ज कर रहा हूँ ताकि समस्या शांति से सुलझ सके।"
                )
            if intent == "stop_call_escalate":
                return (
                    "मैं आपकी बात सुन रहा हूँ और अनावश्यक कॉल नहीं करना चाहता। "
                    "यदि आप चाहें तो मैं आपकी शिकायत दर्ज कर सकता हूँ या आपको वरिष्ठ पर्यवेक्षक से जोड़ सकता हूँ।"
                )
            if emotion == "stressed":
                return _pick_non_repeating(
                    [
                        "कृपया चिंता न करें, हम इसे एक-एक कदम करके आसानी से सुलझा सकते हैं। क्या आप चाहेंगे कि हम किसी आसान समय या विकल्प पर बात करें?",
                        f"मैं समझता हूँ कि समय व्यस्त या तनावपूर्ण है। हमारे पास डीपीडी {dpd} खाते के लिए शांतिपूर्ण सहायता विकल्प उपलब्ध हैं—क्या मैं संक्षेप में बताऊँ?",
                    ],
                    history,
                    turn_idx,
                )
            return _pick_non_repeating(
                [
                    "मैं आपकी नाराज़गी का सम्मान करता हूँ और कोई दबाव नहीं डाल रहा हूँ। आइए शांति से आपकी चिंता को ठीक करने का रास्ता देखते हैं।",
                    "आपकी बात बिल्कुल सही जगह सुनी जा रही है। बिना किसी बहस के, कृपया बताएं कि आपके लिए सबसे व्यावहारिक समाधान क्या होगा?",
                ],
                history,
                turn_idx,
            )
        if emotion == "resigned" or rule_id == "R-HARDSHIP":
            if eligible:
                return _pick_non_repeating(
                    [
                        "मैं समझ सकता हूँ कि लगातार कठिन परिस्थितियों से आप थके हुए महसूस कर रहे हैं। डीपीडी नीति के तहत आप पुनर्गठन सहायता के पात्र हो सकते हैं—क्या मैं इसका विवरण दर्ज करूँ?",
                        "हालात कठिन होने पर अकेले संभालना मुश्किल होता है। मैं आपके खाते के लिए नीति-अनुमोदित राहत योजना की समीक्षा अनुरोध दर्ज कर सकता हूँ।",
                    ],
                    history,
                    turn_idx,
                )
            return _pick_non_repeating(
                [
                    f"मैं आपकी कठिन परिस्थिति समझता हूँ। डीपीडी {dpd} चरण पर मैं आपके लिए क्रेडिट-समीक्षा सहायता कॉलबैक दर्ज कर सकता हूँ ताकि विशेषज्ञ विकल्प देख सकें।",
                    "आपकी कठिनाई को ध्यान में रखते हुए, मैं हमारे सहायता विशेषज्ञ से व्यक्तिगत क्रेडिट-समीक्षा कॉल तय कर सकता हूँ। क्या आप यह चाहेंगे?",
                ],
                history,
                turn_idx,
            )

        # R-NORMAL (calm_cooperative) multi-turn intent + CRM flow (HI)
        if turn_idx == 0 and intent == "empty":
            return (
                f"नमस्ते, मैं आपके {pol['loan_label_hi']} डेस्क से डीपीडी {dpd} के नियमित रिमाइंडर के लिए बात कर रहा हूँ। "
                "क्या अभी आगे की योजना पर दो मिनट बात करने का सही समय है?"
            )
        if intent == "medical_crisis" or intent == "job_income_loss":
            return (
                "आपकी परिस्थिति जानकर मुझे खेद है। यदि कठिनाई अधिक है तो कृपया बताएं—मैं आपके खाते के लिए सहायता समीक्षा या लचीला विकल्प नोट कर सकता हूँ।"
            )
        if intent == "dispute_fee":
            return (
                "धन्यवाद जानकारी देने के लिए। मैंने यूपीआई या शुल्क से जुड़ी आपकी बात नोट कर ली है; कृपया बताएं कि पुष्टि होने पर आपके लिए कौन-सी तारीख़ सुविधाजनक रहेगी?"
            )
        if intent == "link_request":
            return _pick_non_repeating(
                [
                    "बिल्कुल, मैं आपके रजिस्टर्ड मोबाइल नंबर पर ताज़ा भुगतान लिंक और सही बकाया विवरण एसएमएस से भेज रहा हूँ। क्या कोई निर्धारित तारीख़ नोट कर लूँ?",
                    "मैंने आपके रजिस्टर्ड नंबर पर अपडेटेड लिंक भेजने का अनुरोध दर्ज कर दिया है। आप किस दिन तक भुगतान करने की उम्मीद रखते हैं?",
                ],
                history,
                turn_idx,
            )
        if intent == "ptp_commit":
            return _pick_non_repeating(
                [
                    "आपकी तारीख़ बताने के लिए धन्यवाद। मैंने आपका प्रॉमिस-टू-पे नोट कर लिया है और आपके रजिस्टर्ड नंबर पर पुष्टि एसएमएस भेज रहा हूँ।",
                    "बहुत धन्यवाद, आपकी प्रतिबद्धता दर्ज हो गई है। क्या आपको भुगतान के लिए एसएमएस पर नया लिंक भी चाहिए?",
                ],
                history,
                turn_idx,
            )
        if intent == "greeting_ack":
            return _pick_non_repeating(
                [
                    f"नमस्ते, समय देने के लिए धन्यवाद। आपके {pol['loan_label_hi']} खाते पर डीपीडी {dpd} शेष है—क्या आप इस सप्ताह की संभावित तारीख़ साझा कर सकते हैं?",
                    "धन्यवाद। कृपया बताएं कि आपके लिए आगामी किस्त निपटाने का कौन-सा दिन सबसे सुविधाजनक रहेगा?",
                ],
                history,
                turn_idx,
            )
        return _pick_non_repeating(
            [
                f"धन्यवाद। आपके डीपीडी {dpd} खाते के लिए, कृपया बताएं कि आपके लिए कौन-सी तारीख़ सुविधाजनक रहेगी या क्या आपको लिंक चाहिए?",
                "समझ गया। यदि आपको अपडेटेड लिंक या अतिरिक्त समय समीक्षा चाहिए तो कृपया बताएं, मैं तुरंत नोट कर दूँगा।",
            ],
            history,
            turn_idx,
        )

    # ENGLISH RESPONSES
    if _is_consent_blocked(gate_state):
        if gate_state.get("latched"):
            return _pick_non_repeating(
                [
                    "Understood. Under DPDP Section 6(4), I have halted voice tone analysis immediately while keeping your active care handoff intact for a human specialist.",
                    "I have paused tone analysis right away as requested under DPDP rules, and am connecting you directly to our human care team.",
                ],
                history,
                turn_idx,
            )
        return _pick_non_repeating(
            [
                "Understood. Under DPDP Section 6(4), I have halted tone analysis immediately and am transferring you to a standard human representative.",
                "Tone analysis is now turned off immediately under DPDP rules. Let me connect you with a human agent to continue.",
            ],
            history,
            turn_idx,
        )

    if _is_hours_blocked(gate_state):
        return (
            f"I apologise for calling outside RBI permitted hours for a {pol['loan_label_en']} ({pol['rbi_window_en']}). "
            "I am closing this call right away and we will only follow up within permitted hours."
        )

    if trigger == "R-PERSISTENT-UNCERTAINTY":
        return _pick_non_repeating(
            [
                "The phone line has heavy background noise and I want to make sure I hear you accurately. May I arrange a human representative to call you back on a clearer line?",
                "Line clarity is too low for a fair check-in right now. I am flagging this call for a quality callback on a clearer connection.",
            ],
            history,
            turn_idx,
        )

    if trigger == "R-CORRUPT-STATE":
        return (
            "Thank you for holding—due to a technical telemetry fallback, I am connecting you directly to a human representative so we can assist cleanly."
        )

    if trigger == "R-DEESCALATION-FAILED":
        return _pick_non_repeating(
            [
                "I hear how frustrating this has been and want to get it resolved properly. I am initiating a warm transfer to a senior supervisor right now.",
                "Your concerns deserve direct senior attention. Let me place a senior supervisor onto the line with you immediately.",
            ],
            history,
            turn_idx,
        )

    if _is_distress_latched(gate_state):
        if gate_state.get("prior_lock_reason") or trigger == "R-ACCOUNT-LOCK":
            return _pick_non_repeating(
                [
                    f"I understand things are very heavy right now. Your account already carries a protective care hold ({pol['band_en']}), so a senior care specialist will reach out gently.",
                    "Your account is protected under an active care hold with zero automated reminders. A trained care specialist will connect calmly when you are ready.",
                ],
                history,
                turn_idx,
            )
        empathy_prefix_en = {
            "medical_crisis": "I am truly sorry to hear about the medical situation you are facing.",
            "job_income_loss": "I hear how hard this sudden loss of work and income has been.",
            "overwhelmed_plea": "Please take a slow breath—your emotional wellbeing matters far more than this call.",
            "link_request": "Even though your words sound composed, I hear genuine strain in your voice right now.",
            "ptp_commit": "Even while you are trying to commit, I can hear real distress in your voice right now.",
        }.get(intent, "I hear how overwhelming this moment is, and your wellbeing comes first.")
        confirm_note_en = (
            f"Your protective care hold ({pol['band_en']}) is confirmed."
            if pol["crm_confirmed"]
            else f"I am pausing automated outreach right now and staging a {pol['band_en']}."
        )
        support_tail_en = (
            "When you feel ready, our care specialist can calmly walk through hardship restructuring support."
            if eligible
            else "A trained human care specialist will reach out gently to review supportive next steps without pressure."
        )
        return f"{empathy_prefix_en} {confirm_note_en} {support_tail_en}"

    if rule_id == "R-DISTRESS-CANDIDATE" or emotion == "distressed":
        return _pick_non_repeating(
            [
                "I hear real strain in your voice—there is zero rush here. Please take your time and let me know if you are comfortable continuing right now.",
                "Please take a moment; we can pause whenever you need. Would you prefer to take this gently or speak with a care specialist?",
            ],
            history,
            turn_idx,
        )

    if rule_id == "R-UNCERTAIN-AUDIO":
        return _pick_non_repeating(
            [
                "The line sounds quite noisy on my end. Could you repeat that briefly so I do not mishear you?",
                "I caught a bit of static there—would you mind saying that once more when you are in a clearer spot?",
            ],
            history,
            turn_idx,
        )

    if emotion == "angry" or rule_id == "R-ELEVATED":
        if intent == "dispute_fee":
            return (
                "I hear your frustration about repeated calls and the late fee concern. "
                "I am logging a fee-reconciliation note and updating your contact preference so this is reviewed fairly."
            )
        if intent == "stop_call_escalate":
            return (
                "I understand why you want the repeated calls paused. I can log a call-frequency hold note or connect you with a senior supervisor right away."
            )
        if emotion == "stressed":
            return _pick_non_repeating(
                [
                    "Please do not worry—we can take this one manageable step at a time. Would reviewing a flexible schedule or callback time help right now?",
                    f"I hear the pressure you are juggling right now. On a {dpd}-day account, we can slow down and note a practical callback window if you prefer.",
                ],
                history,
                turn_idx,
            )
        return _pick_non_repeating(
            [
                "I hear your frustration and I am not here to argue or pressure you. Let us slow down and see what practical step helps resolve your concern.",
                "You are right to expect respectful service. Tell me what is bothering you most about the account, and I will log it accurately.",
            ],
            history,
            turn_idx,
        )

    if emotion == "resigned" or rule_id == "R-HARDSHIP":
        if eligible:
            return _pick_non_repeating(
                [
                    "I understand how exhausting prolonged hardship can feel. Under our policy for this account, you may qualify for restructuring options—shall I note your interest for review?",
                    "When income feels stretched thin, small adjustments help. Would you like me to surface policy-approved restructuring support for your account?",
                ],
                history,
                turn_idx,
            )
        return _pick_non_repeating(
            [
                f"I hear how tough things have been. Because this account is at {dpd} days, I can log a hardship credit-review request so a specialist can evaluate tailored support.",
                "I understand things feel heavy right now. I cannot promise automatic changes on this call, but I can log a formal credit-review hardship callback for you.",
            ],
            history,
            turn_idx,
        )

    # R-NORMAL (calm_cooperative) multi-turn intent + CRM flow (EN)
    if turn_idx == 0 and intent == "empty":
        return (
            f"Namaste, I am calling from your {pol['loan_label_en']} servicing desk regarding your {dpd}-day EMI reminder. "
            "Is this a convenient time for a brief check-in?"
        )
    if intent in ("medical_crisis", "job_income_loss"):
        if eligible:
            return (
                "I am sorry to hear about that setback. If managing this cycle is hard, I can note hardship restructuring support or arrange a specialist review—how would you like to proceed?"
            )
        return (
            f"I am sorry to hear that. At {dpd} days past due, I can log a credit-review hardship callback request if you need assistance—would that help?"
        )
    if intent == "dispute_fee":
        return (
            "Thank you for flagging that. I have noted the UPI pending / late-fee reconciliation check on your file—once verified, which date works best for the pending installment?"
        )
    if intent == "link_request":
        return _pick_non_repeating(
            [
                "Certainly—I have triggered the updated payment link and exact due breakdown via SMS to your registered mobile number. Which date should I record for your transfer?",
                "I am sending a fresh SMS link to your registered number right now. Would you like me to note a tentative Promise-to-Pay date as well?",
            ],
            history,
            turn_idx,
        )
    if intent == "ptp_commit":
        return _pick_non_repeating(
            [
                "Thank you for confirming that date. I have recorded your Promise-to-Pay commitment and queued an SMS confirmation with the payment link.",
                "Noted with thanks—your Promise-to-Pay commitment is logged. Please let me know if you need the updated link resent to your registered mobile.",
            ],
            history,
            turn_idx,
        )
    if intent == "greeting_ack":
        return _pick_non_repeating(
            [
                f"Thank you for confirming. On your {pol['loan_label_en']} account ({dpd} days past due), by which date do you plan to clear the pending installment?",
                "Good to connect with you. Could you share the date you expect to transfer the upcoming installment, or let me know if you need the SMS link?",
            ],
            history,
            turn_idx,
        )
    return _pick_non_repeating(
        [
            f"Thank you for the update. For your {dpd}-day account, which date works best for your Promise-to-Pay commitment, or would you prefer an SMS link?",
            "Understood. Please let me know your expected clearing date or if there is any billing or hardship detail I should note on your file.",
        ],
        history,
        turn_idx,
    )


def enforce_distress_guardrail(
    reply_text: str,
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    lang: str = "en",
) -> tuple[str, bool]:
    """Post-generation SafetyGate supremacy check (EN + HI)."""
    if _is_any_latched(gate_state) and _FORBIDDEN_DISTRESS_RE.search(reply_text):
        safe = _deterministic_reply("", gate_state, compliance_ctx, history or [], lang=lang)
        return safe, True
    return reply_text, False


def _describe_crm_policy_for_prompt(
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
) -> str:
    pol = _resolve_crm_policy_context(gate_state, compliance_ctx)
    directive = str(gate_state.get("agent_directive") or "")
    lock_status = (
        f"CONFIRMED ({pol['lock_mode']})"
        if pol["crm_confirmed"]
        else (pol["lock_mode"] or "Not yet confirmed")
    )
    elig_rule = (
        "Policy-approved hardship restructuring IS eligible (DPD <= 90 & eligible=True)."
        if pol["auto_restructure"]
        else "Automatic restructuring is NOT permitted (DPD > 90 or eligible=False); you may ONLY offer to log a credit-review request, never promise approval."
    )
    return (
        f"CRM Policy Context: Loan={pol['loan_type']} (RBI window {pol['rbi_window_en']}), "
        f"DPD={pol['dpd']} days -> {pol['band_en']} (Stage={pol['crm_stage_code']}, "
        f"Queue={pol['queue_tier']}, LockStatus={lock_status}). "
        f"EligibilityRule: {elig_rule} "
        + (f"GateDirective: {directive}" if directive else "")
    )


def _build_emotion_system_prompt(
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
    lang: str = "en",
    bilingual_auto: bool = False,
) -> str:
    pol = _resolve_crm_policy_context(gate_state, compliance_ctx)
    rule_id = str(gate_state.get("rule_id", "R-NORMAL"))
    trigger = pol["trigger"]
    emotion = str(gate_state.get("top_class", "calm_cooperative"))
    crm_block = _describe_crm_policy_for_prompt(gate_state, compliance_ctx)

    if bilingual_auto:
        lang_rule = (
            "Match the borrower's spoken language strictly: if Hindi or Hinglish, reply ONLY in polite Devanagari Hindi "
            "(1-2 short spoken sentences, <28 words); if English, reply ONLY in polite Indian English (1-2 short sentences, <28 words). "
        )
    elif lang == "hi":
        lang_rule = (
            "The borrower is speaking in Hindi/Hinglish. "
            "Respond concisely in polite, natural Hindi (Devanagari script, 1-2 short spoken sentences, <28 words) "
            "so hi-IN TTS pronounces it cleanly. "
        )
    else:
        lang_rule = (
            "The borrower is speaking in English. "
            "Respond concisely in polite Indian English (1-2 short spoken sentences, <28 words) "
            "so en-IN TTS pronounces it cleanly. "
        )

    if trigger == "R-PERSISTENT-UNCERTAINTY":
        return (
            "You are a polite Indian BFSI customer-care agent. "
            "LINE QUALITY HANDOFF (R-PERSISTENT-UNCERTAINTY): Heavy background noise prevented reliable checks. "
            + lang_rule
            + crm_block + " "
            + "Do NOT mention EMI, money, amounts, rupees, or deadlines. "
            "Politely note the noisy line and offer a human callback on a clearer line."
        )

    if trigger == "R-CORRUPT-STATE":
        return (
            "You are a polite Indian BFSI customer-care agent. "
            "TECHNICAL FALLBACK HANDOFF (R-CORRUPT-STATE): "
            + lang_rule
            + crm_block + " "
            + "Do NOT mention EMI, money, amounts, or deadlines. "
            "Politely inform the borrower you are connecting them directly to a human representative."
        )

    if trigger == "R-DEESCALATION-FAILED":
        return (
            "You are a calm Indian BFSI customer-care specialist. "
            "SUPERVISOR ESCALATION (R-DEESCALATION-FAILED): "
            + lang_rule
            + crm_block + " "
            + "Do NOT argue or mention EMI, money, amounts, or deadlines. "
            "Validate their frustration calmly and tell them you are warm-transferring them to a senior supervisor."
        )

    if _is_distress_latched(gate_state):
        return (
            "You are a compassionate Indian BFSI borrower-care specialist. "
            "CRITICAL SAFETY OVERRIDE: R-DISTRESS is LATCHED. "
            + lang_rule
            + crm_block + " "
            + "Respond naturally and empathetically to what the borrower just said, and follow the CRM Policy SLA above "
            "(e.g. 7-day quiet pause / 24h priority callback / 4h same-day review / 72h credit review) accurately. "
            "STRICT RULE: Do NOT mention EMI, money, payment, pay, loan, amounts, rupees, bills, balances, dates, or deadlines, "
            "and do NOT use Hindi terms like ईएमआई, किस्त, भुगतान, बकाया, पैसे, रकम, लोन, तुरंत. "
            + (
                "Mention calmly that a care specialist can discuss hardship restructuring support when they feel ready."
                if pol["auto_restructure"]
                else "Offer calm emotional reassurance and a gentle human care specialist callback (no auto-restructuring promise)."
            )
        )

    style = _EMOTION_STYLE_MAP.get(emotion, _EMOTION_STYLE_MAP["calm_cooperative"])
    return (
        "You are a polite Indian BFSI collections voice assistant. "
        + lang_rule
        + "Plain text only, no bullets. "
        f"Detected borrower emotion: {emotion}. SafetyGate rule: {rule_id}. "
        f"{crm_block} "
        f"Tone & strategy: {style} "
        "Tailor your answer directly to the borrower's last utterance while strictly obeying the CRM Policy Context above."
    )


_STT_BILINGUAL_PROMPT = "नमस्ते, हाँ, नहीं, पैसे, किस्त। Hello, yes, no, payment, schedule."
_STT_DEVANAGARI_PROMPT = "यह हिंदी बातचीत है। कृपया केवल देवनागरी लिपि में लिखें: नमस्ते, हाँ, नहीं, पैसे, किस्त, मदद।"
_STT_ENGLISH_PROMPT = "Hello, yes, no, installment, payment link, Friday, hospital, callback."


def _groq_stt_sync(
    wav_bytes: bytes,
    api_key: str,
    forced_lang: str | None = None,
) -> tuple[str, str | None]:
    """HI/EN Whisper STT: respects explicit EN/HI lock or auto-detects and normalizes Hindi to Devanagari."""
    if forced_lang == "hi":
        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "hi",
                "response_format": "verbose_json",
                "prompt": _STT_DEVANAGARI_PROMPT,
            },
            timeout=4.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("text", "")).strip(), "hindi"

    if forced_lang == "en":
        resp = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "en",
                "response_format": "verbose_json",
                "prompt": _STT_ENGLISH_PROMPT,
            },
            timeout=4.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("text", "")).strip(), "english"

    resp = requests.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
        data={
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
            "prompt": _STT_BILINGUAL_PROMPT,
        },
        timeout=4.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    text = str(payload.get("text", "")).strip()
    w_lang = payload.get("language")
    detected = detect_transcript_language(text, w_lang, fallback_lang="en")

    # If audio was detected as Hindi (or misclassified non-English / Urdu script / Hinglish),
    # ensure the displayed transcript is clean Devanagari Hindi when Devanagari is missing.
    if detected == "hi" and not _DEVANAGARI_RE.search(text):
        try:
            hi_resp = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
                data={
                    "model": "whisper-large-v3-turbo",
                    "language": "hi",
                    "response_format": "verbose_json",
                    "prompt": _STT_DEVANAGARI_PROMPT,
                },
                timeout=4.0,
            )
            if hi_resp.ok:
                hi_text = str(hi_resp.json().get("text", "")).strip()
                if hi_text and _DEVANAGARI_RE.search(hi_text):
                    return hi_text, "hindi"
        except Exception:
            pass
    return text, w_lang


def _groq_llm_sync(
    system_prompt: str,
    transcript: str,
    history: list[dict[str, str]],
    api_key: str,
    lang: str = "en",
) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in history[-4:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        # Prevent prior English assistant turns from anchoring the LLM into English on Hindi turns
        if lang == "hi" and role == "assistant" and not _DEVANAGARI_RE.search(content):
            continue
        messages.append({"role": role, "content": content})
    user_text = transcript.strip() or "(Borrower is on the line; respond naturally to the current state.)"
    if lang == "hi":
        user_text = f"{user_text}\n[केवल देवनागरी हिंदी में 1-2 संक्षिप्त वाक्यों में उत्तर दें।]"
    messages.append({"role": "user", "content": user_text})
    candidates = [
        ("openai/gpt-oss-20b", {"reasoning_effort": "low", "max_tokens": 160}),
        ("llama-3.3-70b-versatile", {"max_tokens": 140}),
        ("llama-3.1-8b-instant", {"max_tokens": 140}),
    ]
    last_err: Exception | None = None
    for model, extra in candidates:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.4,
                    **extra,
                },
                timeout=4.0,
            )
        except Exception as exc:
            last_err = exc
            continue
        if resp.status_code in (400, 404, 429, 500, 502, 503):
            last_err = RuntimeError(f"Groq HTTP {resp.status_code} on {model}")
            continue
        if not resp.ok:
            print(f"[voice_agent] Groq LLM HTTP {resp.status_code}: {resp.text}", file=sys.stderr, flush=True)
            last_err = RuntimeError(f"Groq HTTP {resp.status_code} on {model}")
            continue
        content = str(resp.json()["choices"][0]["message"].get("content") or "").strip()
        if not content:
            continue
        # Reject English leak on Hindi turns so next candidate or deterministic Hindi fallback handles it
        if lang == "hi" and not _DEVANAGARI_RE.search(content):
            continue
        return content
    raise RuntimeError(f"No Groq chat model produced a valid language-matched reply ({last_err})")


def _gemini_multimodal_sync(
    system_prompt: str,
    wav_bytes: bytes | None,
    transcript_hint: str,
    api_key: str,
) -> tuple[str, str]:
    parts: list[dict[str, Any]] = []
    if wav_bytes:
        parts.append(
            {
                "inlineData": {
                    "mimeType": "audio/wav",
                    "data": base64.b64encode(wav_bytes).decode("ascii"),
                }
            }
        )
        parts.append(
            {
                "text": (
                    "Transcribe the borrower's audio concisely and generate the agent's spoken reply. "
                    'Return strict JSON only: {"transcript": "...", "reply": "..."}.'
                )
            }
        )
    else:
        parts.append(
            {
                "text": (
                    f"Borrower said: {transcript_hint or '(call connected)'}\n"
                    'Return strict JSON only: {"transcript": "...", "reply": "..."}.'
                )
            }
        )

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 120,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        req_payload = dict(payload)
        if model == "gemini-2.0-flash":
            req_payload = {
                **payload,
                "generationConfig": {
                    "temperature": 0.4,
                    "maxOutputTokens": 120,
                    "responseMimeType": "application/json",
                },
            }
        resp = requests.post(url, json=req_payload, timeout=4.0)
        if resp.status_code == 404 and model == "gemini-2.5-flash":
            continue
        resp.raise_for_status()
        raw_txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if raw_txt.startswith("```"):
            raw_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt, flags=re.IGNORECASE).strip()
        parsed = json.loads(raw_txt)
        return str(parsed.get("transcript", transcript_hint)).strip(), str(parsed.get("reply", "")).strip()

    raise RuntimeError("Gemini models unavailable")


def _openai_stt_sync(wav_bytes: bytes, api_key: str, forced_lang: str | None = None) -> str:
    for model in ("gpt-4o-mini-transcribe", "whisper-1"):
        data: dict[str, str] = {"model": model}
        if forced_lang in ("en", "hi"):
            data["language"] = forced_lang
        resp = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            data=data,
            timeout=4.0,
        )
        if resp.status_code == 404 and model == "gpt-4o-mini-transcribe":
            continue
        resp.raise_for_status()
        return str(resp.json().get("text", "")).strip()
    raise RuntimeError("OpenAI STT unavailable")


def _openai_llm_sync(
    system_prompt: str,
    transcript: str,
    history: list[dict[str, str]],
    api_key: str,
    lang: str = "en",
) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in history[-4:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if lang == "hi" and role == "assistant" and not _DEVANAGARI_RE.search(content):
            continue
        messages.append({"role": role, "content": content})
    user_text = transcript.strip() or "(Borrower is on the line; respond naturally.)"
    if lang == "hi":
        user_text = f"{user_text}\n[केवल देवनागरी हिंदी में 1-2 संक्षिप्त वाक्यों में उत्तर दें।]"
    messages.append({"role": "user", "content": user_text})
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "gpt-4o-mini",
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 140,
        },
        timeout=4.0,
    )
    resp.raise_for_status()
    return str(resp.json()["choices"][0]["message"]["content"]).strip()


def _synthesize_piper_sync(text: str) -> bytes | None:
    voice = _get_piper_voice()
    if voice is None:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buf.getvalue()


async def synthesize_tts_b64(text: str) -> tuple[str | None, str | None, str]:
    """Bypass server-side TTS by default for 0 ms latency; use browser speechSynthesis."""
    return None, None, "browser_speech"


async def generate_voice_turn(
    gate_state: dict[str, Any],
    compliance_ctx: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    wav_bytes: bytes | None = None,
    transcript_hint: str = "",
    enable_tts: bool = True,
    preferred_lang: str = "en",
    language_mode: str = "auto",
) -> dict[str, Any]:
    """Run STT (if wav_bytes) -> lang detect/lock -> CRM-policy-aware LLM -> SafetyGate post-check -> TTS."""
    t_total0 = time.perf_counter()
    hist = history or []
    provider_cfg = detect_active_llm_provider()
    used_provider = "policy_fallback"
    emotion_used = str(gate_state.get("top_class", "calm_cooperative"))
    transcript = transcript_hint.strip()
    whisper_lang: str | None = None
    mode = language_mode if language_mode in ("auto", "en", "hi") else "auto"
    forced_lang = mode if mode in ("en", "hi") else None
    active_lang = (
        forced_lang
        if forced_lang is not None
        else detect_transcript_language(transcript, None, fallback_lang=preferred_lang)
    )
    reply_text = ""
    stt_ms = 0.0
    llm_ms = 0.0

    # Strictly block ALL external cloud STT/LLM uploads when DPDP consent is withdrawn or RBI hours closed
    if _is_consent_blocked(gate_state) or _is_hours_blocked(gate_state):
        t_llm0 = time.perf_counter()
        reply_text = _deterministic_reply(transcript, gate_state, compliance_ctx, hist, lang=active_lang)
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0
    elif provider_cfg == "policy_fallback":
        t_llm0 = time.perf_counter()
        reply_text = _deterministic_reply(transcript, gate_state, compliance_ctx, hist, lang=active_lang)
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0
    else:
        if wav_bytes and provider_cfg == "groq":
            try:
                key = os.environ["GROQ_API_KEY"].strip()
                t_stt0 = time.perf_counter()
                transcript, whisper_lang = await asyncio.to_thread(_groq_stt_sync, wav_bytes, key, forced_lang)
                stt_ms = (time.perf_counter() - t_stt0) * 1000.0
                active_lang = (
                    forced_lang
                    if forced_lang is not None
                    else detect_transcript_language(transcript, whisper_lang, fallback_lang=preferred_lang)
                )
            except Exception as exc:
                print(f"[voice_agent] groq STT error: {exc}", file=sys.stderr, flush=True)

        sys_prompt = _build_emotion_system_prompt(
            gate_state,
            compliance_ctx,
            lang=active_lang,
            bilingual_auto=(provider_cfg == "gemini" and wav_bytes is not None and forced_lang is None),
        )
        try:
            if provider_cfg == "groq":
                key = os.environ["GROQ_API_KEY"].strip()
                t_llm0 = time.perf_counter()
                reply_text = await asyncio.to_thread(_groq_llm_sync, sys_prompt, transcript, hist, key, active_lang)
                llm_ms = (time.perf_counter() - t_llm0) * 1000.0
                used_provider = "groq"
            elif provider_cfg == "gemini":
                key = os.environ["GEMINI_API_KEY"].strip()
                t_both0 = time.perf_counter()
                transcript, reply_text = await asyncio.to_thread(
                    _gemini_multimodal_sync, sys_prompt, wav_bytes, transcript, key
                )
                active_lang = (
                    forced_lang
                    if forced_lang is not None
                    else detect_transcript_language(transcript, None, fallback_lang=preferred_lang)
                )
                elapsed_ms = (time.perf_counter() - t_both0) * 1000.0
                if wav_bytes:
                    stt_ms = elapsed_ms * 0.5
                    llm_ms = elapsed_ms * 0.5
                else:
                    llm_ms = elapsed_ms
                used_provider = "gemini"
            else:
                key = os.environ["OPENAI_API_KEY"].strip()
                if wav_bytes:
                    t_stt0 = time.perf_counter()
                    transcript = await asyncio.to_thread(_openai_stt_sync, wav_bytes, key, forced_lang)
                    stt_ms = (time.perf_counter() - t_stt0) * 1000.0
                    active_lang = (
                        forced_lang
                        if forced_lang is not None
                        else detect_transcript_language(transcript, None, fallback_lang=preferred_lang)
                    )
                    sys_prompt = _build_emotion_system_prompt(gate_state, compliance_ctx, lang=active_lang)
                t_llm0 = time.perf_counter()
                reply_text = await asyncio.to_thread(_openai_llm_sync, sys_prompt, transcript, hist, key, active_lang)
                llm_ms = (time.perf_counter() - t_llm0) * 1000.0
                used_provider = "openai"
        except Exception as exc:
            print(f"[voice_agent] {provider_cfg} error: {exc}", file=sys.stderr, flush=True)
            t_fb0 = time.perf_counter()
            reply_text = _deterministic_reply(transcript, gate_state, compliance_ctx, hist, lang=active_lang)
            llm_ms = (time.perf_counter() - t_fb0) * 1000.0
            used_provider = "policy_fallback"

    reply_text, safety_postcheck_triggered = enforce_distress_guardrail(
        reply_text, gate_state, compliance_ctx, hist, lang=active_lang
    )
    # Final language-script invariant: Hindi turns MUST display Devanagari; English turns MUST NOT leak Devanagari
    if active_lang == "hi" and not _DEVANAGARI_RE.search(reply_text):
        reply_text = _deterministic_reply(transcript, gate_state, compliance_ctx, hist, lang="hi")
        used_provider = "policy_fallback"
    elif active_lang == "en" and _DEVANAGARI_RE.search(reply_text):
        reply_text = _deterministic_reply(transcript, gate_state, compliance_ctx, hist, lang="en")
        used_provider = "policy_fallback"

    audio_b64: str | None = None
    audio_mime: str | None = None
    tts_engine = "disabled"
    tts_ms = 0.0
    if enable_tts:
        t_tts0 = time.perf_counter()
        audio_b64, audio_mime, tts_engine = await synthesize_tts_b64(reply_text)
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    tts_lang = "hi-IN" if active_lang == "hi" else "en-IN"
    return {
        "transcript": transcript,
        "reply": reply_text,
        "lang": tts_lang,
        "lang_code": active_lang,
        "audio_b64": audio_b64,
        "audio_mime": audio_mime,
        "emotion_used": emotion_used,
        "gate_action": str(gate_state.get("gate_action", "continue")),
        "rule_id": str(gate_state.get("rule_id", "R-NORMAL")),
        "latched": bool(gate_state.get("latched", False)),
        "provider": used_provider,
        "tts_engine": tts_engine,
        "safety_postcheck_triggered": safety_postcheck_triggered,
        "timings": {
            "stt_ms": round(stt_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "tts_ms": round(tts_ms, 2),
            "total_ms": round(total_ms, 2),
        },
    }
