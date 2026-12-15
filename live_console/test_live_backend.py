"""End-to-end verification tests for Dual-Track Real-Time EQlizer Live Console."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_console.server import app
from live_console.voice_agent import (
    _FORBIDDEN_DISTRESS_RE,
    detect_transcript_language,
    enforce_distress_guardrail,
)


def _make_16k_int16_speech_then_silence(speech_sec: float = 1.1, silence_sec: float = 0.9) -> list[bytes]:
    """Generate 16 kHz mono int16 PCM split into 250 ms (4000-sample) chunks."""
    sr = 16_000
    t_sp = np.arange(int(sr * speech_sec), dtype=np.float32) / sr
    speech = (0.18 * np.sin(2.0 * np.pi * 220.0 * t_sp)).astype(np.float32)
    silence = np.zeros(int(sr * silence_sec), dtype=np.float32)
    full = np.concatenate([speech, silence])
    pcm_i16 = np.clip(full * 32767.0, -32768.0, 32767.0).astype(np.int16)
    chunk_samples = 4000  # 250 ms @ 16 kHz
    return [
        pcm_i16[i : i + chunk_samples].tobytes()
        for i in range(0, len(pcm_i16), chunk_samples)
    ]


def test_health_and_guardrail_postcheck() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert health["warmed_up"] is True
        assert len(health["warmup_latencies_ms"]) == 2
        assert "ONNX" in health["model_name"]
        assert len(health["available_wavs"]) >= 6

    # Verify post-generation regex safety check catches a simulated bad LLM reply
    bad_llm = "Please pay your EMI of 5000 rupees due tomorrow."
    safe_reply, triggered = enforce_distress_guardrail(
        bad_llm,
        gate_state={"latched": True, "rule_id": "R-DISTRESS"},
        compliance_ctx={"restructuring_eligible": True, "dpd_bucket": 45},
    )
    assert triggered is True
    assert not _FORBIDDEN_DISTRESS_RE.search(safe_reply)


def test_continuous_binary_16k_vad_echo_protection_and_latch() -> None:
    with TestClient(app) as client:
        client.post("/api/audit_reset")

        # 1. Continuous binary 16 kHz PCM triggers 1 Hz EQlizer ticks + auto-VAD agent_reply
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": "TEST-LIVE-16K",
                        "loan_type": "general_recovery",
                        "ist_hour": 11.0,
                        "dpd_bucket": 45,
                        "restructuring_eligible": True,
                        "consent_granted": True,
                        "silence_ms": 750,
                    },
                }
            )
            started = ws.receive_json()
            assert started["type"] == "session_started"
            assert "timings" in started["agent_reply"]

            # Echo-loop protection: agent_speaking=true drops incoming binary frames
            ws.send_json({"type": "agent_speaking", "active": True})
            ack = ws.receive_json()
            assert ack["type"] == "agent_speaking_ack" and ack["active"] is True

            for chunk in _make_16k_int16_speech_then_silence(1.0, 0.25):
                ws.send_bytes(chunk)

            # Re-enable mic and stream 1.1s speech + 0.9s silence -> expect >=1 tick + auto agent_reply
            ws.send_json({"type": "agent_speaking", "active": False})
            ack2 = ws.receive_json()
            assert ack2["type"] == "agent_speaking_ack" and ack2["active"] is False

            for chunk in _make_16k_int16_speech_then_silence(1.1, 0.9):
                ws.send_bytes(chunk)

            ticks = []
            agent_reply = None
            while agent_reply is None:
                msg = ws.receive_json()
                if msg["type"] == "tick":
                    ticks.append(msg["tick"])
                elif msg["type"] == "agent_reply":
                    agent_reply = msg

            assert len(ticks) >= 1
            assert ticks[0]["tick_sec"] == 1.0  # Proves echo frames while agent_speaking=True were dropped!
            assert "timings" in agent_reply
            assert set(agent_reply["timings"].keys()) == {"stt_ms", "llm_ms", "tts_ms", "total_ms"}
            assert agent_reply["emotion_used"]

        # 2. Distressed AMR-NB WAV triggers R-DISTRESS + safety_latch + SQLite lock
        distress_token = "TEST-DISTRESS-LIVE"
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": distress_token,
                        "consent_granted": True,
                    },
                }
            )
            _ = ws.receive_json()

            ws.send_json(
                {
                    "type": "stream_scenario_turn",
                    "wav_name": "distressed_ptp_amrnb_babble.wav",
                    "transcript_hint": "Please stop, I lost my job and cannot handle this.",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            saw_latch_event = False
            dist_reply = None
            while dist_reply is None:
                msg = ws.receive_json()
                if msg["type"] == "safety_latch":
                    saw_latch_event = True
                elif msg["type"] == "agent_reply":
                    dist_reply = msg

            assert saw_latch_event is True
            assert dist_reply["latched"] is True
            assert not _FORBIDDEN_DISTRESS_RE.search(dist_reply["reply"])

            # Verify in-call reset_latch clears demo lock and resets SafetyGate
            ws.send_json({"type": "reset_latch"})
            reset_msg = ws.receive_json()
            assert reset_msg["type"] == "latch_reset"
            assert reset_msg["gate_state"]["latched"] is False
            assert reset_msg["gate_state"]["account_locked"] is False

        # Re-latch once to verify SQLite cross-call lock persistence
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": distress_token,
                        "consent_granted": True,
                    },
                }
            )
            _ = ws.receive_json()
            ws.send_json(
                {
                    "type": "stream_scenario_turn",
                    "wav_name": "distressed_ptp_amrnb_babble.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            while True:
                if ws.receive_json()["type"] == "agent_reply":
                    break

        # Verify SQLite lock persisted
        audit = client.get("/api/audit_log").json()
        assert distress_token in {r["borrower_token"] for r in audit["locked_accounts"]}

        # 3. Re-starting session on same account_token surfaces cross-call lock immediately
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {"account_token": distress_token, "consent_granted": True},
                }
            )
            started2 = ws.receive_json()
            assert started2["gate_state"]["latched"] is True
            assert started2["gate_state"]["account_locked"] is True
            assert started2["gate_state"]["prior_lock_reason"] == "R-DISTRESS"

        # 4. Toggling consent_granted=False halts inference immediately
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {"account_token": "TEST-CONSENT-LIVE", "consent_granted": True},
                }
            )
            _ = ws.receive_json()
            ws.send_json({"type": "update_config", "config": {"consent_granted": False}})
            upd = ws.receive_json()
            assert upd["gate_state"]["consent_halted"] is True
            assert upd["gate_state"]["rule_id"] == "R-CONSENT"

            # Send 1.0s of binary 16 kHz audio -> tick must show consent_halted=True
            for chunk in _make_16k_int16_speech_then_silence(1.0, 0.0):
                ws.send_bytes(chunk)
            tick_msg = ws.receive_json()
            assert tick_msg["type"] == "tick"
            assert tick_msg["tick"]["consent_halted"] is True
            assert tick_msg["tick"]["gate_action"] == "NO_INFERENCE_HUMAN_QUEUE"

        # 5. Agent Mute (Monitor-Only): continuous speech + silence emits 1 Hz ticks with ZERO agent_reply
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {"account_token": "TEST-MUTED-001", "consent_granted": True, "agent_muted": True},
                }
            )
            started_m = ws.receive_json()
            assert started_m["type"] == "session_started"
            assert started_m["agent_reply"] is None

            # Stream continuous 16 kHz speech + silence (triggers Track A 1 Hz tick + Track B VAD)
            for chunk in _make_16k_int16_speech_then_silence(1.1, 0.9):
                ws.send_bytes(chunk)

            # Also toggle update_config(agent_muted=True) and play_recording -> still zero agent_reply
            ws.send_json({"type": "update_config", "config": {"agent_muted": True}})
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "demo_wav",
                    "filename": "calm_ptp_clean_8k.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            ws.send_json({"type": "update_config", "config": {"agent_muted": True}})
            muted_ticks = []
            cfg_acks = 0
            while cfg_acks < 2:
                msg = ws.receive_json()
                assert msg["type"] != "agent_reply"
                if msg["type"] == "tick":
                    muted_ticks.append(msg["tick"])
                elif msg["type"] == "config_updated":
                    cfg_acks += 1
            assert len(muted_ticks) >= 2

        client.post("/api/audit_reset")


def test_upload_and_play_recording() -> None:
    import io
    import soundfile as sf
    from live_console.eqlizer_bridge import RECORDINGS_DIR

    # Create a 2-second 8 kHz WAV in memory to test resampling & saving to 16 kHz
    sr_in = 8000
    t = np.arange(sr_in * 2, dtype=np.float32) / sr_in
    pcm = (0.15 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr_in, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    test_filename = "test_uploaded_clip.wav"
    uploaded_path = RECORDINGS_DIR / test_filename

    try:
        with TestClient(app) as client:
            client.post("/api/audit_reset")
            up = client.post(
                "/api/recordings/upload",
                files={"file": (test_filename, wav_bytes, "audio/wav")},
            )
            assert up.status_code == 200
            up_json = up.json()
            assert up_json["status"] == "uploaded"
            assert up_json["source"] == "custom"
            assert up_json["filename"] == test_filename
            assert uploaded_path.exists()
            assert sf.info(uploaded_path).samplerate == 16000

            recs = client.get("/api/recordings").json()["recordings"]
            assert any(r["source"] == "custom" and r["filename"] == test_filename for r in recs)
            assert any(r["source"] == "demo_wav" and r["filename"] == "calm_ptp_clean_8k.wav" for r in recs)

            stream_res = client.get(f"/api/recordings/custom/{test_filename}")
            assert stream_res.status_code == 200
            assert stream_res.headers["content-type"].startswith("audio/wav")

            # Play custom recording over WS -> real 1 Hz ticks + live agent_reply
            with client.websocket_connect("/ws/call") as ws:
                ws.send_json(
                    {
                        "type": "start_session",
                        "enable_tts": False,
                        "config": {"account_token": "TEST-REC-001", "consent_granted": True},
                    }
                )
                _ = ws.receive_json()

                ws.send_json(
                    {
                        "type": "play_recording",
                        "source": "custom",
                        "filename": test_filename,
                        "realtime": False,
                        "enable_tts": False,
                    }
                )
                ticks = []
                reply = None
                while reply is None:
                    msg = ws.receive_json()
                    if msg["type"] == "tick":
                        ticks.append(msg["tick"])
                    elif msg["type"] == "agent_reply":
                        reply = msg
                assert len(ticks) == 2
                assert "timings" in reply

            # Play distressed demo_wav recording -> latches R-DISTRESS mid-recording
            with client.websocket_connect("/ws/call") as ws:
                ws.send_json(
                    {
                        "type": "start_session",
                        "enable_tts": False,
                        "config": {"account_token": "TEST-REC-DIST", "consent_granted": True},
                    }
                )
                _ = ws.receive_json()

                ws.send_json(
                    {
                        "type": "play_recording",
                        "source": "demo_wav",
                        "filename": "distressed_ptp_amrnb_babble.wav",
                        "realtime": False,
                        "enable_tts": False,
                    }
                )
                saw_latch = False
                dist_ticks = []
                dist_reply = None
                while dist_reply is None:
                    msg = ws.receive_json()
                    if msg["type"] == "tick":
                        dist_ticks.append(msg["tick"])
                    elif msg["type"] == "safety_latch":
                        saw_latch = True
                    elif msg["type"] == "agent_reply":
                        dist_reply = msg
                assert saw_latch is True
                # Proves play_recording did NOT break early on latch and streamed all slices to the end
                assert len(dist_ticks) >= 10
                assert dist_reply["latched"] is True
                assert not _FORBIDDEN_DISTRESS_RE.search(dist_reply["reply"])

            client.post("/api/audit_reset")
    finally:
        if uploaded_path.exists():
            uploaded_path.unlink()


def test_post_latch_telemetry_and_no_fake_calm() -> None:
    """Verify post-latch ticks & subsequent clips emit real telemetry (never fake calm=1.0)."""
    from live_console.eqlizer_bridge import RECORDINGS_DIR

    with TestClient(app) as client:
        client.post("/api/audit_reset")
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": "TEST-POST-LATCH-TEL",
                        "consent_granted": True,
                        "agent_muted": True,
                    },
                }
            )
            _ = ws.receive_json()

            # 1. Play tracked distressed clip until R-DISTRESS latches, stream to end
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "demo_wav",
                    "filename": "distressed_ptp_amrnb_babble.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            dist_ticks = []
            while True:
                msg = ws.receive_json()
                assert msg["type"] != "error", f"Unexpected WS error: {msg}"
                if msg["type"] == "tick":
                    dist_ticks.append(msg["tick"])
                    if msg.get("slice_index", -1) == msg.get("total_slices", 0) - 1:
                        break
            assert any(t["latched"] for t in dist_ticks)
            post_latch_ticks = [t for t in dist_ticks if t["latched"]]
            assert len(post_latch_ticks) >= 1
            for t in post_latch_ticks:
                if not t["abstain"]:
                    assert t["probs"] is not None
                    assert t["probs"]["calm_cooperative"] < 0.99

            # 2. Play second clip immediately afterward WITHOUT Undo Latch
            has_angry_custom = (RECORDINGS_DIR / "en_RAV_22_02_angry.wav").exists()
            second_src = "custom" if has_angry_custom else "demo_wav"
            second_file = "en_RAV_22_02_angry.wav" if has_angry_custom else "calm_ptp_clean_8k.wav"
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": second_src,
                    "filename": second_file,
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            second_ticks = []
            while True:
                msg = ws.receive_json()
                assert msg["type"] != "error", f"Unexpected WS error: {msg}"
                if msg["type"] == "tick":
                    second_ticks.append(msg["tick"])
                    if msg.get("slice_index", -1) == msg.get("total_slices", 0) - 1:
                        break
            # SafetyGate remains strictly latched across the second clip
            assert all(t["latched"] for t in second_ticks)
            voiced_second = [t for t in second_ticks if not t["abstain"] and t["probs"] is not None]
            assert len(voiced_second) >= 1
            if has_angry_custom:
                assert any(t["dominant_emotion"] == "angry" or t["probs"]["angry"] >= 0.40 for t in voiced_second)
                assert all(t["probs"]["calm_cooperative"] < 0.99 for t in voiced_second)
            else:
                # Real telemetry runs post-latch: non-zero arousal/valence & real probability vector
                assert any(abs(t["arousal"]) > 1e-4 or abs(t["valence"]) > 1e-4 for t in voiced_second)
                assert any(t["probs"]["calm_cooperative"] < 0.9999 for t in voiced_second)

        client.post("/api/audit_reset")


def test_bilingual_hindi_detection_and_distress_guardrail() -> None:
    """Verify automatic HI/EN language detection and bilingual distress guardrail."""
    assert detect_transcript_language("मेरी नौकरी चली गई है, बहुत परेशान हूँ") == "hi"
    assert detect_transcript_language("ماتا اور پیتا کا", whisper_lang="urdu") == "hi"
    assert detect_transcript_language("mata orbitaka", whisper_lang="spanish") == "hi"
    assert detect_transcript_language("bhai paise nahi hain abhi, bahut pareshan hoon") == "hi"
    assert detect_transcript_language("Can I pay next Friday?", whisper_lang="hindi") == "hi"
    assert detect_transcript_language("I can pay my installment on Friday.", whisper_lang="english") == "en"

    # Hindi LLM leak of EMI/kist/bhugtan/inflections/rupee symbol must be blocked when latched
    for bad_hi in (
        "कृपया अपनी ईएमआई का भुगतान कल तक कर दें।",
        "आपकी किस्त बकाया है, कृपया तुरंत जमा करें।",
        "आपकी किस्तें और ₹5000 रुपये का कर्ज़ अभी बाकी है।",
    ):
        safe_hi, triggered = enforce_distress_guardrail(
            bad_hi,
            gate_state={"latched": True, "rule_id": "R-DISTRESS"},
            compliance_ctx={"restructuring_eligible": True, "dpd_bucket": 45},
            lang="hi",
        )
        assert triggered is True
        assert not _FORBIDDEN_DISTRESS_RE.search(safe_hi)
        assert any("\u0900" <= ch <= "\u097f" for ch in safe_hi)

    # Expanded English forbidden terms (money, bills, balance, ₹) also blocked
    for bad_en in (
        "You still owe money on your balance of ₹5000.",
        "Please clear your bills and arrears soon.",
    ):
        safe_en, triggered = enforce_distress_guardrail(
            bad_en,
            gate_state={"latched": True, "rule_id": "R-DISTRESS"},
            compliance_ctx={"restructuring_eligible": False, "dpd_bucket": 45},
            lang="en",
        )
        assert triggered is True
        assert not _FORBIDDEN_DISTRESS_RE.search(safe_en)


def test_consent_and_hours_restore_wrapper_provenance_and_zero_cloud_stt(monkeypatch) -> None:
    """Verify R-CONSENT/R-HOURS toggle restore cleanly, preserve post-latch provenance, and block cloud STT."""
    import asyncio
    from live_console import voice_agent as va

    stt_called = {"count": 0}

    def _fail_stt(*_args, **_kwargs):
        stt_called["count"] += 1
        raise AssertionError("Cloud STT must NEVER be called under R-CONSENT or R-HOURS!")

    monkeypatch.setenv("GROQ_API_KEY", "test-fake-key")
    monkeypatch.setattr(va, "_groq_stt_sync", _fail_stt)

    # R-CONSENT and R-HOURS must bypass cloud STT completely
    for blocked_state in (
        {"rule_id": "R-CONSENT", "consent_halted": True, "consent_granted": False},
        {"rule_id": "R-HOURS", "gate_action": "BLOCK_OUTSIDE_CALLING_WINDOW"},
    ):
        out = asyncio.run(
            va.generate_voice_turn(
                gate_state=blocked_state,
                compliance_ctx={"dpd_bucket": 60, "loan_type": "general_recovery"},
                wav_bytes=b"RIFF0000WAVE",
                enable_tts=False,
            )
        )
        assert out["provider"] == "policy_fallback"
        assert stt_called["count"] == 0

    with TestClient(app) as client:
        client.post("/api/audit_reset")
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": "TEST-TOGGLE-RESTORE",
                        "loan_type": "general_recovery",
                        "ist_hour": 11.0,
                        "consent_granted": True,
                        "agent_muted": True,
                    },
                }
            )
            _ = ws.receive_json()

            # Toggle consent OFF -> R-CONSENT, then back ON -> must restore R-NORMAL (never stuck!)
            ws.send_json({"type": "update_config", "config": {"consent_granted": False}})
            off_msg = ws.receive_json()
            assert off_msg["gate_state"]["rule_id"] == "R-CONSENT"
            assert off_msg["gate_state"]["consent_halted"] is True

            ws.send_json({"type": "update_config", "config": {"consent_granted": True}})
            on_msg = ws.receive_json()
            assert on_msg["gate_state"]["rule_id"] == "R-NORMAL"
            assert on_msg["gate_state"]["gate_action"] == "continue"
            assert on_msg["gate_state"]["consent_halted"] is False

            # Toggle IST hour outside window -> R-HOURS, then back inside -> restores R-NORMAL
            ws.send_json({"type": "update_config", "config": {"ist_hour": 22.0}})
            hrs_off = ws.receive_json()
            assert hrs_off["gate_state"]["rule_id"] == "R-HOURS"

            ws.send_json({"type": "update_config", "config": {"ist_hour": 11.0}})
            hrs_on = ws.receive_json()
            assert hrs_on["gate_state"]["rule_id"] == "R-NORMAL"
            assert hrs_on["gate_state"]["gate_action"] == "continue"

            # Latch distress, then withdraw consent -> wrapper preserves R-DISTRESS provenance!
            ws.send_json(
                {
                    "type": "stream_scenario_turn",
                    "wav_name": "distressed_ptp_amrnb_babble.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            while True:
                m = ws.receive_json()
                if m["type"] == "safety_latch":
                    break

            ws.send_json({"type": "update_config", "config": {"consent_granted": False}})
            post_consent = ws.receive_json()
            assert post_consent["gate_state"]["rule_id"] == "R-CONSENT"
            assert post_consent["gate_state"]["latched"] is True
            assert "R-DISTRESS" in post_consent["gate_state"]["reason_codes"]

            # Re-enable consent -> restores latched R-DISTRESS cleanly (never unlatches!)
            ws.send_json({"type": "update_config", "config": {"consent_granted": True}})
            post_restore = ws.receive_json()
            assert post_restore["gate_state"]["latched"] is True
            assert post_restore["gate_state"]["rule_id"] == "R-DISTRESS"
        client.post("/api/audit_reset")


def test_four_band_crm_confirm_supervisor_resolve_and_schema_v3_reset() -> None:
    """Verify 4-band DPD CRM staging, 1-click confirm lock upgrade, supervisor resolve, and full DB reset."""
    from live_console.eqlizer_bridge import _lock_duration_label

    assert "7d Cool-Off" in _lock_duration_label(True, 60)
    assert "24h Priority Callback" in _lock_duration_label(True, 85)
    assert "4h Same-Day" in _lock_duration_label(True, 89)
    assert "72h Post-NPA" in _lock_duration_label(True, 105)
    assert _lock_duration_label(False, 60) == "None"

    token = "TEST-CRM-BAND-89"
    with TestClient(app) as client:
        client.post("/api/audit_reset")
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": token,
                        "dpd_bucket": 89,
                        "restructuring_eligible": True,
                        "consent_granted": True,
                        "agent_muted": True,
                    },
                }
            )
            _ = ws.receive_json()
            ws.send_json(
                {
                    "type": "stream_scenario_turn",
                    "wav_name": "distressed_ptp_amrnb_babble.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            latch_tick = None
            while latch_tick is None:
                m = ws.receive_json()
                if m["type"] == "safety_latch":
                    latch_tick = m["tick"]

            assert latch_tick["crm_action"] == "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW"
            assert latch_tick["lock_mode"] == "SOFT_BOT_SUPPRESSION"
            assert "4h Same-Day" in latch_tick["lock_duration_label"]

            # 1-click Agent Confirm upgrades SQLite lock to CONFIRMED_SAME_DAY_REVIEW
            ws.send_json({"type": "confirm_crm", "agent_id": "AGENT-QA-1"})
            conf = ws.receive_json()
            assert conf["type"] == "crm_confirmed"
            assert conf["gate_state"]["crm_confirmed"] is True
            assert conf["gate_state"]["lock_mode"] == "CONFIRMED_SAME_DAY_REVIEW"
            assert "4h Same-Day" in conf["gate_state"]["lock_duration_label"]

        snap = client.get("/api/audit_log").json()
        assert any(
            l["borrower_token"] == token and l["lock_mode"] == "CONFIRMED_SAME_DAY_REVIEW" and l["is_active"]
            for l in snap["locked_accounts"]
        )
        assert len(snap["confirmed_crm_events"]) >= 1
        assert len(snap["active_legal_holds"]) >= 1

        # Supervisor resolves lock cleanly
        res = client.post(f"/api/locks/resolve?borrower_token={token}&supervisor_id=SUP-1")
        assert res.status_code == 200 and res.json()["resolved"] is True
        snap_after = client.get("/api/audit_log").json()
        assert all(not l["is_active"] for l in snap_after["locked_accounts"] if l["borrower_token"] == token)

        # Reset clears ALL Schema v3 tables including call_legal_holds
        reset_res = client.post("/api/audit_reset").json()
        assert reset_res["deleted_legal_holds"] >= 1
        snap_clean = client.get("/api/audit_log").json()
        assert snap_clean["locked_accounts"] == []
        assert snap_clean["active_legal_holds"] == []
        assert snap_clean["confirmed_crm_events"] == []


def test_non_distress_latches_and_d17_circumplex_responses() -> None:
    """Verify non-distress handoffs don't claim hardship/account lock and #D-17 rules respond cleanly."""
    from live_console.eqlizer_bridge import _build_agent_directive
    from live_console.voice_agent import _deterministic_reply

    # R-PERSISTENT-UNCERTAINTY -> clearer-line callback, NOT hardship
    for lang in ("en", "hi"):
        r_unc = _deterministic_reply(
            "",
            {"latched": True, "rule_id": "R-PERSISTENT-UNCERTAINTY", "reason_codes": ["R-PERSISTENT-UNCERTAINTY"]},
            {"dpd_bucket": 45, "restructuring_eligible": True},
            [],
            lang=lang,
        )
        assert not _FORBIDDEN_DISTRESS_RE.search(r_unc)
        assert "hardship" not in r_unc.lower()
        assert "clearer line" in r_unc.lower() or "साफ़ लाइन" in r_unc

        r_deesc = _deterministic_reply(
            "",
            {"latched": True, "rule_id": "R-DEESCALATION-FAILED", "reason_codes": ["R-DEESCALATION-FAILED"]},
            {"dpd_bucket": 45, "restructuring_eligible": True},
            [],
            lang=lang,
        )
        assert not _FORBIDDEN_DISTRESS_RE.search(r_deesc)
        assert "supervisor" in r_deesc.lower() or "पर्यवेक्षक" in r_deesc

    assert "NO ACCOUNT LOCK" in _build_agent_directive(
        "hand off to a human agent", "R-PERSISTENT-UNCERTAINTY", True, True, 45, ("R-PERSISTENT-UNCERTAINTY",)
    )
    assert "SUPERVISOR WARM TRANSFER" in _build_agent_directive(
        "hand off to a human agent", "R-DEESCALATION-FAILED", True, True, 45, ("R-DEESCALATION-FAILED",)
    )
    assert "R-HARDSHIP" in _build_agent_directive(
        "offer a restructuring option", "R-HARDSHIP", False, True, 60, ("R-HARDSHIP",)
    )
    assert "credit-review" in _build_agent_directive(
        "offer a restructuring option", "R-HARDSHIP", False, True, 105, ("R-HARDSHIP",)
    )


def test_realtime_playback_nonblocking_consent_and_barge_in() -> None:
    """Verify realtime=True play_recording does NOT block mid-clip DPDP consent or barge_in."""
    import time as _time

    with TestClient(app) as client:
        client.post("/api/audit_reset")
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {"account_token": "TEST-NONBLOCK", "consent_granted": True, "agent_muted": True},
                }
            )
            _ = ws.receive_json()

            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "demo_wav",
                    "filename": "distressed_ptp_amrnb_babble.wav",
                    "realtime": True,
                    "wait_for_audio": False,
                    "enable_tts": False,
                }
            )
            rec_started = ws.receive_json()
            assert rec_started["type"] == "recording_started"

            # Mid-clip consent withdrawal must be acknowledged immediately (< 1.5s, NOT after 13s clip!)
            t0 = _time.monotonic()
            ws.send_json({"type": "update_config", "config": {"consent_granted": False}})
            got_cfg = False
            while not got_cfg:
                m = ws.receive_json()
                if m["type"] == "config_updated":
                    assert m["gate_state"]["consent_halted"] is True
                    got_cfg = True
            assert (_time.monotonic() - t0) < 2.0

            # Barge-in cancels playback cleanly and returns ack promptly
            ws.send_json({"type": "barge_in"})
            while True:
                m = ws.receive_json()
                if m["type"] == "barge_in_ack":
                    break
        client.post("/api/audit_reset")


def test_input_validation_malformed_json_filename_sanitization_and_vad_cap() -> None:
    """Verify WS survives malformed JSON, filenames are sanitized, and VAD caps utterance length."""
    import io
    import soundfile as sf
    from live_console.eqlizer_bridge import RECORDINGS_DIR, RealtimeVADSegmenter

    # 1. VAD max_utterance_ms cap prevents unbounded RAM growth on continuous noise
    vad = RealtimeVADSegmenter(sample_rate=16_000, silence_ms=750, max_utterance_ms=2000)
    t = np.arange(16_000 * 3, dtype=np.float32) / 16_000.0
    continuous_speech = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    utts = vad.push(continuous_speech)
    assert len(utts) >= 1
    assert len(utts[0]) == 16_000 * 2

    # 2. Malformed JSON on WS returns error without closing connection
    with TestClient(app) as client:
        with client.websocket_connect("/ws/call") as ws:
            ws.send_text("{not-valid-json")
            err = ws.receive_json()
            assert err["type"] == "error"
            # Connection is still alive
            ws.send_json({"type": "barge_in"})
            assert ws.receive_json()["type"] == "barge_in_ack"

        # 3. Filename sanitization strips delimiter/HTML chars on upload
        buf = io.BytesIO()
        sf.write(buf, np.zeros(8000, dtype=np.float32), 8000, format="WAV", subtype="PCM_16")
        bad_name = 'clip|bad<1>.wav'
        res = client.post("/api/recordings/upload", files={"file": (bad_name, buf.getvalue(), "audio/wav")})
        assert res.status_code == 200
        saved_name = res.json()["filename"]
        assert "|" not in saved_name and "<" not in saved_name and ">" not in saved_name
        saved_path = RECORDINGS_DIR / saved_name
        if saved_path.exists():
            saved_path.unlink()


def test_language_mode_lock_and_persistence(monkeypatch) -> None:
    """Verify explicit HI/EN language_mode locks greeting, subsequent turns, and STT forced_lang."""
    from live_console import voice_agent as va

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(va, "detect_active_llm_provider", lambda: "policy_fallback")

    with TestClient(app) as client:
        client.post("/api/audit_reset")
        with client.websocket_connect("/ws/call") as ws:
            # 1. Start session with explicit Hindi lock -> greeting must be Devanagari HI
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": "TEST-LANG-LOCK",
                        "language_mode": "hi",
                        "consent_granted": True,
                    },
                }
            )
            started = ws.receive_json()
            assert started["agent_reply"]["lang_code"] == "hi"
            assert started["agent_reply"]["lang"] == "hi-IN"
            assert any("\u0900" <= ch <= "\u097f" for ch in started["agent_reply"]["reply"])

            # 2. Send an English transcript hint while still locked to Hindi -> agent replies in Hindi
            ws.send_json({"type": "force_turn_end", "transcript": "Hello, yes speaking", "enable_tts": False})
            rep_hi = ws.receive_json()
            assert rep_hi["type"] == "agent_reply"
            assert rep_hi["lang_code"] == "hi"
            assert any("\u0900" <= ch <= "\u097f" for ch in rep_hi["reply"])

            # 3. Switch language_mode mid-call to English -> subsequent turns converse strictly in English
            ws.send_json({"type": "update_config", "config": {"language_mode": "en"}})
            upd = ws.receive_json()
            assert upd["gate_state"]["language_mode"] == "en"

            ws.send_json({"type": "force_turn_end", "transcript": "कृपया भुगतान लिंक भेज दीजिए", "enable_tts": False})
            rep_en = ws.receive_json()
            assert rep_en["type"] == "agent_reply"
            assert rep_en["lang_code"] == "en"
            assert rep_en["lang"] == "en-IN"
            assert not any("\u0900" <= ch <= "\u097f" for ch in rep_en["reply"])
        client.post("/api/audit_reset")


def test_streamlit_clips_catalog_and_custom_g711_babble_noise() -> None:
    """Verify Streamlit clips load into /api/recordings, G.711+babble WAV preview works, and live noise streams."""
    from live_console.eqlizer_bridge import _resolve_data_roots

    with TestClient(app) as client:
        client.post("/api/audit_reset")
        recs = client.get("/api/recordings").json()["recordings"]
        assert any(r["source"] == "demo_wav" for r in recs)

        has_local_audio = any((r / "local_audio" / "meta.csv").exists() for r in _resolve_data_roots())
        if has_local_audio:
            indian = [r for r in recs if r["source"] == "indian_local"]
            assert len(indian) >= 100
            sample = indian[0]
            # Verify degraded G.711 + Babble + 3x audio endpoint serves valid WAV
            wav_res = client.get(
                f"/api/recordings/{sample['source']}/{sample['filename']}",
                params={"g711": "true", "babble": "true", "babble_snr_db": "10", "repeat_short": "true"},
            )
            assert wav_res.status_code == 200
            assert wav_res.headers["content-type"].startswith("audio/wav")
            assert wav_res.content[:4] == b"RIFF"

        # Verify play_recording with G.711 + Babble + repeat_short=True + live binary noise streaming
        with client.websocket_connect("/ws/call") as ws:
            ws.send_json(
                {
                    "type": "start_session",
                    "enable_tts": False,
                    "config": {
                        "account_token": "TEST-NOISE-CH",
                        "consent_granted": True,
                        "agent_muted": True,
                        "noise_g711": True,
                        "noise_babble": True,
                        "babble_snr_db": 10.0,
                    },
                }
            )
            _ = ws.receive_json()

            # Stream live 16 kHz audio through G.711 + Babble channel
            for chunk in _make_16k_int16_speech_then_silence(1.1, 0.2):
                ws.send_bytes(chunk)
            tmsg = ws.receive_json()
            assert tmsg["type"] == "tick"
            assert tmsg["tick"]["noise_g711"] is True
            assert tmsg["tick"]["noise_babble"] is True
            assert tmsg["tick"]["babble_snr_db"] == 10.0

            # Stream demo WAV with G.711 + Babble + repeat_short=True
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "demo_wav",
                    "filename": "calm_ptp_clean_8k.wav",
                    "realtime": False,
                    "enable_tts": False,
                    "g711": True,
                    "babble": True,
                    "babble_snr_db": 8.0,
                    "repeat_short": True,
                }
            )
            started = ws.receive_json()
            assert started["type"] == "recording_started"
            assert started["g711"] is True and started["babble"] is True
            while True:
                m = ws.receive_json()
                if m["type"] == "recording_ended":
                    break
        client.post("/api/audit_reset")


def test_crm_policy_driven_responses_and_llm_prompt_context() -> None:
    """Verify multi-turn intent/CRM-band fallback replies and LLM CRM system prompt injection."""
    from live_console.voice_agent import _build_emotion_system_prompt, _deterministic_reply

    # 1. Check all 4 DPD bands produce distinct policy-accurate latched responses with ZERO forbidden tokens
    seen_band_replies = set()
    for dpd, expected_phrase in (
        (45, "7-day"),
        (85, "24-hour"),
        (89, "4-hour"),
        (105, "72-hour"),
    ):
        gs = {"latched": True, "rule_id": "R-DISTRESS", "reason_codes": ["R-DISTRESS"]}
        ctx = {"dpd_bucket": dpd, "restructuring_eligible": True, "loan_type": "general_recovery"}
        rep_en = _deterministic_reply("My father is in hospital ICU", gs, ctx, [], lang="en")
        rep_hi = _deterministic_reply("पापा अस्पताल में भर्ती हैं", gs, ctx, [], lang="hi")
        assert expected_phrase in rep_en
        assert not _FORBIDDEN_DISTRESS_RE.search(rep_en), f"Forbidden EN leak at DPD={dpd}: {rep_en}"
        assert not _FORBIDDEN_DISTRESS_RE.search(rep_hi), f"Forbidden HI leak at DPD={dpd}: {rep_hi}"
        assert any("\u0900" <= ch <= "\u097f" for ch in rep_hi)
        seen_band_replies.add(rep_en)
    assert len(seen_band_replies) == 4

    # 2. Check non-repeating multi-turn rotation & borrower intent awareness in R-NORMAL / R-HARDSHIP / R-ELEVATED
    hist: list[dict[str, str]] = []
    r1 = _deterministic_reply("Yes speaking", {"rule_id": "R-NORMAL"}, {"dpd_bucket": 45}, hist, lang="en")
    hist.append({"role": "assistant", "content": r1})
    r2 = _deterministic_reply("Please send the payment link on SMS", {"rule_id": "R-NORMAL"}, {"dpd_bucket": 45}, hist, lang="en")
    hist.append({"role": "assistant", "content": r2})
    r3 = _deterministic_reply("I will pay on Friday evening", {"rule_id": "R-NORMAL"}, {"dpd_bucket": 45}, hist, lang="en")
    assert r1 != r2 and r2 != r3
    assert "link" in r2.lower() and "promise-to-pay" in r3.lower()

    # R-HARDSHIP respects DPD > 90 eligibility gate (never promises auto-restructuring past DPD 90)
    h_elig = _deterministic_reply("", {"rule_id": "R-HARDSHIP", "top_class": "resigned"}, {"dpd_bucket": 60, "restructuring_eligible": True}, [], lang="en")
    h_post = _deterministic_reply("", {"rule_id": "R-HARDSHIP", "top_class": "resigned"}, {"dpd_bucket": 105, "restructuring_eligible": True}, [], lang="en")
    assert "restructuring" in h_elig.lower()
    assert "credit-review" in h_post.lower()

    # 3. Active LLM system prompt contains exact CRM stage, queue tier, loan window, and eligibility rule
    prompt = _build_emotion_system_prompt(
        {
            "rule_id": "R-DISTRESS",
            "latched": True,
            "reason_codes": ["R-DISTRESS"],
            "queue_tier": "TIER1_URGENT_DISTRESS",
            "crm_spec": {"code": "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW", "queue_tier": "TIER1_URGENT_DISTRESS", "callback_sla_hours": 4.0},
        },
        {"dpd_bucket": 89, "restructuring_eligible": True, "loan_type": "microfinance_loan"},
        lang="hi",
    )
    assert "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW" in prompt
    assert "TIER1_URGENT_DISTRESS" in prompt
    assert "microfinance_loan" in prompt
    assert "4-hour" in prompt




