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

            # 1. Play distressed clip until R-DISTRESS latches, stream to end
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "custom",
                    "filename": "en_RAV_24_04_distressed.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            dist_ticks = []
            while True:
                msg = ws.receive_json()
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

            # 2. Play angry clip immediately afterward WITHOUT Undo Latch
            ws.send_json(
                {
                    "type": "play_recording",
                    "source": "custom",
                    "filename": "en_RAV_22_02_angry.wav",
                    "realtime": False,
                    "enable_tts": False,
                }
            )
            angry_ticks = []
            while True:
                msg = ws.receive_json()
                if msg["type"] == "tick":
                    angry_ticks.append(msg["tick"])
                    if msg.get("slice_index", -1) == msg.get("total_slices", 0) - 1:
                        break
            # SafetyGate remains strictly latched across the second clip
            assert all(t["latched"] for t in angry_ticks)
            voiced_angry = [t for t in angry_ticks if not t["abstain"] and t["probs"] is not None]
            assert len(voiced_angry) >= 1
            # Real telemetry detects angry (not fake calm_cooperative=1.0)
            assert any(t["dominant_emotion"] == "angry" or t["probs"]["angry"] >= 0.40 for t in voiced_angry)
            assert all(t["probs"]["calm_cooperative"] < 0.99 for t in voiced_angry)

        client.post("/api/audit_reset")


def test_bilingual_hindi_detection_and_distress_guardrail() -> None:
    """Verify automatic HI/EN language detection and bilingual distress guardrail."""
    assert detect_transcript_language("मेरी नौकरी चली गई है, बहुत परेशान हूँ") == "hi"
    assert detect_transcript_language("ماتا اور پیتا کا", whisper_lang="urdu") == "hi"
    assert detect_transcript_language("mata orbitaka", whisper_lang="spanish") == "hi"
    assert detect_transcript_language("bhai paise nahi hain abhi, bahut pareshan hoon") == "hi"
    assert detect_transcript_language("Can I pay next Friday?", whisper_lang="hindi") == "hi"
    assert detect_transcript_language("I can pay my installment on Friday.", whisper_lang="english") == "en"

    # Hindi LLM leak of EMI/kist/bhugtan must be blocked when R-DISTRESS is latched
    for bad_hi in (
        "कृपया अपनी ईएमआई का भुगतान कल तक कर दें।",
        "आपकी किस्त बकाया है, कृपया तुरंत जमा करें।",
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


