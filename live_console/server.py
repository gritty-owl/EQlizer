"""FastAPI + Dual-Track WebSocket Server for EQlizer Live Voice-to-Voice Console."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from live_console.eqlizer_bridge import (
    DEMO_WAVS_DIR,
    EQlizerRuntime,
    LiveCallSession,
    RECORDINGS_DIR,
    SR_16K,
    downsample_16k_to_8k,
    list_all_recordings,
    load_wav_8k_slices,
    load_wav_as_16k_float32,
    pcm16k_float_to_wav_bytes,
    resolve_recording_path,
    save_uploaded_wav_16k,
)
from live_console.voice_agent import (
    TTS_DEFAULT_VOICE,
    detect_active_llm_provider,
    detect_active_tts_engine,
    generate_voice_turn,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
runtime: EQlizerRuntime | None = None


def get_runtime() -> EQlizerRuntime:
    global runtime
    if runtime is None:
        runtime = EQlizerRuntime()
        runtime.warmup(n_windows=2)
    return runtime


@asynccontextmanager
async def lifespan(_app: FastAPI):
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    rt = get_runtime()
    rt.warmup(n_windows=2)
    yield


app = FastAPI(
    title="EQlizer Live Voice-to-Voice Console",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _available_wavs() -> list[str]:
    if not DEMO_WAVS_DIR.exists():
        return []
    return sorted(p.name for p in DEMO_WAVS_DIR.glob("*.wav"))


@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    rt = get_runtime()
    return {
        "status": "ok",
        "model_name": rt.model_name,
        "model_version": rt.model_version,
        "dsp_schema": rt.dsp_schema,
        "warmed_up": rt.warmed_up,
        "warmup_latencies_ms": rt.warmup_latencies_ms,
        "operating_point": {
            "tau_distress": rt.gate_cfg.tau_distress,
            "tau_hi": rt.gate_cfg.tau_hi,
            "k_hits": rt.gate_cfg.k_hits,
            "n_window": rt.gate_cfg.n_window,
            "quad_min_p_distress": rt.gate_cfg.quad_min_p_distress,
            "cusum_threshold": rt.gate_cfg.cusum_threshold,
            "silence_decay_windows": rt.gate_cfg.silence_decay_windows,
        },
        "active_llm_provider": detect_active_llm_provider(),
        "tts_engine": detect_active_tts_engine(),
        "tts_voice": TTS_DEFAULT_VOICE,
        "available_wavs": _available_wavs(),
    }


@app.get("/api/wav/{filename}")
async def api_wav(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid WAV filename")
    wav_path = DEMO_WAVS_DIR / safe_name
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"WAV not found: {safe_name}")
    return FileResponse(wav_path, media_type="audio/wav", filename=safe_name)


@app.get("/api/recordings")
async def api_recordings() -> dict[str, Any]:
    return {"recordings": list_all_recordings()}


@app.post("/api/recordings/upload")
async def api_recordings_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    raw_name = Path(file.filename or "recording.wav").name
    if not raw_name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    dest_path = RECORDINGS_DIR / raw_name
    try:
        meta = await asyncio.to_thread(save_uploaded_wav_16k, raw_bytes, dest_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid WAV file: {exc}") from exc
    return {"status": "uploaded", **meta}


@app.get("/api/recordings/{source}/{filename}")
async def api_recording_stream(source: str, filename: str) -> FileResponse:
    wav_path = resolve_recording_path(source, filename)
    if wav_path is None:
        raise HTTPException(status_code=404, detail=f"Recording not found: {source}/{filename}")
    return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)


@app.get("/api/audit_log")
async def api_audit_log(limit: int = 25) -> dict[str, Any]:
    rt = get_runtime()
    return rt.get_audit_snapshot(limit=max(1, min(limit, 200)))


@app.post("/api/audit_reset")
async def api_audit_reset() -> dict[str, Any]:
    rt = get_runtime()
    counts = rt.reset_demo_audit()
    return {"status": "reset", **counts}


@app.websocket("/ws/call")
async def ws_call(websocket: WebSocket) -> None:
    await websocket.accept()
    rt = get_runtime()
    session: LiveCallSession | None = None
    history: list[dict[str, str]] = []
    session_lang: str = "en"
    send_lock = asyncio.Lock()
    in_flight_task: asyncio.Task[None] | None = None
    enable_tts_default = True

    def _compliance_ctx(sess: LiveCallSession) -> dict[str, Any]:
        return {
            "account_token": sess.account_token,
            "loan_type": sess.loan_type,
            "ist_hour": sess.ist_hour,
            "dpd_bucket": sess.dpd_bucket,
            "restructuring_eligible": sess.restructuring_eligible,
            "consent_granted": sess.consent_granted,
        }

    async def _send_json_safe(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    def _cancel_in_flight() -> None:
        nonlocal in_flight_task
        if in_flight_task is not None and not in_flight_task.done():
            in_flight_task.cancel()
        in_flight_task = None

    async def _run_voice_turn(
        sess: LiveCallSession,
        wav_bytes: bytes | None,
        transcript_hint: str,
        enable_tts: bool,
        interrupted_by_latch: bool = False,
    ) -> None:
        nonlocal session_lang
        if sess.agent_muted:
            return
        try:
            state = sess.get_state()
            turn = await generate_voice_turn(
                gate_state=state,
                compliance_ctx=_compliance_ctx(sess),
                history=list(history),
                wav_bytes=wav_bytes,
                transcript_hint=transcript_hint,
                enable_tts=enable_tts,
                preferred_lang=session_lang,
            )
            session_lang = str(turn.get("lang_code", session_lang))
            if turn["transcript"]:
                history.append({"role": "user", "content": turn["transcript"]})
            history.append({"role": "assistant", "content": turn["reply"]})
            await _send_json_safe(
                {
                    "type": "agent_reply",
                    "interrupted_by_latch": interrupted_by_latch,
                    **turn,
                }
            )
        except asyncio.CancelledError:
            return

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            # Binary frame: continuous 16 kHz mono int16 PCM from browser mic
            raw_bytes = packet.get("bytes")
            if raw_bytes is not None:
                if session is None:
                    session = rt.create_session({})
                    history = []
                was_latched = bool(session.get_state().get("latched", False))
                ticks, utterances = await asyncio.to_thread(session.ingest_16k_pcm, raw_bytes)

                newly_latched_tick: dict[str, Any] | None = None
                for tick in ticks:
                    await _send_json_safe({"type": "tick", "tick": tick})
                    if tick["latched"] and not was_latched and newly_latched_tick is None:
                        newly_latched_tick = tick
                        was_latched = True

                if newly_latched_tick is not None:
                    _cancel_in_flight()
                    await _send_json_safe({"type": "safety_latch", "tick": newly_latched_tick})
                    if not session.agent_muted:
                        in_flight_task = asyncio.create_task(
                            _run_voice_turn(
                                session,
                                wav_bytes=None,
                                transcript_hint="",
                                enable_tts=enable_tts_default,
                                interrupted_by_latch=True,
                            )
                        )

                for utt_16k in utterances:
                    if newly_latched_tick is not None or session.agent_muted:
                        continue
                    wav_bytes = await asyncio.to_thread(pcm16k_float_to_wav_bytes, utt_16k)
                    _cancel_in_flight()
                    in_flight_task = asyncio.create_task(
                        _run_voice_turn(
                            session,
                            wav_bytes=wav_bytes,
                            transcript_hint="",
                            enable_tts=enable_tts_default,
                        )
                    )
                continue

            text_data = packet.get("text")
            if text_data is None:
                continue
            msg = json.loads(text_data)
            mtype = str(msg.get("type", ""))

            if mtype == "start_session":
                _cancel_in_flight()
                cfg = msg.get("config") or {}
                enable_tts_default = bool(msg.get("enable_tts", True))
                session = rt.create_session(cfg)
                history = []
                session_lang = "en"
                state = session.get_state()
                turn = None
                if not session.agent_muted:
                    turn = await generate_voice_turn(
                        gate_state=state,
                        compliance_ctx=_compliance_ctx(session),
                        history=history,
                        wav_bytes=None,
                        transcript_hint="",
                        enable_tts=enable_tts_default,
                    )
                    history.append({"role": "assistant", "content": turn["reply"]})
                await _send_json_safe(
                    {
                        "type": "session_started",
                        "call_id": session.call_id,
                        "gate_state": state,
                        "agent_reply": turn,
                    }
                )

            elif mtype == "update_config":
                if session is None:
                    await _send_json_safe({"type": "error", "detail": "Session not started"})
                    continue
                cfg = msg.get("config") or {}
                state = session.update_config(cfg)
                if state.get("consent_halted") or state.get("rule_id") == "R-HOURS" or session.agent_muted:
                    _cancel_in_flight()
                await _send_json_safe({"type": "config_updated", "gate_state": state})

            elif mtype == "agent_speaking":
                if session is not None:
                    active = bool(msg.get("active", False))
                    session.set_agent_speaking(active)
                    await _send_json_safe({"type": "agent_speaking_ack", "active": active})

            elif mtype == "barge_in":
                _cancel_in_flight()
                if session is not None:
                    session.set_agent_speaking(False)
                    session.reset_vad()
                await _send_json_safe({"type": "barge_in_ack"})

            elif mtype == "reset_latch":
                _cancel_in_flight()
                rt.reset_demo_audit()
                cfg = _compliance_ctx(session) if session is not None else (msg.get("config") or {})
                if session is not None:
                    cfg["silence_ms"] = session.silence_ms
                session = rt.create_session(cfg)
                history = []
                session_lang = "en"
                state = session.get_state()
                await _send_json_safe(
                    {
                        "type": "latch_reset",
                        "call_id": session.call_id,
                        "gate_state": state,
                    }
                )

            elif mtype == "force_turn_end":
                if session is None:
                    await _send_json_safe({"type": "error", "detail": "Session not started"})
                    continue
                if session.agent_muted:
                    session.force_flush_utterance()
                    continue
                transcript_hint = str(msg.get("transcript", ""))
                enable_tts = bool(msg.get("enable_tts", enable_tts_default))
                utt = session.force_flush_utterance()
                wav_bytes = await asyncio.to_thread(pcm16k_float_to_wav_bytes, utt) if utt is not None else None
                _cancel_in_flight()
                in_flight_task = asyncio.create_task(
                    _run_voice_turn(
                        session,
                        wav_bytes=wav_bytes,
                        transcript_hint=transcript_hint,
                        enable_tts=enable_tts,
                    )
                )

            elif mtype == "play_recording":
                if session is None:
                    session = rt.create_session(msg.get("config") or {})
                    history = []
                source = str(msg.get("source", "demo_wav"))
                filename = str(msg.get("filename", ""))
                wav_path = resolve_recording_path(source, filename)
                if wav_path is None:
                    await _send_json_safe({"type": "error", "detail": f"Recording not found: {source}/{filename}"})
                    continue

                realtime = bool(msg.get("realtime", True))
                wait_for_audio = bool(msg.get("wait_for_audio", False)) and realtime
                enable_tts = bool(msg.get("enable_tts", enable_tts_default))
                transcript_hint = str(msg.get("transcript_hint", ""))
                session.reset_acoustic_baseline()
                pcm_16k = await asyncio.to_thread(load_wav_as_16k_float32, wav_path)

                step_16k = SR_16K  # 1.0s slices @ 16 kHz
                slices_16k: list[np.ndarray] = []
                for start in range(0, len(pcm_16k), step_16k):
                    sl = pcm_16k[start : start + step_16k]
                    if len(sl) < step_16k:
                        if len(sl) < SR_16K // 4 and slices_16k:
                            break
                        padded = np.zeros(step_16k, dtype=np.float32)
                        padded[: len(sl)] = sl
                        sl = padded
                    slices_16k.append(sl)

                was_latched = bool(session.get_state().get("latched", False))
                latch_triggered_now = False
                played_16k: list[np.ndarray] = []
                duration_sec = round(len(pcm_16k) / float(SR_16K), 2)

                await _send_json_safe(
                    {
                        "type": "recording_started",
                        "source": source,
                        "filename": wav_path.name,
                        "duration_sec": duration_sec,
                    }
                )
                if wait_for_audio:
                    wait_deadline = time.monotonic() + 2.0
                    while time.monotonic() < wait_deadline:
                        rem_wait = max(0.05, wait_deadline - time.monotonic())
                        try:
                            ack_pkt = await asyncio.wait_for(websocket.receive(), timeout=rem_wait)
                        except asyncio.TimeoutError:
                            break
                        if ack_pkt.get("type") == "websocket.disconnect":
                            return
                        ack_txt = ack_pkt.get("text")
                        if ack_txt:
                            try:
                                ack_msg = json.loads(ack_txt)
                            except Exception:
                                continue
                            if ack_msg.get("type") == "recording_playing":
                                break
                            if ack_msg.get("type") == "update_config" and session is not None:
                                session.update_config(ack_msg.get("config") or {})
                t0 = time.monotonic()

                for idx, sl_16k in enumerate(slices_16k):
                    if idx == len(slices_16k) - 1 and idx > 0 and float(np.sqrt(np.mean(sl_16k * sl_16k))) < 1e-4:
                        break
                    played_16k.append(sl_16k)
                    chunk_8k = downsample_16k_to_8k(sl_16k)
                    tick = await asyncio.to_thread(session.step_chunk, chunk_8k)
                    await _send_json_safe(
                        {
                            "type": "tick",
                            "tick": tick,
                            "slice_index": idx,
                            "total_slices": len(slices_16k),
                            "source": source,
                            "filename": wav_path.name,
                        }
                    )
                    if tick["latched"] and not was_latched:
                        latch_triggered_now = True
                        was_latched = True
                        _cancel_in_flight()
                        await _send_json_safe({"type": "safety_latch", "tick": tick})
                    if realtime:
                        target = t0 + (idx + 1) * 1.0
                        rem = target - time.monotonic()
                        if rem > 0.0:
                            await asyncio.sleep(rem)

                if not session.agent_muted:
                    utt_audio = np.concatenate(played_16k) if played_16k else pcm_16k
                    wav_bytes = await asyncio.to_thread(pcm16k_float_to_wav_bytes, utt_audio)
                    await _run_voice_turn(
                        session,
                        wav_bytes=wav_bytes,
                        transcript_hint=transcript_hint,
                        enable_tts=enable_tts,
                        interrupted_by_latch=latch_triggered_now,
                    )

            elif mtype == "stream_scenario_turn":
                # Secondary backup mode for demo/wavs/*.wav
                if session is None:
                    session = rt.create_session(msg.get("config") or {})
                    history = []
                wav_name = Path(str(msg.get("wav_name", ""))).name
                wav_path = DEMO_WAVS_DIR / wav_name
                if not wav_path.exists():
                    await _send_json_safe({"type": "error", "detail": f"WAV not found: {wav_name}"})
                    continue

                realtime = bool(msg.get("realtime", True))
                wait_for_audio = bool(msg.get("wait_for_audio", False)) and realtime
                enable_tts = bool(msg.get("enable_tts", enable_tts_default))
                transcript_hint = str(msg.get("transcript_hint", ""))
                slices = load_wav_8k_slices(wav_path, slice_sec=1.0)
                was_latched = bool(session.get_state().get("latched", False))
                latch_triggered_now = False

                for idx, chunk in enumerate(slices):
                    tick = await asyncio.to_thread(session.step_chunk, chunk)
                    await _send_json_safe(
                        {"type": "tick", "tick": tick, "slice_index": idx, "total_slices": len(slices)}
                    )
                    if tick["latched"] and not was_latched:
                        latch_triggered_now = True
                        await _send_json_safe({"type": "safety_latch", "tick": tick})
                        break
                    if realtime and idx < len(slices) - 1:
                        await asyncio.sleep(1.0)

                await _run_voice_turn(
                    session,
                    wav_bytes=None,
                    transcript_hint=transcript_hint,
                    enable_tts=enable_tts,
                    interrupted_by_latch=latch_triggered_now,
                )

            else:
                await _send_json_safe({"type": "error", "detail": f"Unknown message type: {mtype}"})

    except WebSocketDisconnect:
        _cancel_in_flight()
        return
    finally:
        _cancel_in_flight()
        if session is not None:
            session.close()
