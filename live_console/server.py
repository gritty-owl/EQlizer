"""FastAPI + Dual-Track WebSocket Server for EQlizer Live Voice-to-Voice Console."""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from live_console.eqlizer_bridge import (
    DEMO_WAVS_DIR,
    EQlizerRuntime,
    LiveCallSession,
    RECORDINGS_DIR,
    SR_16K,
    SR_8K,
    apply_channel_noise_to_16k_and_8k,
    extend_short_clip_pcm,
    get_recording_metadata,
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
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload safety cap
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
runtime: EQlizerRuntime | None = None


def _sanitize_wav_filename(raw_filename: str | None) -> str:
    base = Path(raw_filename or "recording.wav").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "recording.wav"
    if not cleaned.lower().endswith(".wav"):
        cleaned = f"{cleaned}.wav"
    return cleaned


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
    orig_name = Path(file.filename or "recording.wav").name
    if not orig_name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")
    raw_name = _sanitize_wav_filename(orig_name)
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Uploaded WAV exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    dest_path = RECORDINGS_DIR / raw_name
    try:
        meta = await asyncio.to_thread(save_uploaded_wav_16k, raw_bytes, dest_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid WAV file: {exc}") from exc
    return {"status": "uploaded", **meta}


@app.get("/api/recordings/{source}/{filename}")
async def api_recording_stream(
    source: str,
    filename: str,
    g711: bool = False,
    babble: bool = False,
    babble_snr_db: float = 10.0,
    repeat_short: bool = False,
) -> Response:
    wav_path = resolve_recording_path(source, filename)
    if wav_path is None:
        raise HTTPException(status_code=404, detail=f"Recording not found: {source}/{filename}")
    if not g711 and not babble and not repeat_short:
        return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)

    def _build_processed_wav() -> bytes:
        pcm_16k = load_wav_as_16k_float32(wav_path)
        deg_16k, _ = apply_channel_noise_to_16k_and_8k(
            pcm_16k,
            g711=g711,
            babble=babble,
            babble_snr_db=babble_snr_db,
        )
        if repeat_short:
            deg_16k = extend_short_clip_pcm(deg_16k, SR_16K, repeat_count=3)
        return pcm16k_float_to_wav_bytes(deg_16k)

    wav_bytes = await asyncio.to_thread(_build_processed_wav)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/api/audit_log")
async def api_audit_log(limit: int = 25) -> dict[str, Any]:
    rt = get_runtime()
    return rt.get_audit_snapshot(limit=max(1, min(limit, 200)))


@app.post("/api/audit_reset")
async def api_audit_reset() -> dict[str, Any]:
    rt = get_runtime()
    counts = rt.reset_demo_audit()
    return {"status": "reset", **counts}


@app.post("/api/locks/resolve")
async def api_resolve_lock(borrower_token: str, supervisor_id: str = "SUP-CONSOLE") -> dict[str, Any]:
    rt = get_runtime()
    try:
        resolved = rt.supervisor_resolve_lock(borrower_token, supervisor_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "resolved" if resolved else "not_found", "borrower_token": borrower_token, "resolved": resolved}


@app.websocket("/ws/call")
async def ws_call(websocket: WebSocket) -> None:
    await websocket.accept()
    rt = get_runtime()
    session: LiveCallSession | None = None
    history: list[dict[str, str]] = []
    session_lang: str = "en"
    send_lock = asyncio.Lock()
    in_flight_task: asyncio.Task[None] | None = None
    in_flight_is_latch = False
    playback_task: asyncio.Task[None] | None = None
    recording_playing_event: asyncio.Event | None = None
    enable_tts_default = True

    def _compliance_ctx(sess: LiveCallSession) -> dict[str, Any]:
        return {
            "account_token": sess.account_token,
            "loan_type": sess.loan_type,
            "ist_hour": sess.ist_hour,
            "dpd_bucket": sess.dpd_bucket,
            "restructuring_eligible": sess.restructuring_eligible,
            "consent_granted": sess.consent_granted,
            "language_mode": sess.language_mode,
            "noise_g711": sess.noise_g711,
            "noise_babble": sess.noise_babble,
            "babble_snr_db": sess.babble_snr_db,
        }

    async def _send_json_safe(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    def _cancel_in_flight() -> None:
        nonlocal in_flight_task, in_flight_is_latch
        if in_flight_task is not None and not in_flight_task.done():
            in_flight_task.cancel()
        in_flight_task = None
        in_flight_is_latch = False

    def _cancel_playback() -> None:
        nonlocal playback_task, recording_playing_event
        if playback_task is not None and not playback_task.done():
            playback_task.cancel()
        playback_task = None
        recording_playing_event = None

    def _replace_session(new_sess: LiveCallSession) -> None:
        nonlocal session
        old = session
        session = new_sess
        if old is not None:
            try:
                old.close()
            except Exception:
                pass

    async def _run_voice_turn(
        sess: LiveCallSession,
        wav_bytes: bytes | None,
        transcript_hint: str,
        enable_tts: bool,
        interrupted_by_latch: bool = False,
    ) -> None:
        nonlocal session_lang, in_flight_is_latch
        if sess.agent_muted:
            return
        try:
            state = sess.get_state()
            safe_wav = (
                None
                if (state.get("consent_halted") or state.get("rule_id") == "R-HOURS")
                else wav_bytes
            )
            pref_lang = sess.language_mode if sess.language_mode in ("en", "hi") else session_lang
            turn = await generate_voice_turn(
                gate_state=state,
                compliance_ctx=_compliance_ctx(sess),
                history=list(history),
                wav_bytes=safe_wav,
                transcript_hint=transcript_hint,
                enable_tts=enable_tts,
                preferred_lang=pref_lang,
                language_mode=sess.language_mode,
            )
            session_lang = str(turn.get("lang_code", pref_lang))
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
        except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
            return
        except Exception as exc:
            print(f"[ws_call] _run_voice_turn error: {exc}", file=sys.stderr, flush=True)
        finally:
            if interrupted_by_latch:
                in_flight_is_latch = False

    async def _execute_recording_playback(
        sess: LiveCallSession,
        source: str,
        wav_path: Path,
        realtime: bool,
        wait_for_audio: bool,
        enable_tts: bool,
        transcript_hint: str,
        play_ack_event: asyncio.Event | None,
        g711: bool = False,
        babble: bool = False,
        babble_snr_db: float = 10.0,
        repeat_short: bool = False,
    ) -> None:
        nonlocal session_lang
        try:
            sess.reset_acoustic_baseline()
            if sess.language_mode == "auto":
                meta = get_recording_metadata(source, wav_path.name)
                if meta and meta.get("language") in ("HI", "EN"):
                    session_lang = "hi" if meta["language"] == "HI" else "en"
                elif wav_path.name.lower().startswith(("iitkgp_", "hi_")):
                    session_lang = "hi"
            else:
                session_lang = sess.language_mode

            pcm_16k_raw = await asyncio.to_thread(load_wav_as_16k_float32, wav_path)
            deg_16k_single, deg_8k_single = await asyncio.to_thread(
                apply_channel_noise_to_16k_and_8k,
                pcm_16k_raw,
                g711=g711,
                babble=babble,
                babble_snr_db=babble_snr_db,
            )
            deg_8k_stream = (
                extend_short_clip_pcm(deg_8k_single, SR_8K, repeat_count=3)
                if repeat_short
                else deg_8k_single
            )

            step_8k = SR_8K  # 1.0s slices @ 8 kHz
            slices_8k: list[np.ndarray] = []
            for start in range(0, len(deg_8k_stream), step_8k):
                sl = deg_8k_stream[start : start + step_8k]
                if len(sl) < step_8k:
                    if len(sl) < SR_8K // 4 and slices_8k:
                        break
                    padded = np.zeros(step_8k, dtype=np.float32)
                    padded[: len(sl)] = sl
                    sl = padded
                slices_8k.append(sl)

            while (
                len(slices_8k) > 1
                and float(np.sqrt(np.mean(slices_8k[-1] * slices_8k[-1]))) < 1e-4
            ):
                slices_8k.pop()

            was_latched = bool(sess.get_state().get("latched", False))
            latch_triggered_now = False
            duration_sec = round(len(deg_8k_stream) / float(SR_8K), 2)

            await _send_json_safe(
                {
                    "type": "recording_started",
                    "source": source,
                    "filename": wav_path.name,
                    "duration_sec": duration_sec,
                    "total_slices": len(slices_8k),
                    "g711": g711,
                    "babble": babble,
                    "babble_snr_db": babble_snr_db,
                }
            )
            if wait_for_audio and play_ack_event is not None:
                try:
                    await asyncio.wait_for(play_ack_event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass

            t0 = time.monotonic()
            for idx, chunk_8k in enumerate(slices_8k):
                tick = await asyncio.to_thread(sess.step_chunk, chunk_8k)
                await _send_json_safe(
                    {
                        "type": "tick",
                        "tick": tick,
                        "slice_index": idx,
                        "total_slices": len(slices_8k),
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

            await _send_json_safe(
                {
                    "type": "recording_ended",
                    "source": source,
                    "filename": wav_path.name,
                    "slices_emitted": len(slices_8k),
                }
            )

            cur_state = sess.get_state()
            if not sess.agent_muted:
                if cur_state.get("consent_halted") or cur_state.get("rule_id") == "R-HOURS":
                    wav_bytes = None
                else:
                    # Send single unrepeated utterance to STT so transcript never duplicates 3x
                    wav_bytes = await asyncio.to_thread(pcm16k_float_to_wav_bytes, deg_16k_single)
                await _run_voice_turn(
                    sess,
                    wav_bytes=wav_bytes,
                    transcript_hint=transcript_hint,
                    enable_tts=enable_tts,
                    interrupted_by_latch=latch_triggered_now,
                )
        except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
            return
        except Exception as exc:
            print(f"[ws_call] playback error: {exc}", file=sys.stderr, flush=True)

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            # Binary frame: continuous 16 kHz mono int16 PCM from browser mic
            raw_bytes = packet.get("bytes")
            if raw_bytes is not None:
                if session is None:
                    _replace_session(rt.create_session({}))
                    history = []
                assert session is not None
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
                        in_flight_is_latch = True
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
                    # Never let a routine VAD turn cancel an in-flight safety-latch override reply
                    if in_flight_is_latch and in_flight_task is not None and not in_flight_task.done():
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
            try:
                msg = json.loads(text_data)
            except json.JSONDecodeError:
                await _send_json_safe({"type": "error", "detail": "Invalid JSON payload"})
                continue
            if not isinstance(msg, dict):
                await _send_json_safe({"type": "error", "detail": "Expected JSON object message"})
                continue
            mtype = str(msg.get("type", ""))

            if mtype == "start_session":
                _cancel_playback()
                _cancel_in_flight()
                cfg = msg.get("config") or {}
                enable_tts_default = bool(msg.get("enable_tts", True))
                _replace_session(rt.create_session(cfg))
                assert session is not None
                history = []
                session_lang = session.language_mode if session.language_mode in ("en", "hi") else "en"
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
                        preferred_lang=session_lang,
                        language_mode=session.language_mode,
                    )
                    session_lang = str(turn.get("lang_code", session_lang))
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
                if session.language_mode in ("en", "hi"):
                    session_lang = session.language_mode
                if state.get("consent_halted") or state.get("rule_id") == "R-HOURS" or session.agent_muted:
                    _cancel_in_flight()
                await _send_json_safe({"type": "config_updated", "gate_state": state})

            elif mtype == "recording_playing":
                if recording_playing_event is not None:
                    recording_playing_event.set()

            elif mtype == "agent_speaking":
                if session is not None:
                    active = bool(msg.get("active", False))
                    session.set_agent_speaking(active)
                    await _send_json_safe({"type": "agent_speaking_ack", "active": active})

            elif mtype == "barge_in":
                _cancel_playback()
                _cancel_in_flight()
                if session is not None:
                    session.set_agent_speaking(False)
                    session.reset_vad()
                await _send_json_safe({"type": "barge_in_ack"})

            elif mtype == "confirm_crm":
                if session is None:
                    await _send_json_safe({"type": "error", "detail": "Session not started"})
                    continue
                agent_id = str(msg.get("agent_id") or "AGENT-CONSOLE")
                try:
                    res = await asyncio.to_thread(session.confirm_staged_crm, agent_id)
                except ValueError as exc:
                    await _send_json_safe({"type": "error", "detail": str(exc)})
                    continue
                await _send_json_safe({"type": "crm_confirmed", **res})

            elif mtype == "reset_latch":
                _cancel_playback()
                _cancel_in_flight()
                rt.reset_demo_audit()
                cfg = _compliance_ctx(session) if session is not None else (msg.get("config") or {})
                if session is not None:
                    cfg["silence_ms"] = session.silence_ms
                    cfg["agent_muted"] = session.agent_muted
                _replace_session(rt.create_session(cfg))
                assert session is not None
                history = []
                session_lang = session.language_mode if session.language_mode in ("en", "hi") else "en"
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
                _cancel_playback()
                if session is None:
                    _replace_session(rt.create_session(msg.get("config") or {}))
                    history = []
                assert session is not None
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
                g711 = bool(msg.get("g711", session.noise_g711))
                babble = bool(msg.get("babble", session.noise_babble))
                babble_snr_db = float(msg.get("babble_snr_db", session.babble_snr_db))
                repeat_short = bool(msg.get("repeat_short", False))

                if realtime:
                    recording_playing_event = asyncio.Event() if wait_for_audio else None
                    playback_task = asyncio.create_task(
                        _execute_recording_playback(
                            sess=session,
                            source=source,
                            wav_path=wav_path,
                            realtime=True,
                            wait_for_audio=wait_for_audio,
                            enable_tts=enable_tts,
                            transcript_hint=transcript_hint,
                            play_ack_event=recording_playing_event,
                            g711=g711,
                            babble=babble,
                            babble_snr_db=babble_snr_db,
                            repeat_short=repeat_short,
                        )
                    )
                else:
                    await _execute_recording_playback(
                        sess=session,
                        source=source,
                        wav_path=wav_path,
                        realtime=False,
                        wait_for_audio=False,
                        enable_tts=enable_tts,
                        transcript_hint=transcript_hint,
                        play_ack_event=None,
                        g711=g711,
                        babble=babble,
                        babble_snr_db=babble_snr_db,
                        repeat_short=repeat_short,
                    )

            elif mtype == "stream_scenario_turn":
                # Secondary backup mode for demo/wavs/*.wav
                _cancel_playback()
                if session is None:
                    _replace_session(rt.create_session(msg.get("config") or {}))
                    history = []
                assert session is not None
                wav_name = Path(str(msg.get("wav_name", ""))).name
                wav_path = DEMO_WAVS_DIR / wav_name
                if not wav_path.exists():
                    await _send_json_safe({"type": "error", "detail": f"WAV not found: {wav_name}"})
                    continue

                realtime = bool(msg.get("realtime", True))
                enable_tts = bool(msg.get("enable_tts", enable_tts_default))
                transcript_hint = str(msg.get("transcript_hint", ""))

                async def _run_scenario(sess: LiveCallSession) -> None:
                    try:
                        slices = await asyncio.to_thread(load_wav_8k_slices, wav_path, 1.0)
                        was_latched = bool(sess.get_state().get("latched", False))
                        latch_triggered_now = False

                        for idx, chunk in enumerate(slices):
                            tick = await asyncio.to_thread(sess.step_chunk, chunk)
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
                            sess,
                            wav_bytes=None,
                            transcript_hint=transcript_hint,
                            enable_tts=enable_tts,
                            interrupted_by_latch=latch_triggered_now,
                        )
                    except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                        return

                if realtime:
                    playback_task = asyncio.create_task(_run_scenario(session))
                else:
                    await _run_scenario(session)

            else:
                await _send_json_safe({"type": "error", "detail": f"Unknown message type: {mtype}"})

    except WebSocketDisconnect:
        _cancel_playback()
        _cancel_in_flight()
        return
    finally:
        _cancel_playback()
        _cancel_in_flight()
        if session is not None:
            session.close()
