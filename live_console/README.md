# `live_console` — EQlizer v7.0 Live Voice-to-Voice Demo Harness

`live_console` is a **thin, swappable FastAPI + WebSocket demonstration harness** built to showcase how the core **EQlizer v7.0** acoustic safety engine governs a real-time voicebot on stage.

## Core Engine vs. Demo Harness

| Layer | Location | Role & IP |
| :--- | :--- | :--- |
| **Core Product (EQlizer v7.0)** | `runtime/`, `train/`, `eval/`, `tests/` | Custom-trained `v7.0` CPU ONNX acoustic stack (`pcen_v2_8k` + 6-layer PSTN SSL `ssl_pstn_6l_v7_fp32.onnx` + Dual-Branch + HistGBDT), zero-ASR `SafetyGate` (`tau=0.55`, `tau_hi=0.95`, `k/n=5/7`, CUSUM), DPDP §6(4) `ring.flush()`, RBI calling-window enforcement, SQLite WAL cross-call locks, and `197/197` AST mutation-tested policy invariants. |
| **Thin Demo Harness** | `live_console/` | Optional FastAPI + `/ws/call` WebSocket wrapper around a commodity Groq Whisper STT (`whisper-large-v3-turbo`) / Groq LLM (`qwen/qwen3.8-27b`) + browser `SpeechSynthesis` voicebot. Built solely to demonstrate live real-time interruption and `enforce_distress_guardrail()` supremacy—replaceable by any bank's existing IVR/voicebot in `<50` lines. |

## Local Run (3 Commands)

```powershell
# 1. Configure API key in live_console/.env (gitignored; optional — falls back to deterministic policy replies)
# GROQ_API_KEY=...

# 2. Start the FastAPI + Dual-Track WebSocket server
.venv\Scripts\python.exe -m uvicorn live_console.server:app --host 127.0.0.1 --port 8000

# 3. Open the console in your browser
start http://127.0.0.1:8000
```

## Verification Commands

```powershell
# Core SafetyGate + CrmPolicy AST mutation audit (154/154 + 43/43 = 197/197 killed)
.venv\Scripts\python.exe tests/mutate_gate.py

# Live console dual-track backend & guardrail regression suite
.venv\Scripts\python.exe -m pytest live_console/test_live_backend.py -v
```
