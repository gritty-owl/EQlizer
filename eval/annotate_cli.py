"""3-Rater Blind Audio-Only Annotation CLI & Local Browser UI for Consented Indian Set.

Randomizes raw clips from `local_audio/` per rater (no speaker/elicited label shown),
collects perceived Arousal [-1, +1], Valence [-1, +1], and 5-state choice, and saves
per-rater CSVs to `data/processed/annotations_rater_<id>.csv`.

Usage:
    # Local browser UI with sliders, 5-step quick buttons, replay & undo (recommended):
    python -m eval.annotate_cli --audio-dir local_audio --rater R1 --ui

    # Terminal CLI (supports 'r' to replay, optional --scale 1-5):
    python -m eval.annotate_cli --audio-dir local_audio --rater R1
    python -m eval.annotate_cli --audio-dir local_audio --rater R1 --scale 1-5
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
import shutil
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from runtime.schemas import STATE_NAMES

CSV_FIELDNAMES = ["rater_id", "clip_name", "arousal", "valence", "state_idx", "state_label"]
SCALE_1_TO_5_MAP: dict[int, float] = {1: -0.8, 2: -0.4, 3: 0.0, 4: 0.4, 5: 0.8}


def _save_rows_atomic(out_csv: Path, rows: list[dict]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_csv.with_suffix(out_csv.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(out_csv)


def _load_existing_rows(out_csv: Path) -> list[dict]:
    rows: list[dict] = []
    if out_csv.exists():
        with out_csv.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(
                    {
                        "rater_id": r["rater_id"],
                        "clip_name": r["clip_name"],
                        "arousal": round(float(r["arousal"]), 4),
                        "valence": round(float(r["valence"]), 4),
                        "state_idx": int(r["state_idx"]),
                        "state_label": r["state_label"],
                    }
                )
    return rows


def _ordered_wavs(audio_dir: Path, rater_id: str, seed: int = 42) -> list[Path]:
    wavs = sorted(audio_dir.rglob("*.wav"))
    rng = random.Random(f"{seed}-{rater_id}")
    rng.shuffle(wavs)
    return wavs


def _play_wav_cli(wav: Path, blind_tmp_wav: Path) -> None:
    try:
        import sounddevice as sd  # optional playback if installed
        import soundfile as sf

        x, sr = sf.read(wav, dtype="float32")
        sd.play(x, sr)
        sd.wait()
    except Exception:
        shutil.copyfile(wav, blind_tmp_wav)
        print(f"  -> Play blinded audio file manually: {blind_tmp_wav}")


def _prompt_dimension(
    prompt: str,
    *,
    lo: float = -1.0,
    hi: float = 1.0,
    allow_quit: bool = False,
    scale_1_to_5: bool = False,
    on_replay: Callable[[], None] | None = None,
) -> float | None:
    while True:
        raw = input(prompt).strip()
        low = raw.lower()
        if allow_quit and low == "q":
            return None
        if on_replay is not None and low == "r":
            on_replay()
            continue
        if scale_1_to_5:
            try:
                step = int(raw)
            except ValueError:
                print(f"  Invalid choice {raw!r}; enter an integer 1..5 (or 'r' to replay).")
                continue
            if step in SCALE_1_TO_5_MAP:
                return SCALE_1_TO_5_MAP[step]
            print(f"  Out of range ({step}); enter 1..5 (1=-0.8, 2=-0.4, 3=0.0, 4=+0.4, 5=+0.8).")
            continue
        try:
            val = float(raw)
        except ValueError:
            print(f"  Invalid number {raw!r}; enter a value in [{lo}, {hi}] (or 'r' to replay).")
            continue
        if not (lo <= val <= hi):
            print(f"  Out of range ({val}); enter a value in [{lo}, {hi}].")
            continue
        return val


def _prompt_float_in_range(prompt: str, lo: float = -1.0, hi: float = 1.0, allow_quit: bool = False) -> float | None:
    return _prompt_dimension(prompt, lo=lo, hi=hi, allow_quit=allow_quit)


def _prompt_state_idx(n_states: int, on_replay: Callable[[], None] | None = None) -> int:
    while True:
        raw = input(f"  State index [0..{n_states - 1}] (or 'r' to replay): ").strip()
        if on_replay is not None and raw.lower() == "r":
            on_replay()
            continue
        try:
            idx = int(raw)
        except ValueError:
            print(f"  Invalid integer {raw!r}; enter an integer 0..{n_states - 1}.")
            continue
        if 0 <= idx < n_states:
            return idx
        print(f"  Index {idx} out of bounds; enter 0..{n_states - 1}.")


def run_annotation_session(
    audio_dir: Path,
    rater_id: str,
    out_csv: Path,
    seed: int = 42,
    scale_1_to_5: bool = False,
) -> None:
    wavs = _ordered_wavs(audio_dir, rater_id, seed=seed)
    if not wavs:
        print(f"No WAV files found in {audio_dir}. Place consented recordings there first.")
        return

    rows = _load_existing_rows(out_csv)
    done_clips = {r["clip_name"] for r in rows}
    remaining = [w for w in wavs if w.name not in done_clips]
    print(f"Rater {rater_id}: {len(done_clips)} done, {len(remaining)} remaining.")
    print("States:", ", ".join(f"{i}={n}" for i, n in enumerate(STATE_NAMES)))
    if scale_1_to_5:
        print("Scale mode: 1=-0.8 | 2=-0.4 | 3=0.0 | 4=+0.4 | 5=+0.8  (type 'r' at any prompt to replay)")
    else:
        print("Tip: type 'r' at any prompt to replay, or run with --ui for sliders & click buttons.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    blind_tmp_wav = out_csv.parent / f"_blind_preview_{rater_id}.wav"
    try:
        for idx, wav in enumerate(remaining, 1):
            # Strict blinding: NEVER print wav.name (which contains SPK_XX and elicited_state!)
            print(f"\n[{idx}/{len(remaining)}] Playing Clip #{idx:03d} (strict audio-only blind)")
            replay = lambda w=wav: _play_wav_cli(w, blind_tmp_wav)
            replay()

            if scale_1_to_5:
                a_prompt = "  Arousal [1=low .. 5=high] ('r' replay, 'q' quit): "
                v_prompt = "  Valence [1=very negative .. 5=positive] ('r' replay): "
            else:
                a_prompt = "  Arousal [-1.0 to +1.0] ('r' replay, 'q' quit): "
                v_prompt = "  Valence [-1.0 to +1.0] ('r' replay): "

            a_val = _prompt_dimension(a_prompt, lo=-1.0, hi=1.0, allow_quit=True, scale_1_to_5=scale_1_to_5, on_replay=replay)
            if a_val is None:
                break
            v_val = _prompt_dimension(v_prompt, lo=-1.0, hi=1.0, allow_quit=False, scale_1_to_5=scale_1_to_5, on_replay=replay)
            assert v_val is not None
            s_idx = _prompt_state_idx(len(STATE_NAMES), on_replay=replay)
            rows.append(
                {
                    "rater_id": rater_id,
                    "clip_name": wav.name,
                    "arousal": round(a_val, 4),
                    "valence": round(v_val, 4),
                    "state_idx": s_idx,
                    "state_label": STATE_NAMES[s_idx],
                }
            )
            _save_rows_atomic(out_csv, rows)
    finally:
        if blind_tmp_wav.exists():
            blind_tmp_wav.unlink()

    print(f"Saved {len(rows)} ratings to {out_csv}")


class _BlindSessionState:
    """Thread-safe blinded session state backing the local browser rating UI.

    Exposes ONLY opaque integer tokens to the browser — never filenames or paths.
    """

    def __init__(self, audio_dir: Path, rater_id: str, out_csv: Path, seed: int = 42) -> None:
        self.rater_id = rater_id
        self.out_csv = out_csv
        self.wavs = _ordered_wavs(audio_dir, rater_id, seed=seed)
        self.rows = _load_existing_rows(out_csv)
        self.lock = threading.Lock()
        self.session_rated_since_start = 0

    def _next_unrated_index(self) -> int | None:
        done = {r["clip_name"] for r in self.rows}
        for i, w in enumerate(self.wavs):
            if w.name not in done:
                return i
        return None

    def get_state(self) -> dict:
        with self.lock:
            total = len(self.wavs)
            done_names = {r["clip_name"] for r in self.rows}
            done_in_set = sum(1 for w in self.wavs if w.name in done_names)
            nxt = self._next_unrated_index()
            break_due = self.session_rated_since_start > 0 and (self.session_rated_since_start % 35 == 0)
            return {
                "rater_id": self.rater_id,
                "total": total,
                "done_count": done_in_set,
                "can_undo": len(self.rows) > 0,
                "break_due": break_due,
                "finished": nxt is None,
                "token": nxt,
                "clip_number": (done_in_set + 1) if nxt is not None else total,
                "audio_url": f"/api/audio/{nxt}" if nxt is not None else None,
            }

    def get_audio_bytes(self, token: int) -> bytes | None:
        with self.lock:
            if 0 <= token < len(self.wavs):
                return self.wavs[token].read_bytes()
            return None

    def submit(self, token: int, arousal: float, valence: float, state_idx: int) -> tuple[bool, str, dict]:
        if not (-1.0 <= arousal <= 1.0):
            return False, "Arousal must be in [-1.0, 1.0].", {}
        if not (-1.0 <= valence <= 1.0):
            return False, "Valence must be in [-1.0, 1.0].", {}
        if not (0 <= state_idx < len(STATE_NAMES)):
            return False, f"State index must be in 0..{len(STATE_NAMES) - 1}.", {}

        with self.lock:
            if not (0 <= token < len(self.wavs)):
                return False, "Invalid clip token.", {}
            cname = self.wavs[token].name
            # Replace if resubmitted for same clip, otherwise append
            self.rows = [r for r in self.rows if r["clip_name"] != cname]
            self.rows.append(
                {
                    "rater_id": self.rater_id,
                    "clip_name": cname,
                    "arousal": round(float(arousal), 4),
                    "valence": round(float(valence), 4),
                    "state_idx": int(state_idx),
                    "state_label": STATE_NAMES[int(state_idx)],
                }
            )
            _save_rows_atomic(self.out_csv, self.rows)
            self.session_rated_since_start += 1
        return True, "Saved", self.get_state()

    def undo(self) -> tuple[bool, dict]:
        with self.lock:
            if not self.rows:
                return False, {}
            self.rows.pop()
            _save_rows_atomic(self.out_csv, self.rows)
            if self.session_rated_since_start > 0:
                self.session_rated_since_start -= 1
        return True, self.get_state()


def _render_ui_html(rater_id: str) -> str:
    safe_rater = html.escape(rater_id)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EQlizer Blind Audio Rater ({safe_rater})</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --card2: #0b1220; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --accent-bg: #0c4a6e;
    --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); display: flex; justify-content: center;
  }}
  .wrap {{ width: 100%; max-width: 780px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }}
  .badge {{ background: var(--accent-bg); color: var(--accent); padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 13px; }}
  .progress-track {{ height: 8px; background: var(--card); border-radius: 999px; overflow: hidden; margin-bottom: 16px; border: 1px solid var(--border); }}
  .progress-fill {{ height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); width: 0%; transition: width .25s ease; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 14px; }}
  .row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  h1 {{ font-size: 18px; margin: 0; }}
  h2 {{ font-size: 14px; margin: 0 0 10px 0; color: #e2e8f0; display: flex; justify-content: space-between; align-items: center; }}
  .val-pill {{ font-family: ui-monospace, Consolas, monospace; font-size: 14px; padding: 2px 10px; border-radius: 8px; background: var(--card2); border: 1px solid var(--border); color: var(--accent); }}
  .val-pill.unset {{ color: var(--muted); }}
  audio {{ width: 100%; margin: 10px 0 8px 0; height: 40px; }}
  .preset-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 12px; }}
  .preset-btn {{
    background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 6px; cursor: pointer; text-align: center; transition: all .12s;
  }}
  .preset-btn:hover {{ border-color: var(--accent); }}
  .preset-btn.active {{ background: var(--accent-bg); border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }}
  .preset-num {{ display: block; font-weight: 700; font-size: 14px; font-family: ui-monospace, Consolas, monospace; }}
  .preset-lbl {{ display: block; font-size: 11px; color: var(--muted); margin-top: 2px; line-height: 1.2; }}
  .preset-btn.active .preset-lbl {{ color: #bae6fd; }}
  input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
  .range-ends {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .state-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; }}
  .state-btn {{
    background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 8px; cursor: pointer; text-align: left; transition: all .12s;
  }}
  .state-btn:hover {{ border-color: var(--accent); }}
  .state-btn.active {{ background: var(--accent-bg); border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }}
  .state-key {{ display: inline-block; width: 20px; height: 20px; line-height: 20px; text-align: center; border-radius: 6px; background: var(--border); font-size: 12px; font-weight: 700; margin-right: 4px; }}
  .state-btn.active .state-key {{ background: var(--accent); color: #0f172a; }}
  .state-name {{ font-weight: 700; font-size: 12px; }}
  .state-desc {{ font-size: 11px; color: var(--muted); margin-top: 5px; line-height: 1.25; }}
  .state-btn.active .state-desc {{ color: #e0f2fe; }}
  .btn {{
    border: 1px solid var(--border); background: var(--card2); color: var(--text);
    padding: 10px 16px; border-radius: 10px; font-weight: 600; font-size: 14px; cursor: pointer;
  }}
  .btn:hover:not(:disabled) {{ border-color: var(--accent); }}
  .btn.primary {{ background: #0284c7; border-color: #38bdf8; color: white; }}
  .btn.primary:hover:not(:disabled) {{ background: #0369a1; }}
  .btn:disabled {{ opacity: 0.4; cursor: not-allowed; }}
  .banner {{ padding: 10px 14px; border-radius: 10px; font-size: 13px; margin-bottom: 12px; display: none; }}
  .banner.warn {{ background: rgba(245, 158, 11, .14); border: 1px solid rgba(245, 158, 11, .5); color: #fde68a; }}
  .banner.info {{ background: rgba(56, 189, 248, .12); border: 1px solid rgba(56, 189, 248, .4); color: #bae6fd; }}
  .hint {{ font-size: 12px; color: var(--muted); }}
  details {{ margin-top: 8px; font-size: 12px; color: var(--muted); }}
  summary {{ cursor: pointer; color: var(--accent); }}
  @media (max-width: 680px) {{
    .preset-grid, .state-grid {{ grid-template-columns: repeat(2, 1fr); }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <h1>EQlizer Blind Audio Rater <span class="badge">Rater {safe_rater}</span></h1>
    <div id="progressText" class="hint">Loading...</div>
  </div>
  <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>

  <div id="breakBanner" class="banner info">
    Ear break reminder: you've rated 35 clips this session. Take a 2-minute pause — your progress is saved after every clip.
  </div>
  <div id="signBanner" class="banner warn">
    Double-check Valence sign: you chose a negative emotion state with positive Valence (&gt; 0). (Still allowed if intentional.)
  </div>

  <div id="mainView">
    <div class="card">
      <div class="row">
        <div>
          <strong id="clipTitle">Clip #001</strong>
          <span class="hint" style="margin-left:8px;">Strict audio-only blind · judge VOICE TONE ONLY (ignore words)</span>
        </div>
        <button class="btn" id="replayBtn" title="Shortcut: R or Space">Replay (R)</button>
      </div>
      <audio id="player" controls autoplay></audio>
      <details>
        <summary>Quick Tie-Breaker Rubric</summary>
        <ul style="margin:6px 0 0 18px; padding:0; line-height:1.5;">
          <li><b>Contradiction rule:</b> Calm words in a trembling/crying voice &rarr; <b>4 (distressed)</b>. Scary words in a flat/relaxed tone &rarr; <b>0 (calm_cooperative)</b>.</li>
          <li><b>Stressed (1) vs Angry (2):</b> Tense/hurried/worried without hostility = <b>1</b>. Loud/sharp/confrontational = <b>2</b>.</li>
          <li><b>Resigned (3) vs Distressed (4):</b> Flat, tired, low-energy acceptance = <b>3</b>. Any audible voice crack, tremor, breath catch, or quiet tearful choke = <b>4</b>.</li>
        </ul>
      </details>
    </div>

    <div class="card">
      <h2>
        <span>1. Arousal <span class="hint">(Energy / Activation)</span></span>
        <span id="arousalPill" class="val-pill unset">Not set</span>
      </h2>
      <div class="preset-grid" id="arousalPresets">
        <button type="button" class="preset-btn" data-val="-0.8"><span class="preset-num">-0.8</span><span class="preset-lbl">Exhausted / Whisper</span></button>
        <button type="button" class="preset-btn" data-val="-0.4"><span class="preset-num">-0.4</span><span class="preset-lbl">Low / Slow</span></button>
        <button type="button" class="preset-btn" data-val="0.0"><span class="preset-num">0.0</span><span class="preset-lbl">Normal</span></button>
        <button type="button" class="preset-btn" data-val="0.4"><span class="preset-num">+0.4</span><span class="preset-lbl">Tense / Hurried</span></button>
        <button type="button" class="preset-btn" data-val="0.8"><span class="preset-num">+0.8</span><span class="preset-lbl">Shouting / Panicked</span></button>
      </div>
      <input id="arousalSlider" type="range" min="-1" max="1" step="0.05" value="0" />
      <div class="range-ends"><span>-1.0 (barely audible)</span><span>0.0 (normal)</span><span>+1.0 (explosive / panic)</span></div>
    </div>

    <div class="card">
      <h2>
        <span>2. Valence <span class="hint">(Pleasantness vs Distress)</span></span>
        <span id="valencePill" class="val-pill unset">Not set</span>
      </h2>
      <div class="preset-grid" id="valencePresets">
        <button type="button" class="preset-btn" data-val="-0.8"><span class="preset-num">-0.8</span><span class="preset-lbl">Sobbing / Intense Rage</span></button>
        <button type="button" class="preset-btn" data-val="-0.4"><span class="preset-num">-0.4</span><span class="preset-lbl">Anxious / Defeated</span></button>
        <button type="button" class="preset-btn" data-val="0.0"><span class="preset-num">0.0</span><span class="preset-lbl">Neutral</span></button>
        <button type="button" class="preset-btn" data-val="0.4"><span class="preset-num">+0.4</span><span class="preset-lbl">Polite / Warm</span></button>
        <button type="button" class="preset-btn" data-val="0.8"><span class="preset-num">+0.8</span><span class="preset-lbl">Cheerful</span></button>
      </div>
      <input id="valenceSlider" type="range" min="-1" max="1" step="0.05" value="0" />
      <div class="range-ends"><span>-1.0 (severe distress/rage)</span><span>0.0 (neutral)</span><span>+1.0 (very positive)</span></div>
    </div>

    <div class="card">
      <h2>
        <span>3. Primary Vocal State <span class="hint">(Keys 0–4)</span></span>
        <span id="statePill" class="val-pill unset">Not set</span>
      </h2>
      <div class="state-grid" id="stateButtons">
        <button type="button" class="state-btn" data-idx="0"><span class="state-key">0</span><span class="state-name">calm</span><div class="state-desc">Steady, relaxed, polite or neutral tone</div></button>
        <button type="button" class="state-btn" data-idx="1"><span class="state-key">1</span><span class="state-name">stressed</span><div class="state-desc">Rushed, tight, anxious (not hostile)</div></button>
        <button type="button" class="state-btn" data-idx="2"><span class="state-key">2</span><span class="state-name">angry</span><div class="state-desc">Loud, sharp, forceful, confrontational</div></button>
        <button type="button" class="state-btn" data-idx="3"><span class="state-key">3</span><span class="state-name">resigned</span><div class="state-desc">Flat, slow, tired defeat (no voice crack)</div></button>
        <button type="button" class="state-btn" data-idx="4"><span class="state-key">4</span><span class="state-name">distressed</span><div class="state-desc">Tremor, crack, sob, choked (even quiet)</div></button>
      </div>
    </div>

    <div class="row">
      <button class="btn" id="undoBtn" disabled>Undo Last</button>
      <div class="hint" id="statusMsg">Pick Arousal, Valence &amp; State — then hit Save &amp; Next (Enter)</div>
      <button class="btn primary" id="submitBtn" disabled>Save &amp; Next (Enter)</button>
    </div>
  </div>

  <div id="doneView" class="card" style="display:none; text-align:center; padding:32px;">
    <h1 style="margin-bottom:8px;">All clips rated for {safe_rater}!</h1>
    <p class="hint" id="doneSummary"></p>
    <p class="hint">You can close this tab and stop the server (Ctrl+C in terminal). Do not discuss scores with other raters until all 3 CSVs are done.</p>
    <button class="btn" id="doneUndoBtn" style="margin-top:8px;">Undo Last Clip</button>
  </div>
</div>

<script>
const STATE_NAMES = {json.dumps(list(STATE_NAMES))};
let currentState = null;
let selArousal = null;
let selValence = null;
let selStateIdx = null;
let submitting = false;

const el = (id) => document.getElementById(id);
const fmt = (v) => (v >= 0 ? "+" : "") + Number(v).toFixed(2);

function updateSignWarning() {{
  const warn = selValence !== null && selStateIdx !== null && selStateIdx !== 0 && selValence > 0.05;
  el("signBanner").style.display = warn ? "block" : "none";
}}

function updateSubmitReady() {{
  const ready = currentState && !currentState.finished && selArousal !== null && selValence !== null && selStateIdx !== null && !submitting;
  el("submitBtn").disabled = !ready;
  updateSignWarning();
}}

function setArousal(v) {{
  selArousal = Number(v);
  el("arousalSlider").value = selArousal;
  el("arousalPill").textContent = fmt(selArousal);
  el("arousalPill").classList.remove("unset");
  document.querySelectorAll("#arousalPresets .preset-btn").forEach((b) => {{
    b.classList.toggle("active", Math.abs(Number(b.dataset.val) - selArousal) < 0.01);
  }});
  updateSubmitReady();
}}

function setValence(v) {{
  selValence = Number(v);
  el("valenceSlider").value = selValence;
  el("valencePill").textContent = fmt(selValence);
  el("valencePill").classList.remove("unset");
  document.querySelectorAll("#valencePresets .preset-btn").forEach((b) => {{
    b.classList.toggle("active", Math.abs(Number(b.dataset.val) - selValence) < 0.01);
  }});
  updateSubmitReady();
}}

function setStateIdx(idx) {{
  selStateIdx = Number(idx);
  el("statePill").textContent = `${{selStateIdx}} = ${{STATE_NAMES[selStateIdx]}}`;
  el("statePill").classList.remove("unset");
  document.querySelectorAll("#stateButtons .state-btn").forEach((b) => {{
    b.classList.toggle("active", Number(b.dataset.idx) === selStateIdx);
  }});
  updateSubmitReady();
}}

function resetSelections() {{
  selArousal = null; selValence = null; selStateIdx = null;
  el("arousalSlider").value = 0; el("valenceSlider").value = 0;
  ["arousalPill", "valencePill", "statePill"].forEach((id) => {{
    el(id).textContent = "Not set";
    el(id).classList.add("unset");
  }});
  document.querySelectorAll(".preset-btn, .state-btn").forEach((b) => b.classList.remove("active"));
  updateSubmitReady();
}}

function playClip() {{
  const p = el("player");
  p.currentTime = 0;
  p.play().catch(() => {{}});
}}

function renderState(st) {{
  currentState = st;
  const pct = st.total > 0 ? Math.round((st.done_count / st.total) * 100) : 100;
  el("progressText").textContent = `${{st.done_count}} / ${{st.total}} done (${{pct}}%)`;
  el("progressFill").style.width = `${{pct}}%`;
  el("undoBtn").disabled = !st.can_undo;
  el("breakBanner").style.display = st.break_due && !st.finished ? "block" : "none";

  if (st.finished) {{
    el("mainView").style.display = "none";
    el("doneView").style.display = "block";
    el("doneSummary").textContent = `Saved ${{st.done_count}} / ${{st.total}} blinded clips to CSV.`;
    return;
  }}

  el("mainView").style.display = "block";
  el("doneView").style.display = "none";
  el("clipTitle").textContent = `Clip #${{String(st.clip_number).padStart(3, "0")}} of ${{st.total}}`;
  resetSelections();
  const p = el("player");
  p.src = st.audio_url + "?t=" + Date.now();
  p.play().catch(() => {{}});
}}

async function fetchState() {{
  const res = await fetch("/api/state", {{ cache: "no-store" }});
  renderState(await res.json());
}}

async function submitCurrent() {{
  if (el("submitBtn").disabled) return;
  submitting = true;
  updateSubmitReady();
  el("statusMsg").textContent = "Saving...";
  try {{
    const res = await fetch("/api/submit", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        token: currentState.token,
        arousal: selArousal,
        valence: selValence,
        state_idx: selStateIdx,
      }}),
    }});
    const data = await res.json();
    if (!res.ok) {{
      el("statusMsg").textContent = "Error: " + (data.error || "failed to save");
      return;
    }}
    el("statusMsg").textContent = "Saved! Loaded next clip.";
    renderState(data.state);
  }} finally {{
    submitting = false;
    updateSubmitReady();
  }}
}}

async function undoLast() {{
  const res = await fetch("/api/undo", {{ method: "POST" }});
  if (res.ok) {{
    const data = await res.json();
    el("statusMsg").textContent = "Reverted last clip — re-rate it now.";
    renderState(data.state);
  }}
}}

document.querySelectorAll("#arousalPresets .preset-btn").forEach((b) =>
  b.addEventListener("click", () => setArousal(b.dataset.val))
);
document.querySelectorAll("#valencePresets .preset-btn").forEach((b) =>
  b.addEventListener("click", () => setValence(b.dataset.val))
);
document.querySelectorAll("#stateButtons .state-btn").forEach((b) =>
  b.addEventListener("click", () => setStateIdx(b.dataset.idx))
);
el("arousalSlider").addEventListener("input", (e) => setArousal(e.target.value));
el("valenceSlider").addEventListener("input", (e) => setValence(e.target.value));
el("replayBtn").addEventListener("click", playClip);
el("submitBtn").addEventListener("click", submitCurrent);
el("undoBtn").addEventListener("click", undoLast);
el("doneUndoBtn").addEventListener("click", undoLast);

document.addEventListener("keydown", (e) => {{
  if (e.target && e.target.tagName === "INPUT" && e.key !== "Enter") return;
  if (e.key === "r" || e.key === "R") {{
    e.preventDefault(); playClip();
  }} else if (e.key === " " && (!e.target || e.target.tagName !== "BUTTON")) {{
    e.preventDefault(); playClip();
  }} else if (["0", "1", "2", "3", "4"].includes(e.key)) {{
    e.preventDefault(); setStateIdx(Number(e.key));
  }} else if (e.key === "Enter" && !el("submitBtn").disabled) {{
    e.preventDefault(); submitCurrent();
  }}
}});

fetchState();
</script>
</body>
</html>
"""


def create_annotation_server(
    audio_dir: Path,
    rater_id: str,
    out_csv: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    seed: int = 42,
) -> tuple[ThreadingHTTPServer, _BlindSessionState]:
    session = _BlindSessionState(audio_dir, rater_id, out_csv, seed=seed)
    index_bytes = _render_ui_html(rater_id).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # Keep terminal clean and strictly blind (never log paths)

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(index_bytes)))
                self.end_headers()
                self.wfile.write(index_bytes)
                return
            if path == "/api/state":
                self._send_json(session.get_state())
                return
            if path.startswith("/api/audio/"):
                try:
                    token = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                wav_bytes = session.get_audio_bytes(token)
                if wav_bytes is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/submit":
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    ok, msg, st = session.submit(
                        token=int(body["token"]),
                        arousal=float(body["arousal"]),
                        valence=float(body["valence"]),
                        state_idx=int(body["state_idx"]),
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                if not ok:
                    self._send_json({"error": msg}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, "state": st})
                return
            if path == "/api/undo":
                ok, st = session.undo()
                if not ok:
                    self._send_json({"error": "Nothing to undo."}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, "state": st})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, session


def run_annotation_ui(
    audio_dir: Path,
    rater_id: str,
    out_csv: Path,
    *,
    port: int = 8765,
    seed: int = 42,
    open_browser: bool = True,
) -> None:
    server, session = create_annotation_server(audio_dir, rater_id, out_csv, port=port, seed=seed)
    if not session.wavs:
        server.server_close()
        print(f"No WAV files found in {audio_dir}. Place consented recordings there first.")
        return

    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    st = session.get_state()
    print(f"EQlizer Blind Audio Rater UI ({rater_id}): {st['done_count']}/{st['total']} done.")
    print(f"Open in browser: {url}")
    print(f"Saving incrementally to: {out_csv}  (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. All submitted ratings are safely saved.")
    finally:
        server.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, default=Path("local_audio"))
    ap.add_argument("--rater", type=str, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ui", action="store_true", help="Launch local browser UI with sliders, click buttons, replay & undo.")
    ap.add_argument("--port", type=int, default=8765, help="Local port for --ui server (0 picks any free port).")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser in --ui mode.")
    ap.add_argument(
        "--scale",
        choices=("raw", "1-5"),
        default="raw",
        help="CLI scale mode: 'raw' [-1.0..+1.0] or '1-5' (auto-mapped to -0.8,-0.4,0.0,+0.4,+0.8).",
    )
    args = ap.parse_args()
    out_p = args.out or Path(f"data/processed/annotations_rater_{args.rater}.csv")
    if args.ui:
        run_annotation_ui(args.audio_dir, args.rater, out_p, port=args.port, open_browser=not args.no_browser)
    else:
        run_annotation_session(args.audio_dir, args.rater, out_p, scale_1_to_5=(args.scale == "1-5"))
