"""Disjoint Train vs. Test Narrowband Indian Telephony Degradation Pipeline (EQlizer v3.1).

Strictly separates:
- Train degradations: G.711 mu-law (8 kHz, 300-3400 Hz), AMR-NB 12.2 kbps, stationary white/pink noise (10-20 dB)
- Unseen Test degradations: G.711 A-law (Indian PSTN E1), harsh CELP AMR-NB 4.75/7.40 kbps,
  modulated babble/street noise (5-15 dB), and 3% burst packet loss (PLC).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from runtime.audio_dsp import (
    SR_8K,
    apply_telephony_bandpass_8k,
    g711_alaw_codec,
    sanitize_headroom_8k,
    select_active_2_5s_window,
)


def find_ffmpeg_exe() -> str | None:
    """Locate ffmpeg.exe on PATH or in WinGet Gyan.FFmpeg packages."""
    env_ff = os.environ.get("FFMPEG_EXE")
    if env_ff and Path(env_ff).exists():
        return env_ff
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.exists():
            matches = list(pkg_root.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"))
            if matches:
                return str(matches[0])
    return None


def has_amrnb_encoder(ffmpeg_exe: str | None = None) -> bool:
    ff = ffmpeg_exe or find_ffmpeg_exe()
    if not ff:
        return False
    res = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    return "libopencore_amrnb" in res.stdout


def apply_amrnb_codec_8k(
    pcm_8k: np.ndarray,
    bitrate: str = "4.75k",
    ffmpeg_exe: str | None = None,
) -> np.ndarray:
    """Encode & decode 8 kHz float32 audio through real CELP libopencore_amrnb via RAM pipes (zero disk writes)."""
    ff = ffmpeg_exe or find_ffmpeg_exe()
    if not ff:
        raise RuntimeError("ffmpeg.exe not found; run `winget install Gyan.FFmpeg`")
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if len(x) == 0:
        return x
    pcm16 = np.round(x * 32767.0).astype("<i2").tobytes()
    enc = subprocess.run(
        [
            ff,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(SR_8K),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopencore_amrnb",
            "-b:a",
            bitrate,
            "-f",
            "amr",
            "pipe:1",
        ],
        input=pcm16,
        capture_output=True,
        check=True,
    )
    dec = subprocess.run(
        [
            ff,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "amr",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            str(SR_8K),
            "-ac",
            "1",
            "pipe:1",
        ],
        input=enc.stdout,
        capture_output=True,
        check=True,
    )
    y = np.frombuffer(dec.stdout, dtype="<f4").copy()
    if len(y) >= len(x):
        return np.clip(y[: len(x)], -0.9999, 0.9999).astype(np.float32)
    return np.clip(np.pad(y, (0, len(x) - len(y))), -0.9999, 0.9999).astype(np.float32)


def add_modulated_babble_noise(pcm_8k: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Non-stationary amplitude-modulated street/call-centre babble noise (unseen test noise)."""
    n = len(pcm_8k)
    t = np.arange(n, dtype=np.float32) / float(SR_8K)
    # Pink-ish spectrum modulated by multi-talker syllabic envelopes (3-7 Hz)
    raw = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    # Simple 1-pole low-pass + telephony bandpass -> speech-like spectral tilt
    babble = apply_telephony_bandpass_8k(raw)
    env = 0.5 + 0.3 * np.sin(2.0 * np.pi * 3.2 * t + rng.uniform(0, 6.28)) + 0.2 * np.sin(2.0 * np.pi * 5.7 * t)
    babble = (babble * env).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(pcm_8k * pcm_8k) + 1e-12))
    bab_rms = float(np.sqrt(np.mean(babble * babble) + 1e-12))
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return np.clip(pcm_8k + babble * (target_noise_rms / bab_rms), -0.9999, 0.9999).astype(np.float32)


def degrade_g711_alaw_50_50(
    pcm_8k: np.ndarray,
    is_clean: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic G.711 A-law + SNR mix returning aligned (2.5s @ 8kHz, 2.5s @ 16kHz) active windows."""
    bp = apply_telephony_bandpass_8k(sanitize_headroom_8k(pcm_8k))
    cod = g711_alaw_codec(bp)
    snr_db = float(rng.uniform(28.0, 36.0)) if is_clean else float(rng.uniform(8.0, 16.0))
    sig_rms = float(np.sqrt(np.mean(cod * cod) + 1e-12))
    noise = rng.normal(0.0, sig_rms / (10.0 ** (snr_db / 20.0)), size=len(cod)).astype(np.float32)
    noisy = np.clip(cod + noise, -1.0, 1.0).astype(np.float32)
    return select_active_2_5s_window(noisy)


def apply_burst_packet_loss(pcm_8k: np.ndarray, loss_rate: float = 0.03, frame_ms: int = 20, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate 20 ms VoIP/2G burst packet dropouts with simple zero-order-hold PLC."""
    r = rng or np.random.default_rng(42)
    x = pcm_8k.copy()
    flen = int(SR_8K * frame_ms / 1000)
    n_frames = len(x) // flen
    i = 0
    while i < n_frames:
        if r.random() < loss_rate:
            burst = int(r.choice([1, 2]))
            for b in range(burst):
                if i + b < n_frames:
                    start = (i + b) * flen
                    x[start : start + flen] *= 0.05  # damped PLC dropout
            i += burst
        else:
            i += 1
    return x
