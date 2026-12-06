"""Shared Audio DSP & Telephony Preprocessing for EQlizer v3.1.

CRITICAL INVARIANT (Train/Serve Parity):
Both offline training feature extraction (train/) and live CPU streaming (runtime/)
MUST call `prepare_2_5s_window()` from this module so framing, padding, and 8->16 kHz
resampling are bit-identical.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.signal as sig

SR_8K: int = 8_000
SR_16K: int = 16_000
WINDOW_SEC: float = 2.5
HOP_SEC: float = 1.0
WIN_SAMPLES_8K: int = int(SR_8K * WINDOW_SEC)   # 20,000 samples
WIN_SAMPLES_16K: int = int(SR_16K * WINDOW_SEC) # 40,000 samples

_SOS_TELEPHONY_8K = sig.butter(4, [300.0, 3400.0], btype="bandpass", fs=float(SR_8K), output="sos")


def prepare_2_5s_window(pcm_8k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Produce canonical (20_000 @ 8 kHz, 40_000 @ 16 kHz) float32 windows.

    - Multi-channel input takes channel 0 (borrower RTP leg).
    - Longer inputs take the causal tail (most recent 2.5 s).
    - Shorter inputs are left-zero-padded so speech aligns at the causal edge.
    """
    x = np.asarray(pcm_8k, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0]
    if x.ndim != 1:
        x = x.reshape(-1)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if len(x) >= WIN_SAMPLES_8K:
        win_8k = x[-WIN_SAMPLES_8K:].copy()
    else:
        win_8k = np.zeros(WIN_SAMPLES_8K, dtype=np.float32)
        if len(x) > 0:
            win_8k[-len(x) :] = x

    win_16k = sig.resample_poly(win_8k, 2, 1).astype(np.float32)
    if len(win_16k) > WIN_SAMPLES_16K:
        win_16k = win_16k[:WIN_SAMPLES_16K]
    elif len(win_16k) < WIN_SAMPLES_16K:
        win_16k = np.pad(win_16k, (WIN_SAMPLES_16K - len(win_16k), 0))
    return win_8k, win_16k


def apply_telephony_bandpass_8k(pcm_8k: np.ndarray) -> np.ndarray:
    """Apply 300-3,400 Hz ITU narrowband telephony bandpass filter at 8 kHz."""
    return sig.sosfilt(_SOS_TELEPHONY_8K, np.asarray(pcm_8k, dtype=np.float32)).astype(np.float32)


def g711_ulaw_codec(pcm_8k: np.ndarray, mu: float = 255.0) -> np.ndarray:
    """Pure-NumPy ITU-T G.711 mu-law 8-bit companding (train-time codec)."""
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quant = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    out = np.sign(quant) * ((1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0))
    return out.astype(np.float32)


def g711_alaw_codec(pcm_8k: np.ndarray, a: float = 87.6) -> np.ndarray:
    """Pure-NumPy ITU-T G.711 A-law 8-bit companding (Indian PSTN E1 test codec)."""
    x = np.clip(np.asarray(pcm_8k, dtype=np.float32), -1.0, 1.0)
    ax = np.abs(x)
    ln_a_p1 = 1.0 + np.log(a)
    comp = np.where(ax < 1.0 / a, (a * ax) / ln_a_p1, (1.0 + np.log(np.maximum(a * ax, 1e-12))) / ln_a_p1)
    comp = np.sign(x) * comp
    quant = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    aq = np.abs(quant)
    mag = np.where(aq < 1.0 / ln_a_p1, (aq * ln_a_p1) / a, np.exp(aq * ln_a_p1 - 1.0) / a)
    return (np.sign(quant) * mag).astype(np.float32)


@dataclass
class VADMetrics:
    voiced_ratio: float
    pause_ratio: float
    snr_db: float
    speech_rms: float
    noise_rms: float


class SobbingSafeVADTracker:
    """Frame-level VAD + Minimum-Statistics pure-background SNR tracker.

    Never estimates background noise from breathy/unvoiced speech inside an active turn
    (which caused crying/sobbing to read as low SNR). Only updates the background noise
    floor on pure non-speech frames (speech_prob < 0.05).
    """

    def __init__(
        self,
        sr: int = SR_8K,
        frame_ms: float = 30.0,
        energy_floor: float = 1e-4,
    ) -> None:
        self.sr = sr
        self.frame_len = int(sr * frame_ms / 1000.0)
        self._noise_rms: float = energy_floor
        self._initialized: bool = False

    def analyze_window(self, win_8k: np.ndarray) -> VADMetrics:
        x = np.asarray(win_8k, dtype=np.float32)
        n_frames = len(x) // self.frame_len
        if n_frames == 0:
            return VADMetrics(0.0, 1.0, 20.0, 0.0, self._noise_rms)

        frames = x[: n_frames * self.frame_len].reshape(n_frames, self.frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

        # Zero-crossing rate + band-energy proxy for soft speech probability [0, 1]
        zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
        if not self._initialized:
            self._noise_rms = float(max(np.percentile(rms, 10), 1e-4))
            self._initialized = True

        ratio = rms / max(self._noise_rms, 1e-5)
        # Soft probability: voiced/breathy speech raises RMS above background without extreme pure white ZCR
        speech_prob = 1.0 / (1.0 + np.exp(-2.2 * (np.log1p(np.maximum(ratio - 1.5, 0.0)) - 0.55)))
        speech_prob = np.where((zcr > 0.45) & (ratio < 2.2), speech_prob * 0.25, speech_prob)

        # Update background noise floor STRICTLY on pure background frames (prob < 0.05)
        bg_mask = speech_prob < 0.05
        if np.any(bg_mask):
            bg_est = float(np.percentile(rms[bg_mask], 25))
            self._noise_rms = float(max(0.92 * self._noise_rms + 0.08 * bg_est, 1e-5))

        voiced_mask = speech_prob >= 0.50
        voiced_ratio = float(np.mean(voiced_mask))

        # Compute internal pause ratio between first and last voiced frame
        voiced_idx = np.flatnonzero(voiced_mask)
        if len(voiced_idx) >= 2:
            span = voiced_mask[voiced_idx[0] : voiced_idx[-1] + 1]
            pause_ratio = float(1.0 - np.mean(span))
        else:
            pause_ratio = 0.0 if voiced_ratio > 0.0 else 1.0

        speech_rms = float(np.mean(rms[voiced_mask])) if np.any(voiced_mask) else self._noise_rms
        snr_db = float(20.0 * math.log10(max(speech_rms, 1e-6) / max(self._noise_rms, 1e-6)))
        snr_db = float(np.clip(snr_db, -10.0, 45.0))
        return VADMetrics(
            voiced_ratio=voiced_ratio,
            pause_ratio=pause_ratio,
            snr_db=snr_db,
            speech_rms=speech_rms,
            noise_rms=self._noise_rms,
        )


class RingBuffer8k:
    """Ephemeral RAM-only ring buffer (never writes raw audio to disk)."""

    def __init__(self, max_samples: int = WIN_SAMPLES_8K) -> None:
        self._buf = np.zeros(max_samples, dtype=np.float32)
        self._filled: int = 0

    def push(self, chunk_8k: np.ndarray) -> None:
        x = np.asarray(chunk_8k, dtype=np.float32).reshape(-1)
        n = len(x)
        if n == 0:
            return
        if n >= len(self._buf):
            self._buf[:] = x[-len(self._buf) :]
            self._filled = len(self._buf)
        else:
            self._buf[:-n] = self._buf[n:]
            self._buf[-n:] = x
            self._filled = min(len(self._buf), self._filled + n)

    def get_window(self) -> tuple[np.ndarray, np.ndarray]:
        return prepare_2_5s_window(self._buf)

    def flush(self) -> None:
        """Immediately zero RAM audio on mid-call DPDP consent withdrawal."""
        self._buf.fill(0.0)
        self._filled = 0


def _build_mel_filterbank_8k(
    n_fft: int = 256,
    n_mels: int = 64,
    sr: int = SR_8K,
    fmin: float = 200.0,
    fmax: float = 3800.0,
) -> np.ndarray:
    """Triangular Mel filterbank natively matched to 8 kHz telephony bandwidth."""
    def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / float(center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / float(right - center)
    return fb


_MEL_FB_8K: np.ndarray = _build_mel_filterbank_8k()


def extract_logmel_8k(win_8k: np.ndarray) -> np.ndarray:
    """Pure-SciPy native 8 kHz Log-Mel Spectrogram [1, 64, 251] float32 (train/serve shared)."""
    x = np.asarray(win_8k, dtype=np.float32).reshape(-1)
    if len(x) != WIN_SAMPLES_8K:
        x, _ = prepare_2_5s_window(x)
    _, _, zxx = sig.stft(
        x,
        fs=float(SR_8K),
        window="hann",
        nperseg=256,
        noverlap=176,
        nfft=256,
        boundary="zeros",
        padded=True,
    )
    power = (zxx.real * zxx.real + zxx.imag * zxx.imag).astype(np.float32)  # [129, 251]
    mel = _MEL_FB_8K @ power  # [64, 251]
    log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)
    mu = float(np.mean(log_mel))
    sd = float(max(np.std(log_mel), 1e-4))
    norm = np.clip((log_mel - mu) / sd, -4.0, 4.0)
    return norm[None, :, :].astype(np.float32)
