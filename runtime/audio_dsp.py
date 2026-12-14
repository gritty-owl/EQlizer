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
WIN_SAMPLES_8K: int = int(SR_8K * WINDOW_SEC)
WIN_SAMPLES_16K: int = int(SR_16K * WINDOW_SEC)

_SOS_TELEPHONY_8K = sig.butter(4, [300.0, 3400.0], btype="bandpass", fs=float(SR_8K), output="sos")


def prepare_2_5s_window(pcm_8k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Produce canonical (20_000 @ 8 kHz, 40_000 @ 16 kHz) float32 windows.

    - Multi-channel input takes channel 0 (borrower RTP leg).
    - Longer inputs take the causal tail (most recent 2.5 s).
    - Shorter inputs are left-zero-padded so speech aligns at the causal edge.
    """
    win_8k = prepare_2_5s_window_8k(pcm_8k)
    win_16k = sig.resample_poly(win_8k, 2, 1).astype(np.float32)
    if len(win_16k) > WIN_SAMPLES_16K:
        win_16k = win_16k[:WIN_SAMPLES_16K]
    elif len(win_16k) < WIN_SAMPLES_16K:
        win_16k = np.pad(win_16k, (WIN_SAMPLES_16K - len(win_16k), 0))
    return win_8k, win_16k


def prepare_2_5s_window_8k(pcm_8k: np.ndarray) -> np.ndarray:
    """Fast 8 kHz-only canonical 2.5 s (20_000 sample) window without unused 16 kHz resampling."""
    x = np.asarray(pcm_8k, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0]
    if x.ndim != 1:
        x = x.reshape(-1)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if len(x) >= WIN_SAMPLES_8K:
        return x[-WIN_SAMPLES_8K:].copy()
    win_8k = np.zeros(WIN_SAMPLES_8K, dtype=np.float32)
    if len(x) > 0:
        win_8k[-len(x) :] = x
    return win_8k


def select_active_2_5s_window(pcm_8k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the highest-energy 2.5 s span for offline clips > 2.5 s (avoids trailing studio silence)."""
    x = np.asarray(pcm_8k, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0]
    if x.ndim != 1:
        x = x.reshape(-1)
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) > WIN_SAMPLES_8K:
        x64 = x.astype(np.float64)
        csum = np.empty(len(x64) + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(x64 * x64, out=csum[1:])
        win_energy = csum[WIN_SAMPLES_8K:] - csum[:-WIN_SAMPLES_8K]
        best_start = int(np.argmax(win_energy))
        x = x[best_start : best_start + WIN_SAMPLES_8K]
    return prepare_2_5s_window(x)


def sanitize_headroom_8k(
    pcm_8k: np.ndarray,
    clip_limit: float = 0.98,
    min_rms_floor: float = 0.008,
    max_boost: float = 3.0,
    silence_rms: float = 1e-4,
) -> np.ndarray:
    """Headroom-safe peak limiter + anti-underflow floor preserving natural quiet-vs-loud effort dynamics.

    Unlike aggressive per-clip ALC (which compresses quiet sad/resigned speech to the same RMS as
    calm conversational speech), this leaves normal telephony levels untouched and only:
    1. Attenuates clipping peaks above `clip_limit` (0.98).
    2. Gently lifts ultra-quiet (< -42 dBFS) recordings up toward `min_rms_floor`.
    """
    x = np.asarray(pcm_8k, dtype=np.float32)
    if len(x) == 0:
        return x
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(x)))
    if not math.isfinite(peak) or peak <= 1e-8:
        return x
    if peak > clip_limit:
        return (x * (clip_limit / peak)).astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if silence_rms < rms < min_rms_floor:
        gain = min(max_boost, min_rms_floor / rms, clip_limit / peak)
        return (x * gain).astype(np.float32)
    return x


def apply_telephony_bandpass_8k(pcm_8k: np.ndarray) -> np.ndarray:
    """Apply 300-3,400 Hz ITU narrowband telephony bandpass filter at 8 kHz."""
    return sig.sosfilt(_SOS_TELEPHONY_8K, np.asarray(pcm_8k, dtype=np.float32)).astype(np.float32)


class CausalTelephonyBandpass8k:
    """Stateful causal 300-3,400 Hz SOS bandpass filter with zero chunk-boundary transients."""

    def __init__(self) -> None:
        self._zi = sig.sosfilt_zi(_SOS_TELEPHONY_8K).astype(np.float32) * 0.0

    def reset(self) -> None:
        self._zi = sig.sosfilt_zi(_SOS_TELEPHONY_8K).astype(np.float32) * 0.0

    def process(self, chunk_8k: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk_8k, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, 0]
        x = x.reshape(-1)
        if len(x) == 0:
            return x
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.all(np.isfinite(self._zi)):
            self.reset()
        y, self._zi = sig.sosfilt(_SOS_TELEPHONY_8K, x, zi=self._zi)
        if not np.all(np.isfinite(y)):
            self.reset()
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y.astype(np.float32)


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
        self._energy_floor = float(energy_floor)
        self._noise_rms: float = float(energy_floor)
        self._initialized: bool = False

    def reset(self) -> None:
        """Reset per-call noise-floor state (must be called between independent clips/calls)."""
        self._noise_rms = self._energy_floor
        self._initialized = False

    def analyze_window(self, win_8k: np.ndarray) -> VADMetrics:
        x = np.asarray(win_8k, dtype=np.float32)
        n_frames = len(x) // self.frame_len
        if n_frames == 0:
            return VADMetrics(0.0, 1.0, 20.0, 0.0, self._noise_rms)

        frames = x[: n_frames * self.frame_len].reshape(n_frames, self.frame_len)
        # Exclude digital zero-padding frames (e.g. RingBuffer8k startup left-pad) so _noise_rms
        # never locks to -80 dB (1e-4) and saturates snr_db at 45.0 dB on noisy 10 dB babble calls.
        frame_peak = np.max(np.abs(frames), axis=1)
        active_mask = frame_peak > 1e-6
        if not np.any(active_mask):
            return VADMetrics(0.0, 1.0, 20.0, 0.0, self._noise_rms)

        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
        act_rms = rms[active_mask]

        if not self._initialized and float(np.max(act_rms)) > 2e-4:
            p10_init = float(np.percentile(act_rms, 10))
            p90_init = float(np.percentile(act_rms, 90))
            # Guard constant-amplitude synthetic test tones (where p10 ~= p90)
            if p10_init <= 0.75 * p90_init:
                self._noise_rms = float(max(p10_init, self._energy_floor))
            else:
                self._noise_rms = float(max(self._noise_rms, self._energy_floor))
            self._initialized = True

        ratio = rms / max(self._noise_rms, 1e-5)
        # Smooth symmetric log-ratio sigmoid centered at ratio ~= 2.233 (50% voiced crossover)
        # so pure background (ratio <= 1.15) reaches speech_prob < 0.05 while sobbing/speech never enters bg_mask.
        log_ratio = np.log(np.maximum(ratio, 1e-4))
        speech_prob = 1.0 / (1.0 + np.exp(-4.5 * (log_ratio - 0.8035)))
        speech_prob = np.where((zcr > 0.45) & (ratio < 2.2), speech_prob * 0.25, speech_prob)

        # Update background noise floor STRICTLY on non-padded pure background frames (prob < 0.05),
        # with asymmetric recovery so loud initial speech can decay downward cleanly to quiet pauses.
        bg_mask = (speech_prob < 0.05) & active_mask
        if np.any(bg_mask):
            bg_est = float(np.percentile(rms[bg_mask], 25))
            if bg_est < self._noise_rms:
                self._noise_rms = float(max(0.65 * self._noise_rms + 0.35 * bg_est, 1e-5))
            else:
                self._noise_rms = float(max(0.92 * self._noise_rms + 0.08 * bg_est, 1e-5))
        elif len(act_rms) >= 8:
            p10_act = float(np.percentile(act_rms, 10))
            p90_act = float(np.percentile(act_rms, 90))
            if p10_act > 1.5 * self._noise_rms and p10_act <= 0.75 * p90_act:
                self._noise_rms = float(max(0.75 * self._noise_rms + 0.25 * p10_act, 1e-5))

        voiced_mask = (speech_prob >= 0.50) & active_mask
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

    def get_window_8k(self) -> np.ndarray:
        return prepare_2_5s_window_8k(self._buf)

    def get_active_filled_8k(self) -> np.ndarray:
        """Return only the populated tail samples during cold-start (< 2.5 s) without zero-padding."""
        if self._filled <= 0:
            return np.zeros(0, dtype=np.float32)
        if self._filled >= len(self._buf):
            return self._buf.copy()
        return self._buf[-self._filled :].copy()

    @property
    def is_warmed_up(self) -> bool:
        return self._filled >= SR_8K

    def flush(self) -> None:
        """Immediately zero RAM audio on mid-call DPDP consent withdrawal."""
        self._buf.fill(0.0)
        self._filled = 0


def _build_mel_filterbank_8k(
    n_fft: int = 512,
    n_mels: int = 64,
    sr: int = SR_8K,
    fmin: float = 200.0,
    fmax: float = 3800.0,
) -> np.ndarray:
    """Continuous-Hz Slaney-normalized triangular Mel filterbank for 8 kHz telephony (zero dead bins)."""
    def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(
        float(_hz_to_mel(np.array([fmin]))[0]),
        float(_hz_to_mel(np.array([fmax]))[0]),
        n_mels + 2,
    )
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)

    for m in range(n_mels):
        left, center, right = float(hz_pts[m]), float(hz_pts[m + 1]), float(hz_pts[m + 2])
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, down))
        if float(np.sum(tri)) <= 1e-8:
            nearest = int(np.argmin(np.abs(fft_freqs - center)))
            tri[nearest] = 1.0
        enorm = 2.0 / max(right - left, 1e-6)
        fb[m] = (tri * enorm).astype(np.float32)
    return fb


_MEL_FB_8K: np.ndarray = _build_mel_filterbank_8k(n_fft=512)


def extract_logmel_8k(win_8k: np.ndarray) -> np.ndarray:
    """Pure-SciPy native 8 kHz Log-Mel Spectrogram [1, 64, 251] float32 (train/serve shared)."""
    x = np.asarray(win_8k, dtype=np.float32).reshape(-1)
    if len(x) != WIN_SAMPLES_8K:
        x = prepare_2_5s_window_8k(x)
    elif not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    _, _, zxx = sig.stft(
        x,
        fs=float(SR_8K),
        window="hann",
        nperseg=256,
        noverlap=176,
        nfft=512,
        boundary="zeros",
        padded=True,
    )
    power = (zxx.real * zxx.real + zxx.imag * zxx.imag).astype(np.float32)
    mel = _MEL_FB_8K @ power  # [64, 251], all 64 bands strictly active
    log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)
    mu = float(np.mean(log_mel))
    sd = float(max(np.std(log_mel), 1e-4))
    norm = np.clip((log_mel - mu) / sd, -4.0, 4.0)
    return norm[None, :, :].astype(np.float32)


def _compute_temporal_delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Weighted finite-difference temporal delta along time axis [F, T]."""
    padded = np.pad(feat, ((0, 0), (width, width)), mode="edge")
    denom = float(sum(k * k for k in range(1, width + 1)) * 2)
    out = np.zeros_like(feat, dtype=np.float32)
    for k in range(1, width + 1):
        out += k * (padded[:, width + k : width + k + feat.shape[1]] - padded[:, width - k : width - k + feat.shape[1]])
    return (out / denom).astype(np.float32)


def extract_logmel_deltas_8k(win_8k: np.ndarray) -> np.ndarray:
    """Native 8 kHz 3-ch [Global-Norm Log-Mel, Causal PCEN, PCEN Delta] [3, 64, 251] float32.

    Preserves cross-band spectral envelope/tilt in ch0 (without destructive per-band CMVN)
    and suppresses stationary CELP buzz / babble floor via causal PCEN in ch1 & ch2.
    """
    x = np.asarray(win_8k, dtype=np.float32).reshape(-1)
    if len(x) != WIN_SAMPLES_8K:
        x = prepare_2_5s_window_8k(x)
    elif not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    _, _, zxx = sig.stft(
        x,
        fs=float(SR_8K),
        window="hann",
        nperseg=256,
        noverlap=176,
        nfft=512,
        boundary="zeros",
        padded=True,
    )
    power = (zxx.real * zxx.real + zxx.imag * zxx.imag).astype(np.float32)
    mel = _MEL_FB_8K @ power  # [64, 251]
    log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)

    # Active-frame mask so trailing/leading silence never skews standardization
    frame_e = log_mel.mean(axis=0)
    thr = max(float(np.percentile(frame_e, 25)), float(frame_e.max()) - 4.0)
    active = frame_e > thr
    if int(np.sum(active)) < 5:
        active = np.ones(log_mel.shape[1], dtype=bool)

    def _global_norm(m: np.ndarray) -> np.ndarray:
        mu = float(m[:, active].mean())
        sd = max(float(m[:, active].std()), 1e-4)
        return np.clip((m - mu) / sd, -4.0, 4.0).astype(np.float32)

    # Ch0: Global-normalized Log-Mel (preserves spectral tilt & formant envelope)
    ch0 = _global_norm(log_mel)

    # Ch1: Causal 1-pole IIR PCEN (s=0.04, alpha=0.98, delta=2.0, r=0.5)
    s = 0.04
    b_pcen = np.array([s], dtype=np.float32)
    a_pcen = np.array([1.0, -(1.0 - s)], dtype=np.float32)
    zi_base = sig.lfilter_zi(b_pcen, a_pcen).astype(np.float32)
    zi = zi_base[None, :] * mel[:, :1]
    smooth_m, _ = sig.lfilter(b_pcen, a_pcen, mel, axis=1, zi=zi)
    pcen = np.power(
        mel / np.power(1e-6 + np.maximum(smooth_m, 0.0), 0.98) + 2.0,
        0.5,
    ) - math.sqrt(2.0)
    ch1 = _global_norm(pcen.astype(np.float32))

    # Ch2: Temporal Delta of PCEN
    ch2 = _global_norm(_compute_temporal_delta(ch1, width=2))
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
