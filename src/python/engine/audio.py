"""T945.1: Pure-NumPy audio preprocessing (16 kHz mono PCM resampling, STFT,
Mel filterbank, log-Mel spectrogram) and Gemma 4 Audio Tower frontend."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

TARGET_SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30.0
DEFAULT_N_FFT = 400
DEFAULT_HOP_LENGTH = 160
DEFAULT_WIN_LENGTH = 400
DEFAULT_N_MELS = 128

ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".webm", ".ogg", ".flac", ".m4a")
ALLOWED_AUDIO_MIME_PREFIXES: tuple[str, ...] = (
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/webm",
    "audio/ogg",
    "audio/flac",
    "audio/mp4",
    "audio/x-m4a",
)


def validate_audio_attachment(
    filename: str,
    mime_type: str = "",
    duration_seconds: float | None = None,
    *,
    max_seconds: float = MAX_AUDIO_SECONDS,
) -> dict[str, Any]:
    """Validate audio file extension / MIME type and duration limit.

    Returns ``{"ok": True, ...}`` on success or ``{"ok": False, "code": ..., "error": ...}``
    on unsupported format or over-duration rejection.
    """
    lower_name = (filename or "").strip().lower()
    lower_mime = (mime_type or "").split(";", 1)[0].strip().lower()
    ext_ok = any(lower_name.endswith(ext) for ext in ALLOWED_AUDIO_EXTENSIONS)
    mime_ok = bool(lower_mime) and any(lower_mime.startswith(p) for p in ALLOWED_AUDIO_MIME_PREFIXES)
    if not (ext_ok or mime_ok):
        return {
            "ok": False,
            "code": "unsupported_format",
            "error": f"Unsupported audio format ({filename or mime_type or 'unknown'}). Supported: {', '.join(ALLOWED_AUDIO_EXTENSIONS)}",
        }
    if duration_seconds is not None:
        if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
            return {
                "ok": False,
                "code": "invalid_duration",
                "error": "Audio duration must be a positive finite number of seconds.",
            }
        if duration_seconds > max_seconds:
            return {
                "ok": False,
                "code": "duration_exceeded",
                "error": f"Audio duration {duration_seconds:.1f}s exceeds the {max_seconds:.0f}s limit.",
            }
    return {
        "ok": True,
        "filename": filename,
        "mime_type": lower_mime,
        "duration_seconds": duration_seconds,
        "max_seconds": max_seconds,
    }


def to_mono_float32(samples: NDArray[Any]) -> NDArray[Any]:
    """Convert 1D or 2D PCM audio into a contiguous 1D float32 mono array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Audio PCM array is empty.")
    if arr.ndim == 1:
        mono = arr
    elif arr.ndim == 2:
        # Accept both (channels, samples) and (samples, channels) where channels <= 8
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            mono = arr.mean(axis=0, dtype=np.float32)
        else:
            mono = arr.mean(axis=1, dtype=np.float32)
    else:
        raise ValueError(f"Expected 1D or 2D PCM array, got shape {arr.shape}.")
    return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)


def resample_mono_pcm(
    samples: NDArray[Any],
    src_sample_rate: int,
    *,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    max_seconds: float | None = MAX_AUDIO_SECONDS,
) -> NDArray[Any]:
    """T945.1.1: Convert PCM to mono float32 and resample to 16 kHz using pure NumPy.

    When downsampling, applies a Hann-windowed sinc low-pass filter to prevent aliasing
    before linear interpolation onto the target sample grid.
    """
    if src_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive integers.")
    mono = to_mono_float32(samples)
    duration = float(mono.shape[0]) / float(src_sample_rate)
    if max_seconds is not None and duration > max_seconds + 1e-6:
        raise ValueError(f"Audio duration {duration:.2f}s exceeds maximum {max_seconds:.1f}s.")
    if src_sample_rate == target_sample_rate:
        return mono

    n_src = mono.shape[0]
    n_dst = max(1, round(n_src * target_sample_rate / src_sample_rate))

    work = mono
    if target_sample_rate < src_sample_rate:
        # Anti-aliasing Hann-windowed sinc low-pass FIR filter at Nyquist of target_sample_rate
        cutoff = 0.45 * (float(target_sample_rate) / float(src_sample_rate))
        half_taps = min(31, max(4, n_src // 4))
        t = np.arange(-half_taps, half_taps + 1, dtype=np.float64)
        sinc = (2.0 * cutoff) * np.sinc(2.0 * cutoff * t)
        win = 0.5 - 0.5 * np.cos(2.0 * math.pi * (t + half_taps) / (2.0 * half_taps))
        kernel = (sinc * win).astype(np.float32)
        kernel_sum = float(kernel.sum())
        if kernel_sum > 0.0:
            kernel /= kernel_sum
        work = np.convolve(work, kernel, mode="same").astype(np.float32, copy=False)

    src_pos = np.arange(n_dst, dtype=np.float64) * (float(src_sample_rate) / float(target_sample_rate))
    src_pos = np.clip(src_pos, 0.0, float(n_src - 1))
    idx0 = np.floor(src_pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_src - 1)
    frac = (src_pos - idx0).astype(np.float32)
    out = work[idx0] * (1.0 - frac) + work[idx1] * frac
    return np.ascontiguousarray(out, dtype=np.float32)


def hz_to_mel(hz: NDArray[Any] | float, *, htk: bool = True) -> NDArray[Any]:
    """Convert frequency in Hz to Mel scale (HTK by default, or Slaney)."""
    f = np.asarray(hz, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + f / 700.0)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, f / f_sp)


def mel_to_hz(mel: NDArray[Any] | float, *, htk: bool = True) -> NDArray[Any]:
    """Convert Mel scale back to Hz."""
    m = np.asarray(mel, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank(
    *,
    n_fft: int = DEFAULT_N_FFT,
    n_mels: int = DEFAULT_N_MELS,
    sample_rate: int = TARGET_SAMPLE_RATE,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = True,
    norm: str | None = "slaney",
) -> NDArray[Any]:
    """T945.1.2: Build a triangular Mel filterbank matrix of shape ``(n_mels, n_fft // 2 + 1)``."""
    nyquist = float(sample_rate) * 0.5
    hi = nyquist if fmax is None else min(float(fmax), nyquist)
    lo = max(0.0, float(fmin))
    if hi <= lo:
        raise ValueError(f"fmax ({hi}) must exceed fmin ({lo}).")
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, nyquist, n_bins, dtype=np.float64)

    mel_lo = float(hz_to_mel(lo, htk=htk))
    mel_hi = float(hz_to_mel(hi, htk=htk))
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts, htk=htk)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / max(f_center - f_left, 1e-12)
        down = (f_right - fft_freqs) / max(f_right - f_center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        if norm == "slaney":
            width = max(f_right - f_left, 1e-12)
            fb[m] *= 2.0 / width
    return fb.astype(np.float32)


def stft_power(
    pcm: NDArray[Any],
    *,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    win_length: int = DEFAULT_WIN_LENGTH,
    center: bool = True,
    preemphasis: float = 0.0,
) -> NDArray[Any]:
    """T945.1.2: Compute STFT power spectrogram ``|X|^2`` of shape ``(n_frames, n_fft // 2 + 1)``."""
    x = to_mono_float32(pcm)
    if win_length > n_fft or hop_length <= 0 or n_fft <= 0:
        raise ValueError("Invalid STFT parameters.")
    if preemphasis > 0.0 and x.shape[0] > 1:
        x = np.concatenate([x[:1], x[1:] - np.float32(preemphasis) * x[:-1]])
    if center:
        pad = n_fft // 2
        if x.shape[0] > 1:
            x = np.pad(x, (pad, pad), mode="reflect")
        else:
            x = np.pad(x, (pad, pad), mode="constant")
    if x.shape[0] < n_fft:
        x = np.pad(x, (0, n_fft - x.shape[0]), mode="constant")

    n_frames = 1 + (x.shape[0] - n_fft) // hop_length
    stride = x.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(n_frames, n_fft),
        strides=(stride * hop_length, stride),
    ).copy()

    # Periodic Hann window matching torch.hann_window(win_length, periodic=True)
    n = np.arange(win_length, dtype=np.float64)
    hann = (0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(win_length))).astype(np.float32)
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        right = n_fft - win_length - left
        window = np.pad(hann, (left, right), mode="constant")
    else:
        window = hann

    windowed = frames * window[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    return power


def log_mel_spectrogram(
    pcm: NDArray[Any],
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    win_length: int = DEFAULT_WIN_LENGTH,
    n_mels: int = DEFAULT_N_MELS,
    fmin: float = 0.0,
    fmax: float | None = None,
    log_floor: float = 1e-6,
    center: bool = True,
    htk: bool = True,
    norm: str | None = "slaney",
    normalize: bool = False,
) -> NDArray[Any]:
    """T945.1.2: Compute log-Mel spectrogram of shape ``(n_frames, n_mels)`` in float32."""
    resampled = resample_mono_pcm(pcm, sample_rate, target_sample_rate=TARGET_SAMPLE_RATE, max_seconds=None)
    power = stft_power(resampled, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
    fb = mel_filterbank(
        n_fft=n_fft,
        n_mels=n_mels,
        sample_rate=TARGET_SAMPLE_RATE,
        fmin=fmin,
        fmax=fmax,
        htk=htk,
        norm=norm,
    )
    mel = np.matmul(power, fb.T)
    log_mel = np.log(np.maximum(mel, np.float32(log_floor))).astype(np.float32)
    if normalize:
        mean = float(log_mel.mean())
        std = float(log_mel.std())
        log_mel = ((log_mel - mean) / max(std, 1e-6)).astype(np.float32)
    return np.ascontiguousarray(log_mel, dtype=np.float32)


@dataclass
class Gemma4AudioConfig:
    """Minimal configuration for Gemma 4 Audio Tower frontend."""

    sample_rate: int = TARGET_SAMPLE_RATE
    n_mels: int = DEFAULT_N_MELS
    n_fft: int = DEFAULT_N_FFT
    hop_length: int = DEFAULT_HOP_LENGTH
    hidden_size: int = 1024
    text_hidden_size: int = 2048
    subsampling_factor: int = 4
    rms_norm_eps: float = 1e-6


def _rms_norm(x: NDArray[Any], weight: NDArray[Any], eps: float = 1e-6) -> NDArray[Any]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * weight


class Gemma4AudioTower:
    """T945.1.3 / T945.3.2: Pure-NumPy Gemma 4 Audio Tower frontend.

    Maps 16 kHz mono PCM -> log-Mel frames `(T, n_mels)` -> temporal subsampling
    `(T // subsampling_factor, subsampling_factor * n_mels)` -> hidden projection
    -> RMSNorm -> multimodal audio projector into language-model embedding space
    `(n_audio_tokens, text_hidden_size)`.
    """

    def __init__(self, config: Gemma4AudioConfig, weights: dict[str, NDArray[Any]]):
        self.config = config
        self.weights = weights

    def encode_features(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        """Project log-Mel features `(T, n_mels)` into LM embeddings `(N, text_hidden_size)`."""
        feats = np.asarray(log_mel, dtype=np.float32)
        if feats.ndim != 2 or feats.shape[1] != self.config.n_mels:
            raise ValueError(f"Expected log-Mel shape (T, {self.config.n_mels}), got {feats.shape}.")
        factor = max(1, int(self.config.subsampling_factor))
        n_frames = feats.shape[0]
        pad = (-n_frames) % factor
        if pad:
            feats = np.pad(feats, ((0, pad), (0, 0)), mode="edge")
        stacked = feats.reshape(feats.shape[0] // factor, factor * self.config.n_mels)

        w_in = self.weights["input_proj.weight"].astype(np.float32, copy=False)
        h = np.matmul(stacked, w_in.T)
        if "input_proj.bias" in self.weights:
            h = h + self.weights["input_proj.bias"].astype(np.float32, copy=False)
        # GELU (tanh approximation)
        h = np.float32(0.5) * h * (np.float32(1.0) + np.tanh(np.float32(math.sqrt(2.0 / math.pi)) * (h + np.float32(0.044715) * (h * h * h))))

        if "norm.weight" in self.weights:
            h = _rms_norm(h, self.weights["norm.weight"].astype(np.float32, copy=False), self.config.rms_norm_eps)

        w_proj = self.weights["audio_projector.weight"].astype(np.float32, copy=False)
        out = np.matmul(h, w_proj.T)
        if "audio_projector.bias" in self.weights:
            out = out + self.weights["audio_projector.bias"].astype(np.float32, copy=False)
        return np.ascontiguousarray(out, dtype=np.float32)

    def encode_pcm(self, samples: NDArray[Any], src_sample_rate: int) -> NDArray[Any]:
        """End-to-end PCM -> 16 kHz mono -> log-Mel -> LM audio embeddings."""
        pcm16 = resample_mono_pcm(samples, src_sample_rate, target_sample_rate=self.config.sample_rate)
        mel = log_mel_spectrogram(
            pcm16,
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            n_mels=self.config.n_mels,
        )
        return self.encode_features(mel)
