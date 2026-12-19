"""Pure-NumPy frontend, layer helpers, and projector classes for audio projectors.

Split from ``engine.audio_projectors`` to keep module responsibilities focused
and file sizes maintainable (T3161.1.2).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.audio import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_N_MELS,
    DEFAULT_WIN_LENGTH,
    TARGET_SAMPLE_RATE,
    mel_filterbank,
    resample_mono_pcm,
    stft_power,
)

_np_any: Any = np
_EINSUM: Callable[..., NDArray[Any]] = _np_any.einsum


def _empty_metadata() -> dict[str, Any]:
    return {}


SUPPORTED_SAMPLE_RATES: tuple[int, ...] = (16_000, 24_000)


# --------------------------------------------------------------------------- #
# Common math & pure-NumPy layer helpers
# --------------------------------------------------------------------------- #


def _rms_norm(x: NDArray[Any], weight: NDArray[Any], eps: float = 1e-6) -> NDArray[Any]:
    arr = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps))
    return ((arr / rms) * weight.astype(np.float32, copy=False)).astype(np.float32, copy=False)


def _layer_norm(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None = None,
    eps: float = 1e-5,
) -> NDArray[Any]:
    arr = np.asarray(x, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True)
    var = np.mean((arr - mean) * (arr - mean), axis=-1, keepdims=True)
    out = ((arr - mean) / np.sqrt(var + np.float32(eps))) * weight.astype(np.float32, copy=False)
    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


def _gelu(x: NDArray[Any]) -> NDArray[Any]:
    arr = np.asarray(x, dtype=np.float32)
    c = np.float32(math.sqrt(2.0 / math.pi))
    return (
        np.float32(0.5)
        * arr
        * (np.float32(1.0) + np.tanh(c * (arr + np.float32(0.044715) * (arr * arr * arr))))
    ).astype(np.float32, copy=False)


def _silu(x: NDArray[Any]) -> NDArray[Any]:
    arr = np.asarray(x, dtype=np.float32)
    clipped = np.clip(arr, -60.0, 60.0)
    return (arr / (np.float32(1.0) + np.exp(-clipped))).astype(np.float32, copy=False)


def _linear(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None) -> NDArray[Any]:
    out = np.matmul(x, weight.astype(np.float32, copy=False).T)
    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


def _conv1d(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
    groups: int = 1,
) -> NDArray[Any]:
    """Pure-NumPy 1D convolution: ``x (in_ch, T)``, ``weight (out_ch, in_ch // groups, K)``."""
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    in_ch, _ = arr.shape
    out_ch, w_in_g, kernel = w.shape
    if in_ch % groups != 0 or out_ch % groups != 0 or in_ch // groups != w_in_g:
        raise ValueError(f"conv1d shape mismatch: x={arr.shape}, weight={w.shape}, groups={groups}")
    padded = np.pad(arr, ((0, 0), (padding, padding)), mode="constant") if padding > 0 else arr
    if padded.shape[1] < kernel:
        padded = np.pad(padded, ((0, 0), (0, kernel - padded.shape[1])), mode="constant")
    out_len = max(1, (padded.shape[1] - kernel) // stride + 1)

    starts = np.arange(out_len, dtype=np.intp) * stride
    offsets = np.arange(kernel, dtype=np.intp)
    idx = starts[None, :] + offsets[:, None]  # (K, out_len)
    cols = padded[:, idx]  # (in_ch, K, out_len)

    if groups == 1:
        y = np.matmul(w.reshape(out_ch, in_ch * kernel), cols.reshape(in_ch * kernel, out_len))
    elif groups == in_ch == out_ch:
        y = _EINSUM("ck,ckl->cl", w[:, 0, :], cols)
    else:
        c_out_g = out_ch // groups
        y = np.empty((out_ch, out_len), dtype=np.float32)
        for g in range(groups):
            wg = w[g * c_out_g : (g + 1) * c_out_g].reshape(c_out_g, w_in_g * kernel)
            cg = cols[g * w_in_g : (g + 1) * w_in_g].reshape(w_in_g * kernel, out_len)
            y[g * c_out_g : (g + 1) * c_out_g] = np.matmul(wg, cg)

    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)[:, None]
    return y.astype(np.float32, copy=False)


def _stack_frames(feats: NDArray[Any], factor: int) -> NDArray[Any]:
    """Stack consecutive temporal frames ``(T, D)`` -> ``(ceil(T/factor), factor*D)``."""
    f = max(1, int(factor))
    n_frames, dim = feats.shape
    pad = (-n_frames) % f
    if pad:
        feats = np.pad(feats, ((0, pad), (0, 0)), mode="edge")
    return feats.reshape(feats.shape[0] // f, f * dim)


# --------------------------------------------------------------------------- #
# Common 16kHz / 24kHz mel & frame preprocessing helper
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AudioFrontendParams:
    """Shared frontend parameters supporting 16 kHz and 24 kHz audio."""

    sample_rate: int = TARGET_SAMPLE_RATE
    n_fft: int = DEFAULT_N_FFT
    hop_length: int = DEFAULT_HOP_LENGTH
    win_length: int = DEFAULT_WIN_LENGTH
    n_mels: int = DEFAULT_N_MELS
    fmin: float = 0.0
    fmax: float | None = None
    log_floor: float = 1e-6
    center: bool = True
    htk: bool = True
    norm: str | None = "slaney"
    normalize: bool = False


def preprocess_audio_features(
    pcm: NDArray[Any],
    src_sample_rate: int,
    *,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    n_fft: int | None = None,
    hop_length: int | None = None,
    win_length: int | None = None,
    n_mels: int = DEFAULT_N_MELS,
    fmin: float = 0.0,
    fmax: float | None = None,
    log_floor: float = 1e-6,
    center: bool = True,
    htk: bool = True,
    norm: str | None = "slaney",
    normalize: bool = False,
    max_seconds: float | None = None,
) -> NDArray[Any]:
    """Convert raw PCM audio into float32 log-Mel frames ``(n_frames, n_mels)``.

    Supports both 16 kHz and 24 kHz target sample rates using the shared pure-NumPy
    resampler, STFT power spectrogram, and triangular Mel filterbank from ``engine.audio``.
    When ``n_fft``/``hop_length``/``win_length`` are omitted at 24 kHz, they scale
    proportionally to preserve the 25 ms window / 10 ms hop geometry (600 / 240 / 600).
    """
    if target_sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise ValueError(
            f"Unsupported target_sample_rate={target_sample_rate}. Supported: {SUPPORTED_SAMPLE_RATES}."
        )
    if target_sample_rate == 24_000:
        eff_n_fft = 600 if n_fft is None else n_fft
        eff_hop = 240 if hop_length is None else hop_length
        eff_win = eff_n_fft if win_length is None else win_length
    else:
        eff_n_fft = DEFAULT_N_FFT if n_fft is None else n_fft
        eff_hop = DEFAULT_HOP_LENGTH if hop_length is None else hop_length
        eff_win = eff_n_fft if win_length is None else win_length

    resampled = resample_mono_pcm(
        pcm,
        src_sample_rate,
        target_sample_rate=target_sample_rate,
        max_seconds=max_seconds,
    )
    power = stft_power(
        resampled,
        n_fft=eff_n_fft,
        hop_length=eff_hop,
        win_length=eff_win,
        center=center,
    )
    fb = mel_filterbank(
        n_fft=eff_n_fft,
        n_mels=n_mels,
        sample_rate=target_sample_rate,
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


def expected_projected_frames(n_mel_frames: int, factor: int) -> int:
    """Return output token count after temporal stacking/striding by ``factor``."""
    if n_mel_frames <= 0:
        raise ValueError(f"n_mel_frames must be positive, got {n_mel_frames}.")
    f = max(1, int(factor))
    return (n_mel_frames + f - 1) // f


# --------------------------------------------------------------------------- #
# Projector configuration & base class
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AudioProjectorConfig:
    """Configuration shared across Conformer-style and Whisper-style audio projectors."""

    model_type: str
    sample_rate: int = TARGET_SAMPLE_RATE
    n_mels: int = DEFAULT_N_MELS
    n_fft: int | None = None
    hop_length: int | None = None
    win_length: int | None = None
    encoder_dim: int = 256
    projector_hidden_dim: int = 512
    text_hidden_size: int = 2048
    subsampling_factor: int = 4
    conv_kernel_size: int = 5
    norm_eps: float = 1e-6
    supports_omni_output: bool = False
    normalize_mel: bool = False
    metadata: dict[str, Any] = field(default_factory=_empty_metadata)


class BaseAudioProjector(ABC):
    """Abstract pure-NumPy Audio Projector mapping PCM/log-Mel -> LM embeddings."""

    family: str = "base"

    def __init__(self, config: AudioProjectorConfig, weights: Mapping[str, NDArray[Any]]) -> None:
        self.config = config
        self.weights = weights

    def _validate_mel(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        feats = np.asarray(log_mel, dtype=np.float32)
        if feats.ndim != 2 or feats.shape[0] <= 0 or feats.shape[1] != self.config.n_mels:
            raise ValueError(
                f"Expected non-empty log-Mel shape (T, {self.config.n_mels}), got {feats.shape}."
            )
        return np.ascontiguousarray(feats, dtype=np.float32)

    @abstractmethod
    def encode_features(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        """Project log-Mel features ``(T, n_mels)`` -> ``(N_tokens, text_hidden_size)``."""

    def encode_pcm(self, samples: NDArray[Any], src_sample_rate: int) -> NDArray[Any]:
        """End-to-end PCM -> resampled log-Mel -> projected LM embeddings."""
        mel = preprocess_audio_features(
            samples,
            src_sample_rate,
            target_sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            n_mels=self.config.n_mels,
            normalize=self.config.normalize_mel,
        )
        return self.encode_features(mel)


# --------------------------------------------------------------------------- #
# Conformer-style & Whisper-style projector implementations
# --------------------------------------------------------------------------- #


class ConformerAudioProjector(BaseAudioProjector):
    """Pure-NumPy Conformer-style frontend + MLP projector.

    Pipeline: temporal frame stacking -> input projection -> SiLU ->
    depthwise Conv1D (residual) -> RMSNorm -> gated/GELU 2-layer MLP projector.
    Used by ``lfm2.5-audio``, ``lfm3-audio``, ``lfm3-omni``, and ``phi4-audio``.
    """

    family = "conformer"

    def encode_features(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        feats = self._validate_mel(log_mel)
        stacked = _stack_frames(feats, self.config.subsampling_factor)

        h = _linear(
            stacked,
            self.weights["frontend.weight"],
            self.weights.get("frontend.bias"),
        )
        h = _silu(h)

        # Depthwise temporal convolution with residual connection
        k = int(self.weights["dwconv.weight"].shape[2])
        conv_out = _conv1d(
            h.T,
            self.weights["dwconv.weight"],
            self.weights.get("dwconv.bias"),
            stride=1,
            padding=k // 2,
            groups=h.shape[1],
        ).T
        h = h + _silu(conv_out)
        h = _rms_norm(h, self.weights["norm.weight"], eps=self.config.norm_eps)

        # Optional gated projection (SwiGLU) when gate weight is present
        if "proj_gate.weight" in self.weights:
            gate = _silu(
                _linear(h, self.weights["proj_gate.weight"], self.weights.get("proj_gate.bias"))
            )
            up = _linear(h, self.weights["proj_up.weight"], self.weights.get("proj_up.bias"))
            mid = gate * up
        else:
            mid = _gelu(
                _linear(h, self.weights["proj_up.weight"], self.weights.get("proj_up.bias"))
            )

        out = _linear(mid, self.weights["proj_out.weight"], self.weights.get("proj_out.bias"))
        return np.ascontiguousarray(out, dtype=np.float32)


class WhisperStyleAudioProjector(BaseAudioProjector):
    """Pure-NumPy Whisper-style dual Conv1D frontend + MLP projector.

    Pipeline: conv1 (stride 1, GELU) -> conv2 (stride 2, GELU) -> optional
    frame stacking -> LayerNorm -> 2-layer GELU MLP adapter into LM space.
    Used by ``qwen2.5-omni``.
    """

    family = "whisper"

    def encode_features(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        feats = self._validate_mel(log_mel)
        x = feats.T  # (n_mels, T)
        x = _gelu(
            _conv1d(
                x,
                self.weights["conv1.weight"],
                self.weights.get("conv1.bias"),
                stride=1,
                padding=1,
            )
        )
        x = _gelu(
            _conv1d(
                x,
                self.weights["conv2.weight"],
                self.weights.get("conv2.bias"),
                stride=2,
                padding=1,
            )
        )
        h = x.T  # (T_conv, encoder_dim)

        # Additional temporal stacking after stride-2 conv2 if subsampling_factor > 2
        extra_factor = max(1, self.config.subsampling_factor // 2)
        if extra_factor > 1:
            h = _stack_frames(h, extra_factor)

        h = _layer_norm(
            h,
            self.weights["norm.weight"],
            self.weights.get("norm.bias"),
            eps=self.config.norm_eps,
        )
        mid = _gelu(_linear(h, self.weights["proj_fc1.weight"], self.weights.get("proj_fc1.bias")))
        out = _linear(mid, self.weights["proj_fc2.weight"], self.weights.get("proj_fc2.bias"))
        return np.ascontiguousarray(out, dtype=np.float32)


class UltravoxAudioProjector(BaseAudioProjector):
    """Pure-NumPy Ultravox frame-stacking multimodal audio adapter.

    Pipeline: frame stacking (`subsampling_factor` frames) -> RMSNorm ->
    linear_1 -> SwiGLU/GELU -> LayerNorm -> linear_2 into LM embedding space.
    """

    family = "ultravox"

    def encode_features(self, log_mel: NDArray[Any]) -> NDArray[Any]:
        feats = self._validate_mel(log_mel)
        stacked = _stack_frames(feats, self.config.subsampling_factor)
        h = _rms_norm(stacked, self.weights["ln_pre.weight"], eps=self.config.norm_eps)
        mid = _linear(h, self.weights["linear_1.weight"], self.weights.get("linear_1.bias"))
        if "linear_gate.weight" in self.weights:
            gate = _silu(
                _linear(h, self.weights["linear_gate.weight"], self.weights.get("linear_gate.bias"))
            )
            mid = mid * gate
        else:
            mid = _silu(mid)
        mid = _layer_norm(
            mid,
            self.weights["ln_post.weight"],
            self.weights.get("ln_post.bias"),
            eps=self.config.norm_eps,
        )
        out = _linear(mid, self.weights["linear_2.weight"], self.weights.get("linear_2.bias"))
        return np.ascontiguousarray(out, dtype=np.float32)


class LfmAudioProjector(ConformerAudioProjector):
    """Audio projector for ``lfm2.5-audio``, ``lfm3-audio``, and ``lfm3-omni``."""

    family = "lfm-audio"


class Qwen25OmniAudioProjector(WhisperStyleAudioProjector):
    """Audio projector for ``qwen2.5-omni``."""

    family = "qwen2.5-omni"


class Phi4AudioProjector(ConformerAudioProjector):
    """Audio projector for ``phi4-audio``."""

    family = "phi4-audio"


# --------------------------------------------------------------------------- #
# Deterministic pure-NumPy weight initializer
# --------------------------------------------------------------------------- #


def init_projector_weights(
    config: AudioProjectorConfig,
    *,
    projector_cls: type[BaseAudioProjector],
    seed: int = 0,
    scale: float = 0.05,
) -> dict[str, NDArray[Any]]:
    """Generate finite deterministic float32 weights matching ``projector_cls``."""
    rng = np.random.default_rng(seed)
    s = np.float32(scale)
    d_mel = config.n_mels
    d_enc = config.encoder_dim
    d_hid = config.projector_hidden_dim
    d_txt = config.text_hidden_size
    factor = max(1, int(config.subsampling_factor))
    k = max(3, int(config.conv_kernel_size) | 1)

    def _w(*shape: int) -> NDArray[Any]:
        return (rng.standard_normal(shape).astype(np.float32)) * s

    if issubclass(projector_cls, ConformerAudioProjector):
        return {
            "frontend.weight": _w(d_enc, factor * d_mel),
            "frontend.bias": np.zeros(d_enc, dtype=np.float32),
            "dwconv.weight": _w(d_enc, 1, k),
            "dwconv.bias": np.zeros(d_enc, dtype=np.float32),
            "norm.weight": np.ones(d_enc, dtype=np.float32),
            "proj_gate.weight": _w(d_hid, d_enc),
            "proj_gate.bias": np.zeros(d_hid, dtype=np.float32),
            "proj_up.weight": _w(d_hid, d_enc),
            "proj_up.bias": np.zeros(d_hid, dtype=np.float32),
            "proj_out.weight": _w(d_txt, d_hid),
            "proj_out.bias": np.zeros(d_txt, dtype=np.float32),
        }

    if issubclass(projector_cls, WhisperStyleAudioProjector):
        extra = max(1, factor // 2)
        return {
            "conv1.weight": _w(d_enc, d_mel, 3),
            "conv1.bias": np.zeros(d_enc, dtype=np.float32),
            "conv2.weight": _w(d_enc, d_enc, 3),
            "conv2.bias": np.zeros(d_enc, dtype=np.float32),
            "norm.weight": np.ones(extra * d_enc, dtype=np.float32),
            "norm.bias": np.zeros(extra * d_enc, dtype=np.float32),
            "proj_fc1.weight": _w(d_hid, extra * d_enc),
            "proj_fc1.bias": np.zeros(d_hid, dtype=np.float32),
            "proj_fc2.weight": _w(d_txt, d_hid),
            "proj_fc2.bias": np.zeros(d_txt, dtype=np.float32),
        }

    if issubclass(projector_cls, UltravoxAudioProjector):
        in_dim = factor * d_mel
        return {
            "ln_pre.weight": np.ones(in_dim, dtype=np.float32),
            "linear_1.weight": _w(d_hid, in_dim),
            "linear_1.bias": np.zeros(d_hid, dtype=np.float32),
            "linear_gate.weight": _w(d_hid, in_dim),
            "linear_gate.bias": np.zeros(d_hid, dtype=np.float32),
            "ln_post.weight": np.ones(d_hid, dtype=np.float32),
            "ln_post.bias": np.zeros(d_hid, dtype=np.float32),
            "linear_2.weight": _w(d_txt, d_hid),
            "linear_2.bias": np.zeros(d_txt, dtype=np.float32),
        }

    raise TypeError(f"Unsupported projector class for weight initialization: {projector_cls!r}")
