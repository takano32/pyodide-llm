"""T3074: Audio projector registry & pure-NumPy Conformer/Whisper-style feature
projection for LFM2.5-Audio, LFM3-Audio, LFM3-Omni, Qwen2.5-Omni, Ultravox,
and Phi-4 Audio, plus an Omni audio-token-to-waveform hook for ``engine.tts``.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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
from engine.audio_codecs import (
    AUDIO_CODECS,
    AudioCodecSpec,
    align_multiscale_tokens,
    decode_rvq_tokens,
    init_synthetic_codebooks,
    list_audio_codecs,
    resolve_audio_codec_spec,
    upsample_snac_tokens,
)

SUPPORTED_SAMPLE_RATES: tuple[int, ...] = (16_000, 24_000)


# --------------------------------------------------------------------------- #
# Common math & pure-NumPy layer helpers
# --------------------------------------------------------------------------- #


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps))
    return ((arr / rms) * weight.astype(np.float32, copy=False)).astype(np.float32, copy=False)


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True)
    var = np.mean((arr - mean) * (arr - mean), axis=-1, keepdims=True)
    out = ((arr - mean) / np.sqrt(var + np.float32(eps))) * weight.astype(np.float32, copy=False)
    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


def _gelu(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    c = np.float32(math.sqrt(2.0 / math.pi))
    return (
        np.float32(0.5)
        * arr
        * (np.float32(1.0) + np.tanh(c * (arr + np.float32(0.044715) * (arr * arr * arr))))
    ).astype(np.float32, copy=False)


def _silu(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    clipped = np.clip(arr, -60.0, 60.0)
    return (arr / (np.float32(1.0) + np.exp(-clipped))).astype(np.float32, copy=False)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = np.matmul(x, weight.astype(np.float32, copy=False).T)
    if bias is not None:
        out = out + bias.astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


def _conv1d(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
    groups: int = 1,
) -> np.ndarray:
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
        y = np.einsum("ck,ckl->cl", w[:, 0, :], cols)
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


def _stack_frames(feats: np.ndarray, factor: int) -> np.ndarray:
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
    pcm: np.ndarray,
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
) -> np.ndarray:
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
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAudioProjector(ABC):
    """Abstract pure-NumPy Audio Projector mapping PCM/log-Mel -> LM embeddings."""

    family: str = "base"

    def __init__(self, config: AudioProjectorConfig, weights: Mapping[str, np.ndarray]) -> None:
        self.config = config
        self.weights = weights

    def _validate_mel(self, log_mel: np.ndarray) -> np.ndarray:
        feats = np.asarray(log_mel, dtype=np.float32)
        if feats.ndim != 2 or feats.shape[0] <= 0 or feats.shape[1] != self.config.n_mels:
            raise ValueError(
                f"Expected non-empty log-Mel shape (T, {self.config.n_mels}), got {feats.shape}."
            )
        return np.ascontiguousarray(feats, dtype=np.float32)

    @abstractmethod
    def encode_features(self, log_mel: np.ndarray) -> np.ndarray:
        """Project log-Mel features ``(T, n_mels)`` -> ``(N_tokens, text_hidden_size)``."""

    def encode_pcm(self, samples: np.ndarray, src_sample_rate: int) -> np.ndarray:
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

    def encode_features(self, log_mel: np.ndarray) -> np.ndarray:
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

    def encode_features(self, log_mel: np.ndarray) -> np.ndarray:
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

    def encode_features(self, log_mel: np.ndarray) -> np.ndarray:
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
) -> dict[str, np.ndarray]:
    """Generate finite deterministic float32 weights matching ``projector_cls``."""
    rng = np.random.default_rng(seed)
    s = np.float32(scale)
    d_mel = config.n_mels
    d_enc = config.encoder_dim
    d_hid = config.projector_hidden_dim
    d_txt = config.text_hidden_size
    factor = max(1, int(config.subsampling_factor))
    k = max(3, int(config.conv_kernel_size) | 1)

    def _w(*shape: int) -> np.ndarray:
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


# --------------------------------------------------------------------------- #
# Audio Projector Registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AudioProjectorSpec:
    """Registry entry describing a supported Audio / Omni projector family."""

    name: str
    projector_cls: type[BaseAudioProjector]
    default_config: AudioProjectorConfig
    aliases: tuple[str, ...] = ()


AUDIO_PROJECTOR_REGISTRY: dict[str, AudioProjectorSpec] = {}
_PROJECTOR_ALIASES: dict[str, str] = {}


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def register_audio_projector(spec: AudioProjectorSpec) -> AudioProjectorSpec:
    """Register an audio projector spec and its lookup aliases."""
    canonical = _normalize_name(spec.name)
    AUDIO_PROJECTOR_REGISTRY[canonical] = spec
    _PROJECTOR_ALIASES[canonical] = canonical
    for alias in spec.aliases:
        _PROJECTOR_ALIASES[_normalize_name(alias)] = canonical
    return spec


def _register_builtin_projectors() -> None:
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm2.5-audio",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm2.5-audio",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("lfm25-audio", "lfm2.5_audio", "liquid-lfm2.5-audio"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm3-audio",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm3-audio",
                sample_rate=24_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("lfm3_audio", "liquid-lfm3-audio"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="lfm3-omni",
            projector_cls=LfmAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="lfm3-omni",
                sample_rate=24_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=True,
            ),
            aliases=("lfm3_omni", "liquid-lfm3-omni"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="qwen2.5-omni",
            projector_cls=Qwen25OmniAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="qwen2.5-omni",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=4,
                supports_omni_output=True,
                normalize_mel=True,
            ),
            aliases=("qwen25-omni", "qwen2.5_omni", "qwen-omni"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="ultravox",
            projector_cls=UltravoxAudioProjector,
            default_config=AudioProjectorConfig(
                model_type="ultravox",
                sample_rate=16_000,
                n_mels=128,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=2048,
                subsampling_factor=8,
                supports_omni_output=False,
            ),
            aliases=("fixie-ultravox", "ultravox-v0.5"),
        )
    )
    register_audio_projector(
        AudioProjectorSpec(
            name="phi4-audio",
            projector_cls=Phi4AudioProjector,
            default_config=AudioProjectorConfig(
                model_type="phi4-audio",
                sample_rate=16_000,
                n_mels=80,
                encoder_dim=256,
                projector_hidden_dim=512,
                text_hidden_size=3072,
                subsampling_factor=4,
                conv_kernel_size=5,
                supports_omni_output=False,
            ),
            aliases=("phi-4-audio", "phi4_audio", "phi-4-multimodal-audio"),
        )
    )


_register_builtin_projectors()


def list_audio_projectors() -> tuple[str, ...]:
    """Return sorted canonical names of all registered audio projectors."""
    return tuple(sorted(AUDIO_PROJECTOR_REGISTRY.keys()))


def resolve_audio_projector_spec(name: str) -> AudioProjectorSpec:
    """Resolve a canonical name or alias to its ``AudioProjectorSpec``."""
    key = _normalize_name(name)
    canonical = _PROJECTOR_ALIASES.get(key)
    if canonical is None or canonical not in AUDIO_PROJECTOR_REGISTRY:
        supported = ", ".join(list_audio_projectors())
        raise KeyError(f"Unknown audio projector {name!r}. Supported: {supported}.")
    return AUDIO_PROJECTOR_REGISTRY[canonical]


def create_audio_projector(
    name: str,
    config: AudioProjectorConfig | None = None,
    weights: Mapping[str, np.ndarray] | None = None,
    *,
    seed: int = 0,
) -> BaseAudioProjector:
    """Instantiate a registered audio projector by name or alias."""
    spec = resolve_audio_projector_spec(name)
    eff_cfg = spec.default_config if config is None else config
    eff_weights = (
        init_projector_weights(eff_cfg, projector_cls=spec.projector_cls, seed=seed)
        if weights is None
        else weights
    )
    return spec.projector_cls(eff_cfg, eff_weights)


# --------------------------------------------------------------------------- #
# Discrete RVQ Audio Codec Projector (Mimi / EnCodec / SNAC / DAC)
# --------------------------------------------------------------------------- #


class DiscreteAudioCodecProjector:
    """Pure-NumPy projector bridging discrete RVQ audio codec tokens to LM embeddings.

    Wired directly to ``engine.audio_codecs`` to support uniform-rate RVQ codecs
    (``mimi``, ``encodec``, ``dac``) and hierarchical multi-scale codecs (``snac``).
    """

    def __init__(
        self,
        codec: str | AudioCodecSpec,
        codebooks: np.ndarray | Sequence[np.ndarray] | None = None,
        *,
        text_hidden_size: int | None = None,
        output_proj: np.ndarray | None = None,
        output_bias: np.ndarray | None = None,
        quantizer_weights: Sequence[float] | np.ndarray | None = None,
        num_codebooks: int | None = None,
        codebook_size: int | None = None,
        codebook_dim: int | None = None,
        seed: int = 0,
    ) -> None:
        base_spec = resolve_audio_codec_spec(codec)
        eff_num_cb = base_spec.num_codebooks if num_codebooks is None else int(num_codebooks)
        eff_cb_size = base_spec.codebook_size if codebook_size is None else int(codebook_size)
        eff_cb_dim = base_spec.codebook_dim if codebook_dim is None else int(codebook_dim)
        if (
            eff_num_cb != base_spec.num_codebooks
            or eff_cb_size != base_spec.codebook_size
            or eff_cb_dim != base_spec.codebook_dim
        ):
            ratios = (
                base_spec.scale_ratios[:eff_num_cb]
                if eff_num_cb <= len(base_spec.scale_ratios)
                else base_spec.scale_ratios
                + (base_spec.scale_ratios[-1],) * (eff_num_cb - len(base_spec.scale_ratios))
            )
            self.spec = AudioCodecSpec(
                name=base_spec.name,
                sample_rate=base_spec.sample_rate,
                frame_rate=base_spec.frame_rate,
                num_codebooks=eff_num_cb,
                codebook_size=eff_cb_size,
                codebook_dim=eff_cb_dim,
                scale_ratios=ratios,
                hierarchical=base_spec.hierarchical,
                aliases=base_spec.aliases,
            )
        else:
            self.spec = base_spec

        if codebooks is None:
            self.codebooks: np.ndarray | Sequence[np.ndarray] = init_synthetic_codebooks(
                self.spec,
                seed=seed,
            )
        else:
            self.codebooks = codebooks

        in_dim = (
            int(self.codebooks.shape[2])
            if isinstance(self.codebooks, np.ndarray) and self.codebooks.ndim == 3
            else int(np.asarray(self.codebooks[0]).shape[1])
        )
        if output_proj is not None:
            self.output_proj: np.ndarray | None = np.ascontiguousarray(output_proj, dtype=np.float32)
            self.text_hidden_size: int = int(self.output_proj.shape[0])
        elif text_hidden_size is not None and int(text_hidden_size) != in_dim:
            rng = np.random.default_rng(seed + 1)
            self.text_hidden_size = int(text_hidden_size)
            self.output_proj = (
                rng.standard_normal((self.text_hidden_size, in_dim)).astype(np.float32)
                * np.float32(0.05)
            )
        else:
            self.output_proj = None
            self.text_hidden_size = in_dim if text_hidden_size is None else int(text_hidden_size)

        self.output_bias: np.ndarray | None = (
            np.ascontiguousarray(output_bias, dtype=np.float32) if output_bias is not None else None
        )
        self.quantizer_weights = quantizer_weights

    def align_tokens(
        self,
        tokens: Sequence[np.ndarray | Sequence[int]],
        *,
        scale_ratios: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Align hierarchical multi-scale tokens (e.g. SNAC 1:2:4) onto the finest grid."""
        if (
            self.spec.name == "snac"
            and scale_ratios is None
            and len(tokens) == len(self.spec.scale_ratios)
        ):
            return upsample_snac_tokens(tokens, codebook_size=self.spec.codebook_size)
        ratios = (
            self.spec.scale_ratios[: len(tokens)]
            if scale_ratios is None
            else tuple(scale_ratios)
        )
        return align_multiscale_tokens(
            tokens,
            scale_ratios=ratios,
            codebook_size=self.spec.codebook_size,
        )

    def decode_to_embeddings(
        self,
        tokens: np.ndarray | Sequence[np.ndarray | Sequence[int]],
        *,
        weights: Sequence[float] | np.ndarray | None = None,
        scale_ratios: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Expand discrete RVQ tokens into summed codebook embeddings ``(n_frames, codebook_dim)``."""
        eff_weights = self.quantizer_weights if weights is None else weights
        return decode_rvq_tokens(
            tokens,
            self.codebooks,
            spec=self.spec,
            weights=eff_weights,
            scale_ratios=scale_ratios,
        )

    def encode_tokens(
        self,
        tokens: np.ndarray | Sequence[np.ndarray | Sequence[int]],
        *,
        weights: Sequence[float] | np.ndarray | None = None,
        scale_ratios: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Expand discrete RVQ tokens and project into LM embedding space ``(n_frames, text_hidden_size)``."""
        eff_weights = self.quantizer_weights if weights is None else weights
        return decode_rvq_tokens(
            tokens,
            self.codebooks,
            spec=self.spec,
            weights=eff_weights,
            scale_ratios=scale_ratios,
            output_proj=self.output_proj,
            output_bias=self.output_bias,
        )


def create_audio_codec_projector(
    codec: str | AudioCodecSpec,
    *,
    codebooks: np.ndarray | Sequence[np.ndarray] | None = None,
    text_hidden_size: int | None = None,
    output_proj: np.ndarray | None = None,
    output_bias: np.ndarray | None = None,
    quantizer_weights: Sequence[float] | np.ndarray | None = None,
    num_codebooks: int | None = None,
    codebook_size: int | None = None,
    codebook_dim: int | None = None,
    seed: int = 0,
) -> DiscreteAudioCodecProjector:
    """Create a ``DiscreteAudioCodecProjector`` for a registered discrete audio codec."""
    return DiscreteAudioCodecProjector(
        codec,
        codebooks=codebooks,
        text_hidden_size=text_hidden_size,
        output_proj=output_proj,
        output_bias=output_bias,
        quantizer_weights=quantizer_weights,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        codebook_dim=codebook_dim,
        seed=seed,
    )


# --------------------------------------------------------------------------- #
# Omni audio-token-to-waveform hook interface connecting to engine.tts / codecs
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OmniAudioDecodeResult:
    """Structured result returned by the Omni audio-token-to-waveform hook."""

    codec_tokens: tuple[int, ...]
    sample_rate: int
    waveform: np.ndarray | None
    wav_bytes: bytes | None = None
    backend: str = "none"
    rvq_embeddings: np.ndarray | None = None
    codec_name: str | None = None


def _load_tts_helpers() -> tuple[Callable[..., list[int]] | None, Callable[..., bytes] | None]:
    """Lazily import ``extract_audio_tokens`` and ``write_wav_pcm16`` from ``engine.tts``."""
    try:
        from engine.tts import extract_audio_tokens, write_wav_pcm16
    except ImportError:
        return None, None
    return extract_audio_tokens, write_wav_pcm16


@dataclass
class OmniAudioDecoderHook:
    """Hook bridging Omni LLM audio output tokens to ``engine.tts`` and ``engine.audio_codecs``."""

    audio_token_start: int
    codebook_size: int
    sample_rate: int = 24_000
    codec_decoder: Any | None = None
    codec_spec: AudioCodecSpec | str | None = None
    rvq_codebooks: np.ndarray | Sequence[np.ndarray] | None = None
    rvq_weights: Sequence[float] | np.ndarray | None = None
    rvq_scale_ratios: Sequence[int] | None = None
    rvq_output_proj: np.ndarray | None = None
    rvq_output_bias: np.ndarray | None = None

    def extract_tokens(self, token_ids: Sequence[int]) -> list[int]:
        extract_fn, _ = _load_tts_helpers()
        if extract_fn is not None:
            return extract_fn(token_ids, self.audio_token_start, self.codebook_size)
        end = self.audio_token_start + self.codebook_size
        return [int(t - self.audio_token_start) for t in token_ids if self.audio_token_start <= t < end]

    def decode_rvq_tokens(
        self,
        tokens: np.ndarray | Sequence[np.ndarray | Sequence[int]],
        *,
        return_wav: bool = False,
    ) -> OmniAudioDecodeResult:
        """Decode multi-codebook RVQ tokens via ``engine.audio_codecs.decode_rvq_tokens``."""
        if self.rvq_codebooks is None:
            raise ValueError("OmniAudioDecoderHook requires 'rvq_codebooks' to decode RVQ tokens.")
        spec = resolve_audio_codec_spec(self.codec_spec) if self.codec_spec is not None else None
        rvq_embs = decode_rvq_tokens(
            tokens,
            self.rvq_codebooks,
            spec=spec,
            weights=self.rvq_weights,
            scale_ratios=self.rvq_scale_ratios,
            output_proj=self.rvq_output_proj,
            output_bias=self.rvq_output_bias,
        )
        eff_sr = spec.sample_rate if spec is not None else self.sample_rate
        flat_tokens: list[int] = []
        if isinstance(tokens, np.ndarray):
            flat_tokens = [int(v) for v in tokens.ravel()]
        else:
            for level in tokens:
                flat_tokens.extend(int(v) for v in np.asarray(level).ravel())

        waveform: np.ndarray | None = None
        wav_bytes: bytes | None = None
        if self.codec_decoder is not None and callable(getattr(self.codec_decoder, "decode_embeddings", None)):
            waveform = np.asarray(self.codec_decoder.decode_embeddings(rvq_embs), dtype=np.float32)
            if return_wav:
                _, write_wav_fn = _load_tts_helpers()
                if write_wav_fn is not None:
                    wav_bytes = write_wav_fn(waveform, sample_rate=eff_sr)

        return OmniAudioDecodeResult(
            codec_tokens=tuple(flat_tokens),
            sample_rate=eff_sr,
            waveform=waveform,
            wav_bytes=wav_bytes,
            backend="engine.audio_codecs",
            rvq_embeddings=rvq_embs,
            codec_name=spec.name if spec is not None else None,
        )

    def decode_tokens(
        self,
        token_ids: Sequence[int],
        *,
        return_wav: bool = False,
    ) -> OmniAudioDecodeResult:
        codec_tokens = self.extract_tokens(token_ids)
        if not codec_tokens:
            return OmniAudioDecodeResult(
                codec_tokens=(),
                sample_rate=self.sample_rate,
                waveform=None,
                wav_bytes=None,
                backend="none",
            )
        if self.codec_decoder is None:
            if self.rvq_codebooks is not None:
                return self.decode_rvq_tokens(
                    np.asarray([codec_tokens], dtype=np.int64),
                    return_wav=return_wav,
                )
            return OmniAudioDecodeResult(
                codec_tokens=tuple(codec_tokens),
                sample_rate=self.sample_rate,
                waveform=None,
                wav_bytes=None,
                backend="none",
            )
        waveform = np.asarray(self.codec_decoder.decode_tokens(codec_tokens), dtype=np.float32)
        wav_bytes: bytes | None = None
        if return_wav:
            _, write_wav_fn = _load_tts_helpers()
            if write_wav_fn is not None:
                wav_bytes = write_wav_fn(waveform, sample_rate=self.sample_rate)
        return OmniAudioDecodeResult(
            codec_tokens=tuple(codec_tokens),
            sample_rate=self.sample_rate,
            waveform=waveform,
            wav_bytes=wav_bytes,
            backend="engine.tts",
        )


def decode_omni_audio_tokens(
    token_ids: Sequence[int],
    *,
    audio_token_start: int,
    codebook_size: int,
    decoder: Any | None = None,
    sample_rate: int = 24_000,
    return_wav: bool = False,
) -> OmniAudioDecodeResult:
    """Convenience wrapper around ``OmniAudioDecoderHook.decode_tokens``."""
    hook = OmniAudioDecoderHook(
        audio_token_start=audio_token_start,
        codebook_size=codebook_size,
        sample_rate=sample_rate,
        codec_decoder=decoder,
    )
    return hook.decode_tokens(token_ids, return_wav=return_wav)


def concat_audio_text_embeddings(
    text_embeds: np.ndarray,
    audio_embeds: np.ndarray,
    *,
    insert_index: int | None = None,
) -> np.ndarray:
    """Concatenate projected audio embeddings ``(N_a, D)`` with text embeddings ``(N_t, D)``.

    When ``insert_index`` is ``None`` or ``<= 0``, audio embeddings are prepended.
    When ``insert_index >= N_t``, audio embeddings are appended.
    Returns a contiguous ``float32`` array of shape ``(N_t + N_a, D)``.
    """
    txt = np.asarray(text_embeds, dtype=np.float32)
    aud = np.asarray(audio_embeds, dtype=np.float32)
    if txt.ndim != 2 or aud.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got text={txt.shape}, audio={aud.shape}.")
    if txt.shape[1] != aud.shape[1]:
        raise ValueError(
            f"Hidden size mismatch: text_embeds dim={txt.shape[1]} != audio_embeds dim={aud.shape[1]}."
        )
    if aud.shape[0] == 0:
        return np.ascontiguousarray(txt, dtype=np.float32)
    if txt.shape[0] == 0:
        return np.ascontiguousarray(aud, dtype=np.float32)
    if insert_index is None or insert_index <= 0:
        return np.ascontiguousarray(np.concatenate([aud, txt], axis=0), dtype=np.float32)
    if insert_index >= txt.shape[0]:
        return np.ascontiguousarray(np.concatenate([txt, aud], axis=0), dtype=np.float32)
    return np.ascontiguousarray(
        np.concatenate([txt[:insert_index], aud, txt[insert_index:]], axis=0),
        dtype=np.float32,
    )


__all__ = (
    "AUDIO_CODECS",
    "AUDIO_PROJECTOR_REGISTRY",
    "SUPPORTED_SAMPLE_RATES",
    "AudioCodecSpec",
    "AudioFrontendParams",
    "AudioProjectorConfig",
    "AudioProjectorSpec",
    "BaseAudioProjector",
    "ConformerAudioProjector",
    "DiscreteAudioCodecProjector",
    "LfmAudioProjector",
    "OmniAudioDecodeResult",
    "OmniAudioDecoderHook",
    "Phi4AudioProjector",
    "Qwen25OmniAudioProjector",
    "UltravoxAudioProjector",
    "WhisperStyleAudioProjector",
    "align_multiscale_tokens",
    "concat_audio_text_embeddings",
    "create_audio_codec_projector",
    "create_audio_projector",
    "decode_omni_audio_tokens",
    "decode_rvq_tokens",
    "expected_projected_frames",
    "init_projector_weights",
    "init_synthetic_codebooks",
    "list_audio_codecs",
    "list_audio_projectors",
    "preprocess_audio_features",
    "register_audio_projector",
    "resolve_audio_codec_spec",
    "resolve_audio_projector_spec",
    "upsample_snac_tokens",
)
