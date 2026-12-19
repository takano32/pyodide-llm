"""Codec language-model TTS decoder (T122).

Pure NumPy implementation of Conv1D (standard, depthwise, dilated, grouped),
ConvNeXt-1D backbone blocks, Vocos/WavTokenizer ISTFT head, audio token
extraction, and PCM16 WAV serialization. Supports both OuteTTS
(OuteAI/OuteTTS-0.2-500M, OuteAI/Llama-OuteTTS-1.0-1B) and Apache-2.0/MIT
Vocos/WavTokenizer codec LMs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_np_any: Any = np
_EINSUM: Callable[..., NDArray[Any]] = _np_any.einsum

from engine.audio_projectors import (
    OmniAudioDecodeResult,
    OmniAudioDecoderHook,
    decode_omni_audio_tokens,
)
from engine.audio_projectors import (
    extract_audio_tokens as extract_audio_tokens,
)
from engine.audio_projectors import (
    write_wav_pcm16 as write_wav_pcm16,
)


def gelu(x: NDArray[Any]) -> NDArray[Any]:
    """Fast GELU activation (tanh approximation)."""
    x = np.asarray(x, dtype=np.float32)
    c = np.float32(np.sqrt(2.0 / np.pi))
    return np.float32(0.5) * x * (
        np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x))
    )


def layer_norm_1d(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any],
    eps: float = 1e-6,
) -> NDArray[Any]:
    """Channel-wise LayerNorm over (C, L) tensor."""
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=0, keepdims=True)
    normed = (x - mean) / np.sqrt(var + np.float32(eps))
    return normed * weight[:, None] + bias[:, None]


def conv1d_im2col(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> NDArray[Any]:
    """1D convolution for (C_in, L) input and (C_out, C_in // groups, K) weight."""
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    c_in, length = x.shape
    c_out, c_in_g, k = weight.shape
    if c_in % groups != 0 or c_out % groups != 0 or c_in // groups != c_in_g:
        raise ValueError(
            f"Incompatible conv1d shapes: x={x.shape}, weight={weight.shape}, groups={groups}"
        )

    x_pad = np.pad(x, ((0, 0), (padding, padding)), mode="constant") if padding > 0 else x

    eff_k = (k - 1) * dilation + 1
    l_pad = x_pad.shape[1]
    l_out = (l_pad - eff_k) // stride + 1
    if l_out <= 0:
        raise ValueError(f"Non-positive output length {l_out} for input length {length}")

    # Build index matrix of shape (k, l_out)
    starts = np.arange(l_out, dtype=np.intp) * stride
    offsets = np.arange(k, dtype=np.intp) * dilation
    idx = starts[None, :] + offsets[:, None]  # (k, l_out)

    # cols: (c_in, k, l_out)
    cols = x_pad[:, idx]

    if groups == 1:
        w_mat = weight.reshape(c_out, c_in * k)
        c_mat = cols.reshape(c_in * k, l_out)
        out = w_mat @ c_mat
    elif groups == c_in == c_out:
        # Depthwise Conv1D: weight is (C, 1, K)
        out = _EINSUM("ck,ckl->cl", weight[:, 0, :], cols)
    else:
        c_out_g = c_out // groups
        out = np.empty((c_out, l_out), dtype=np.float32)
        for g in range(groups):
            w_g = weight[g * c_out_g : (g + 1) * c_out_g].reshape(c_out_g, c_in_g * k)
            c_g = cols[g * c_in_g : (g + 1) * c_in_g].reshape(c_in_g * k, l_out)
            out[g * c_out_g : (g + 1) * c_out_g] = w_g @ c_g

    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float32)[:, None]
    return out.astype(np.float32, copy=False)


def hann_window_periodic(length: int) -> NDArray[Any]:
    """Periodic Hann window matching torch.hann_window(length, periodic=True)."""
    n = np.arange(length, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)).astype(np.float32)


def istft(
    mag: NDArray[Any],
    phase: NDArray[Any],
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    window: NDArray[Any] | None = None,
    center: bool = True,
) -> NDArray[Any]:
    """Inverse STFT with overlap-add synthesis from magnitude and phase (n_fft//2+1, T)."""
    mag = np.asarray(mag, dtype=np.float32)
    phase = np.asarray(phase, dtype=np.float32)
    n_bins, n_frames = mag.shape
    if n_bins != n_fft // 2 + 1:
        raise ValueError(f"Expected {n_fft // 2 + 1} frequency bins, got {n_bins}")

    win_len = n_fft if win_length is None else win_length
    win = hann_window_periodic(win_len) if window is None else np.asarray(window, dtype=np.float32)
    if win.shape[0] < n_fft:
        pad_left = (n_fft - win.shape[0]) // 2
        pad_right = n_fft - win.shape[0] - pad_left
        win = np.pad(win, (pad_left, pad_right), mode="constant")

    spec = mag * (np.cos(phase) + 1j * np.sin(phase))
    frames = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32)  # (n_fft, T)
    frames *= win[:, None]

    out_len = (n_frames - 1) * hop_length + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    win_sq_sum = np.zeros(out_len, dtype=np.float32)
    win_sq = win * win

    for t in range(n_frames):
        pos = t * hop_length
        y[pos : pos + n_fft] += frames[:, t]
        win_sq_sum[pos : pos + n_fft] += win_sq

    nonzero = win_sq_sum > np.float32(1e-8)
    y[nonzero] /= win_sq_sum[nonzero]

    if center:
        pad = n_fft // 2
        if out_len > 2 * pad:
            y = y[pad:-pad]
    return y


@dataclass
class ConvNeXtBlock1D:
    """Vocos / WavTokenizer ConvNeXt-1D residual block."""

    dwconv_weight: NDArray[Any]  # (C, 1, K)
    dwconv_bias: NDArray[Any]  # (C,)
    norm_weight: NDArray[Any]  # (C,)
    norm_bias: NDArray[Any]  # (C,)
    pwconv1_weight: NDArray[Any]  # (H, C)
    pwconv1_bias: NDArray[Any]  # (H,)
    pwconv2_weight: NDArray[Any]  # (C, H)
    pwconv2_bias: NDArray[Any]  # (C,)
    gamma: NDArray[Any] | None = None  # (C,)

    def __call__(self, x: NDArray[Any]) -> NDArray[Any]:
        residual = x
        k = self.dwconv_weight.shape[2]
        h = conv1d_im2col(
            x,
            self.dwconv_weight,
            self.dwconv_bias,
            stride=1,
            padding=k // 2,
            groups=x.shape[0],
        )
        h = layer_norm_1d(h, self.norm_weight, self.norm_bias)
        h = self.pwconv1_weight @ h + self.pwconv1_bias[:, None]
        h = gelu(h)
        h = self.pwconv2_weight @ h + self.pwconv2_bias[:, None]
        if self.gamma is not None:
            h = h * self.gamma[:, None]
        return residual + h


@dataclass
class VocosCodecDecoder:
    """Vocos / WavTokenizer audio codec token decoder."""

    codebook: NDArray[Any]  # (V, D_in)
    embed_weight: NDArray[Any]  # (C, D_in, K)
    embed_bias: NDArray[Any]  # (C,)
    norm_in_weight: NDArray[Any]  # (C,)
    norm_in_bias: NDArray[Any]  # (C,)
    blocks: Sequence[ConvNeXtBlock1D]
    norm_out_weight: NDArray[Any]  # (C,)
    norm_out_bias: NDArray[Any]  # (C,)
    head_weight: NDArray[Any]  # (n_fft + 2, C)
    head_bias: NDArray[Any]  # (n_fft + 2,)
    n_fft: int = 1024
    hop_length: int = 256
    sample_rate: int = 24000
    max_mag: float = 1e2

    def decode_tokens(self, tokens: Sequence[int] | NDArray[Any]) -> NDArray[Any]:
        idx = np.asarray(tokens, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("tokens must be a non-empty 1D sequence")
        # (T, D_in) -> (D_in, T)
        x = self.codebook[idx].T.astype(np.float32, copy=False)
        k = self.embed_weight.shape[2]
        x = conv1d_im2col(x, self.embed_weight, self.embed_bias, stride=1, padding=k // 2)
        x = layer_norm_1d(x, self.norm_in_weight, self.norm_in_bias)
        for blk in self.blocks:
            x = blk(x)
        x = layer_norm_1d(x, self.norm_out_weight, self.norm_out_bias)
        spec_raw = self.head_weight @ x + self.head_bias[:, None]  # (n_fft + 2, T)
        n_bins = self.n_fft // 2 + 1
        mag = np.exp(np.clip(spec_raw[:n_bins], -10.0, 10.0))
        mag = np.minimum(mag, np.float32(self.max_mag))
        phase = spec_raw[n_bins:]
        audio = istft(mag, phase, n_fft=self.n_fft, hop_length=self.hop_length, center=True)
        return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)

    def make_omni_hook(
        self,
        audio_token_start: int,
        codebook_size: int,
    ) -> OmniAudioDecoderHook:
        """Create an ``OmniAudioDecoderHook`` bound to this decoder instance."""
        return OmniAudioDecoderHook(
            audio_token_start=audio_token_start,
            codebook_size=codebook_size,
            sample_rate=self.sample_rate,
            codec_decoder=self,
        )


def create_omni_decoder_hook(
    audio_token_start: int,
    codebook_size: int,
    *,
    decoder: VocosCodecDecoder | None = None,
    sample_rate: int = 24000,
) -> OmniAudioDecoderHook:
    """Construct an ``OmniAudioDecoderHook`` backed by ``engine.tts``."""
    eff_sr = decoder.sample_rate if decoder is not None else sample_rate
    return OmniAudioDecoderHook(
        audio_token_start=audio_token_start,
        codebook_size=codebook_size,
        sample_rate=eff_sr,
        codec_decoder=decoder,
    )


def decode_omni_tokens(
    token_ids: Sequence[int],
    audio_token_start: int,
    codebook_size: int,
    *,
    decoder: VocosCodecDecoder | None = None,
    sample_rate: int = 24000,
    return_wav: bool = False,
) -> OmniAudioDecodeResult:
    """Decode Omni LLM audio output tokens via ``engine.audio_projectors.decode_omni_audio_tokens``."""
    eff_sr = decoder.sample_rate if decoder is not None else sample_rate
    return decode_omni_audio_tokens(
        token_ids,
        audio_token_start=audio_token_start,
        codebook_size=codebook_size,
        decoder=decoder,
        sample_rate=eff_sr,
        return_wav=return_wav,
    )
