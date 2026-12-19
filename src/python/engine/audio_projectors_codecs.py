"""Discrete RVQ audio codec projector and Omni audio-token-to-waveform hook.

Split from ``engine.audio_projectors`` to keep module responsibilities focused
and file sizes maintainable (T3161.1.2).
"""
from __future__ import annotations

import io
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.audio_codecs import (
    AudioCodecSpec,
    align_multiscale_tokens,
    decode_rvq_tokens,
    init_synthetic_codebooks,
    resolve_audio_codec_spec,
    upsample_snac_tokens,
)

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
        codebooks: NDArray[Any] | Sequence[NDArray[Any]] | None = None,
        *,
        text_hidden_size: int | None = None,
        output_proj: NDArray[Any] | None = None,
        output_bias: NDArray[Any] | None = None,
        quantizer_weights: Sequence[float] | NDArray[Any] | None = None,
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
            self.codebooks: NDArray[Any] | Sequence[NDArray[Any]] = init_synthetic_codebooks(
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
            self.output_proj: NDArray[Any] | None = np.ascontiguousarray(output_proj, dtype=np.float32)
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

        self.output_bias: NDArray[Any] | None = (
            np.ascontiguousarray(output_bias, dtype=np.float32) if output_bias is not None else None
        )
        self.quantizer_weights = quantizer_weights

    def align_tokens(
        self,
        tokens: Sequence[NDArray[Any] | Sequence[int]],
        *,
        scale_ratios: Sequence[int] | None = None,
    ) -> NDArray[Any]:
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
        tokens: NDArray[Any] | Sequence[NDArray[Any] | Sequence[int]],
        *,
        weights: Sequence[float] | NDArray[Any] | None = None,
        scale_ratios: Sequence[int] | None = None,
    ) -> NDArray[Any]:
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
        tokens: NDArray[Any] | Sequence[NDArray[Any] | Sequence[int]],
        *,
        weights: Sequence[float] | NDArray[Any] | None = None,
        scale_ratios: Sequence[int] | None = None,
    ) -> NDArray[Any]:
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
    codebooks: NDArray[Any] | Sequence[NDArray[Any]] | None = None,
    text_hidden_size: int | None = None,
    output_proj: NDArray[Any] | None = None,
    output_bias: NDArray[Any] | None = None,
    quantizer_weights: Sequence[float] | NDArray[Any] | None = None,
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
    waveform: NDArray[Any] | None
    wav_bytes: bytes | None = None
    backend: str = "none"
    rvq_embeddings: NDArray[Any] | None = None
    codec_name: str | None = None


def extract_audio_tokens(
    token_ids: Sequence[int],
    audio_token_start: int,
    codebook_size: int,
) -> list[int]:
    """Filter LM token IDs to codec indices in [0, codebook_size)."""
    end = audio_token_start + codebook_size
    return [int(t - audio_token_start) for t in token_ids if audio_token_start <= t < end]


def write_wav_pcm16(waveform: NDArray[Any], sample_rate: int = 24000) -> bytes:
    """Encode a 1D float32 waveform in [-1, 1] as 16-bit mono PCM WAV bytes."""
    wf = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(wf * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@dataclass
class OmniAudioDecoderHook:
    """Hook bridging Omni LLM audio output tokens to ``engine.tts`` and ``engine.audio_codecs``."""

    audio_token_start: int
    codebook_size: int
    sample_rate: int = 24_000
    codec_decoder: Any | None = None
    codec_spec: AudioCodecSpec | str | None = None
    rvq_codebooks: NDArray[Any] | Sequence[NDArray[Any]] | None = None
    rvq_weights: Sequence[float] | NDArray[Any] | None = None
    rvq_scale_ratios: Sequence[int] | None = None
    rvq_output_proj: NDArray[Any] | None = None
    rvq_output_bias: NDArray[Any] | None = None

    def extract_tokens(self, token_ids: Sequence[int]) -> list[int]:
        return extract_audio_tokens(token_ids, self.audio_token_start, self.codebook_size)

    def decode_rvq_tokens(
        self,
        tokens: NDArray[Any] | Sequence[NDArray[Any] | Sequence[int]],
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

        waveform: NDArray[Any] | None = None
        wav_bytes: bytes | None = None
        if self.codec_decoder is not None and callable(getattr(self.codec_decoder, "decode_embeddings", None)):
            waveform = np.asarray(self.codec_decoder.decode_embeddings(rvq_embs), dtype=np.float32)
            if return_wav:
                wav_bytes = write_wav_pcm16(waveform, sample_rate=eff_sr)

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
            wav_bytes = write_wav_pcm16(waveform, sample_rate=self.sample_rate)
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
    text_embeds: NDArray[Any],
    audio_embeds: NDArray[Any],
    *,
    insert_index: int | None = None,
) -> NDArray[Any]:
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
