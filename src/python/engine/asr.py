"""T958.1.2, T958.1.3 & T1237: Pure-NumPy offline Whisper / Moonshine Encoder-Decoder ASR engine,
silence/noise VAD gating, >30s chunking & repetition hallucination suppression,
timestamp token decoding, `.srt` / `.vtt` subtitle formatting, and T955 translation handoff.

Post-processing, hallucination suppression, and SRT/VTT helpers live in ``engine.asr_postprocess``
and are re-exported here for backwards compatibility.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from convert.families.whisper import whisper_log_mel_spectrogram
from numpy.typing import NDArray

from engine.asr_postprocess import (
    DEFAULT_COMPRESSION_RATIO_THRESHOLD as DEFAULT_COMPRESSION_RATIO_THRESHOLD,
)
from engine.asr_postprocess import (
    AsrSegment as AsrSegment,
)
from engine.asr_postprocess import (
    AsrTranscript as AsrTranscript,
)
from engine.asr_postprocess import (
    decode_timestamp_segments as decode_timestamp_segments,
)
from engine.asr_postprocess import (
    deduplicate_overlap_segments as deduplicate_overlap_segments,
)
from engine.asr_postprocess import (
    format_srt as format_srt,
)
from engine.asr_postprocess import (
    format_vtt as format_vtt,
)
from engine.asr_postprocess import (
    handoff_to_structured_translation as handoff_to_structured_translation,
)
from engine.asr_postprocess import (
    postprocess_asr_segments as postprocess_asr_segments,
)
from engine.asr_postprocess import (
    postprocess_asr_text as postprocess_asr_text,
)
from engine.asr_postprocess import (
    restore_asr_punctuation as restore_asr_punctuation,
)
from engine.asr_postprocess import (
    strip_asr_fillers as strip_asr_fillers,
)
from engine.asr_postprocess import (
    suppress_hallucinated_text as suppress_hallucinated_text,
)
from engine.asr_postprocess import (
    text_compression_ratio as text_compression_ratio,
)
from engine.asr_postprocess import (
    validate_subtitles as validate_subtitles,
)

MAX_CHUNK_SECONDS: float = 30.0
DEFAULT_CHUNK_OVERLAP_SECONDS: float = 1.0
DEFAULT_SILENCE_RMS_THRESHOLD: float = 0.008
DEFAULT_NOISE_FLATNESS_THRESHOLD: float = 0.50
DEFAULT_NOISE_CV_THRESHOLD: float = 0.25


@dataclass(frozen=True)
class AsrConfig:
    arch: str = "whisper"
    d_model: int = 384
    encoder_layers: int = 4
    decoder_layers: int = 4
    encoder_attention_heads: int = 6
    decoder_attention_heads: int = 6
    encoder_ffn_dim: int = 1536
    decoder_ffn_dim: int = 1536
    vocab_size: int = 51865
    num_mel_bins: int = 80
    max_source_positions: int = 1500
    max_target_positions: int = 448
    bos_token_id: int = 50258
    eos_token_id: int = 50257
    pad_token_id: int = 50257
    timestamp_begin_id: int = 50364


# ------------------------------------------------------------------ Silence / Noise VAD & Chunking (T1237)


def is_silent_or_noise(
    samples: NDArray[Any],
    sample_rate: int,
    *,
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
    noise_flatness_threshold: float = DEFAULT_NOISE_FLATNESS_THRESHOLD,
    noise_cv_threshold: float = DEFAULT_NOISE_CV_THRESHOLD,
    min_active_ratio: float = 0.05,
) -> tuple[bool, str]:
    """Detect pure silence or stationary broadband noise to prevent Whisper hallucination loops (T1237)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return True, "empty"
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < silence_rms_threshold:
        return True, "silence"

    frame_len = max(1, int(round(sample_rate * 0.02)))
    n_frames = max(1, arr.size // frame_len)
    trimmed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms: NDArray[Any] = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    active_ratio = float(np.mean(frame_rms >= silence_rms_threshold))
    if active_ratio < min_active_ratio:
        return True, "silence"

    if n_frames >= 4:
        mean_frms = float(np.mean(frame_rms))
        cv = float(np.std(frame_rms)) / max(mean_frms, 1e-8)
        n_fft = min(2048, arr.size)
        power = np.abs(np.fft.rfft(arr[:n_fft])) ** 2 + 1e-12
        flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power))
        if flatness >= noise_flatness_threshold and cv <= noise_cv_threshold:
            return True, "broadband_noise"

    return False, "speech"


def chunk_audio_samples(
    samples: NDArray[Any],
    sample_rate: int,
    *,
    chunk_seconds: float = MAX_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_CHUNK_OVERLAP_SECONDS,
) -> list[tuple[float, NDArray[Any]]]:
    """Split >30s audio into overlapping `(offset_sec, chunk_pcm)` windows (T1237)."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if chunk_seconds <= 0:
        raise ValueError(f"chunk_seconds must be positive, got {chunk_seconds}")
    if overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
        raise ValueError(f"overlap_seconds ({overlap_seconds}) must be in [0, chunk_seconds={chunk_seconds})")

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return []
    chunk_len = max(1, int(round(chunk_seconds * sample_rate)))
    if arr.size <= chunk_len:
        return [(0.0, arr)]

    step_len = max(1, int(round((chunk_seconds - overlap_seconds) * sample_rate)))
    chunks: list[tuple[float, NDArray[Any]]] = []
    pos = 0
    while pos < arr.size:
        end = min(arr.size, pos + chunk_len)
        chunks.append((round(pos / float(sample_rate), 3), arr[pos:end]))
        if end >= arr.size:
            break
        pos += step_len
    return chunks


def detect_token_repetition_loop(
    token_ids: Sequence[int],
    *,
    timestamp_begin_id: int | None = None,
    max_ngram: int = 8,
    max_repeats: int = 3,
) -> int | None:
    """Return repeated n-gram length when trailing non-timestamp tokens repeat >= `max_repeats` times."""
    if max_repeats < 2 or max_ngram < 1:
        return None
    content = [int(t) for t in token_ids if timestamp_begin_id is None or int(t) < timestamp_begin_id]
    n = len(content)
    if n < max_repeats:
        return None
    upper = min(max_ngram, n // max_repeats)
    for k in range(1, upper + 1):
        pattern = content[n - k : n]
        matched = True
        for r in range(2, max_repeats + 1):
            if content[n - r * k : n - (r - 1) * k] != pattern:
                matched = False
                break
        if matched:
            return k
    return None


def _layer_norm(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None, eps: float = 1e-5) -> NDArray[Any]:
    arr = np.asarray(x, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True)
    var = np.mean((arr - mean) ** 2, axis=-1, keepdims=True)
    normed = (arr - mean) / np.sqrt(var + np.float32(eps))
    out = normed * weight
    if bias is not None:
        out = out + bias
    return out.astype(np.float32, copy=False)


def _gelu(x: NDArray[Any]) -> NDArray[Any]:
    return (0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))).astype(np.float32)


def _linear(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None) -> NDArray[Any]:
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out.astype(np.float32, copy=False)


def _conv1d(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None, *, stride: int = 1, padding: int = 1) -> NDArray[Any]:
    """Pure-NumPy 1D convolution: x `(in_ch, T)`, weight `(out_ch, in_ch, K)` -> `(out_ch, T_out)`."""
    in_ch, _seq_len = x.shape
    out_ch, w_in, kernel = weight.shape
    if w_in != in_ch:
        raise ValueError(f"conv1d channel mismatch: x={in_ch} vs weight={w_in}")
    padded = np.pad(x, ((0, 0), (padding, padding)), mode="constant") if padding > 0 else x
    out_len = max(1, (padded.shape[1] - kernel) // stride + 1)
    # Build im2col patches (out_len, in_ch * kernel)
    patches = np.empty((out_len, in_ch * kernel), dtype=np.float32)
    for t in range(out_len):
        s = t * stride
        patches[t] = padded[:, s : s + kernel].reshape(-1)
    w_flat = weight.reshape(out_ch, in_ch * kernel)
    y = (w_flat @ patches.T).astype(np.float32)
    if bias is not None:
        y = y + bias[:, None]
    return y


def _mha(
    q_in: NDArray[Any],
    kv_in: NDArray[Any],
    weights: Mapping[str, NDArray[Any]],
    prefix: str,
    n_heads: int,
    *,
    causal: bool = False,
) -> NDArray[Any]:
    t_q, d_model = q_in.shape
    t_kv = kv_in.shape[0]
    head_dim = d_model // n_heads
    q = _linear(q_in, weights[f"{prefix}.q_proj.weight"], weights.get(f"{prefix}.q_proj.bias"))
    k = _linear(kv_in, weights[f"{prefix}.k_proj.weight"], weights.get(f"{prefix}.k_proj.bias"))
    v = _linear(kv_in, weights[f"{prefix}.v_proj.weight"], weights.get(f"{prefix}.v_proj.bias"))

    qh = q.reshape(t_q, n_heads, head_dim).transpose(1, 0, 2)  # (H, T_q, D)
    kh = k.reshape(t_kv, n_heads, head_dim).transpose(1, 0, 2)  # (H, T_kv, D)
    vh = v.reshape(t_kv, n_heads, head_dim).transpose(1, 0, 2)  # (H, T_kv, D)

    scores = (qh @ kh.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(head_dim)))
    if causal and t_q > 1:
        mask = np.triu(np.full((t_q, t_kv), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ctx = (probs @ vh).transpose(1, 0, 2).reshape(t_q, d_model)
    return _linear(ctx, weights[f"{prefix}.out_proj.weight"], weights.get(f"{prefix}.out_proj.bias"))


def _sinusoidal_positions(length: int, d_model: int) -> NDArray[Any]:
    pos = np.arange(length, dtype=np.float32)[:, None]
    half = d_model // 2
    div = np.exp(np.arange(half, dtype=np.float32) * (-math.log(10000.0) / max(half - 1, 1)))
    angles = pos * div[None, :]
    out = np.zeros((length, d_model), dtype=np.float32)
    out[:, :half] = np.sin(angles)
    out[:, half : half * 2] = np.cos(angles)
    return out


class AsrModel:
    """Pure-NumPy Whisper / Moonshine Encoder-Decoder ASR model (T958.1.2, T1237)."""

    def __init__(self, cfg: AsrConfig, weights: Mapping[str, NDArray[Any]]) -> None:
        self.cfg = cfg
        self.weights = weights

    def encode(self, features: NDArray[Any]) -> NDArray[Any]:
        """Run the Audio Encoder over log-Mel `(n_mels, T)` (Whisper) or `(C, T)` (Moonshine) -> `(T_enc, d_model)`."""
        if self.cfg.arch == "whisper":
            h = _gelu(
                _conv1d(
                    features,
                    self.weights["encoder.conv1.weight"],
                    self.weights.get("encoder.conv1.bias"),
                    stride=1,
                    padding=1,
                )
            )
            h = _gelu(
                _conv1d(
                    h,
                    self.weights["encoder.conv2.weight"],
                    self.weights.get("encoder.conv2.bias"),
                    stride=2,
                    padding=1,
                )
            )
            x = h.T  # (T_enc, d_model)
        else:
            w_front = self.weights["encoder.frontend.weight"]
            if w_front.ndim == 3:
                x = _gelu(_conv1d(features, w_front, self.weights.get("encoder.frontend.bias"), stride=2, padding=1)).T
            else:
                x = _gelu(_linear(features.T, w_front, self.weights.get("encoder.frontend.bias")))

        t_enc = x.shape[0]
        pos_emb = self.weights.get("encoder.embed_positions.weight")
        if pos_emb is not None and pos_emb.shape[0] >= t_enc:
            x = x + pos_emb[:t_enc]
        else:
            x = x + _sinusoidal_positions(t_enc, self.cfg.d_model)

        for i in range(self.cfg.encoder_layers):
            p = f"encoder.layers.{i}"
            residual = x
            x_ln = _layer_norm(x, self.weights[f"{p}.self_attn_layer_norm.weight"], self.weights.get(f"{p}.self_attn_layer_norm.bias"))
            x = residual + _mha(x_ln, x_ln, self.weights, f"{p}.self_attn", self.cfg.encoder_attention_heads, causal=False)

            residual = x
            x_ln = _layer_norm(x, self.weights[f"{p}.final_layer_norm.weight"], self.weights.get(f"{p}.final_layer_norm.bias"))
            ff = _gelu(_linear(x_ln, self.weights[f"{p}.fc1.weight"], self.weights.get(f"{p}.fc1.bias")))
            x = residual + _linear(ff, self.weights[f"{p}.fc2.weight"], self.weights.get(f"{p}.fc2.bias"))

        return _layer_norm(x, self.weights["encoder.layer_norm.weight"], self.weights.get("encoder.layer_norm.bias"))

    def decode_logits(self, token_ids: Sequence[int], encoder_hidden: NDArray[Any]) -> NDArray[Any]:
        """Run the Cross-Attention Decoder over `token_ids` and return next-token logits `(vocab_size,)`."""
        ids = np.asarray(token_ids, dtype=np.int64)
        t_dec = ids.shape[0]
        x = self.weights["decoder.embed_tokens.weight"][ids]
        pos_emb = self.weights.get("decoder.embed_positions.weight")
        if pos_emb is not None and pos_emb.shape[0] >= t_dec:
            x = x + pos_emb[:t_dec]
        else:
            x = x + _sinusoidal_positions(t_dec, self.cfg.d_model)

        for i in range(self.cfg.decoder_layers):
            p = f"decoder.layers.{i}"
            # Causal self-attention
            residual = x
            x_ln = _layer_norm(x, self.weights[f"{p}.self_attn_layer_norm.weight"], self.weights.get(f"{p}.self_attn_layer_norm.bias"))
            x = residual + _mha(x_ln, x_ln, self.weights, f"{p}.self_attn", self.cfg.decoder_attention_heads, causal=True)

            # Cross-attention over Audio Encoder states
            residual = x
            x_ln = _layer_norm(x, self.weights[f"{p}.encoder_attn_layer_norm.weight"], self.weights.get(f"{p}.encoder_attn_layer_norm.bias"))
            x = residual + _mha(x_ln, encoder_hidden, self.weights, f"{p}.encoder_attn", self.cfg.decoder_attention_heads, causal=False)

            # FFN
            residual = x
            x_ln = _layer_norm(x, self.weights[f"{p}.final_layer_norm.weight"], self.weights.get(f"{p}.final_layer_norm.bias"))
            ff = _gelu(_linear(x_ln, self.weights[f"{p}.fc1.weight"], self.weights.get(f"{p}.fc1.bias")))
            x = residual + _linear(ff, self.weights[f"{p}.fc2.weight"], self.weights.get(f"{p}.fc2.bias"))

        h_final = _layer_norm(x, self.weights["decoder.layer_norm.weight"], self.weights.get("decoder.layer_norm.bias"))
        return _linear(h_final[-1], self.weights["proj_out.weight"])

    def _transcribe_single_chunk(
        self,
        samples: NDArray[Any],
        sample_rate: int,
        token_to_text: Callable[[int], str],
        *,
        max_tokens: int,
        initial_tokens: Sequence[int] | None,
        timestamp_resolution_sec: float,
        suppress_silence: bool,
        silence_rms_threshold: float,
        max_repeat_ngram: int,
        max_repeats: int,
    ) -> tuple[list[AsrSegment], list[int]]:
        if suppress_silence:
            silent, _reason = is_silent_or_noise(
                samples,
                sample_rate,
                silence_rms_threshold=silence_rms_threshold,
            )
            if silent:
                return [], []

        mel = whisper_log_mel_spectrogram(samples, sample_rate, n_mels=self.cfg.num_mel_bins)
        enc = self.encode(mel)

        seq = list(initial_tokens) if initial_tokens is not None else [self.cfg.bos_token_id]
        generated: list[int] = []
        for _ in range(max_tokens):
            logits = self.decode_logits(seq, enc)
            next_id = int(np.argmax(logits))
            if next_id == self.cfg.eos_token_id:
                break
            seq.append(next_id)
            generated.append(next_id)
            loop_k = detect_token_repetition_loop(
                generated,
                timestamp_begin_id=self.cfg.timestamp_begin_id,
                max_ngram=max_repeat_ngram,
                max_repeats=max_repeats,
            )
            if loop_k is not None:
                # Trim the redundant trailing repetition while keeping the first occurrence.
                trim_count = loop_k * (max_repeats - 1)
                removed = 0
                while generated and removed < trim_count:
                    tok = generated.pop()
                    if tok < self.cfg.timestamp_begin_id:
                        removed += 1
                break

        segments = decode_timestamp_segments(
            generated,
            token_to_text,
            timestamp_begin_id=self.cfg.timestamp_begin_id,
            timestamp_resolution_sec=timestamp_resolution_sec,
            eos_token_id=self.cfg.eos_token_id,
            fallback_duration_sec=max(0.5, len(samples) / float(max(sample_rate, 1))),
        )
        return deduplicate_overlap_segments(segments), generated

    def transcribe(
        self,
        samples: NDArray[Any],
        sample_rate: int,
        token_to_text: Callable[[int], str],
        *,
        max_tokens: int = 128,
        initial_tokens: Sequence[int] | None = None,
        timestamp_resolution_sec: float = 0.02,
        chunk_seconds: float = MAX_CHUNK_SECONDS,
        overlap_seconds: float = DEFAULT_CHUNK_OVERLAP_SECONDS,
        suppress_silence: bool = True,
        silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD,
        max_repeat_ngram: int = 8,
        max_repeats: int = 3,
        remove_fillers: bool = False,
        restore_punctuation: bool = False,
    ) -> AsrTranscript:
        """Run offline audio -> VAD -> >30s chunking -> log-Mel -> Encoder -> guarded Decoder -> SRT/VTT."""
        chunks = chunk_audio_samples(
            samples,
            sample_rate,
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
        )
        if not chunks:
            return AsrTranscript(text="", segments=(), token_ids=(), srt="", vtt=format_vtt(()))

        all_segments: list[AsrSegment] = []
        all_tokens: list[int] = []
        for offset_sec, chunk_pcm in chunks:
            segs, toks = self._transcribe_single_chunk(
                chunk_pcm,
                sample_rate,
                token_to_text,
                max_tokens=max_tokens,
                initial_tokens=initial_tokens,
                timestamp_resolution_sec=timestamp_resolution_sec,
                suppress_silence=suppress_silence,
                silence_rms_threshold=silence_rms_threshold,
                max_repeat_ngram=max_repeat_ngram,
                max_repeats=max_repeats,
            )
            all_tokens.extend(toks)
            all_segments.extend(
                AsrSegment(
                    start_sec=round(seg.start_sec + offset_sec, 3),
                    end_sec=round(seg.end_sec + offset_sec, 3),
                    text=seg.text,
                )
                for seg in segs
            )

        merged_segments = deduplicate_overlap_segments(all_segments)
        if remove_fillers or restore_punctuation:
            merged_segments = postprocess_asr_segments(
                merged_segments,
                remove_fillers=remove_fillers,
                restore_punctuation=restore_punctuation,
            )
        plain_text = " ".join(seg.text for seg in merged_segments).strip()
        return AsrTranscript(
            text=plain_text,
            segments=tuple(merged_segments),
            token_ids=tuple(all_tokens),
            srt=format_srt(merged_segments),
            vtt=format_vtt(merged_segments),
        )

    def encode_and_project(
        self,
        features: NDArray[Any],
        projector: object,
    ) -> NDArray[Any]:
        """Run audio encoder ``features -> (T_enc, d_model)`` and project into LM embedding space."""
        from engine.audio_projectors import BaseAudioProjector, create_audio_projector

        enc_hidden = self.encode(features)
        if isinstance(projector, str):
            proj = create_audio_projector(projector)
        elif isinstance(projector, BaseAudioProjector):
            proj = projector
        else:
            raise TypeError(
                f"projector must be a BaseAudioProjector or str name, got {type(projector).__name__}"
            )
        return proj.encode_features(enc_hidden)

    def prepare_multimodal_embeddings(
        self,
        features: NDArray[Any],
        text_embeds: NDArray[Any],
        projector: object,
        *,
        insert_index: int | None = None,
    ) -> NDArray[Any]:
        """Encode audio features, project via ``projector``, and concatenate with ``text_embeds``."""
        audio_embeds = self.encode_and_project(features, projector)
        return concat_audio_with_text_embeddings(
            text_embeds,
            audio_embeds,
            insert_index=insert_index,
        )


def concat_audio_with_text_embeddings(
    text_embeds: NDArray[Any],
    audio_embeds: NDArray[Any],
    *,
    insert_index: int | None = None,
) -> NDArray[Any]:
    """Concatenate projected audio embeddings with text embeddings via ``engine.audio_projectors``."""
    from engine.audio_projectors import concat_audio_text_embeddings

    return concat_audio_text_embeddings(text_embeds, audio_embeds, insert_index=insert_index)
