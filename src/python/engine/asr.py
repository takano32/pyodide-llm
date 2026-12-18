"""T958.1.2, T958.1.3 & T1237: Pure-NumPy offline Whisper / Moonshine Encoder-Decoder ASR engine,
silence/noise VAD gating, >30s chunking & repetition hallucination suppression,
timestamp token decoding, `.srt` / `.vtt` subtitle formatting, and T955 translation handoff."""
from __future__ import annotations

import math
import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from convert.families.whisper import whisper_log_mel_spectrogram

from engine.structured_doc import TranslationResult, translate_structured

MAX_CHUNK_SECONDS: float = 30.0
DEFAULT_CHUNK_OVERLAP_SECONDS: float = 1.0
DEFAULT_SILENCE_RMS_THRESHOLD: float = 0.008
DEFAULT_NOISE_FLATNESS_THRESHOLD: float = 0.50
DEFAULT_NOISE_CV_THRESHOLD: float = 0.25
DEFAULT_COMPRESSION_RATIO_THRESHOLD: float = 2.4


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


@dataclass(frozen=True)
class AsrSegment:
    """Single timestamped transcription cue."""

    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class AsrTranscript:
    """Completed offline ASR output with plain text, cues, and `.srt`/`.vtt` renderings."""

    text: str
    segments: tuple[AsrSegment, ...]
    token_ids: tuple[int, ...]
    srt: str
    vtt: str


# ------------------------------------------------------------------ Silence / Noise VAD & Hallucination Guards (T1237)


def is_silent_or_noise(
    samples: np.ndarray,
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
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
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
    samples: np.ndarray,
    sample_rate: int,
    *,
    chunk_seconds: float = MAX_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_CHUNK_OVERLAP_SECONDS,
) -> list[tuple[float, np.ndarray]]:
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
    chunks: list[tuple[float, np.ndarray]] = []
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


def text_compression_ratio(text: str) -> float:
    """Compute Whisper-style zlib compression ratio to spot runaway repetitive hallucinations."""
    raw = text.encode("utf-8")
    if not raw:
        return 1.0
    compressed = zlib.compress(raw)
    return len(raw) / float(max(1, len(compressed)))


def suppress_hallucinated_text(
    text: str,
    *,
    max_phrase_repeats: int = 3,
    compression_ratio_threshold: float = DEFAULT_COMPRESSION_RATIO_THRESHOLD,
) -> str:
    """Trim or reject repetitive Whisper hallucination text (T1237)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""

    # Collapse repeated word/phrase n-grams (1..6 words) occurring >= max_phrase_repeats times in a row.
    words = cleaned.split(" ")
    i = 0
    out_words: list[str] = []
    while i < len(words):
        collapsed = False
        for k in range(1, min(7, (len(words) - i) // max_phrase_repeats + 1)):
            phrase = words[i : i + k]
            reps = 1
            while i + (reps + 1) * k <= len(words) and words[i + reps * k : i + (reps + 1) * k] == phrase:
                reps += 1
            if reps >= max_phrase_repeats:
                out_words.extend(phrase)
                i += reps * k
                collapsed = True
                break
        if not collapsed:
            out_words.append(words[i])
            i += 1
    cleaned = " ".join(out_words).strip()

    # If the original text was long and overwhelmingly repetitive (high zlib ratio), drop it as hallucination.
    if len(text.encode("utf-8")) >= 40 and text_compression_ratio(text) > compression_ratio_threshold:
        if len(cleaned) * 2 <= len(text.strip()):
            return ""
    return cleaned


def deduplicate_overlap_segments(segments: Sequence[AsrSegment]) -> list[AsrSegment]:
    """Enforce strictly monotonic timestamps and drop duplicate text at chunk overlap boundaries."""
    out: list[AsrSegment] = []
    last_end = 0.0
    for seg in segments:
        cleaned = suppress_hallucinated_text(seg.text)
        if not cleaned:
            continue
        if out and out[-1].text.strip().lower() == cleaned.lower() and seg.start_sec <= out[-1].end_sec + 1.5:
            # Overlap duplicate cue: extend end_sec slightly if needed and skip duplicate text.
            merged_end = max(out[-1].end_sec, seg.end_sec)
            out[-1] = AsrSegment(start_sec=out[-1].start_sec, end_sec=round(merged_end, 3), text=out[-1].text)
            last_end = out[-1].end_sec
            continue
        start = max(last_end, round(seg.start_sec, 3))
        end = max(start + 0.02, round(seg.end_sec, 3))
        out.append(AsrSegment(start_sec=start, end_sec=end, text=cleaned))
        last_end = end
    return out


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None, eps: float = 1e-5) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    mean = np.mean(arr, axis=-1, keepdims=True)
    var = np.mean((arr - mean) ** 2, axis=-1, keepdims=True)
    normed = (arr - mean) / np.sqrt(var + np.float32(eps))
    out = normed * weight
    if bias is not None:
        out = out + bias
    return out.astype(np.float32, copy=False)


def _gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))))).astype(np.float32)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out.astype(np.float32, copy=False)


def _conv1d(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None, *, stride: int = 1, padding: int = 1) -> np.ndarray:
    """Pure-NumPy 1D convolution: x `(in_ch, T)`, weight `(out_ch, in_ch, K)` -> `(out_ch, T_out)`."""
    in_ch, seq_len = x.shape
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
    q_in: np.ndarray,
    kv_in: np.ndarray,
    weights: Mapping[str, np.ndarray],
    prefix: str,
    n_heads: int,
    *,
    causal: bool = False,
) -> np.ndarray:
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


def _sinusoidal_positions(length: int, d_model: int) -> np.ndarray:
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

    def __init__(self, cfg: AsrConfig, weights: Mapping[str, np.ndarray]) -> None:
        self.cfg = cfg
        self.weights = weights

    def encode(self, features: np.ndarray) -> np.ndarray:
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

    def decode_logits(self, token_ids: Sequence[int], encoder_hidden: np.ndarray) -> np.ndarray:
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
        samples: np.ndarray,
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
        samples: np.ndarray,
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
        features: np.ndarray,
        projector: object,
    ) -> np.ndarray:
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
        features: np.ndarray,
        text_embeds: np.ndarray,
        projector: object,
        *,
        insert_index: int | None = None,
    ) -> np.ndarray:
        """Encode audio features, project via ``projector``, and concatenate with ``text_embeds``."""
        audio_embeds = self.encode_and_project(features, projector)
        return concat_audio_with_text_embeddings(
            text_embeds,
            audio_embeds,
            insert_index=insert_index,
        )


# ------------------------------------------------------------------ Timestamp decoding & SRT/VTT (T958.1.3)


def decode_timestamp_segments(
    token_ids: Sequence[int],
    token_to_text: Callable[[int], str],
    *,
    timestamp_begin_id: int = 50364,
    timestamp_resolution_sec: float = 0.02,
    eos_token_id: int | None = None,
    fallback_duration_sec: float = 2.0,
) -> list[AsrSegment]:
    """Decode Whisper-style timestamped token sequences into strictly monotonic `AsrSegment` cues."""
    segments: list[AsrSegment] = []
    cur_start: float | None = None
    buf_parts: list[str] = []
    last_end = 0.0

    for tok in token_ids:
        tid = int(tok)
        if eos_token_id is not None and tid == eos_token_id:
            break
        if tid >= timestamp_begin_id:
            ts = max(last_end, round((tid - timestamp_begin_id) * timestamp_resolution_sec, 3))
            if cur_start is None:
                cur_start = ts
            else:
                text = "".join(buf_parts).strip()
                end_ts = max(ts, cur_start + timestamp_resolution_sec)
                if text:
                    segments.append(AsrSegment(start_sec=cur_start, end_sec=end_ts, text=text))
                    last_end = end_ts
                buf_parts.clear()
                cur_start = None
        else:
            piece = token_to_text(tid)
            if piece:
                buf_parts.append(piece)

    trailing = "".join(buf_parts).strip()
    if trailing:
        start_ts = cur_start if cur_start is not None else last_end
        end_ts = max(start_ts + timestamp_resolution_sec, round(max(fallback_duration_sec, start_ts + 0.5), 3))
        segments.append(AsrSegment(start_sec=start_ts, end_sec=end_ts, text=trailing))

    return segments


def _format_ts(seconds: float, *, sep: str) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def format_srt(segments: Sequence[AsrSegment]) -> str:
    """Render timestamped segments as standard SubRip (`.srt`)."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{_format_ts(seg.start_sec, sep=',')} --> {_format_ts(seg.end_sec, sep=',')}\n{seg.text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(segments: Sequence[AsrSegment]) -> str:
    """Render timestamped segments as standard WebVTT (`.vtt`)."""
    blocks: list[str] = ["WEBVTT", *(f"{_format_ts(seg.start_sec, sep='.')} --> {_format_ts(seg.end_sec, sep='.')}\n{seg.text}" for seg in segments)]
    return "\n\n".join(blocks) + "\n"


_SRT_CUE_RE = re.compile(
    r"(\d+)\r?\n(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\r?\n(.+?)(?=\r?\n\r?\n|\Z)",
    re.DOTALL,
)
_VTT_CUE_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\r?\n(.+?)(?=\r?\n\r?\n|\Z)",
    re.DOTALL,
)


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def validate_subtitles(content: str, fmt: str) -> tuple[bool, list[str]]:
    """Validate `.srt` or `.vtt` syntax and monotonic cue timestamps (T958.3.2)."""
    errors: list[str] = []
    kind = fmt.strip().lower().lstrip(".")
    if kind == "vtt":
        if not content.lstrip().startswith("WEBVTT"):
            errors.append("WebVTT file must start with 'WEBVTT' header.")
        matches = list(_VTT_CUE_RE.finditer(content))
        prev_end = -1.0
        for idx, m in enumerate(matches, start=1):
            start = _to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
            end = _to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
            if end < start:
                errors.append(f"VTT cue {idx}: end {end:.3f}s < start {start:.3f}s")
            if start < prev_end - 1e-6:
                errors.append(f"VTT cue {idx}: non-monotonic start {start:.3f}s < prev end {prev_end:.3f}s")
            prev_end = end
        if not matches:
            errors.append("VTT contains no valid cues.")
        return len(errors) == 0, errors

    if kind == "srt":
        matches = list(_SRT_CUE_RE.finditer(content))
        prev_end = -1.0
        for expected_idx, m in enumerate(matches, start=1):
            cue_num = int(m.group(1))
            if cue_num != expected_idx:
                errors.append(f"SRT cue number {cue_num} != expected {expected_idx}")
            start = _to_seconds(m.group(2), m.group(3), m.group(4), m.group(5))
            end = _to_seconds(m.group(6), m.group(7), m.group(8), m.group(9))
            if end < start:
                errors.append(f"SRT cue {cue_num}: end {end:.3f}s < start {start:.3f}s")
            if start < prev_end - 1e-6:
                errors.append(f"SRT cue {cue_num}: non-monotonic start {start:.3f}s < prev end {prev_end:.3f}s")
            prev_end = end
        if not matches:
            errors.append("SRT contains no valid cues.")
        return len(errors) == 0, errors

    return False, [f"Unsupported subtitle format: {fmt!r}"]


def handoff_to_structured_translation(
    transcript: AsrTranscript | Sequence[AsrSegment],
    translate_fn: Callable[[str], str],
    *,
    fmt: str = "srt",
    glossary: str | Sequence[tuple[str, str]] | None = None,
) -> TranslationResult:
    """Hand off generated `.srt` or `.vtt` subtitles directly to T955 structured document translation (T958.2.3)."""
    kind = fmt.strip().lower().lstrip(".")
    if kind not in ("srt", "vtt"):
        raise ValueError(f"Subtitle handoff format must be 'srt' or 'vtt', got {fmt!r}")
    if isinstance(transcript, AsrTranscript):
        raw = transcript.srt if kind == "srt" else transcript.vtt
    else:
        raw = format_srt(transcript) if kind == "srt" else format_vtt(transcript)
    return translate_structured(
        raw,
        translate_fn,
        fmt=kind,
        filename=f"transcript.{kind}",
        glossary=glossary if glossary is not None else (),
    )


# ------------------------------------------------------------------ Optional ASR post-processing (T2883)

_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_TERMINAL_PUNCT_RE = re.compile(r"[。！？.!?…」』)）\"]$")
_JP_FILLER_RE = re.compile(
    r"(?:^|(?<=[\s、。，,！？!?]))"
    r"(?:えーっと|えーと|えっと|えー|あのー|あのう|あの|そのー|そのう|えと|うーん|んー|まぁ|まあ)"
    r"(?:[、，,]\s*|(?=$|[\s、。，,！？!?]))"
)
_EN_FILLER_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,;.!?]))"
    r"(?:umm?|uhh?|uh-huh|erm|er|hmm+)"
    r"(?:,\s*|(?=$|[\s,.;!?]))"
)


def strip_asr_fillers(text: str) -> str:
    """Remove common Japanese/English hesitation fillers without altering surrounding content words."""
    if not text or not text.strip():
        return ""
    cleaned = _JP_FILLER_RE.sub(" ", text)
    cleaned = _EN_FILLER_RE.sub(" ", cleaned)
    # Collapse repeated spaces and stray leading/duplicate separators left behind by filler removal.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^[、，,;:\-]+\s*", "", cleaned)
    cleaned = re.sub(r"([、，,])\s*(?:[、，,])+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([、。，,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([、。，,])\s+(?=[\u3040-\u30ff\u4e00-\u9fff])", r"\1", cleaned)
    return cleaned.strip()


def restore_asr_punctuation(text: str) -> str:
    """Restore terminal punctuation (`。` for Japanese/CJK, `.` for Latin text) if missing."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"\s+([、。，,.!?;:])", r"\1", cleaned)
    if _TERMINAL_PUNCT_RE.search(cleaned):
        return cleaned
    if _JP_CHAR_RE.search(cleaned):
        return f"{cleaned}。"
    return f"{cleaned}."


def postprocess_asr_text(
    text: str,
    *,
    remove_fillers: bool = False,
    restore_punctuation: bool = False,
) -> str:
    """Apply optional filler removal and punctuation restoration; returns `text` verbatim when both are False."""
    if not remove_fillers and not restore_punctuation:
        return text
    out = text
    if remove_fillers:
        out = strip_asr_fillers(out)
    if restore_punctuation:
        out = restore_asr_punctuation(out)
    return out


def postprocess_asr_segments(
    segments: Sequence[AsrSegment],
    *,
    remove_fillers: bool = False,
    restore_punctuation: bool = False,
) -> list[AsrSegment]:
    """Apply optional post-processing across `AsrSegment` cues, dropping cues that become empty."""
    if not remove_fillers and not restore_punctuation:
        return list(segments)
    out: list[AsrSegment] = []
    for seg in segments:
        processed = postprocess_asr_text(
            seg.text,
            remove_fillers=remove_fillers,
            restore_punctuation=restore_punctuation,
        )
        if processed:
            out.append(AsrSegment(start_sec=seg.start_sec, end_sec=seg.end_sec, text=processed))
    return out


def concat_audio_with_text_embeddings(
    text_embeds: np.ndarray,
    audio_embeds: np.ndarray,
    *,
    insert_index: int | None = None,
) -> np.ndarray:
    """Concatenate projected audio embeddings with text embeddings via ``engine.audio_projectors``."""
    from engine.audio_projectors import concat_audio_text_embeddings

    return concat_audio_text_embeddings(text_embeds, audio_embeds, insert_index=insert_index)
