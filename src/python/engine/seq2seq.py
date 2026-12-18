"""Pure-NumPy generic Encoder-Decoder (Seq2Seq) runtime helpers (T3076).

Supports:
- Shared Cross-Attention KV cache compatible with ``engine.translation.Context.layers`` (Marian)
- T5 / Flan-T5 / mT5 relative position bucket bias and bias-free RMSNorm encoder/decoder
- BART / NLLB (``m2m_100``) encoder/decoder with forced BOS language-code selection
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

F = np.float32
EPS_RMS = 1e-6
EPS_LN = 1e-5

SUPPORTED_ARCHITECTURES: tuple[str, ...] = (
    "t5",
    "flan-t5",
    "mt5",
    "bart",
    "nllb",
    "m2m_100",
    "marian",
)

_ARCH_ALIASES: dict[str, str] = {
    "t5": "t5",
    "flan-t5": "t5",
    "flan_t5": "t5",
    "mt5": "t5",
    "bart": "bart",
    "mbart": "bart",
    "nllb": "nllb",
    "nllb-200": "nllb",
    "m2m_100": "nllb",
    "m2m100": "nllb",
    "marian": "marian",
}


def normalize_architecture(model_type: str) -> str:
    """Map a model_type or family name to its canonical Seq2Seq family."""
    key = model_type.strip().lower()
    if key not in _ARCH_ALIASES:
        supported = ", ".join(SUPPORTED_ARCHITECTURES)
        raise ValueError(f"Unsupported Seq2Seq architecture {model_type!r} (expected one of: {supported}).")
    return _ARCH_ALIASES[key]


# ---------------------------------------------------------------------------
# Basic pure-NumPy primitives
# ---------------------------------------------------------------------------


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = EPS_RMS) -> np.ndarray:
    """Bias-free RMSNorm over the last axis: ``x * rsqrt(mean(x^2) + eps) * weight``."""
    xf = np.asarray(x, dtype=F)
    wf = np.asarray(weight, dtype=F)
    variance = np.mean(xf * xf, axis=-1, keepdims=True, dtype=F)
    inv_rms = F(1.0) / np.sqrt(variance + F(eps))
    return (xf * inv_rms * wf).astype(F, copy=False)


def layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    eps: float = EPS_LN,
) -> np.ndarray:
    """Standard LayerNorm over the last axis in float32."""
    xf = np.asarray(x, dtype=F)
    wf = np.asarray(weight, dtype=F)
    mean = np.mean(xf, axis=-1, keepdims=True, dtype=F)
    centered = xf - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True, dtype=F)
    normed = centered / np.sqrt(variance + F(eps))
    out = normed * wf
    if bias is not None:
        out = out + np.asarray(bias, dtype=F)
    return out.astype(F, copy=False)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float32."""
    xf = np.asarray(x, dtype=F)
    shifted = xf - np.max(xf, axis=axis, keepdims=True)
    exps = np.exp(shifted).astype(F, copy=False)
    denom = np.sum(exps, axis=axis, keepdims=True, dtype=F)
    return (exps / denom).astype(F, copy=False)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(x, dtype=F), F(0.0))


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU (tanh approximation) in pure NumPy float32."""
    xf = np.asarray(x, dtype=F)
    c = F(np.sqrt(2.0 / np.pi))
    inner = c * (xf + F(0.044715) * xf * xf * xf)
    return (F(0.5) * xf * (F(1.0) + np.tanh(inner))).astype(F, copy=False)


def silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=F)
    return (xf / (F(1.0) + np.exp(-xf))).astype(F, copy=False)


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Matrix multiply ``x @ weight.T + bias`` in float32 (PyTorch Linear convention)."""
    out = np.asarray(x, dtype=F) @ np.asarray(weight, dtype=F).T
    if bias is not None:
        out = out + np.asarray(bias, dtype=F)
    return out.astype(F, copy=False)


def _activation_fn(name: str) -> Callable[[np.ndarray], np.ndarray]:
    key = name.strip().lower()
    if key == "relu":
        return relu
    if key in ("gelu", "gelu_new", "gelu_pytorch_tanh"):
        return gelu
    if key in ("silu", "swish"):
        return silu
    raise ValueError(f"Unsupported activation function {name!r}.")


# ---------------------------------------------------------------------------
# Shared Cross-Attention KV cache (compatible with engine.translation.Context)
# ---------------------------------------------------------------------------


class CrossAttentionKVCache:
    """Per-layer cached Cross-Attention ``(K, V)`` projections of encoder outputs.

    The layout ``list[tuple[np.ndarray, np.ndarray]]`` matches
    ``engine.translation.Context.layers`` so Marian and generic Seq2Seq models
    can share the same encoder-to-decoder handoff contract.
    """

    def __init__(self, layers: Sequence[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        self._layers: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if layers is not None:
            for idx, (k, v) in enumerate(layers):
                self._layers[idx] = (np.asarray(k, dtype=F), np.asarray(v, dtype=F))

    @classmethod
    def from_marian_context(cls, context: Any) -> CrossAttentionKVCache:
        """Wrap an ``engine.translation.Context`` (or any object with ``.layers``)."""
        layers = getattr(context, "layers", None)
        if layers is None:
            raise TypeError("context must have a 'layers' attribute holding (K, V) pairs.")
        return cls(layers)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def __contains__(self, layer_idx: object) -> bool:
        return layer_idx in self._layers

    def get(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        return self._layers.get(layer_idx)

    def set(self, layer_idx: int, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pair = (np.asarray(keys, dtype=F), np.asarray(values, dtype=F))
        self._layers[layer_idx] = pair
        return pair

    def get_or_compute(
        self,
        layer_idx: int,
        encoder_hidden: np.ndarray,
        k_proj: Callable[[np.ndarray], np.ndarray],
        v_proj: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(K, V)`` for ``layer_idx`` or compute and store them once."""
        cached = self._layers.get(layer_idx)
        if cached is not None:
            return cached
        keys = np.asarray(k_proj(encoder_hidden), dtype=F)
        values = np.asarray(v_proj(encoder_hidden), dtype=F)
        self._layers[layer_idx] = (keys, values)
        return keys, values

    def as_marian_layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return contiguous list of ``(K, V)`` tuples matching ``Context.layers``."""
        if not self._layers:
            return []
        max_idx = max(self._layers)
        result: list[tuple[np.ndarray, np.ndarray]] = []
        for idx in range(max_idx + 1):
            if idx not in self._layers:
                raise KeyError(f"CrossAttentionKVCache is missing layer {idx}.")
            result.append(self._layers[idx])
        return result

    def reset(self) -> None:
        self._layers.clear()


# ---------------------------------------------------------------------------
# Self-Attention incremental KV cache
# ---------------------------------------------------------------------------


class SelfAttentionKVCache:
    """Per-layer incremental self-attention ``(K, V)`` cache for autoregressive decoding."""

    def __init__(self) -> None:
        self._layers: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def append(self, layer_idx: int, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k_new = np.asarray(keys, dtype=F)
        v_new = np.asarray(values, dtype=F)
        cached = self._layers.get(layer_idx)
        if cached is None:
            pair = (k_new, v_new)
        else:
            pair = (
                np.concatenate([cached[0], k_new], axis=0),
                np.concatenate([cached[1], v_new], axis=0),
            )
        self._layers[layer_idx] = pair
        return pair

    def get(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray] | None:
        return self._layers.get(layer_idx)

    def reset(self) -> None:
        self._layers.clear()


# ---------------------------------------------------------------------------
# T5 / Flan-T5 / mT5 relative position bucketing and model
# ---------------------------------------------------------------------------


def t5_relative_position_bucket(
    relative_position: np.ndarray,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Translate relative position ``key_pos - query_pos`` to T5 bucket indices.

    Matches the Mesh-TensorFlow / HuggingFace T5 bucketing formula exactly.
    """
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be positive, got {num_buckets}.")
    if max_distance <= 0:
        raise ValueError(f"max_distance must be positive, got {max_distance}.")

    rel = np.asarray(relative_position, dtype=np.int64)
    relative_buckets = np.zeros_like(rel, dtype=np.int64)

    if bidirectional:
        num_buckets //= 2
        relative_buckets = relative_buckets + (rel > 0).astype(np.int64) * num_buckets
        rel = np.abs(rel)
    else:
        rel = -np.minimum(rel, 0)

    max_exact = num_buckets // 2
    is_small = rel < max_exact

    if max_exact > 0 and max_distance > max_exact:
        denom = np.log(float(max_distance) / float(max_exact))
        # Guard log(0) on entries where is_small is True.
        safe_rel = np.where(is_small, 1, rel).astype(np.float64)
        relative_position_if_large = max_exact + (
            np.log(safe_rel / float(max_exact)) / denom * float(num_buckets - max_exact)
        ).astype(np.int64)
        relative_position_if_large = np.minimum(relative_position_if_large, num_buckets - 1)
    else:
        relative_position_if_large = np.full_like(rel, max(num_buckets - 1, 0), dtype=np.int64)

    relative_buckets = relative_buckets + np.where(is_small, rel, relative_position_if_large)
    return relative_buckets


def t5_relative_position_bias(
    query_length: int,
    key_length: int,
    relative_attention_bias: np.ndarray,
    *,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
    query_offset: int = 0,
) -> np.ndarray:
    """Compute T5 relative attention bias tensor of shape ``[num_heads, query_length, key_length]``."""
    context_position = np.arange(query_offset, query_offset + query_length, dtype=np.int64)[:, None]
    memory_position = np.arange(key_length, dtype=np.int64)[None, :]
    relative_position = memory_position - context_position
    buckets = t5_relative_position_bucket(
        relative_position,
        bidirectional=bidirectional,
        num_buckets=num_buckets,
        max_distance=max_distance,
    )
    bias_table = np.asarray(relative_attention_bias, dtype=F)  # [num_buckets, num_heads]
    values = bias_table[buckets]  # [query_length, key_length, num_heads]
    return np.transpose(values, (2, 0, 1)).astype(F, copy=False)


def _split_heads(x: np.ndarray, num_heads: int, head_dim: int) -> np.ndarray:
    """Reshape ``[seq, num_heads * head_dim]`` -> ``[num_heads, seq, head_dim]``."""
    seq = x.shape[0]
    return x.reshape(seq, num_heads, head_dim).transpose(1, 0, 2)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    """Reshape ``[num_heads, seq, head_dim]`` -> ``[seq, num_heads * head_dim]``."""
    num_heads, seq, head_dim = x.shape
    return x.transpose(1, 0, 2).reshape(seq, num_heads * head_dim)


def _causal_mask(query_length: int, key_length: int, query_offset: int = 0) -> np.ndarray:
    """Return additive causal mask ``[1, query_length, key_length]`` with ``-inf`` above diagonal."""
    q_pos = np.arange(query_offset, query_offset + query_length, dtype=np.int64)[:, None]
    k_pos = np.arange(key_length, dtype=np.int64)[None, :]
    masked = k_pos > q_pos
    out = np.zeros((1, query_length, key_length), dtype=F)
    out[0, masked] = -np.inf
    return out


def _multi_head_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_heads: int,
    head_dim: int,
    *,
    scale: float,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    qh = _split_heads(q, num_heads, head_dim)
    kh = _split_heads(k, num_heads, head_dim)
    vh = _split_heads(v, num_heads, head_dim)
    scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) * F(scale)
    if bias is not None:
        scores = scores + np.asarray(bias, dtype=F)
    weights = softmax(scores, axis=-1)
    context = np.matmul(weights, vh)
    return _merge_heads(context).astype(F, copy=False)


@dataclass(frozen=True)
class T5Config:
    """Configuration for T5 / Flan-T5 / mT5 encoder-decoder models."""

    vocab_size: int
    d_model: int
    d_kv: int
    d_ff: int
    num_heads: int
    num_layers: int
    num_decoder_layers: int | None = None
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    layer_norm_epsilon: float = EPS_RMS
    is_gated_act: bool = False
    activation: str = "relu"
    decoder_start_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 0

    @property
    def dec_layers(self) -> int:
        return self.num_layers if self.num_decoder_layers is None else self.num_decoder_layers


@dataclass
class T5AttentionWeights:
    """Bias-free T5 attention weights."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    o: np.ndarray
    relative_attention_bias: np.ndarray | None = None  # [num_buckets, num_heads]


@dataclass
class T5FFNWeights:
    """Bias-free T5 feed-forward weights (standard or gated)."""

    wi_0: np.ndarray
    wo: np.ndarray
    wi_1: np.ndarray | None = None  # Used when is_gated_act is True


@dataclass
class T5EncoderLayerWeights:
    self_attn_norm: np.ndarray
    self_attn: T5AttentionWeights
    ffn_norm: np.ndarray
    ffn: T5FFNWeights


@dataclass
class T5DecoderLayerWeights:
    self_attn_norm: np.ndarray
    self_attn: T5AttentionWeights
    cross_attn_norm: np.ndarray
    cross_attn: T5AttentionWeights
    ffn_norm: np.ndarray
    ffn: T5FFNWeights


class T5Model:
    """Pure-NumPy T5 / Flan-T5 / mT5 encoder-decoder model with bias-free RMSNorm."""

    def __init__(
        self,
        config: T5Config,
        shared_embedding: np.ndarray,
        encoder_layers: Sequence[T5EncoderLayerWeights],
        encoder_final_norm: np.ndarray,
        decoder_layers: Sequence[T5DecoderLayerWeights],
        decoder_final_norm: np.ndarray,
        lm_head: np.ndarray | None = None,
    ) -> None:
        self.config = config
        self.shared_embedding = np.asarray(shared_embedding, dtype=F)
        self.encoder_layers = list(encoder_layers)
        self.encoder_final_norm = np.asarray(encoder_final_norm, dtype=F)
        self.decoder_layers = list(decoder_layers)
        self.decoder_final_norm = np.asarray(decoder_final_norm, dtype=F)
        self.lm_head = self.shared_embedding if lm_head is None else np.asarray(lm_head, dtype=F)
        self._act = _activation_fn(config.activation)

    def _ffn(self, x: np.ndarray, ffn: T5FFNWeights) -> np.ndarray:
        if self.config.is_gated_act and ffn.wi_1 is not None:
            gated = self._act(_linear(x, ffn.wi_0)) * _linear(x, ffn.wi_1)
            return _linear(gated, ffn.wo)
        return _linear(self._act(_linear(x, ffn.wi_0)), ffn.wo)

    def encode(self, input_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        """Encode ``input_ids`` into hidden states ``[seq_len, d_model]``."""
        ids = np.asarray(input_ids, dtype=np.int64)
        hidden = self.shared_embedding[ids]
        cfg = self.config
        position_bias: np.ndarray | None = None
        seq_len = hidden.shape[0]

        for layer in self.encoder_layers:
            normed = rms_norm(hidden, layer.self_attn_norm, cfg.layer_norm_epsilon)
            if position_bias is None and layer.self_attn.relative_attention_bias is not None:
                position_bias = t5_relative_position_bias(
                    seq_len,
                    seq_len,
                    layer.self_attn.relative_attention_bias,
                    bidirectional=True,
                    num_buckets=cfg.relative_attention_num_buckets,
                    max_distance=cfg.relative_attention_max_distance,
                )
            q = _linear(normed, layer.self_attn.q)
            k = _linear(normed, layer.self_attn.k)
            v = _linear(normed, layer.self_attn.v)
            attn_out = _multi_head_attention(
                q, k, v, cfg.num_heads, cfg.d_kv, scale=1.0, bias=position_bias
            )
            hidden = hidden + _linear(attn_out, layer.self_attn.o)

            normed_ffn = rms_norm(hidden, layer.ffn_norm, cfg.layer_norm_epsilon)
            hidden = hidden + self._ffn(normed_ffn, layer.ffn)

        return rms_norm(hidden, self.encoder_final_norm, cfg.layer_norm_epsilon)

    def build_cross_cache(self, encoder_hidden: np.ndarray) -> CrossAttentionKVCache:
        """Precompute Cross-Attention ``(K, V)`` for every decoder layer."""
        cache = CrossAttentionKVCache()
        for idx, layer in enumerate(self.decoder_layers):
            cache.get_or_compute(
                idx,
                encoder_hidden,
                lambda h, w=layer.cross_attn.k: _linear(h, w),
                lambda h, w=layer.cross_attn.v: _linear(h, w),
            )
        return cache

    def _decoder_forward(
        self,
        decoder_input_ids: Sequence[int] | np.ndarray,
        cross_cache: CrossAttentionKVCache,
        *,
        encoder_hidden: np.ndarray | None = None,
        self_kv_cache: SelfAttentionKVCache | None = None,
        query_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(decoder_input_ids, dtype=np.int64)
        hidden = self.shared_embedding[ids]
        cfg = self.config
        q_len = hidden.shape[0]
        k_len = query_offset + q_len
        causal = _causal_mask(q_len, k_len, query_offset=query_offset)
        position_bias: np.ndarray | None = None

        for idx, layer in enumerate(self.decoder_layers):
            normed = rms_norm(hidden, layer.self_attn_norm, cfg.layer_norm_epsilon)
            q = _linear(normed, layer.self_attn.q)
            k = _linear(normed, layer.self_attn.k)
            v = _linear(normed, layer.self_attn.v)
            if self_kv_cache is not None:
                k, v = self_kv_cache.append(idx, k, v)

            if position_bias is None and layer.self_attn.relative_attention_bias is not None:
                rel_bias = t5_relative_position_bias(
                    q_len,
                    k.shape[0],
                    layer.self_attn.relative_attention_bias,
                    bidirectional=False,
                    num_buckets=cfg.relative_attention_num_buckets,
                    max_distance=cfg.relative_attention_max_distance,
                    query_offset=query_offset,
                )
                position_bias = rel_bias + causal
            elif position_bias is None:
                position_bias = causal

            self_out = _multi_head_attention(
                q, k, v, cfg.num_heads, cfg.d_kv, scale=1.0, bias=position_bias
            )
            hidden = hidden + _linear(self_out, layer.self_attn.o)

            normed_cross = rms_norm(hidden, layer.cross_attn_norm, cfg.layer_norm_epsilon)
            cq = _linear(normed_cross, layer.cross_attn.q)
            cached_kv = cross_cache.get(idx)
            if cached_kv is None:
                if encoder_hidden is None:
                    raise ValueError(f"Cross-attention cache missing layer {idx} and encoder_hidden was not provided.")
                ck, cv = cross_cache.get_or_compute(
                    idx,
                    encoder_hidden,
                    lambda h, w=layer.cross_attn.k: _linear(h, w),
                    lambda h, w=layer.cross_attn.v: _linear(h, w),
                )
            else:
                ck, cv = cached_kv

            cross_out = _multi_head_attention(cq, ck, cv, cfg.num_heads, cfg.d_kv, scale=1.0)
            hidden = hidden + _linear(cross_out, layer.cross_attn.o)

            normed_ffn = rms_norm(hidden, layer.ffn_norm, cfg.layer_norm_epsilon)
            hidden = hidden + self._ffn(normed_ffn, layer.ffn)

        hidden = rms_norm(hidden, self.decoder_final_norm, cfg.layer_norm_epsilon)
        logits = _linear(hidden, self.lm_head)
        return logits, hidden

    def decode_sequence(
        self,
        decoder_input_ids: Sequence[int] | np.ndarray,
        cross_cache: CrossAttentionKVCache,
        encoder_hidden: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Full sequence forward pass through decoder (no incremental self-KV cache)."""
        return self._decoder_forward(
            decoder_input_ids,
            cross_cache,
            encoder_hidden=encoder_hidden,
            self_kv_cache=None,
            query_offset=0,
        )

    def decode_step(
        self,
        token_id: int,
        position: int,
        cross_cache: CrossAttentionKVCache,
        self_kv_cache: SelfAttentionKVCache,
        encoder_hidden: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single incremental decoder step returning ``(logits[vocab], hidden[d_model])``."""
        logits, hidden = self._decoder_forward(
            [token_id],
            cross_cache,
            encoder_hidden=encoder_hidden,
            self_kv_cache=self_kv_cache,
            query_offset=position,
        )
        return logits[0], hidden[0]

    def greedy_decode(self, input_ids: Sequence[int] | np.ndarray, max_new_tokens: int = 32) -> list[int]:
        """Encode source tokens and greedily decode until EOS or ``max_new_tokens``."""
        enc = self.encode(input_ids)
        cross_cache = self.build_cross_cache(enc)
        self_cache = SelfAttentionKVCache()
        token = self.config.decoder_start_token_id
        generated: list[int] = []
        for pos in range(max_new_tokens):
            logits, _ = self.decode_step(token, pos, cross_cache, self_cache)
            token = int(np.argmax(logits))
            if token == self.config.eos_token_id:
                break
            generated.append(token)
        return generated


# ---------------------------------------------------------------------------
# BART / NLLB (m2m_100) encoder-decoder model
# ---------------------------------------------------------------------------


def sinusoidal_position_embeddings(num_positions: int, d_model: int, padding_idx: int = 1) -> np.ndarray:
    """Compute M2M-100 / NLLB sinusoidal position embedding table ``[num_positions, d_model]``."""
    half_dim = d_model // 2
    emb_scale = np.log(10000.0) / max(half_dim - 1, 1)
    freqs = np.exp(np.arange(half_dim, dtype=np.float64) * -emb_scale)
    positions = np.arange(num_positions, dtype=np.float64)[:, None] * freqs[None, :]
    table = np.concatenate([np.sin(positions), np.cos(positions)], axis=1)
    if d_model % 2 == 1:
        table = np.concatenate([table, np.zeros((num_positions, 1), dtype=np.float64)], axis=1)
    if 0 <= padding_idx < num_positions:
        table[padding_idx, :] = 0.0
    return table.astype(F, copy=False)


@dataclass(frozen=True)
class Seq2SeqConfig:
    """Configuration for BART / NLLB (``m2m_100``) encoder-decoder models."""

    arch: str
    vocab_size: int
    d_model: int
    encoder_ffn_dim: int
    decoder_ffn_dim: int
    encoder_attention_heads: int
    decoder_attention_heads: int
    encoder_layers: int
    decoder_layers: int
    max_position_embeddings: int = 1024
    layer_norm_epsilon: float = EPS_LN
    scale_embedding: bool = False
    normalize_before: bool = False
    activation: str = "gelu"
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    decoder_start_token_id: int = 2
    forced_bos_token_id: int | None = None
    lang_code_to_id: Mapping[str, int] = field(default_factory=dict)

    @property
    def encoder_head_dim(self) -> int:
        return self.d_model // self.encoder_attention_heads

    @property
    def decoder_head_dim(self) -> int:
        return self.d_model // self.decoder_attention_heads


def resolve_forced_bos_token_id(config: Seq2SeqConfig, lang: str | None = None) -> int | None:
    """Resolve the forced BOS token ID for BART / NLLB language-code control."""
    if lang is not None:
        if lang not in config.lang_code_to_id:
            known = ", ".join(sorted(config.lang_code_to_id))
            raise ValueError(f"Unknown target language code {lang!r} (known: {known}).")
        return int(config.lang_code_to_id[lang])
    if config.forced_bos_token_id is not None:
        return int(config.forced_bos_token_id)
    return None


@dataclass
class LinearWeights:
    weight: np.ndarray
    bias: np.ndarray | None = None


@dataclass
class BartAttentionWeights:
    q: LinearWeights
    k: LinearWeights
    v: LinearWeights
    o: LinearWeights


@dataclass
class NormWeights:
    weight: np.ndarray
    bias: np.ndarray | None = None


@dataclass
class BartEncoderLayerWeights:
    self_attn: BartAttentionWeights
    self_attn_norm: NormWeights
    fc1: LinearWeights
    fc2: LinearWeights
    ffn_norm: NormWeights


@dataclass
class BartDecoderLayerWeights:
    self_attn: BartAttentionWeights
    self_attn_norm: NormWeights
    cross_attn: BartAttentionWeights
    cross_attn_norm: NormWeights
    fc1: LinearWeights
    fc2: LinearWeights
    ffn_norm: NormWeights


class BartModel:
    """Pure-NumPy BART / NLLB (``m2m_100``) encoder-decoder model.

    Handles:
    - Post-norm (BART: ``normalize_before=False``) and pre-norm (NLLB/m2m_100: ``normalize_before=True``)
    - Learned or sinusoidal positional embeddings
    - Optional ``sqrt(d_model)`` embedding scaling (NLLB/m2m_100)
    - Forced BOS language-code token selection on decoder step 0
    """

    def __init__(
        self,
        config: Seq2SeqConfig,
        shared_embedding: np.ndarray,
        encoder_pos_embedding: np.ndarray,
        decoder_pos_embedding: np.ndarray,
        encoder_layers: Sequence[BartEncoderLayerWeights],
        decoder_layers: Sequence[BartDecoderLayerWeights],
        *,
        encoder_final_norm: NormWeights | None = None,
        decoder_final_norm: NormWeights | None = None,
        lm_head: np.ndarray | None = None,
        final_logits_bias: np.ndarray | None = None,
        position_offset: int = 2,
    ) -> None:
        self.config = config
        self.shared_embedding = np.asarray(shared_embedding, dtype=F)
        self.encoder_pos_embedding = np.asarray(encoder_pos_embedding, dtype=F)
        self.decoder_pos_embedding = np.asarray(decoder_pos_embedding, dtype=F)
        self.encoder_layers = list(encoder_layers)
        self.decoder_layers = list(decoder_layers)
        self.encoder_final_norm = encoder_final_norm
        self.decoder_final_norm = decoder_final_norm
        self.lm_head = self.shared_embedding if lm_head is None else np.asarray(lm_head, dtype=F)
        self.final_logits_bias = None if final_logits_bias is None else np.asarray(final_logits_bias, dtype=F)
        self.position_offset = position_offset
        self._act = _activation_fn(config.activation)
        self._embed_scale = F(np.sqrt(config.d_model)) if config.scale_embedding else F(1.0)

    def _embed(self, ids: np.ndarray, pos_table: np.ndarray, offset: int) -> np.ndarray:
        tok = self.shared_embedding[ids] * self._embed_scale
        positions = np.arange(offset, offset + len(ids), dtype=np.int64) + self.position_offset
        return (tok + pos_table[positions]).astype(F, copy=False)

    def _norm(self, x: np.ndarray, nw: NormWeights) -> np.ndarray:
        return layer_norm(x, nw.weight, nw.bias, self.config.layer_norm_epsilon)

    def encode(self, input_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        hidden = self._embed(ids, self.encoder_pos_embedding, offset=0)
        cfg = self.config
        scale = 1.0 / np.sqrt(cfg.encoder_head_dim)

        for layer in self.encoder_layers:
            residual = hidden
            x = self._norm(hidden, layer.self_attn_norm) if cfg.normalize_before else hidden
            q = _linear(x, layer.self_attn.q.weight, layer.self_attn.q.bias)
            k = _linear(x, layer.self_attn.k.weight, layer.self_attn.k.bias)
            v = _linear(x, layer.self_attn.v.weight, layer.self_attn.v.bias)
            attn_out = _multi_head_attention(
                q, k, v, cfg.encoder_attention_heads, cfg.encoder_head_dim, scale=scale
            )
            hidden = residual + _linear(attn_out, layer.self_attn.o.weight, layer.self_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.self_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.ffn_norm) if cfg.normalize_before else hidden
            ffn_out = self._act(_linear(x, layer.fc1.weight, layer.fc1.bias))
            hidden = residual + _linear(ffn_out, layer.fc2.weight, layer.fc2.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.ffn_norm)

        if self.encoder_final_norm is not None:
            hidden = self._norm(hidden, self.encoder_final_norm)
        return hidden

    def build_cross_cache(self, encoder_hidden: np.ndarray) -> CrossAttentionKVCache:
        """Precompute Cross-Attention ``(K, V)`` for every decoder layer."""
        cache = CrossAttentionKVCache()
        for idx, layer in enumerate(self.decoder_layers):
            cache.get_or_compute(
                idx,
                encoder_hidden,
                lambda h, w=layer.cross_attn.k: _linear(h, w.weight, w.bias),
                lambda h, w=layer.cross_attn.v: _linear(h, w.weight, w.bias),
            )
        return cache

    def _decoder_forward(
        self,
        decoder_input_ids: Sequence[int] | np.ndarray,
        cross_cache: CrossAttentionKVCache,
        *,
        encoder_hidden: np.ndarray | None = None,
        self_kv_cache: SelfAttentionKVCache | None = None,
        query_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(decoder_input_ids, dtype=np.int64)
        hidden = self._embed(ids, self.decoder_pos_embedding, offset=query_offset)
        cfg = self.config
        q_len = hidden.shape[0]
        k_len = query_offset + q_len
        causal = _causal_mask(q_len, k_len, query_offset=query_offset)
        scale = 1.0 / np.sqrt(cfg.decoder_head_dim)

        for idx, layer in enumerate(self.decoder_layers):
            residual = hidden
            x = self._norm(hidden, layer.self_attn_norm) if cfg.normalize_before else hidden
            q = _linear(x, layer.self_attn.q.weight, layer.self_attn.q.bias)
            k = _linear(x, layer.self_attn.k.weight, layer.self_attn.k.bias)
            v = _linear(x, layer.self_attn.v.weight, layer.self_attn.v.bias)
            if self_kv_cache is not None:
                k, v = self_kv_cache.append(idx, k, v)
            self_out = _multi_head_attention(
                q, k, v, cfg.decoder_attention_heads, cfg.decoder_head_dim, scale=scale, bias=causal
            )
            hidden = residual + _linear(self_out, layer.self_attn.o.weight, layer.self_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.self_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.cross_attn_norm) if cfg.normalize_before else hidden
            cq = _linear(x, layer.cross_attn.q.weight, layer.cross_attn.q.bias)
            cached_kv = cross_cache.get(idx)
            if cached_kv is None:
                if encoder_hidden is None:
                    raise ValueError(f"Cross-attention cache missing layer {idx} and encoder_hidden was not provided.")
                ck, cv = cross_cache.get_or_compute(
                    idx,
                    encoder_hidden,
                    lambda h, w=layer.cross_attn.k: _linear(h, w.weight, w.bias),
                    lambda h, w=layer.cross_attn.v: _linear(h, w.weight, w.bias),
                )
            else:
                ck, cv = cached_kv
            cross_out = _multi_head_attention(
                cq, ck, cv, cfg.decoder_attention_heads, cfg.decoder_head_dim, scale=scale
            )
            hidden = residual + _linear(cross_out, layer.cross_attn.o.weight, layer.cross_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.cross_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.ffn_norm) if cfg.normalize_before else hidden
            ffn_out = self._act(_linear(x, layer.fc1.weight, layer.fc1.bias))
            hidden = residual + _linear(ffn_out, layer.fc2.weight, layer.fc2.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.ffn_norm)

        if self.decoder_final_norm is not None:
            hidden = self._norm(hidden, self.decoder_final_norm)
        logits = _linear(hidden, self.lm_head, self.final_logits_bias)
        return logits, hidden

    def decode_sequence(
        self,
        decoder_input_ids: Sequence[int] | np.ndarray,
        cross_cache: CrossAttentionKVCache,
        encoder_hidden: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._decoder_forward(
            decoder_input_ids,
            cross_cache,
            encoder_hidden=encoder_hidden,
            self_kv_cache=None,
            query_offset=0,
        )

    def decode_step(
        self,
        token_id: int,
        position: int,
        cross_cache: CrossAttentionKVCache,
        self_kv_cache: SelfAttentionKVCache,
        encoder_hidden: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        logits, hidden = self._decoder_forward(
            [token_id],
            cross_cache,
            encoder_hidden=encoder_hidden,
            self_kv_cache=self_kv_cache,
            query_offset=position,
        )
        return logits[0], hidden[0]

    def greedy_decode(
        self,
        input_ids: Sequence[int] | np.ndarray,
        max_new_tokens: int = 32,
        *,
        lang: str | None = None,
    ) -> list[int]:
        """Encode and greedily decode, enforcing forced BOS language token at step 0 if set."""
        forced_bos = resolve_forced_bos_token_id(self.config, lang=lang)
        enc = self.encode(input_ids)
        cross_cache = self.build_cross_cache(enc)
        self_cache = SelfAttentionKVCache()

        token = self.config.decoder_start_token_id
        generated: list[int] = []
        for pos in range(max_new_tokens):
            logits, _ = self.decode_step(token, pos, cross_cache, self_cache)
            token = forced_bos if (pos == 0 and forced_bos is not None) else int(np.argmax(logits))
            if token == self.config.eos_token_id:
                break
            generated.append(token)
        return generated
