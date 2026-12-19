"""T5 / Flan-T5 / mT5 relative position bucketing and pure-NumPy model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.seq2seq_core import (
    EPS_RMS,
    CrossAttentionKVCache,
    F,
    SelfAttentionKVCache,
    activation_fn,
    causal_mask,
    linear,
    multi_head_attention,
    rms_norm,
)


def t5_relative_position_bucket(
    relative_position: NDArray[Any],
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> NDArray[Any]:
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
    relative_attention_bias: NDArray[Any],
    *,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
    query_offset: int = 0,
) -> NDArray[Any]:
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

    q: NDArray[Any]
    k: NDArray[Any]
    v: NDArray[Any]
    o: NDArray[Any]
    relative_attention_bias: NDArray[Any] | None = None  # [num_buckets, num_heads]


@dataclass
class T5FFNWeights:
    """Bias-free T5 feed-forward weights (standard or gated)."""

    wi_0: NDArray[Any]
    wo: NDArray[Any]
    wi_1: NDArray[Any] | None = None  # Used when is_gated_act is True


@dataclass
class T5EncoderLayerWeights:
    self_attn_norm: NDArray[Any]
    self_attn: T5AttentionWeights
    ffn_norm: NDArray[Any]
    ffn: T5FFNWeights


@dataclass
class T5DecoderLayerWeights:
    self_attn_norm: NDArray[Any]
    self_attn: T5AttentionWeights
    cross_attn_norm: NDArray[Any]
    cross_attn: T5AttentionWeights
    ffn_norm: NDArray[Any]
    ffn: T5FFNWeights


class T5Model:
    """Pure-NumPy T5 / Flan-T5 / mT5 encoder-decoder model with bias-free RMSNorm."""

    def __init__(
        self,
        config: T5Config,
        shared_embedding: NDArray[Any],
        encoder_layers: Sequence[T5EncoderLayerWeights],
        encoder_final_norm: NDArray[Any],
        decoder_layers: Sequence[T5DecoderLayerWeights],
        decoder_final_norm: NDArray[Any],
        lm_head: NDArray[Any] | None = None,
    ) -> None:
        self.config = config
        self.shared_embedding = np.asarray(shared_embedding, dtype=F)
        self.encoder_layers = list(encoder_layers)
        self.encoder_final_norm = np.asarray(encoder_final_norm, dtype=F)
        self.decoder_layers = list(decoder_layers)
        self.decoder_final_norm = np.asarray(decoder_final_norm, dtype=F)
        self.lm_head = self.shared_embedding if lm_head is None else np.asarray(lm_head, dtype=F)
        self._act = activation_fn(config.activation)

    def _ffn(self, x: NDArray[Any], ffn: T5FFNWeights) -> NDArray[Any]:
        if self.config.is_gated_act and ffn.wi_1 is not None:
            gated = self._act(linear(x, ffn.wi_0)) * linear(x, ffn.wi_1)
            return linear(gated, ffn.wo)
        return linear(self._act(linear(x, ffn.wi_0)), ffn.wo)

    def encode(self, input_ids: Sequence[int] | NDArray[Any]) -> NDArray[Any]:
        """Encode ``input_ids`` into hidden states ``[seq_len, d_model]``."""
        ids = np.asarray(input_ids, dtype=np.int64)
        hidden = self.shared_embedding[ids]
        cfg = self.config
        position_bias: NDArray[Any] | None = None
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
            q = linear(normed, layer.self_attn.q)
            k = linear(normed, layer.self_attn.k)
            v = linear(normed, layer.self_attn.v)
            attn_out = multi_head_attention(
                q, k, v, cfg.num_heads, cfg.d_kv, scale=1.0, bias=position_bias
            )
            hidden = hidden + linear(attn_out, layer.self_attn.o)

            normed_ffn = rms_norm(hidden, layer.ffn_norm, cfg.layer_norm_epsilon)
            hidden = hidden + self._ffn(normed_ffn, layer.ffn)

        return rms_norm(hidden, self.encoder_final_norm, cfg.layer_norm_epsilon)

    def build_cross_cache(self, encoder_hidden: NDArray[Any]) -> CrossAttentionKVCache:
        """Precompute Cross-Attention ``(K, V)`` for every decoder layer."""
        cache = CrossAttentionKVCache()
        for idx, layer in enumerate(self.decoder_layers):
            cache.get_or_compute(
                idx,
                encoder_hidden,
                lambda h, w=layer.cross_attn.k: linear(h, w),
                lambda h, w=layer.cross_attn.v: linear(h, w),
            )
        return cache

    def _decoder_forward(
        self,
        decoder_input_ids: Sequence[int] | NDArray[Any],
        cross_cache: CrossAttentionKVCache,
        *,
        encoder_hidden: NDArray[Any] | None = None,
        self_kv_cache: SelfAttentionKVCache | None = None,
        query_offset: int = 0,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        ids = np.asarray(decoder_input_ids, dtype=np.int64)
        hidden = self.shared_embedding[ids]
        cfg = self.config
        q_len = hidden.shape[0]
        k_len = query_offset + q_len
        causal = causal_mask(q_len, k_len, query_offset=query_offset)
        position_bias: NDArray[Any] | None = None

        for idx, layer in enumerate(self.decoder_layers):
            normed = rms_norm(hidden, layer.self_attn_norm, cfg.layer_norm_epsilon)
            q = linear(normed, layer.self_attn.q)
            k = linear(normed, layer.self_attn.k)
            v = linear(normed, layer.self_attn.v)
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

            self_out = multi_head_attention(
                q, k, v, cfg.num_heads, cfg.d_kv, scale=1.0, bias=position_bias
            )
            hidden = hidden + linear(self_out, layer.self_attn.o)

            normed_cross = rms_norm(hidden, layer.cross_attn_norm, cfg.layer_norm_epsilon)
            cq = linear(normed_cross, layer.cross_attn.q)
            cached_kv = cross_cache.get(idx)
            if cached_kv is None:
                if encoder_hidden is None:
                    raise ValueError(f"Cross-attention cache missing layer {idx} and encoder_hidden was not provided.")
                ck, cv = cross_cache.get_or_compute(
                    idx,
                    encoder_hidden,
                    lambda h, w=layer.cross_attn.k: linear(h, w),
                    lambda h, w=layer.cross_attn.v: linear(h, w),
                )
            else:
                ck, cv = cached_kv

            cross_out = multi_head_attention(cq, ck, cv, cfg.num_heads, cfg.d_kv, scale=1.0)
            hidden = hidden + linear(cross_out, layer.cross_attn.o)

            normed_ffn = rms_norm(hidden, layer.ffn_norm, cfg.layer_norm_epsilon)
            hidden = hidden + self._ffn(normed_ffn, layer.ffn)

        hidden = rms_norm(hidden, self.decoder_final_norm, cfg.layer_norm_epsilon)
        logits = linear(hidden, self.lm_head)
        return logits, hidden

    def decode_sequence(
        self,
        decoder_input_ids: Sequence[int] | NDArray[Any],
        cross_cache: CrossAttentionKVCache,
        encoder_hidden: NDArray[Any] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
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
        encoder_hidden: NDArray[Any] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Single incremental decoder step returning ``(logits[vocab], hidden[d_model])``."""
        logits, hidden = self._decoder_forward(
            [token_id],
            cross_cache,
            encoder_hidden=encoder_hidden,
            self_kv_cache=self_kv_cache,
            query_offset=position,
        )
        return logits[0], hidden[0]

    def greedy_decode(self, input_ids: Sequence[int] | NDArray[Any], max_new_tokens: int = 32) -> list[int]:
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
