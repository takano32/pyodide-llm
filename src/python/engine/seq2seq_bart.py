"""BART / NLLB (m2m_100) pure-NumPy encoder-decoder model and sinusoidal embeddings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.seq2seq_core import (
    EPS_LN,
    CrossAttentionKVCache,
    F,
    SelfAttentionKVCache,
    activation_fn,
    causal_mask,
    layer_norm,
    linear,
    multi_head_attention,
)


def _empty_lang_map() -> dict[str, int]:
    return {}


def sinusoidal_position_embeddings(num_positions: int, d_model: int, padding_idx: int = 1) -> NDArray[Any]:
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
    lang_code_to_id: Mapping[str, int] = field(default_factory=_empty_lang_map)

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
    weight: NDArray[Any]
    bias: NDArray[Any] | None = None


@dataclass
class BartAttentionWeights:
    q: LinearWeights
    k: LinearWeights
    v: LinearWeights
    o: LinearWeights


@dataclass
class NormWeights:
    weight: NDArray[Any]
    bias: NDArray[Any] | None = None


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
        shared_embedding: NDArray[Any],
        encoder_pos_embedding: NDArray[Any],
        decoder_pos_embedding: NDArray[Any],
        encoder_layers: Sequence[BartEncoderLayerWeights],
        decoder_layers: Sequence[BartDecoderLayerWeights],
        *,
        encoder_final_norm: NormWeights | None = None,
        decoder_final_norm: NormWeights | None = None,
        lm_head: NDArray[Any] | None = None,
        final_logits_bias: NDArray[Any] | None = None,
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
        self._act = activation_fn(config.activation)
        self._embed_scale = F(np.sqrt(config.d_model)) if config.scale_embedding else F(1.0)

    def _embed(self, ids: NDArray[Any], pos_table: NDArray[Any], offset: int) -> NDArray[Any]:
        tok = self.shared_embedding[ids] * self._embed_scale
        positions = np.arange(offset, offset + len(ids), dtype=np.int64) + self.position_offset
        return (tok + pos_table[positions]).astype(F, copy=False)

    def _norm(self, x: NDArray[Any], nw: NormWeights) -> NDArray[Any]:
        return layer_norm(x, nw.weight, nw.bias, self.config.layer_norm_epsilon)

    def encode(self, input_ids: Sequence[int] | NDArray[Any]) -> NDArray[Any]:
        ids = np.asarray(input_ids, dtype=np.int64)
        hidden = self._embed(ids, self.encoder_pos_embedding, offset=0)
        cfg = self.config
        scale = 1.0 / np.sqrt(cfg.encoder_head_dim)

        for layer in self.encoder_layers:
            residual = hidden
            x = self._norm(hidden, layer.self_attn_norm) if cfg.normalize_before else hidden
            q = linear(x, layer.self_attn.q.weight, layer.self_attn.q.bias)
            k = linear(x, layer.self_attn.k.weight, layer.self_attn.k.bias)
            v = linear(x, layer.self_attn.v.weight, layer.self_attn.v.bias)
            attn_out = multi_head_attention(
                q, k, v, cfg.encoder_attention_heads, cfg.encoder_head_dim, scale=scale
            )
            hidden = residual + linear(attn_out, layer.self_attn.o.weight, layer.self_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.self_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.ffn_norm) if cfg.normalize_before else hidden
            ffn_out = self._act(linear(x, layer.fc1.weight, layer.fc1.bias))
            hidden = residual + linear(ffn_out, layer.fc2.weight, layer.fc2.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.ffn_norm)

        if self.encoder_final_norm is not None:
            hidden = self._norm(hidden, self.encoder_final_norm)
        return hidden

    def build_cross_cache(self, encoder_hidden: NDArray[Any]) -> CrossAttentionKVCache:
        """Precompute Cross-Attention ``(K, V)`` for every decoder layer."""
        cache = CrossAttentionKVCache()
        for idx, layer in enumerate(self.decoder_layers):
            cache.get_or_compute(
                idx,
                encoder_hidden,
                lambda h, w=layer.cross_attn.k: linear(h, w.weight, w.bias),
                lambda h, w=layer.cross_attn.v: linear(h, w.weight, w.bias),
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
        hidden = self._embed(ids, self.decoder_pos_embedding, offset=query_offset)
        cfg = self.config
        q_len = hidden.shape[0]
        k_len = query_offset + q_len
        causal = causal_mask(q_len, k_len, query_offset=query_offset)
        scale = 1.0 / np.sqrt(cfg.decoder_head_dim)

        for idx, layer in enumerate(self.decoder_layers):
            residual = hidden
            x = self._norm(hidden, layer.self_attn_norm) if cfg.normalize_before else hidden
            q = linear(x, layer.self_attn.q.weight, layer.self_attn.q.bias)
            k = linear(x, layer.self_attn.k.weight, layer.self_attn.k.bias)
            v = linear(x, layer.self_attn.v.weight, layer.self_attn.v.bias)
            if self_kv_cache is not None:
                k, v = self_kv_cache.append(idx, k, v)
            self_out = multi_head_attention(
                q, k, v, cfg.decoder_attention_heads, cfg.decoder_head_dim, scale=scale, bias=causal
            )
            hidden = residual + linear(self_out, layer.self_attn.o.weight, layer.self_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.self_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.cross_attn_norm) if cfg.normalize_before else hidden
            cq = linear(x, layer.cross_attn.q.weight, layer.cross_attn.q.bias)
            cached_kv = cross_cache.get(idx)
            if cached_kv is None:
                if encoder_hidden is None:
                    raise ValueError(f"Cross-attention cache missing layer {idx} and encoder_hidden was not provided.")
                ck, cv = cross_cache.get_or_compute(
                    idx,
                    encoder_hidden,
                    lambda h, w=layer.cross_attn.k: linear(h, w.weight, w.bias),
                    lambda h, w=layer.cross_attn.v: linear(h, w.weight, w.bias),
                )
            else:
                ck, cv = cached_kv
            cross_out = multi_head_attention(
                cq, ck, cv, cfg.decoder_attention_heads, cfg.decoder_head_dim, scale=scale
            )
            hidden = residual + linear(cross_out, layer.cross_attn.o.weight, layer.cross_attn.o.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.cross_attn_norm)

            residual = hidden
            x = self._norm(hidden, layer.ffn_norm) if cfg.normalize_before else hidden
            ffn_out = self._act(linear(x, layer.fc1.weight, layer.fc1.bias))
            hidden = residual + linear(ffn_out, layer.fc2.weight, layer.fc2.bias)
            if not cfg.normalize_before:
                hidden = self._norm(hidden, layer.ffn_norm)

        if self.decoder_final_norm is not None:
            hidden = self._norm(hidden, self.decoder_final_norm)
        logits = linear(hidden, self.lm_head, self.final_logits_bias)
        return logits, hidden

    def decode_sequence(
        self,
        decoder_input_ids: Sequence[int] | NDArray[Any],
        cross_cache: CrossAttentionKVCache,
        encoder_hidden: NDArray[Any] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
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
        input_ids: Sequence[int] | NDArray[Any],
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
