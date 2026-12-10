"""T960.2: Llama 4 (`llama4_text`) NumPy reference inference engine.

Implements:
- iRoPE (Interleaved RoPE / NoPE layers with RoPE bypass on NoPE layers)
- Long-context query temperature scaling on NoPE layers
- Chunked Local Attention (`[chunk_start, pos]`) on RoPE layers
- Shared Expert + Routed Top-K MoE sum path (sigmoid or softmax routing)
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from engine.layers import (
    apply_irope,
    llama4_attention_step,
    rmsnorm,
    rope_frequencies,
    silu,
)
from engine.moe import shared_routed_moe_forward


@dataclass(frozen=True)
class Llama4Config:
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int = 8192
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-5
    attention_chunk_size: int = 8192
    nope_layers: tuple[bool, ...] = ()
    use_temperature_tuning: bool = True
    floor_scale: float = 8192.0
    attn_scale: float = 0.1
    use_qk_norm: bool = False
    n_experts: int = 16
    top_k: int = 1
    expert_dim: int = 0
    shared_dim: int = 0
    dense_dim: int = 0
    moe_layers: tuple[bool, ...] = ()
    router_act: str = "sigmoid"
    norm_topk_prob: bool = False

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Llama4Config:
        return cls(
            dim=int(cfg["dim"]),
            n_layers=int(cfg["n_layers"]),
            n_heads=int(cfg["n_heads"]),
            n_kv_heads=int(cfg["n_kv_heads"]),
            head_dim=int(cfg["head_dim"]),
            vocab_size=int(cfg.get("vocab_size", 0)),
            max_seq_len=int(cfg.get("max_seq_len", 8192)),
            rope_theta=float(cfg.get("rope_theta", 500000.0)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            attention_chunk_size=int(cfg.get("attention_chunk_size", 8192)),
            nope_layers=tuple(bool(v) for v in cfg["nope_layers"]),
            use_temperature_tuning=bool(cfg.get("use_temperature_tuning", True)),
            floor_scale=float(cfg.get("floor_scale", 8192.0)),
            attn_scale=float(cfg.get("attn_scale", 0.1)),
            use_qk_norm=bool(cfg.get("use_qk_norm", False)),
            n_experts=int(cfg.get("n_experts", 16)),
            top_k=int(cfg.get("top_k", 1)),
            expert_dim=int(cfg.get("expert_dim", 0)),
            shared_dim=int(cfg.get("shared_dim", 0)),
            dense_dim=int(cfg.get("dense_dim", 0)),
            moe_layers=tuple(bool(v) for v in cfg["moe_layers"]),
            router_act=str(cfg.get("router_act", "sigmoid")),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", False)),
        )


class Llama4KvCache:
    """Per-layer GQA KV cache for Llama 4 forward pass."""

    def __init__(self, n_layers: int, max_seq_len: int, n_kv_heads: int, head_dim: int) -> None:
        self.n_layers = int(n_layers)
        self.max_seq_len = int(max_seq_len)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.k = np.zeros((self.n_layers, self.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self.v = np.zeros((self.n_layers, self.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)

    def reset(self) -> None:
        self.k.fill(0.0)
        self.v.fill(0.0)


def llama4_layer_forward_step(
    x: np.ndarray,
    pos: int,
    layer_idx: int,
    cfg: Llama4Config,
    layer_weights: Mapping[str, Any],
    cache: Llama4KvCache,
) -> np.ndarray:
    """Run one Llama 4 decoder layer (iRoPE/Chunked Attention + Shared/Routed MoE or Dense SwiGLU)."""
    x = np.asarray(x, dtype=np.float32)
    is_nope = bool(cfg.nope_layers[layer_idx])
    is_moe = bool(cfg.moe_layers[layer_idx])

    # 1. Pre-attention RMSNorm & QKV projections
    xb = rmsnorm(x, layer_weights["att_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
    q = (layer_weights["wq"] @ xb).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)
    k = (layer_weights["wk"] @ xb).reshape(cfg.n_kv_heads, cfg.head_dim).astype(np.float32)
    v = (layer_weights["wv"] @ xb).reshape(cfg.n_kv_heads, cfg.head_dim).astype(np.float32)

    # 2. iRoPE: apply RoPE on RoPE layers, bypass on NoPE layers
    if not is_nope:
        freqs = rope_frequencies(cfg.head_dim, cfg.rope_theta)
        angles = np.float64(pos) * freqs
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        q = apply_irope(q, cos, sin, is_nope=False)
        k = apply_irope(k, cos, sin, is_nope=False)

    # Optional QK L2/RMS norm on RoPE layers
    if not is_nope and cfg.use_qk_norm:
        q = q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + np.float32(cfg.rms_norm_eps))
        k = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + np.float32(cfg.rms_norm_eps))

    cache.k[layer_idx, pos] = k
    cache.v[layer_idx, pos] = v

    # 3. Attention: NoPE global + temperature scaling OR RoPE chunked local attention
    attn_out = llama4_attention_step(
        q,
        cache.k[layer_idx],
        cache.v[layer_idx],
        pos,
        is_nope=is_nope,
        chunk_size=cfg.attention_chunk_size,
        use_temperature_tuning=cfg.use_temperature_tuning,
        floor_scale=cfg.floor_scale,
        attn_scale=cfg.attn_scale,
    )
    x = (x + (layer_weights["wo"] @ attn_out.reshape(-1))).astype(np.float32)

    # 4. Post-attention RMSNorm & Shared+Routed MoE (or Dense FFN)
    xn = rmsnorm(x, layer_weights["ffn_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
    if is_moe:
        ffn_out = shared_routed_moe_forward(
            xn,
            layer_weights["router_weight"],
            layer_weights["expert_w1"],
            layer_weights["expert_w2"],
            layer_weights["expert_w3"],
            top_k=cfg.top_k,
            shared_w1=layer_weights["shared_w1"],
            shared_w2=layer_weights["shared_w2"],
            shared_w3=layer_weights["shared_w3"],
            router_act=cfg.router_act,
            norm_topk_prob=cfg.norm_topk_prob,
        )
    else:
        gate = silu(layer_weights["w1"] @ xn)
        up = layer_weights["w3"] @ xn
        ffn_out = (layer_weights["w2"] @ (gate * up)).astype(np.float32)

    return (x + ffn_out).astype(np.float32)


def llama4_forward_step(
    token_id: int,
    pos: int,
    cfg: Llama4Config,
    model_weights: Mapping[str, Any],
    cache: Llama4KvCache,
) -> np.ndarray:
    """Run full Llama 4 forward step from token ID to vocabulary logits."""
    x = np.asarray(model_weights["embed_tokens"][int(token_id)], dtype=np.float32).copy()
    for layer_idx in range(cfg.n_layers):
        x = llama4_layer_forward_step(x, pos, layer_idx, cfg, model_weights["layers"][layer_idx], cache)
    x_norm = rmsnorm(x, model_weights["final_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
    return (model_weights["lm_head"] @ x_norm).astype(np.float32)
