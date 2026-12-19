"""T960.2, T1641: Llama 4 (`llama4_text`) NumPy reference inference engine.

Implements:
- iRoPE (Interleaved RoPE / NoPE layers with RoPE bypass on NoPE layers)
- Long-context query temperature scaling on NoPE layers
- Chunked Local Attention (`[chunk_start, pos]`) on RoPE layers
- Shared Expert + Routed Top-K MoE sum path (sigmoid or softmax routing)
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np

from engine.layers import (
    apply_irope,
    llama4_attention_step,
    rmsnorm,
    rope_frequencies,
    silu,
)
from engine.moe import shared_routed_moe_forward

# T1641: Memory safety ceiling for Llama 4 KV cache allocations (128M float32 elements per K/V tensor = 512 MB each).
MAX_KV_CACHE_ELEMENTS: Final[int] = 128 * 1024 * 1024
_VALID_ROUTER_ACTS: Final[frozenset[str]] = frozenset({"sigmoid", "softmax"})


def _require_int(value: object, *, field: str, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field}: expected integer, got {type(value).__name__}")
    parsed = int(cast(int, value))
    if parsed < min_value:
        raise ValueError(f"{field}: value {parsed} is below minimum {min_value}")
    return parsed


def _require_float(value: object, *, field: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field}: expected finite float, got {type(value).__name__}")
    parsed = float(cast(float, value))
    if not math.isfinite(parsed):
        raise ValueError(f"{field}: must be finite, got {parsed!r}")
    if positive and parsed <= 0.0:
        raise ValueError(f"{field}: must be positive, got {parsed!r}")
    return parsed


def _require_bool_tuple(value: object, *, field: str) -> tuple[bool, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{field}: expected iterable of booleans, got {type(cast(object, value)).__name__}")
    out: list[bool] = []
    for idx, item in enumerate(cast(Iterable[Any], value)):
        if isinstance(item, bool):
            out.append(item)
        elif isinstance(item, (int, np.integer)) and int(cast(int, item)) in (0, 1):
            out.append(bool(cast(int, item)))
        else:
            raise ValueError(f"{field}[{idx}]: expected boolean, got {type(cast(object, item)).__name__}")
    return tuple(out)


def _require_keys(mapping: Mapping[str, Any], keys: Sequence[str], *, context: str) -> None:
    for key in keys:
        if key not in mapping:
            raise KeyError(f"{context}: missing required key {key!r}")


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

    def __post_init__(self) -> None:
        dim = _require_int(self.dim, field="dim", min_value=1)
        n_layers = _require_int(self.n_layers, field="n_layers", min_value=1)
        n_heads = _require_int(self.n_heads, field="n_heads", min_value=1)
        n_kv_heads = _require_int(self.n_kv_heads, field="n_kv_heads", min_value=1)
        head_dim = _require_int(self.head_dim, field="head_dim", min_value=2)
        _require_int(self.vocab_size, field="vocab_size", min_value=0)
        _require_int(self.max_seq_len, field="max_seq_len", min_value=1)
        _require_int(self.attention_chunk_size, field="attention_chunk_size", min_value=1)
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        _require_float(self.rope_theta, field="rope_theta", positive=True)
        _require_float(self.rms_norm_eps, field="rms_norm_eps", positive=True)
        _require_float(self.floor_scale, field="floor_scale", positive=True)
        _require_float(self.attn_scale, field="attn_scale", positive=False)
        n_experts = _require_int(self.n_experts, field="n_experts", min_value=1)
        top_k = _require_int(self.top_k, field="top_k", min_value=1)
        if top_k > n_experts:
            raise ValueError(f"top_k ({top_k}) cannot exceed n_experts ({n_experts})")
        _require_int(self.expert_dim, field="expert_dim", min_value=0)
        _require_int(self.shared_dim, field="shared_dim", min_value=0)
        _require_int(self.dense_dim, field="dense_dim", min_value=0)
        if self.router_act not in _VALID_ROUTER_ACTS:
            raise ValueError(f"Unsupported router_act {self.router_act!r}; expected one of {sorted(_VALID_ROUTER_ACTS)}")
        if self.nope_layers and len(self.nope_layers) != n_layers:
            raise ValueError(f"nope_layers length ({len(self.nope_layers)}) must match n_layers ({n_layers})")
        if self.moe_layers and len(self.moe_layers) != n_layers:
            raise ValueError(f"moe_layers length ({len(self.moe_layers)}) must match n_layers ({n_layers})")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> Llama4Config:
        if not isinstance(cast(object, cfg), Mapping):
            raise TypeError(f"Llama4Config.from_dict: expected mapping, got {type(cfg).__name__}")
        return cls(
            dim=_require_int(cfg["dim"], field="dim", min_value=1),
            n_layers=_require_int(cfg["n_layers"], field="n_layers", min_value=1),
            n_heads=_require_int(cfg["n_heads"], field="n_heads", min_value=1),
            n_kv_heads=_require_int(cfg["n_kv_heads"], field="n_kv_heads", min_value=1),
            head_dim=_require_int(cfg["head_dim"], field="head_dim", min_value=2),
            vocab_size=_require_int(cfg.get("vocab_size", 0), field="vocab_size", min_value=0),
            max_seq_len=_require_int(cfg.get("max_seq_len", 8192), field="max_seq_len", min_value=1),
            rope_theta=_require_float(cfg.get("rope_theta", 500000.0), field="rope_theta", positive=True),
            rms_norm_eps=_require_float(cfg.get("rms_norm_eps", 1e-5), field="rms_norm_eps", positive=True),
            attention_chunk_size=_require_int(cfg.get("attention_chunk_size", 8192), field="attention_chunk_size", min_value=1),
            nope_layers=_require_bool_tuple(cfg["nope_layers"], field="nope_layers"),
            use_temperature_tuning=bool(cfg.get("use_temperature_tuning", True)),
            floor_scale=_require_float(cfg.get("floor_scale", 8192.0), field="floor_scale", positive=True),
            attn_scale=_require_float(cfg.get("attn_scale", 0.1), field="attn_scale", positive=False),
            use_qk_norm=bool(cfg.get("use_qk_norm", False)),
            n_experts=_require_int(cfg.get("n_experts", 16), field="n_experts", min_value=1),
            top_k=_require_int(cfg.get("top_k", 1), field="top_k", min_value=1),
            expert_dim=_require_int(cfg.get("expert_dim", 0), field="expert_dim", min_value=0),
            shared_dim=_require_int(cfg.get("shared_dim", 0), field="shared_dim", min_value=0),
            dense_dim=_require_int(cfg.get("dense_dim", 0), field="dense_dim", min_value=0),
            moe_layers=_require_bool_tuple(cfg["moe_layers"], field="moe_layers"),
            router_act=str(cfg.get("router_act", "sigmoid")),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", False)),
        )


class Llama4KvCache:
    """Per-layer GQA KV cache for Llama 4 forward pass."""

    n_layers: int
    max_seq_len: int
    n_kv_heads: int
    head_dim: int
    k: np.ndarray[Any, np.dtype[np.float32]]
    v: np.ndarray[Any, np.dtype[np.float32]]

    def __init__(self, n_layers: int, max_seq_len: int, n_kv_heads: int, head_dim: int) -> None:
        self.n_layers = _require_int(n_layers, field="n_layers", min_value=1)
        self.max_seq_len = _require_int(max_seq_len, field="max_seq_len", min_value=1)
        self.n_kv_heads = _require_int(n_kv_heads, field="n_kv_heads", min_value=1)
        self.head_dim = _require_int(head_dim, field="head_dim", min_value=1)
        total_elements = self.n_layers * self.max_seq_len * self.n_kv_heads * self.head_dim
        if total_elements > MAX_KV_CACHE_ELEMENTS:
            raise ValueError(
                f"Llama4KvCache allocation of {total_elements} float32 elements per tensor exceeds "
                f"MAX_KV_CACHE_ELEMENTS ({MAX_KV_CACHE_ELEMENTS})"
            )
        self.k = np.zeros((self.n_layers, self.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)
        self.v = np.zeros((self.n_layers, self.max_seq_len, self.n_kv_heads, self.head_dim), dtype=np.float32)

    def reset(self) -> None:
        self.k.fill(0.0)
        self.v.fill(0.0)


def llama4_layer_forward_step(
    x: np.ndarray[Any, Any],
    pos: int,
    layer_idx: int,
    cfg: Llama4Config,
    layer_weights: Mapping[str, Any],
    cache: Llama4KvCache,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Run one Llama 4 decoder layer (iRoPE/Chunked Attention + Shared/Routed MoE or Dense SwiGLU)."""
    if not isinstance(cast(object, cfg), Llama4Config):
        raise TypeError(f"cfg must be Llama4Config, got {type(cfg).__name__}")
    if not isinstance(cast(object, cache), Llama4KvCache):
        raise TypeError(f"cache must be Llama4KvCache, got {type(cache).__name__}")
    if not isinstance(cast(object, layer_weights), Mapping):
        raise TypeError(f"layer_weights must be a mapping, got {type(layer_weights).__name__}")

    safe_pos = _require_int(pos, field="pos", min_value=0)
    if safe_pos >= cache.max_seq_len:
        raise IndexError(f"pos {safe_pos} out of range for cache.max_seq_len={cache.max_seq_len}")
    safe_layer = _require_int(layer_idx, field="layer_idx", min_value=0)
    if safe_layer >= cfg.n_layers or safe_layer >= cache.n_layers:
        raise IndexError(
            f"layer_idx {safe_layer} out of range for cfg.n_layers={cfg.n_layers}, cache.n_layers={cache.n_layers}"
        )
    if safe_layer >= len(cfg.nope_layers) or safe_layer >= len(cfg.moe_layers):
        raise IndexError(f"layer_idx {safe_layer} out of range for nope_layers/moe_layers masks")
    if cache.n_kv_heads != cfg.n_kv_heads or cache.head_dim != cfg.head_dim:
        raise ValueError(
            f"cache shape (n_kv_heads={cache.n_kv_heads}, head_dim={cache.head_dim}) "
            f"does not match cfg (n_kv_heads={cfg.n_kv_heads}, head_dim={cfg.head_dim})"
        )

    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim != 1 or x_arr.shape[0] != cfg.dim:
        raise ValueError(f"Expected 1-D activation vector of shape ({cfg.dim},), got {x_arr.shape}")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Input activation vector x must contain only finite values (no NaN/Inf)")

    is_nope = bool(cfg.nope_layers[safe_layer])
    is_moe = bool(cfg.moe_layers[safe_layer])

    _require_keys(layer_weights, ("att_norm", "wq", "wk", "wv", "wo", "ffn_norm"), context="layer_weights")
    if is_moe:
        _require_keys(
            layer_weights,
            ("router_weight", "expert_w1", "expert_w2", "expert_w3", "shared_w1", "shared_w2", "shared_w3"),
            context="layer_weights (MoE)",
        )
    else:
        _require_keys(layer_weights, ("w1", "w2", "w3"), context="layer_weights (Dense)")

    # 1. Pre-attention RMSNorm & QKV projections
    xb = rmsnorm(x_arr, layer_weights["att_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
    q = (layer_weights["wq"] @ xb).reshape(cfg.n_heads, cfg.head_dim).astype(np.float32)
    k = (layer_weights["wk"] @ xb).reshape(cfg.n_kv_heads, cfg.head_dim).astype(np.float32)
    v = (layer_weights["wv"] @ xb).reshape(cfg.n_kv_heads, cfg.head_dim).astype(np.float32)

    # 2. iRoPE: apply RoPE on RoPE layers, bypass on NoPE layers
    if not is_nope:
        freqs = rope_frequencies(cfg.head_dim, cfg.rope_theta)
        angles = np.float64(safe_pos) * freqs
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        q = apply_irope(q, cos, sin, is_nope=False)
        k = apply_irope(k, cos, sin, is_nope=False)

    # Optional QK L2/RMS norm on RoPE layers
    if not is_nope and cfg.use_qk_norm:
        q = q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + np.float32(cfg.rms_norm_eps))
        k = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + np.float32(cfg.rms_norm_eps))

    cache.k[safe_layer, safe_pos] = k
    cache.v[safe_layer, safe_pos] = v

    # 3. Attention: NoPE global + temperature scaling OR RoPE chunked local attention
    attn_out = llama4_attention_step(
        q,
        cache.k[safe_layer],
        cache.v[safe_layer],
        safe_pos,
        is_nope=is_nope,
        chunk_size=cfg.attention_chunk_size,
        use_temperature_tuning=cfg.use_temperature_tuning,
        floor_scale=cfg.floor_scale,
        attn_scale=cfg.attn_scale,
    )
    x_arr = (x_arr + (layer_weights["wo"] @ attn_out.reshape(-1))).astype(np.float32)

    # 4. Post-attention RMSNorm & Shared+Routed MoE (or Dense FFN)
    xn = rmsnorm(x_arr, layer_weights["ffn_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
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

    return (x_arr + ffn_out).astype(np.float32)


def llama4_forward_step(
    token_id: int,
    pos: int,
    cfg: Llama4Config,
    model_weights: Mapping[str, Any],
    cache: Llama4KvCache,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Run full Llama 4 forward step from token ID to vocabulary logits."""
    if not isinstance(cast(object, cfg), Llama4Config):
        raise TypeError(f"cfg must be Llama4Config, got {type(cfg).__name__}")
    if not isinstance(cast(object, cache), Llama4KvCache):
        raise TypeError(f"cache must be Llama4KvCache, got {type(cache).__name__}")
    if not isinstance(cast(object, model_weights), Mapping):
        raise TypeError(f"model_weights must be a mapping, got {type(model_weights).__name__}")

    _require_keys(model_weights, ("embed_tokens", "layers", "final_norm", "lm_head"), context="model_weights")
    safe_token = _require_int(token_id, field="token_id", min_value=0)
    safe_pos = _require_int(pos, field="pos", min_value=0)

    embed_tokens = np.asarray(model_weights["embed_tokens"], dtype=np.float32)
    if embed_tokens.ndim != 2 or embed_tokens.shape[1] != cfg.dim:
        raise ValueError(f"embed_tokens must have shape (vocab_size, {cfg.dim}), got {embed_tokens.shape}")
    if safe_token >= embed_tokens.shape[0]:
        raise IndexError(f"token_id {safe_token} out of range for vocab_size={embed_tokens.shape[0]}")

    layers = model_weights["layers"]
    if not isinstance(layers, Sequence):
        raise ValueError(f"model_weights['layers'] must have at least {cfg.n_layers} layers")
    layers_seq = cast(Sequence[Mapping[str, Any]], layers)
    if len(layers_seq) < cfg.n_layers:
        raise ValueError(f"model_weights['layers'] must have at least {cfg.n_layers} layers")

    x = embed_tokens[safe_token].copy()
    for layer_idx in range(cfg.n_layers):
        x = llama4_layer_forward_step(x, safe_pos, layer_idx, cfg, layers_seq[layer_idx], cache)
    x_norm = rmsnorm(x, model_weights["final_norm"], eps=cfg.rms_norm_eps).astype(np.float32)
    return (model_weights["lm_head"] @ x_norm).astype(np.float32)
