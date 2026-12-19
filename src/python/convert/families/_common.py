"""Shared config validation, tensor lookup, and mapping helpers for converter families.

Only imports stdlib, numpy, and `convert.families.family` so any family module
can import from `_common` without introducing circular dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.families.family import refuse

__all__ = [
    "default_rope_and_eps",
    "llama_gguf_map",
    "llama_hf_map",
    "lookup_first",
    "lookup_first_in_configs",
    "moe_gguf_base",
    "optional_positive_float",
    "optional_positive_int",
    "pick_tensor",
    "require_mapping",
    "require_non_neg_int",
    "require_pos_float",
    "require_pos_int",
    "strict_int",
]

Float32Array = NDArray[np.float32]


def lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    """Return the first non-``None`` value in *config* matching any key in *keys*."""
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def lookup_first_in_configs(
    configs: tuple[Mapping[str, Any], ...],
    keys: tuple[str, ...],
    default: Any = None,
) -> Any:
    """Return the first non-``None`` value across *configs* matching any key in *keys*."""
    for cfg in configs:
        for key in keys:
            if key in cfg and cfg[key] is not None:
                return cfg[key]
    return default


def require_pos_int(value: Any, name: str, model_type: str) -> int:
    """Validate that *value* is a strictly positive ``int`` (not ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def require_non_neg_int(value: Any, name: str, model_type: str) -> int:
    """Validate that *value* is a non-negative ``int`` (not ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        refuse(f"{model_type} requires non-negative integer {name}, got {value!r}")
    return value


def require_pos_float(value: Any, name: str, model_type: str, *, kind: str = "number") -> float:
    """Validate that *value* is a positive number (not ``bool``) and return it as ``float``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
        refuse(f"{model_type} requires positive {kind} {name}, got {value!r}")
    return float(value)


def require_mapping(value: Any, label: str = "config.json") -> Mapping[str, Any]:
    """Validate that *value* is a ``Mapping`` or call ``refuse``."""
    if not isinstance(value, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], value)


def strict_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    """Validate that *value* is an integer (or ``np.integer``, excluding ``bool``) with optional lower bound."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        refuse(f"{label} must be an integer, got {value!r}")
    parsed = int(cast(int, value))
    if min_value is not None and parsed < min_value:
        refuse(f"{label} must be >= {min_value}, got {parsed}")
    return parsed


def optional_positive_int(config: Mapping[str, Any], key: str, default: int | None = None) -> int | None:
    """Return a validated positive integer for *key* from *config*, or *default* when absent/``None``."""
    raw = config.get(key)
    if raw is None:
        return default
    return strict_int(raw, key, min_value=1)


def optional_positive_float(config: Mapping[str, Any], key: str, default: float) -> float:
    """Return a validated finite positive float for *key* from *config*, or *default* when absent/``None``."""
    raw = config.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        refuse(f"{key} must be a number, got {raw!r}")
    val = float(cast(float, raw))
    if not np.isfinite(val) or val <= 0.0:
        refuse(f"{key} must be finite and > 0, got {raw!r}")
    return val


def pick_tensor(tensors: Mapping[str, ArrayLike], candidates: tuple[str, ...]) -> Float32Array | None:
    """Return the first matching candidate tensor as a finite contiguous ``float32`` array."""
    for name in candidates:
        if name in tensors:
            arr = np.asarray(tensors[name], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Tensor {name!r} contains non-finite values")
            return np.ascontiguousarray(arr, dtype=np.float32)
    return None


def default_rope_and_eps(
    config: Mapping[str, Any],
    *,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
) -> dict[str, Any]:
    """Return a shallow copy of *config* with default ``rms_norm_eps`` and ``rope_theta`` populated."""
    out = dict(require_mapping(config))
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = rms_norm_eps
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = rope_theta
    return out


def moe_gguf_base(
    key: Callable[..., Any],
    tensors: Mapping[str, Any],
    *,
    base_config_fn: Callable[[Callable[..., Any], Mapping[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Build a base GGUF config dict enriched with standard MoE metadata counts."""
    cfg = base_config_fn(key, tensors)
    expert_count = key("expert_count")
    if expert_count is not None:
        cfg["n_routed_experts"] = int(expert_count)
    used_count = key("expert_used_count")
    if used_count is not None:
        cfg["num_experts_per_tok"] = int(used_count)
    shared_count = key("expert_shared_count")
    if shared_count is not None:
        cfg["n_shared_experts"] = int(shared_count)
    ff_exp = key("expert_feed_forward_length")
    if ff_exp is not None:
        cfg["moe_intermediate_size"] = int(ff_exp)
    return cfg


def llama_hf_map(prefix: str = "model.layers.{i}.") -> dict[str, str]:
    """Standard Hugging Face weight name mapping for Llama-style decoder layers."""
    return {
        "embed_tokens": "model.embed_tokens.weight",
        "attn_norm": f"{prefix}input_layernorm.weight",
        "q_proj": f"{prefix}self_attn.q_proj.weight",
        "k_proj": f"{prefix}self_attn.k_proj.weight",
        "v_proj": f"{prefix}self_attn.v_proj.weight",
        "o_proj": f"{prefix}self_attn.o_proj.weight",
        "ffn_norm": f"{prefix}post_attention_layernorm.weight",
        "gate_proj": f"{prefix}mlp.gate_proj.weight",
        "up_proj": f"{prefix}mlp.up_proj.weight",
        "down_proj": f"{prefix}mlp.down_proj.weight",
        "output_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
    }


def llama_gguf_map() -> dict[str, str]:
    """Standard GGUF tensor name mapping for Llama-style decoder layers."""
    return {
        "embed_tokens": "token_embd.weight",
        "attn_norm": "blk.{i}.attn_norm.weight",
        "q_proj": "blk.{i}.attn_q.weight",
        "k_proj": "blk.{i}.attn_k.weight",
        "v_proj": "blk.{i}.attn_v.weight",
        "o_proj": "blk.{i}.attn_output.weight",
        "ffn_norm": "blk.{i}.ffn_norm.weight",
        "gate_proj": "blk.{i}.ffn_gate.weight",
        "up_proj": "blk.{i}.ffn_up.weight",
        "down_proj": "blk.{i}.ffn_down.weight",
        "output_norm": "output_norm.weight",
        "lm_head": "output.weight",
    }
