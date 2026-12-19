# A StableLM (T616: Japanese StableLM 3B 4E1T, StableLM 2, transformers' model_type "stablelm"): LayerNorm (weight +
# bias), partial RoPE (default 25% of each head), SwiGLU FFN, optional q/k/v biases (use_qkv_bias), optional per-head
# QK LayerNorm (use_qk_norm / qk_layernorm, T3126), and optional parallel residual (use_parallel_residual).
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeGuard, cast

from convert.families.family import Family, nothing, refuse, rotary_dim
from convert.families.gpt2 import layer_norm_agrees
from convert.families.llama import has_bias, has_qk_norm


class _HeadDims(Protocol):
    n_heads: int
    n_kv_heads: int


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _normalize_qk_norm_flag(cfg: Mapping[str, Any]) -> bool:
    raw_use_qk = cfg.get("use_qk_norm")
    raw_qk_ln = cfg.get("qk_layernorm")
    if raw_use_qk is not None and not isinstance(raw_use_qk, bool):
        raise ValueError(f"Invalid StableLM use_qk_norm: expected bool, got {raw_use_qk!r}")
    if raw_qk_ln is not None and not isinstance(raw_qk_ln, bool):
        raise ValueError(f"Invalid StableLM qk_layernorm: expected bool, got {raw_qk_ln!r}")
    return bool(raw_use_qk) or bool(raw_qk_ln)


def stablelm_sources(
    d: _HeadDims,
    prefix: str,
    rotary: int | None,
) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    n_heads = getattr(d, "n_heads", None)
    n_kv_heads = getattr(d, "n_kv_heads", None)
    if not _is_int(n_heads) or n_heads <= 0:
        raise ValueError(f"Invalid n_heads in StableLM dims: expected positive int, got {n_heads!r}")
    if not _is_int(n_kv_heads) or n_kv_heads <= 0:
        raise ValueError(f"Invalid n_kv_heads in StableLM dims: expected positive int, got {n_kv_heads!r}")
    if rotary is not None and (not _is_int(rotary) or rotary < 0):
        raise ValueError(f"Invalid rotary dim in StableLM sources: expected non-negative int or None, got {rotary!r}")

    layer = "model.layers.{}."
    norm_turn: tuple[Any, ...] = ("heads", 1, 0, 1, rotary)
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": (layer + "input_layernorm.weight", None),
        "ln_att_bias": (layer + "input_layernorm.bias", None),
        "wq": (layer + "self_attn.q_proj.weight", ("heads", 1, 0, n_heads, rotary)),
        "wk": (layer + "self_attn.k_proj.weight", ("heads", 1, 0, n_kv_heads, rotary)),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "bq": (layer + "self_attn.q_proj.bias", ("heads", 1, 0, n_heads, rotary)),
        "bk": (layer + "self_attn.k_proj.bias", ("heads", 1, 0, n_kv_heads, rotary)),
        "bv": (layer + "self_attn.v_proj.bias", None),
        "q_norm": (layer + "self_attn.q_norm.weight", norm_turn),
        "k_norm": (layer + "self_attn.k_norm.weight", norm_turn),
        "rms_ffn_weight": (layer + "post_attention_layernorm.weight", None),
        "ln_ffn_bias": (layer + "post_attention_layernorm.bias", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "ln_final_bias": ("model.norm.bias", None),
        "wcls": ("lm_head.weight", None),
    }


def stablelm_names(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _require_mapping(config, "StableLM config")
    rotary_pct = cfg.get("rotary_pct", cfg.get("partial_rotary_factor", 0.25))
    if rotary_pct is not None:
        if not _is_finite_number(rotary_pct) or not (0.0 <= float(rotary_pct) <= 1.0):
            raise ValueError(
                f"Invalid StableLM rotary_pct/partial_rotary_factor: expected number in [0, 1], got {rotary_pct!r}"
            )
    rms_norm_eps = cfg.get("layer_norm_eps", cfg.get("rms_norm_eps", 1e-5))
    if not _is_finite_number(rms_norm_eps) or float(rms_norm_eps) <= 0.0:
        raise ValueError(f"Invalid StableLM layer_norm_eps: expected finite positive number, got {rms_norm_eps!r}")
    use_qk_norm = _normalize_qk_norm_flag(cfg)
    return {
        **cfg,
        "rotary_pct": rotary_pct,
        "rms_norm_eps": float(rms_norm_eps),
        "use_qk_norm": use_qk_norm,
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", False)),
    }


def stablelm_check(config: Mapping[str, Any]) -> None:
    cfg = _require_mapping(config, "StableLM config")
    if cfg.get("hidden_act", "silu") != "silu":
        refuse(f"its activation is {cfg['hidden_act']}, not silu")
    _normalize_qk_norm_flag(cfg)
    if rotary_dim(cfg) < 2:
        refuse("it rotates none of each head")


def stablelm_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    if not callable(key):
        raise TypeError(f"GGUF key accessor must be callable, got {type(key).__name__}")
    tensor_map = _require_mapping(tensors, "GGUF tensors")

    dim = key("embedding_length")
    heads = key("attention.head_count")
    if dim is not None and (not _is_int(dim) or dim <= 0):
        raise ValueError(f"Invalid GGUF embedding_length: expected positive int, got {dim!r}")
    if heads is not None and (not _is_int(heads) or heads <= 0):
        raise ValueError(f"Invalid GGUF attention.head_count: expected positive int, got {heads!r}")

    kv_heads = key("attention.head_count_kv", heads)
    if kv_heads is not None and (not _is_int(kv_heads) or kv_heads <= 0):
        raise ValueError(f"Invalid GGUF attention.head_count_kv: expected positive int, got {kv_heads!r}")

    raw_theta = key("rope.freq_base", 10000.0)
    if not _is_finite_number(raw_theta) or float(raw_theta) <= 0.0:
        raise ValueError(f"Invalid GGUF rope.freq_base: expected finite positive number, got {raw_theta!r}")

    raw_eps = key("attention.layer_norm_epsilon", 1e-5)
    if not _is_finite_number(raw_eps) or float(raw_eps) <= 0.0:
        raise ValueError(f"Invalid GGUF attention.layer_norm_epsilon: expected finite positive number, got {raw_eps!r}")

    partial_rotary_factor: float | None = None
    if dim is not None and heads is not None:
        if dim % heads != 0:
            raise ValueError(f"Invalid GGUF embedding_length ({dim}): must be divisible by head_count ({heads})")
        head_dim = dim // heads
        rope_dims = key("rope.dimension_count", 0)
        if not _is_int(rope_dims) or rope_dims < 0 or rope_dims > head_dim:
            raise ValueError(
                f"Invalid GGUF rope.dimension_count: expected int in [0, {head_dim}], got {rope_dims!r}"
            )
        partial_rotary_factor = rope_dims / head_dim

    return {
        "hidden_size": dim,
        "intermediate_size": key("feed_forward_length"),
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": key("context_length"),
        "rope_theta": float(raw_theta),
        "partial_rotary_factor": partial_rotary_factor,
        "use_parallel_residual": bool(key("use_parallel_residual", False)),
        "use_qk_norm": "blk.0.attn_q_norm.weight" in tensor_map,
        "layer_norm_eps": float(raw_eps),
        "hidden_act": "silu",
        "tie_word_embeddings": "output.weight" not in tensor_map,
    }


def stablelm_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    own_cfg = _require_mapping(own, "StableLM GGUF config")
    ref_cfg = _require_mapping(config, "StableLM config")
    return [
        *layer_norm_agrees(own_cfg, ref_cfg),
        ("number of rotated values of a head", rotary_dim(own_cfg), rotary_dim(ref_cfg)),
        (
            "parallel residual",
            bool(own_cfg.get("use_parallel_residual", False)),
            bool(ref_cfg.get("use_parallel_residual", False)),
        ),
        (
            "QK LayerNorm",
            bool(own_cfg.get("use_qk_norm", False) or own_cfg.get("qk_layernorm", False)),
            bool(ref_cfg.get("use_qk_norm", False) or ref_cfg.get("qk_layernorm", False)),
        ),
    ]


def _stablelm_found(source: Any) -> dict[str, bool]:
    return {"bias": bool(has_bias(source)), "qk_norm": bool(has_qk_norm(source))}


def _stablelm_options(config: Mapping[str, Any]) -> dict[str, bool]:
    cfg = _require_mapping(config, "StableLM config")
    return {"parallel_residual": bool(cfg.get("use_parallel_residual", False))}


STABLELM = Family(
    "StableLM",
    "stablelm",
    stablelm_sources,
    stablelm_check,
    after=stablelm_names,
    found=_stablelm_found,
    options=_stablelm_options,
    gguf="stablelm",
    gguf_config=stablelm_gguf_config,
    gguf_marks=nothing,
    agrees=stablelm_agrees,
    gguf_names=(
        {
            "token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output_norm.bias": "model.norm.bias",
            "output.weight": "lm_head.weight",
        },
        "model.layers.{}.",
        {
            "attn_norm": "input_layernorm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "ffn_norm": "post_attention_layernorm",
            "ffn_gate": "mlp.gate_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
        },
    ),
)
