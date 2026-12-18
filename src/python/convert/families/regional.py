"""T3137.1.3: Dedicated regional/specialized converter families (`yuan2`, `telechat`, `map_neo`).

Covers the 3 structurally divergent architectures deferred from T3124:
- `yuan2`: IEITYuan Yuan 2.0 (`YuanForCausalLM`, GGUF `"yuan2"`) with Localized Filtering-based Attention (LFA)
  2-layer 1D convolutions (`lf_gate.conv1`, `lf_gate.conv2`, `lf_gate.output_layernorm`).
- `telechat`: China Telecom TeleChat / TeleChat2 (`TelechatForCausalLM` / `TeleChat2ForCausalLM`, GGUF `"telechat"`)
  with `transformer.h.*` naming, separate `query` + fused `key_value` projections, and attention/MLP output biases.
- `map_neo`: M-A-P MAP-Neo (`MapNeoForCausalLM`, GGUF `"map_neo"`) with custom `modeling_neo.py` config
  normalization and optional attention/MLP biases.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA, check

Float32Array = NDArray[np.float32]

DEFAULT_YUAN2_NORM_EPS: Final[float] = 1e-6
DEFAULT_TELECHAT_NORM_EPS: Final[float] = 1e-6
DEFAULT_MAP_NEO_NORM_EPS: Final[float] = 1e-5
DEFAULT_ROPE_THETA: Final[float] = 10000.0


@dataclass(frozen=True)
class RegionalFamilySpec:
    """Safetensors/GGUF mapping specification for a dedicated regional model family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    default_norm_eps: float = DEFAULT_YUAN2_NORM_EPS
    default_rope_theta: float = DEFAULT_ROPE_THETA
    has_lfa_conv: bool = False
    fused_kv: bool = False
    has_output_bias: bool = False


def _llama_gguf_base() -> dict[str, str]:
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


REGIONAL_FAMILY_SPECS: Final[dict[str, RegionalFamilySpec]] = {
    "yuan2": RegionalFamilySpec(
        model_type="yuan2",
        title="Yuan 2.0",
        hf_architecture="YuanForCausalLM",
        gguf_arch="yuan2",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.input_layernorm.weight",
            "q_proj": "model.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "model.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "model.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "model.layers.{i}.self_attn.o_proj.weight",
            "lfa_conv1": "model.layers.{i}.self_attn.lf_gate.conv1.weight",
            "lfa_conv2": "model.layers.{i}.self_attn.lf_gate.conv2.weight",
            "lfa_norm": "model.layers.{i}.self_attn.lf_gate.output_layernorm.weight",
            "ffn_norm": "model.layers.{i}.post_attention_layernorm.weight",
            "gate_proj": "model.layers.{i}.mlp.gate_proj.weight",
            "up_proj": "model.layers.{i}.mlp.up_proj.weight",
            "down_proj": "model.layers.{i}.mlp.down_proj.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            **_llama_gguf_base(),
            "lfa_conv1": "blk.{i}.attn_lfa_conv1.weight",
            "lfa_conv2": "blk.{i}.attn_lfa_conv2.weight",
            "lfa_norm": "blk.{i}.attn_lfa_norm.weight",
        },
        default_norm_eps=DEFAULT_YUAN2_NORM_EPS,
        has_lfa_conv=True,
    ),
    "telechat": RegionalFamilySpec(
        model_type="telechat",
        title="TeleChat",
        hf_architecture="TelechatForCausalLM",
        gguf_arch="telechat",
        layer_prefix="transformer.h.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.word_embeddings.weight",
            "attn_norm": "transformer.h.{i}.input_layernorm.weight",
            "q_proj": "transformer.h.{i}.self_attention.query.weight",
            "kv_proj": "transformer.h.{i}.self_attention.key_value.weight",
            "o_proj": "transformer.h.{i}.self_attention.dense.weight",
            "o_bias": "transformer.h.{i}.self_attention.dense.bias",
            "ffn_norm": "transformer.h.{i}.post_attention_layernorm.weight",
            "gate_proj": "transformer.h.{i}.mlp.gate_proj.weight",
            "up_proj": "transformer.h.{i}.mlp.up_proj.weight",
            "down_proj": "transformer.h.{i}.mlp.down_proj.weight",
            "down_bias": "transformer.h.{i}.mlp.down_proj.bias",
            "output_norm": "transformer.ln_f.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            **_llama_gguf_base(),
            "o_bias": "blk.{i}.attn_output.bias",
            "down_bias": "blk.{i}.ffn_down.bias",
        },
        default_norm_eps=DEFAULT_TELECHAT_NORM_EPS,
        fused_kv=True,
        has_output_bias=True,
    ),
    "map_neo": RegionalFamilySpec(
        model_type="map_neo",
        title="MAP-Neo",
        hf_architecture="MapNeoForCausalLM",
        gguf_arch="map_neo",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.input_layernorm.weight",
            "q_proj": "model.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "model.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "model.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "model.layers.{i}.self_attn.o_proj.weight",
            "ffn_norm": "model.layers.{i}.post_attention_layernorm.weight",
            "gate_proj": "model.layers.{i}.mlp.gate_proj.weight",
            "up_proj": "model.layers.{i}.mlp.up_proj.weight",
            "down_proj": "model.layers.{i}.mlp.down_proj.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors=_llama_gguf_base(),
        default_norm_eps=DEFAULT_MAP_NEO_NORM_EPS,
    ),
}


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _require_pos_float(value: Any, name: str, model_type: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
        refuse(f"{model_type} requires positive float {name}, got {value!r}")
    return float(value)


def _yuan2_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(config)
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = DEFAULT_YUAN2_NORM_EPS
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = DEFAULT_ROPE_THETA
    if out.get("use_lf_gate") is None:
        out["use_lf_gate"] = True
    return out


def _telechat_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(config)
    aliases = (
        ("hidden_size", ("hidden_size", "n_embed")),
        ("num_hidden_layers", ("num_hidden_layers", "n_layer")),
        ("num_attention_heads", ("num_attention_heads", "n_head")),
        ("intermediate_size", ("intermediate_size", "ffn_hidden_size")),
        ("max_position_embeddings", ("max_position_embeddings", "seq_length", "training_seqlen")),
        ("rms_norm_eps", ("rms_norm_eps", "layer_norm_epsilon")),
    )
    for dst, srcs in aliases:
        if out.get(dst) is None:
            val = _lookup_first(out, srcs)
            if val is not None:
                out[dst] = val
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = DEFAULT_TELECHAT_NORM_EPS
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = DEFAULT_ROPE_THETA
    return out


def _map_neo_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(config)
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = DEFAULT_MAP_NEO_NORM_EPS
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = DEFAULT_ROPE_THETA
    return out


YUAN2: Final[Family] = LLAMA._replace(title="Yuan 2.0", arch="llama", before=_yuan2_before, gguf="yuan2")
TELECHAT: Final[Family] = LLAMA._replace(title="TeleChat", arch="llama", before=_telechat_before, gguf="telechat")
def _map_neo_check(config: Mapping[str, Any]) -> None:
    check(config, biased=bool(config.get("attention_bias", False)))


MAP_NEO: Final[Family] = LLAMA._replace(
    title="MAP-Neo",
    arch="llama",
    check=_map_neo_check,
    before=_map_neo_before,
    gguf="map_neo",
)


def split_telechat_kv(
    kv_weight: ArrayLike,
    n_kv_heads: int,
    head_dim: int,
    *,
    interleaved: bool = True,
) -> tuple[Float32Array, Float32Array]:
    """Split TeleChat fused `self_attention.key_value.weight` (`[2*kv_dim, dim]`) into `(k_weight, v_weight)`."""
    if isinstance(n_kv_heads, bool) or not isinstance(n_kv_heads, int) or n_kv_heads <= 0:
        raise ValueError(f"n_kv_heads must be a positive integer, got {n_kv_heads!r}")
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive integer, got {head_dim!r}")
    arr = np.asarray(kv_weight, dtype=np.float32)
    kv_dim = n_kv_heads * head_dim
    if arr.ndim != 2 or arr.shape[0] != 2 * kv_dim:
        raise ValueError(f"Expected 2D fused KV weight with {2 * kv_dim} rows, got shape {arr.shape}")
    if interleaved:
        reshaped = arr.reshape(n_kv_heads, 2, head_dim, arr.shape[1])
        k = np.ascontiguousarray(reshaped[:, 0, :, :].reshape(kv_dim, arr.shape[1]), dtype=np.float32)
        v = np.ascontiguousarray(reshaped[:, 1, :, :].reshape(kv_dim, arr.shape[1]), dtype=np.float32)
        return k, v
    return (
        np.ascontiguousarray(arr[:kv_dim], dtype=np.float32),
        np.ascontiguousarray(arr[kv_dim:], dtype=np.float32),
    )


def normalize_regional_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a `yuan2`, `telechat`, or `map_neo` HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = str(config.get("model_type", "")).strip().lower().replace("-", "_")
    alias_map = {"yuan": "yuan2", "telechat2": "telechat"}
    model_type = alias_map.get(raw, raw)
    if model_type not in REGIONAL_FAMILY_SPECS:
        refuse(f"unknown regional model_type {raw!r}; expected one of {sorted(REGIONAL_FAMILY_SPECS)}")
    spec = REGIONAL_FAMILY_SPECS[model_type]

    if model_type == "telechat":
        cfg = _telechat_before(config)
    elif model_type == "yuan2":
        cfg = _yuan2_before(config)
    else:
        cfg = _map_neo_before(config)

    hidden_size = _require_pos_int(cfg.get("hidden_size"), "hidden_size", model_type)
    n_layers = _require_pos_int(cfg.get("num_hidden_layers"), "num_hidden_layers", model_type)
    n_heads = _require_pos_int(cfg.get("num_attention_heads"), "num_attention_heads", model_type)
    n_kv_heads = _require_pos_int(
        _lookup_first(cfg, ("num_key_value_heads", "n_kv_heads"), n_heads),
        "num_key_value_heads",
        model_type,
    )
    if n_heads % n_kv_heads != 0:
        refuse(f"{model_type} num_attention_heads ({n_heads}) must be divisible by num_key_value_heads ({n_kv_heads})")
    head_dim_raw = cfg.get("head_dim")
    if head_dim_raw is not None:
        head_dim = _require_pos_int(head_dim_raw, "head_dim", model_type)
    else:
        if hidden_size % n_heads != 0:
            refuse(f"{model_type} hidden_size ({hidden_size}) must be divisible by num_attention_heads ({n_heads})")
        head_dim = hidden_size // n_heads

    intermediate_size = _require_pos_int(
        _lookup_first(cfg, ("intermediate_size", "ffn_hidden_size"), hidden_size * 4),
        "intermediate_size",
        model_type,
    )
    max_position_embeddings = _require_pos_int(
        _lookup_first(cfg, ("max_position_embeddings", "seq_length"), 4096),
        "max_position_embeddings",
        model_type,
    )
    norm_eps = _require_pos_float(
        _lookup_first(cfg, ("rms_norm_eps", "layer_norm_epsilon"), spec.default_norm_eps),
        "rms_norm_eps",
        model_type,
    )
    rope_theta = _require_pos_float(cfg.get("rope_theta", spec.default_rope_theta), "rope_theta", model_type)

    result: dict[str, Any] = {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "rms_norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "has_lfa_conv": spec.has_lfa_conv,
        "fused_kv": spec.fused_kv,
        "has_output_bias": spec.has_output_bias,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }
    if model_type == "yuan2":
        result["use_lf_gate"] = bool(cfg.get("use_lf_gate", True))
        result["lf_conv2d_group"] = _require_pos_int(cfg.get("lf_conv2d_group", 1), "lf_conv2d_group", model_type)
        lf_pad = cfg.get("lf_conv2d_num_pad", 0)
        if isinstance(lf_pad, bool) or not isinstance(lf_pad, int) or lf_pad < 0:
            refuse(f"yuan2 requires non-negative integer lf_conv2d_num_pad, got {lf_pad!r}")
        result["lf_conv2d_num_pad"] = lf_pad
    elif model_type == "map_neo":
        result["attention_bias"] = bool(cfg.get("attention_bias", False))
        result["mlp_bias"] = bool(cfg.get("mlp_bias", False))
    return result


def regional_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    canonical = model_type.strip().lower().replace("-", "_") if isinstance(model_type, str) else model_type
    alias_map = {"yuan": "yuan2", "telechat2": "telechat"}
    canonical = alias_map.get(canonical, canonical) if isinstance(canonical, str) else canonical
    if canonical not in REGIONAL_FAMILY_SPECS:
        refuse(f"unknown regional model_type {model_type!r}; expected one of {sorted(REGIONAL_FAMILY_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = REGIONAL_FAMILY_SPECS[canonical]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


__all__ = [
    "DEFAULT_MAP_NEO_NORM_EPS",
    "DEFAULT_ROPE_THETA",
    "DEFAULT_TELECHAT_NORM_EPS",
    "DEFAULT_YUAN2_NORM_EPS",
    "MAP_NEO",
    "REGIONAL_FAMILY_SPECS",
    "RegionalFamilySpec",
    "TELECHAT",
    "YUAN2",
    "normalize_regional_config",
    "regional_tensor_map",
    "split_telechat_kv",
]
