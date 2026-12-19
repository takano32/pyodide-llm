"""T961.1.1 / T1529: RWKV-7 (Goose) constant-memory RNN family definition, state layout, and weight conversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from convert.families.family import Family, positive, refuse
from convert.families.gpt2 import GPT2
from convert.families.llama import LLAMA

Float32Array = NDArray[np.float32]

DEFAULT_HEAD_DIM: Final[int] = 64
DEFAULT_LAYER_NORM_EPS: Final[float] = 1e-5
DEFAULT_GROUP_NORM_EPS: Final[float] = 64e-5
MAX_LAYERS: Final[int] = 4096

RWKV7: Final[Family] = LLAMA._replace(
    title="RWKV-7",
    arch="rwkv7",
    sources=GPT2.sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="rwkv7",
    gguf_names=GPT2.gguf_names,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)

__all__: Final[tuple[str, ...]] = (
    "DEFAULT_GROUP_NORM_EPS",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_LAYER_NORM_EPS",
    "MAX_LAYERS",
    "RWKV7",
    "convert_rwkv7_checkpoint",
    "convert_rwkv7_layer_weights",
    "extract_rwkv7_config",
)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _strict_int(value: Any, label: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        refuse(f"RWKV-7 requires integer {label}, got {value!r}")
    if min_value is not None and value < min_value:
        refuse(f"RWKV-7 requires {label} >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        refuse(f"RWKV-7 requires {label} <= {max_value}, got {value}")
    return value


def _strict_positive_float(value: Any, label: str) -> float:
    if not positive(value):
        refuse(f"RWKV-7 requires positive finite {label}, got {value!r}")
    return float(value)


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any) -> Any:
    for key in keys:
        if key in config:
            return config[key]
    return default


def _to_finite_f32(raw: Any, name: str) -> Float32Array:
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"RWKV-7 tensor {name!r} is not a numeric array (got {type(cast(object, raw)).__name__})")
    try:
        arr_raw = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"RWKV-7 tensor {name!r} could not be converted to an array: {exc}") from exc
    if arr_raw.dtype == object or arr_raw.dtype.kind not in ("i", "u", "f", "b"):
        raise ValueError(f"RWKV-7 tensor {name!r} has non-numeric dtype {arr_raw.dtype}")
    arr = np.ascontiguousarray(arr_raw, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"RWKV-7 tensor {name!r} contains non-finite (NaN/Inf) values")
    return arr


def extract_rwkv7_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate RWKV-7 (Goose) dimensions and O(1) state layout from config.json."""
    _require_mapping(config, "config")
    dim = _strict_int(_lookup_first(config, ("hidden_size", "n_embd"), 0), "hidden_size")
    n_layers = _strict_int(_lookup_first(config, ("num_hidden_layers", "n_layer"), 0), "num_hidden_layers")
    head_dim = _strict_int(_lookup_first(config, ("head_dim", "head_size"), DEFAULT_HEAD_DIM), "head_dim")
    default_heads = dim // head_dim if head_dim > 0 else 0
    n_heads = _strict_int(_lookup_first(config, ("num_attention_heads",), default_heads), "num_attention_heads")
    vocab_size = _strict_int(_lookup_first(config, ("vocab_size",), 0), "vocab_size", min_value=0)
    ffn_dim = _strict_int(_lookup_first(config, ("intermediate_size", "hidden_size_ffn"), dim * 4), "intermediate_size")
    default_lora = max(4, min(64, dim // 2))
    decay_lora = _strict_int(_lookup_first(config, ("decay_low_rank_dim",), default_lora), "decay_low_rank_dim")
    a_lora = _strict_int(_lookup_first(config, ("a_low_rank_dim",), default_lora), "a_low_rank_dim")
    g_lora = _strict_int(_lookup_first(config, ("gate_low_rank_dim",), default_lora), "gate_low_rank_dim")

    if dim <= 0 or n_layers <= 0 or head_dim <= 0 or n_heads <= 0:
        refuse("RWKV-7 requires positive hidden_size, num_hidden_layers, head_dim, and num_attention_heads")
    if n_layers > MAX_LAYERS:
        refuse(f"RWKV-7 num_hidden_layers ({n_layers}) exceeds maximum ({MAX_LAYERS})")
    if n_heads * head_dim != dim:
        refuse(f"RWKV-7 requires num_attention_heads ({n_heads}) * head_dim ({head_dim}) == hidden_size ({dim})")
    if ffn_dim <= 0:
        refuse("RWKV-7 requires positive intermediate_size")
    if decay_lora <= 0 or a_lora <= 0 or g_lora <= 0:
        refuse("RWKV-7 requires positive decay_low_rank_dim, a_low_rank_dim, and gate_low_rank_dim")

    layer_norm_eps = _strict_positive_float(
        _lookup_first(config, ("layer_norm_eps",), DEFAULT_LAYER_NORM_EPS),
        "layer_norm_eps",
    )
    group_norm_eps = _strict_positive_float(
        _lookup_first(config, ("group_norm_eps",), DEFAULT_GROUP_NORM_EPS),
        "group_norm_eps",
    )

    state_floats_per_layer = 2 * dim + n_heads * head_dim * head_dim
    total_state_bytes = n_layers * state_floats_per_layer * 4

    return {
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "ffn_dim": ffn_dim,
        "decay_lora": decay_lora,
        "a_lora": a_lora,
        "g_lora": g_lora,
        "layer_norm_eps": layer_norm_eps,
        "group_norm_eps": group_norm_eps,
        "kv_cache_bytes": 0,
        "state_bytes": total_state_bytes,
        "rewindable": False,
    }


def _pick(tensors: Mapping[str, Any], candidates: tuple[str, ...]) -> Float32Array | None:
    for name in candidates:
        if name in tensors:
            return _to_finite_f32(tensors[name], name)
    return None


def _require(tensors: Mapping[str, Any], candidates: tuple[str, ...], label: str) -> Float32Array:
    arr = _pick(tensors, candidates)
    if arr is None:
        raise KeyError(f"Missing RWKV-7 tensor {label} (tried {candidates})")
    return arr


def convert_rwkv7_layer_weights(
    tensors: Mapping[str, Any],
    rwkv_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Convert one RWKV-7 (Goose) layer's Time-Mixing and Channel-Mixing weights into canonical float32 arrays."""
    _require_mapping(tensors, "tensors")
    _require_mapping(rwkv_cfg, "rwkv_cfg")
    raw_layer_idx = cast(object, layer_idx)
    if isinstance(raw_layer_idx, bool) or not isinstance(raw_layer_idx, int):
        raise TypeError(f"layer_idx must be int, got {type(layer_idx).__name__}")
    if layer_idx < 0:
        raise ValueError(f"layer_idx must be non-negative, got {layer_idx}")

    required_keys = ("dim", "n_heads", "head_dim", "ffn_dim", "decay_lora", "a_lora", "g_lora")
    for key in required_keys:
        if key not in rwkv_cfg:
            raise KeyError(f"Missing required RWKV-7 config field {key!r}")

    dim = _strict_int(rwkv_cfg["dim"], "dim", min_value=1)
    n_heads = _strict_int(rwkv_cfg["n_heads"], "n_heads", min_value=1)
    head_dim = _strict_int(rwkv_cfg["head_dim"], "head_dim", min_value=1)
    if n_heads * head_dim != dim:
        refuse(f"RWKV-7 layer {layer_idx} requires n_heads ({n_heads}) * head_dim ({head_dim}) == dim ({dim})")
    ffn_dim = _strict_int(rwkv_cfg["ffn_dim"], "ffn_dim", min_value=1)
    decay_lora = _strict_int(rwkv_cfg["decay_lora"], "decay_lora", min_value=1)
    a_lora = _strict_int(rwkv_cfg["a_lora"], "a_lora", min_value=1)
    g_lora = _strict_int(rwkv_cfg["g_lora"], "g_lora", min_value=1)

    hf = f"blocks.{layer_idx}."
    alt = f"model.layers.{layer_idx}."

    def req(suffix: str, alt_suffix: str, shape: tuple[int, ...]) -> Float32Array:
        arr = _require(tensors, (f"{hf}{suffix}", f"{alt}{alt_suffix}", suffix), f"layer {layer_idx} {suffix}")
        if arr.shape != shape:
            raise ValueError(f"RWKV-7 layer {layer_idx} {suffix} shape {arr.shape} != expected {shape}")
        return arr

    def opt(suffix: str, alt_suffix: str, default: Float32Array) -> Float32Array:
        arr = _pick(tensors, (f"{hf}{suffix}", f"{alt}{alt_suffix}", suffix))
        if arr is None:
            return np.ascontiguousarray(default, dtype=np.float32)
        if arr.shape != default.shape:
            raise ValueError(f"RWKV-7 layer {layer_idx} {suffix} shape {arr.shape} != expected {default.shape}")
        return arr

    ones_d = np.ones((dim,), dtype=np.float32)
    zeros_d = np.zeros((dim,), dtype=np.float32)

    return {
        # Pre-LayerNorms
        "ln1_w": opt("ln1.weight", "pre_norm.weight", ones_d),
        "ln1_b": opt("ln1.bias", "pre_norm.bias", zeros_d),
        "ln2_w": opt("ln2.weight", "ffn_norm.weight", ones_d),
        "ln2_b": opt("ln2.bias", "ffn_norm.bias", zeros_d),
        # Time-Mixing token shift factors
        "x_r": opt("att.x_r", "attn.x_r", np.full((dim,), 0.5, dtype=np.float32)),
        "x_w": opt("att.x_w", "attn.x_w", np.full((dim,), 0.5, dtype=np.float32)),
        "x_k": opt("att.x_k", "attn.x_k", np.full((dim,), 0.5, dtype=np.float32)),
        "x_v": opt("att.x_v", "attn.x_v", np.full((dim,), 0.5, dtype=np.float32)),
        "x_a": opt("att.x_a", "attn.x_a", np.full((dim,), 0.5, dtype=np.float32)),
        "x_g": opt("att.x_g", "attn.x_g", np.full((dim,), 0.5, dtype=np.float32)),
        # Time-Mixing projections
        "w_r": req("att.receptance.weight", "attn.r_proj.weight", (dim, dim)),
        "w_k": req("att.key.weight", "attn.k_proj.weight", (dim, dim)),
        "w_v": req("att.value.weight", "attn.v_proj.weight", (dim, dim)),
        "w_o": req("att.output.weight", "attn.o_proj.weight", (dim, dim)),
        # Decay low-rank MLP (w0 + w2 @ tanh(w1 @ xw))
        "w0": opt("att.w0", "attn.w0", zeros_d),
        "w1": req("att.w1", "attn.w1", (decay_lora, dim)),
        "w2": req("att.w2", "attn.w2", (dim, decay_lora)),
        # In-context learning rate low-rank MLP (a0 + a2 @ (a1 @ xa))
        "a0": opt("att.a0", "attn.a0", zeros_d),
        "a1": req("att.a1", "attn.a1", (a_lora, dim)),
        "a2": req("att.a2", "attn.a2", (dim, a_lora)),
        # Output gate low-rank MLP (g2 @ sigmoid(g1 @ xg))
        "g1": req("att.g1", "attn.g1", (g_lora, dim)),
        "g2": req("att.g2", "attn.g2", (dim, g_lora)),
        # Key scaling & residual bonus
        "k_k": opt("att.k_k", "attn.k_k", ones_d),
        "k_a": opt("att.k_a", "attn.k_a", ones_d),
        "r_k": opt("att.r_k", "attn.r_k", np.zeros((n_heads, head_dim), dtype=np.float32)),
        # GroupNorm per head
        "ln_x_w": opt("att.ln_x.weight", "attn.g_norm.weight", ones_d),
        "ln_x_b": opt("att.ln_x.bias", "attn.g_norm.bias", zeros_d),
        # Channel-Mixing
        "ffn_x_k": opt("ffn.x_k", "ffn.x_k", np.full((dim,), 0.5, dtype=np.float32)),
        "ffn_key": req("ffn.key.weight", "ffn.key.weight", (ffn_dim, dim)),
        "ffn_value": req("ffn.value.weight", "ffn.value.weight", (dim, ffn_dim)),
    }


def convert_rwkv7_checkpoint(
    config: Mapping[str, Any],
    tensors: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a complete RWKV-7 checkpoint into canonical engine weights + O(1) state metadata."""
    _require_mapping(config, "config")
    _require_mapping(tensors, "tensors")
    cfg = extract_rwkv7_config(config)
    dim = int(cfg["dim"])
    vocab_size = int(cfg["vocab_size"])

    emb = _require(tensors, ("emb.weight", "model.embed_tokens.weight", "token_embd.weight"), "emb.weight")
    if vocab_size > 0:
        if emb.shape != (vocab_size, dim):
            raise ValueError(f"RWKV-7 emb.weight shape {emb.shape} != {(vocab_size, dim)}")
    elif emb.ndim != 2 or emb.shape[0] <= 0 or emb.shape[1] != dim:
        raise ValueError(f"RWKV-7 emb.weight shape {emb.shape} must be (vocab_size > 0, {dim})")

    ones_d = np.ones((dim,), dtype=np.float32)
    zeros_d = np.zeros((dim,), dtype=np.float32)
    ln_out_w = _pick(tensors, ("ln_out.weight", "model.norm.weight", "output_norm.weight"))
    ln_out_b = _pick(tensors, ("ln_out.bias", "model.norm.bias", "output_norm.bias"))
    head = _pick(tensors, ("head.weight", "lm_head.weight", "output.weight"))
    if ln_out_w is None:
        ln_out_w = ones_d
    elif ln_out_w.shape != (dim,):
        raise ValueError(f"RWKV-7 ln_out.weight shape {ln_out_w.shape} != expected {(dim,)}")
    if ln_out_b is None:
        ln_out_b = zeros_d
    elif ln_out_b.shape != (dim,):
        raise ValueError(f"RWKV-7 ln_out.bias shape {ln_out_b.shape} != expected {(dim,)}")
    if head is None:
        head = emb
    elif head.shape != emb.shape:
        raise ValueError(f"RWKV-7 head.weight shape {head.shape} != expected {emb.shape}")

    layers = [convert_rwkv7_layer_weights(tensors, cfg, layer_idx=i) for i in range(int(cfg["n_layers"]))]
    return cfg, {
        "embed_tokens": emb,
        "ln_out_w": ln_out_w,
        "ln_out_b": ln_out_b,
        "head": head,
        "layers": layers,
    }
