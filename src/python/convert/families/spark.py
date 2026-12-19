# A Spark-X2.5 (T342: XHToken's, transformers' model_type "spark2_5", by the model's own modeling_spark.py): a Llama's
# layers, three of every four of which attend a window of the last positions and turn their whole heads by a base of
# their own while the others turn a quarter of each head; q, k and v in one matrix; a gate of each head of the
# attention's output; and the exact GELU in the gate of its FFN (engine/layers.py has the rule,
# docs/notes/t339-spark-x-2026-10-15.md the model).
from __future__ import annotations

import math
from collections.abc import Callable, Container, Mapping, Sequence
from typing import Any, TypeGuard, cast

from convert.families.family import Family, head_size, positive, refuse
from convert.families.llama import gguf_config
from convert.families.local import (
    FULL,
    SLIDING,
    by_kind,
    local_agrees,
    local_check,
    local_options,
    scaling_of,
    without_rope,
)

# (what Spark2_5Config.get_rope_theta() and get_partial_rotary_factor() say where a kind says none)
THETA: float = 10000.0
PART: float = 1.0


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _require_container(value: object, name: str) -> Container[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Container):
        raise TypeError(f"{name} must be a non-string container, got {type(value).__name__}")
    return cast(Container[Any], value)


def _require_positive_int(value: object, name: str) -> int:
    if not _is_positive_int(value):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validated_head_size(config: Mapping[str, Any]) -> int:
    raw_head_dim = config.get("head_dim")
    if raw_head_dim is not None:
        if not _is_positive_int(raw_head_dim):
            raise ValueError(f"Invalid head_dim: {raw_head_dim!r}")
    else:
        hidden = config.get("hidden_size")
        heads = config.get("num_attention_heads")
        if not _is_positive_int(hidden) or not _is_positive_int(heads):
            raise ValueError(
                f"Invalid attention dimensions: hidden_size={hidden!r}, num_attention_heads={heads!r}"
            )
        if hidden // heads <= 0:
            raise ValueError(
                f"Invalid attention dimensions: hidden_size={hidden} < num_attention_heads={heads}"
            )
    return int(head_size(config))


def spark_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """A Spark-X2.5's config.json by the names the rest of the converter reads: its rope_parameters has a dict for
    each kind of layer, which normalize() would read as one model's and find no theta in. The full-attention layers'
    base and part of a head as rope_theta and rotary_pct (a GPT-NeoX's name: rotary_dim() reads it), the
    sliding-attention layers' as rope_local_base_freq and local_rotary_pct. Twice is once."""
    cfg = _require_mapping(config, "config")
    of = by_kind(cfg)
    scaling = scaling_of(cfg, of)
    raw_full = of(FULL)
    full_rope: Mapping[str, Any] = raw_full if isinstance(cast(object, raw_full), Mapping) else {}
    raw_sliding = of(SLIDING)
    sliding_rope: Mapping[str, Any] = raw_sliding if isinstance(cast(object, raw_sliding), Mapping) else {}
    return {
        **without_rope(cfg),
        **({"rope_scaling": scaling} if scaling else {}),
        "rope_theta": full_rope.get("rope_theta", cfg.get("rope_theta", THETA)),
        "rotary_pct": full_rope.get("partial_rotary_factor", cfg.get("rotary_pct", PART)),
        "rope_local_base_freq": sliding_rope.get("rope_theta", cfg.get("rope_local_base_freq", THETA)),
        "local_rotary_pct": sliding_rope.get("partial_rotary_factor", cfg.get("local_rotary_pct", PART)),
        "tie_word_embeddings": cfg.get("tie_word_embeddings", False),
        "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
    }


def turns(config: Mapping[str, Any]) -> tuple[int, ...]:
    """How many values of each layer's heads RoPE turns: the whole head of a sliding-attention layer, the full-attention
    layers' part of the others (rotary_dim(), which the options say as "rotary")."""
    cfg = _require_mapping(config, "config")
    size = _validated_head_size(cfg)
    raw_pct = cfg.get("rotary_pct")
    if not _is_finite_number(raw_pct) or raw_pct < 0 or raw_pct > 1.0:
        raise ValueError(f"Invalid rotary_pct: {raw_pct!r}")
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, (str, bytes, bytearray)) or not isinstance(layer_types, Sequence) or not layer_types:
        raise ValueError(f"layer_types must be a non-empty sequence, got {layer_types!r}")
    part = int(size * float(raw_pct)) // 2 * 2
    return tuple(size if kind == SLIDING else part for kind in cast(list[Any] | tuple[Any, ...], layer_types))


def spark_check(config: Mapping[str, Any]) -> None:
    """T342: what Spark2_5 computes and the engine has not: an activation other than the exact GELU, a gate of the
    heads other than a sigmoid's or none, biases, a local layer that turns part of its heads, a config.json that does
    not say its layers."""
    cfg = _require_mapping(config, "config")
    activation = cfg.get("hidden_act", "gelu")
    if activation != "gelu":
        refuse(f"its activation is {activation}, not gelu")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        refuse("its layers have biases")
    if not cfg.get("headwise_attn_output_gate") or cfg.get("gate_attn_act_mode", "sigmoid") != "sigmoid":
        refuse("it gates the heads of its attention otherwise than by a sigmoid of a value a head")
    local_check(cfg)
    local_pct = cfg.get("local_rotary_pct")
    rotary_pct = cfg.get("rotary_pct")
    if isinstance(local_pct, bool) or local_pct != 1.0 or not positive(rotary_pct) or rotary_pct > 1:
        refuse("it turns its heads by RoPE in a way the engine does not know")
    try:
        layer_turns = turns(cfg)
    except ValueError:
        refuse("it turns its heads by RoPE in a way the engine does not know")
    if min(layer_turns) < 2:
        refuse("it turns its heads by RoPE in a way the engine does not know")


def spark_sources(d: Any, prefix: str, rotary: int | tuple[int, ...]) -> dict[str, tuple[str, Any]]:
    """T342: by the model's names. q, k and v are one matrix (q_k_v_proj: q's rows, then k's, then v's), which is cut;
    q and k are interleaved as a Llama's are, over the values RoPE turns of that layer's heads (rotary: a number for
    each layer, Family.turns(); one number for all, or 0 for the whole head, where nothing says which layer is which:
    a plan that only sizes a model)."""
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"prefix must be a str, got {type(prefix).__name__}")
    q_dim = _require_positive_int(getattr(d, "q_dim", None), "d.q_dim")
    kv_dim = _require_positive_int(getattr(d, "kv_dim", None), "d.kv_dim")
    n_heads = _require_positive_int(getattr(d, "n_heads", None), "d.n_heads")
    n_kv_heads = _require_positive_int(getattr(d, "n_kv_heads", None), "d.n_kv_heads")
    d_head_size = _require_positive_int(getattr(d, "head_size", None), "d.head_size")

    if isinstance(rotary, tuple):
        if not rotary or not all(_is_non_negative_int(v) for v in rotary):
            raise ValueError(f"rotary tuple must contain non-negative integers, got {rotary!r}")

        def width(layer: int) -> int:
            if not _is_non_negative_int(layer) or layer >= len(rotary):
                raise IndexError(f"layer index {layer!r} out of range for rotary tuple of length {len(rotary)}")
            return rotary[layer]
    else:
        if not _is_non_negative_int(rotary):
            raise ValueError(f"rotary must be a non-negative integer or tuple of them, got {rotary!r}")
        fixed_width = rotary or d_head_size

        def width(layer: int) -> int:
            return fixed_width

    def of(name: str) -> str:
        return "model.layers.{}." + name + ".weight"

    rows, keys = q_dim + 2 * kv_dim, q_dim + kv_dim

    def cut(start: int, stop: int, heads: int) -> Callable[[int], tuple[tuple[Any, ...], tuple[Any, ...]]]:
        return lambda layer: (("rows", start, stop, rows), ("heads", 1, 0, heads, width(layer)))

    return {
        "token_embedding_table": ("model.embedding.weight", None),
        "rms_att_weight": (of("input_layernorm"), None),
        "wq": (of("self_attn.q_k_v_proj"), cut(0, q_dim, n_heads)),
        "wk": (of("self_attn.q_k_v_proj"), cut(q_dim, keys, n_kv_heads)),
        "wv": (of("self_attn.q_k_v_proj"), ("rows", keys, rows, rows)),
        "wo": (of("self_attn.out_proj"), None),
        "head_gate": (of("self_attn.g_proj"), None),
        "rms_ffn_weight": (of("post_attention_layernorm"), None),
        "w1": (of("mlp.gate_proj"), None),
        "w2": (of("mlp.down_proj"), None),
        "w3": (of("mlp.up_proj"), None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


# ---- a GGUF of a Spark-X2.5
def spark_gguf_config(key: Callable[..., Any], tensors: Container[str]) -> dict[str, Any]:
    """T342: what llama.cpp says of a Spark-X2.5 (XHToken's Q8_0 GGUF of the 1.7B: docs/notes/t339-spark-x-2026-10-15.md),
    by config.json's names: which layers have the window as attention.sliding_window_pattern (a yes for each
    sliding-attention layer), the window, the full-attention layers' base and part of a head as rope.freq_base and
    rope.dimension_count, the others' as rope.freq_base_swa and rope.dimension_count_swa."""
    if not callable(key):
        raise TypeError(f"key must be callable, got {type(key).__name__}")
    tensor_names = _require_container(tensors, "tensors")
    config: dict[str, Any] = gguf_config(key, tensor_names)
    pattern = key("attention.sliding_window_pattern")
    raw_size = config.get("head_dim")
    size = raw_size if _is_positive_int(raw_size) else 0

    if isinstance(pattern, list):
        kinds = [SLIDING if here else FULL for here in cast(list[Any], pattern)]
    else:
        raw_blocks = key("block_count")
        if raw_blocks is None:
            blocks = 0
        elif not _is_non_negative_int(raw_blocks):
            raise ValueError(f"Invalid GGUF block_count: {raw_blocks!r}")
        else:
            blocks = raw_blocks
        kinds = [FULL] * blocks

    raw_swa_freq = key("rope.freq_base_swa", THETA)
    if raw_swa_freq is None:
        swa_freq = THETA
    elif not _is_finite_number(raw_swa_freq) or raw_swa_freq <= 0:
        raise ValueError(f"Invalid GGUF rope.freq_base_swa: {raw_swa_freq!r}")
    else:
        swa_freq = float(raw_swa_freq)

    rotary_pct: float | None = None
    local_rotary_pct: float | None = None
    if size:
        raw_dim_count = key("rope.dimension_count", size)
        if raw_dim_count is None:
            dim_count = size
        elif not _is_non_negative_int(raw_dim_count):
            raise ValueError(f"Invalid GGUF rope.dimension_count: {raw_dim_count!r}")
        else:
            dim_count = raw_dim_count

        raw_swa_count = key("rope.dimension_count_swa", size)
        if raw_swa_count is None:
            swa_count = size
        elif not _is_non_negative_int(raw_swa_count):
            raise ValueError(f"Invalid GGUF rope.dimension_count_swa: {raw_swa_count!r}")
        else:
            swa_count = raw_swa_count

        rotary_pct = dim_count / size
        local_rotary_pct = swa_count / size

    config.update(
        layer_types=kinds,
        sliding_window=key("attention.sliding_window"),
        hidden_act="gelu",
        headwise_attn_output_gate=True,
        gate_attn_act_mode="sigmoid",
        rope_local_base_freq=swa_freq,
        rotary_pct=rotary_pct,
        local_rotary_pct=local_rotary_pct,
    )
    return config


def spark_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    # T342: which layers are local ones, their window and their base, and how much of a full-attention layer's heads
    # RoPE turns: no tensor shows them
    own_cfg = _require_mapping(own, "own")
    other_cfg = _require_mapping(config, "config")
    return [
        local_agrees(own_cfg, other_cfg),
        ("part of a head RoPE turns", turns(own_cfg), turns(other_cfg)),
    ]


# T342: llama.cpp's names of it (as XHToken's GGUF has them: q, k and v one matrix as the original's, in Hugging Face's
# order, and the gate of the heads, attn_gate). Nothing is stored otherwise than the original has it
SPARK = Family("Spark-X2.5", "spark", spark_sources, spark_check, before=spark_config, options=local_options,
               free_heads=True, turns=turns,
               gguf="spark2_5", gguf_config=spark_gguf_config, agrees=spark_agrees,
               gguf_names=({"token_embd.weight": "model.embedding.weight", "output_norm.weight": "model.norm.weight",
                            "output.weight": "lm_head.weight"},
                           "model.layers.{}.",
                           {"attn_norm": "input_layernorm", "attn_qkv": "self_attn.q_k_v_proj",
                            "attn_gate": "self_attn.g_proj", "attn_output": "self_attn.out_proj",
                            "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj",
                            "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}))
