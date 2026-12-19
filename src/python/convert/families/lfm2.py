# An LFM2 and an LFM2.5 (T359, from T260: Liquid AI's): a Qwen3 some of whose layers are convolution layers.
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol, TypeGuard, cast

from convert.families.family import Family, refuse
from convert.families.llama import check, gguf_config


class _HeadDims(Protocol):
    n_heads: int
    n_kv_heads: int


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _parse_attending_indices(attending: Any, layers: int) -> set[int]:
    if attending is None:
        return set(range(layers))
    if isinstance(attending, (str, bytes, bytearray)) or not isinstance(attending, Iterable):
        raise ValueError(f"Invalid full_attn_idxs: expected an iterable of layer indices, got {type(attending).__name__}")
    indices: set[int] = set()
    for item in cast(Iterable[Any], attending):
        if not _is_int(item):
            raise ValueError(f"Invalid full_attn_idxs entry: expected int, got {type(item).__name__}")
        if item < 0 or item >= layers:
            raise ValueError(f"Invalid full_attn_idxs entry {item}: out of range for {layers} layers")
        indices.add(item)
    return indices


def lfm2_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T260: an LFM2's config.json by the names the rest of the converter reads, as transformers' Lfm2Config and Lfm2MLP
    read it (7cd73d9d: configuration_lfm2.py, lines 81 to 92; modeling_lfm2.py, 119 to 133). layer_types, or every
    layer of full_attn_idxs an attention layer and the others convolution layers. The FFN's inside: block_ff_dim where
    there is one, else intermediate_size; with block_auto_adjust_ff_dim (on unless said off) two thirds of it, times
    block_ffn_dim_multiplier, up to a multiple of block_multiple_of (LFM2.5-350M: 6656 becomes 4608). tie_embedding
    wins over tie_word_embeddings, the epsilon of every RMSNorm is norm_eps, and theta is 1e6 where none is said.
    Twice is once: what it writes it reads back as it is."""
    cfg = _require_mapping(config, "LFM2 config")
    layers, kinds = cfg.get("num_hidden_layers"), cfg.get("layer_types")
    if kinds is None and _is_int(layers):
        if layers < 0:
            raise ValueError(f"Invalid num_hidden_layers: expected non-negative int, got {layers}")
        attending = _parse_attending_indices(cfg.get("full_attn_idxs"), layers)
        kinds = ["full_attention" if layer in attending else "conv" for layer in range(layers)]

    hidden = cfg.get("block_ff_dim", cfg.get("intermediate_size"))
    if cfg.get("block_auto_adjust_ff_dim", True) and _is_int(hidden):
        if hidden <= 0:
            raise ValueError(f"Invalid FFN dimension for auto-adjustment: expected positive int, got {hidden}")
        hidden = int(2 * hidden / 3)
        multiplier = cfg.get("block_ffn_dim_multiplier", 1.0)
        multiple = cfg.get("block_multiple_of", 256)
        if multiplier is not None:
            if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)):
                raise ValueError(f"Invalid block_ffn_dim_multiplier: expected finite positive number, got {multiplier!r}")
            mult_f = float(multiplier)
            if not math.isfinite(mult_f) or mult_f <= 0.0:
                raise ValueError(f"Invalid block_ffn_dim_multiplier: expected finite positive number, got {multiplier!r}")
            if not _is_int(multiple) or multiple <= 0:
                raise ValueError(f"Invalid block_multiple_of: expected positive int, got {multiple!r}")
            hidden = int(mult_f * hidden)
            hidden = multiple * ((hidden + multiple - 1) // multiple)

    rope_raw = cfg.get("rope_parameters")
    rope: Mapping[str, Any] = cast(Mapping[str, Any], rope_raw) if isinstance(rope_raw, Mapping) else {}
    rest = {key: value for key, value in cfg.items() if key not in ("block_ff_dim", "full_attn_idxs")}
    return {
        **rest,
        "layer_types": kinds,
        "intermediate_size": hidden,
        "block_auto_adjust_ff_dim": False,
        "rope_theta": rope.get("rope_theta", cfg.get("rope_theta", 1000000.0)),
        "rms_norm_eps": cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5)),
        "tie_word_embeddings": cfg.get("tie_embedding", cfg.get("tie_word_embeddings", True)),
    }


def convolution(config: Mapping[str, Any]) -> dict[str, Any]:
    """FORM's "convolution" from an LFM2's (normalized) config.json: a letter for every layer, "c" for a convolution
    layer and "a" for one that attends, and the taps of the convolution (conv_L_cache, 3 where none is said, as
    transformers' Lfm2Config has it)."""
    cfg = _require_mapping(config, "LFM2 config")
    layers_count = cfg.get("num_hidden_layers")
    kinds = cfg.get("layer_types")
    if (
        not _is_int(layers_count)
        or layers_count <= 0
        or not isinstance(kinds, list)
        or len(cast(list[Any], kinds)) != layers_count
        or any(not isinstance(kind, str) or kind not in ("conv", "full_attention") for kind in cast(list[Any], kinds))
    ):
        raise ValueError(
            "This model cannot be converted: its layers are not convolution layers and attention layers, "
            "one kind for every layer."
        )
    taps = cfg.get("conv_L_cache", 3)
    if not _is_int(taps) or taps < 2:
        raise ValueError("This model cannot be converted: its config.json has no usable conv_L_cache.")
    return {"layers": "".join("c" if kind == "conv" else "a" for kind in cast(list[str], kinds)), "taps": taps}


def lfm2_check(config: Mapping[str, Any]) -> None:
    """T260: what transformers' Lfm2 has and the engine has not (a bias in the convolution layers: conv_bias, which
    no published model sets), and what conversion_plan() cannot tell apart (a single layer of a kind is one
    tensor to it, as the only layer of a Llama is: the review of T229)."""
    cfg = _require_mapping(config, "LFM2 config")
    check(cfg)
    layers: str = convolution(cfg)["layers"]
    if cfg.get("conv_bias"):
        refuse("its convolution layers have biases")
    if min(layers.count("c"), layers.count("a")) < 2:
        refuse("it has fewer than two convolution layers or fewer than two attention layers")


def lfm2_sources(
    d: _HeadDims,
    prefix: str,
    rotary: int | None,
) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    # T260: by transformers' names of an Lfm2. q and k (and the norms of their heads) are turned as a Qwen3's; the
    # taps as a Qwen3.5's convolution's
    n_heads = getattr(d, "n_heads", None)
    n_kv_heads = getattr(d, "n_kv_heads", None)
    if not _is_int(n_heads) or n_heads <= 0:
        raise ValueError(f"Invalid n_heads in LFM2 dims: expected positive int, got {n_heads!r}")
    if not _is_int(n_kv_heads) or n_kv_heads <= 0:
        raise ValueError(f"Invalid n_kv_heads in LFM2 dims: expected positive int, got {n_kv_heads!r}")

    def _of(name: str, transform: tuple[Any, ...] | None = None) -> tuple[str, tuple[Any, ...] | None]:
        return ("model.layers.{}." + name + ".weight", transform)

    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": _of("operator_norm"),
        "wq": _of("self_attn.q_proj", ("permute", n_heads)),
        "wk": _of("self_attn.k_proj", ("permute", n_kv_heads)),
        "wv": _of("self_attn.v_proj"),
        "wo": _of("self_attn.out_proj"),
        "q_norm": _of("self_attn.q_layernorm", ("permute", 1)),
        "k_norm": _of("self_attn.k_layernorm", ("permute", 1)),
        "win": _of("conv.in_proj"),
        "conv": _of("conv.conv", ("taps",)),
        "wout": _of("conv.out_proj"),
        "rms_ffn_weight": _of("ffn_norm"),
        "w1": _of("feed_forward.w1"),
        "w2": _of("feed_forward.w2"),
        "w3": _of("feed_forward.w3"),
        "rms_final_weight": ("model.embedding_norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


# ---- a GGUF of an LFM2
def lfm2_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T260: llama.cpp says an LFM2's layers by their key-value heads, one number a layer and 0 for a convolution
    layer (conversion/lfm2.py's set_gguf_parameters at f1cee994), the taps as shortconv.l_cache, and the FFN's
    inside as it is (no two thirds left to take). By config.json's names, for lfm2_config()."""
    if not callable(key):
        raise TypeError(f"GGUF key accessor must be callable, got {type(key).__name__}")
    config: dict[str, Any] = gguf_config(key, tensors)
    raw_groups = key("attention.head_count_kv")
    block_count = key("block_count")
    if isinstance(raw_groups, list):
        groups: list[Any] = cast(list[Any], raw_groups)
        if _is_int(block_count) and block_count > 0 and len(groups) != block_count:
            raise ValueError(
                f"This GGUF holds an LFM2 with {len(groups)} attention.head_count_kv entries "
                f"for {block_count} blocks."
            )
    else:
        n_blocks = block_count if _is_int(block_count) and block_count > 0 else 0
        groups = [raw_groups] * n_blocks

    if not groups or not all(_is_int(count) and count >= 0 for count in groups):
        raise ValueError(
            "This GGUF holds an LFM2 whose attention.head_count_kv entries are not non-negative integers."
        )
    attending = sorted({count for count in groups if count > 0})
    if len(attending) != 1:
        raise ValueError(
            f"This GGUF holds an LFM2 whose attention layers have {attending or 'no'} key-value "
            f"heads, not one number for all of them."
        )

    raw_theta = key("rope.freq_base", 1000000.0)
    if isinstance(raw_theta, bool) or not isinstance(raw_theta, (int, float)):
        raise ValueError(f"Invalid GGUF rope.freq_base: expected finite positive number, got {raw_theta!r}")
    rope_theta = float(raw_theta)
    if not math.isfinite(rope_theta) or rope_theta <= 0.0:
        raise ValueError(f"Invalid GGUF rope.freq_base: expected finite positive number, got {raw_theta!r}")

    l_cache = key("shortconv.l_cache")
    if l_cache is not None and (not _is_int(l_cache) or l_cache < 2):
        raise ValueError(f"Invalid GGUF shortconv.l_cache: expected int >= 2, got {l_cache!r}")

    config.update(
        num_key_value_heads=attending[0],
        block_auto_adjust_ff_dim=False,
        layer_types=["full_attention" if count else "conv" for count in groups],
        norm_eps=config["rms_norm_eps"],
        rope_theta=rope_theta,
        **({"conv_L_cache": l_cache} if l_cache is not None else {}),
    )
    return config


def lfm2_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    # T260: an LFM2's convolution comes without its axis of one too, (channels, taps) for Hugging Face's (channels,
    # 1, taps); nothing else of an LFM2 is stored another way than the original has it
    _require_mapping(config, "LFM2 config")
    return {"shortconv.conv.weight": {"axis": 1}}


def lfm2_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    # T260: which layers are convolution layers and their taps, and the FFN's inside as the config's rule makes it
    # (the tensors' sizes would show it too, but only once they stream past)
    own_cfg = _require_mapping(own, "LFM2 GGUF config")
    ref_cfg = _require_mapping(config, "LFM2 config")
    return [
        ("convolution layers", convolution(own_cfg), convolution(ref_cfg)),
        ("size of the FFN", own_cfg.get("intermediate_size"), ref_cfg.get("intermediate_size")),
    ]


# T260: its GGUF by transformers' names of it. llama.cpp calls the last norm token_embd_norm (the model's own name
# for it is embedding_norm), the convolution layer's three tensors shortconv.*, and writes q and k in Hugging
# Face's order, as a Qwen3's (its converter is no child of the Llama's: conversion/lfm2.py at f1cee994)
LFM2 = Family(
    "LFM2",
    "lfm2",
    lfm2_sources,
    lfm2_check,
    before=lfm2_config,
    form={"convolution": convolution},
    gguf="lfm2",
    gguf_config=lfm2_gguf_config,
    gguf_marks=lfm2_gguf_marks,
    agrees=lfm2_agrees,
    gguf_names=(
        {
            "token_embd.weight": "model.embed_tokens.weight",
            "token_embd_norm.weight": "model.embedding_norm.weight",
            "output.weight": "lm_head.weight",
        },
        "model.layers.{}.",
        {
            "attn_norm": "operator_norm",
            "ffn_norm": "ffn_norm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.out_proj",
            "attn_q_norm": "self_attn.q_layernorm",
            "attn_k_norm": "self_attn.k_layernorm",
            "ffn_gate": "feed_forward.w1",
            "ffn_up": "feed_forward.w3",
            "ffn_down": "feed_forward.w2",
            "shortconv.in_proj.weight": "conv.in_proj.weight",
            "shortconv.conv.weight": "conv.conv.weight",
            "shortconv.out_proj.weight": "conv.out_proj.weight",
        },
    ),
)
