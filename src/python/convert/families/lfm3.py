# convert/families/lfm3.py (T619, T1519): Liquid AI's LFM3 (config.json's model_type "lfm3"), as engine/layout.py's "lfm3".
# An LFM2's short-convolution and attention layers, with a per-head sigmoid output gate on attention (gate_proj, as a
# Spark-X2.5's head_gate), sandwich RMSNorms after each operator and FFN (post_operator_norm, post_ffn_norm, as a
# Gemma 3's), sliding-attention local layers (window 256, theta 1e4), and proportional partial RoPE on full-attention
# layers (partial_rotary_factor 0.5, theta 1e6).
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, Protocol, TypeGuard

import numpy as np
import numpy.typing as npt
from engine.layers import rope_frequencies

from convert.families.family import Family, head_size, positive, refuse
from convert.families.llama import check
from convert.families.local import FULL, SLIDING, by_kind, local_options, scaling_of, without_rope

THETA: Final[float] = 1000000.0
LOCAL_THETA: Final[float] = 10000.0
PART: Final[float] = 1.0
VALID_LAYER_TYPES: Final[frozenset[str]] = frozenset({"conv", FULL, SLIDING})


class _HeadDims(Protocol):
    n_heads: int
    n_kv_heads: int


def _require_config_mapping(config: object) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("This model cannot be converted: its config.json is not a mapping.")
    return config


def _is_valid_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_positive(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def lfm3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T619: an LFM3's config.json by the names the rest of the converter reads (by LiquidAI/LFM3-1.7B's
    configuration_lfm3.py / modeling_lfm3.py): per-layer-type rope_parameters into rope_theta, rope_proportion,
    rope_local_base_freq, and local_rotary_pct; norm_eps into rms_norm_eps. Twice is once."""
    cfg = _require_config_mapping(config)
    of = by_kind(cfg)
    full_raw = of(FULL)
    sliding_raw = of(SLIDING)
    full: Mapping[str, Any] = full_raw if isinstance(full_raw, Mapping) else {}
    sliding: Mapping[str, Any] = sliding_raw if isinstance(sliding_raw, Mapping) else {}
    scaling = scaling_of(cfg, of)
    return {
        **without_rope(cfg),
        **({"rope_scaling": scaling} if scaling else {}),
        "rope_theta": full.get("rope_theta", cfg.get("rope_theta", THETA)),
        "rope_proportion": full.get("partial_rotary_factor", cfg.get("rope_proportion", PART)),
        "rope_local_base_freq": sliding.get("rope_theta", cfg.get("rope_local_base_freq", LOCAL_THETA)),
        "local_rotary_pct": sliding.get("partial_rotary_factor", cfg.get("local_rotary_pct", PART)),
        "rms_norm_eps": cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5)),
        "tie_word_embeddings": cfg.get("tie_word_embeddings", True),
    }


def lfm3_convolution(config: Mapping[str, Any]) -> dict[str, Any]:
    """FORM's "convolution" from an LFM3's config.json: "c" for conv layers, "a" for full_attention and
    sliding_attention layers, and conv_L_cache taps."""
    cfg = _require_config_mapping(config)
    kinds = cfg.get("layer_types")
    num_layers = cfg.get("num_hidden_layers")
    if (
        not isinstance(kinds, list)
        or not _is_valid_int(num_layers)
        or num_layers <= 0
        or len(kinds) != num_layers
        or any(not isinstance(kind, str) or kind not in VALID_LAYER_TYPES for kind in kinds)
    ):
        raise ValueError(
            "This model cannot be converted: its layers are not convolution, sliding-attention and "
            "full-attention layers, one kind for every layer."
        )
    taps = cfg.get("conv_L_cache", 7)
    if not _is_valid_int(taps) or taps < 2:
        raise ValueError("This model cannot be converted: its config.json has no usable conv_L_cache.")
    return {"layers": "".join("c" if kind == "conv" else "a" for kind in kinds), "taps": taps}


def lfm3_rotary(config: Mapping[str, Any]) -> int:
    """How many values of a full-attention layer's head RoPE turns (an even number), proportional to head_dim."""
    cfg = _require_config_mapping(config)
    size = head_size(cfg)
    if not _is_valid_int(size) or size < 2 or size % 2 != 0:
        raise ValueError("This model cannot be converted: its config.json has no usable head_dim.")
    prop = cfg.get("rope_proportion", PART)
    if not _is_finite_positive(prop) or float(prop) > 1.0:
        raise ValueError("This model cannot be converted: its config.json has no usable rope_proportion.")
    return int(float(prop) * size) // 2 * 2


def lfm3_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """What the file cannot say: local sliding-attention layers and how much of a full-attention head RoPE turns."""
    cfg = _require_config_mapping(config)
    return {"rotary": lfm3_rotary(cfg), **local_options(cfg)}


def lfm3_check(config: Mapping[str, Any]) -> None:
    """T619: check LFM3 config constraints supported by the engine."""
    cfg = _require_config_mapping(config)
    check(cfg)
    layers = lfm3_convolution(cfg)["layers"]
    if cfg.get("conv_bias"):
        refuse("its convolution layers have biases")
    if not cfg.get("use_sandwich_norm", True):
        refuse("it has no sandwich norms")
    if min(layers.count("c"), layers.count("a")) < 2:
        refuse("it has fewer than two convolution layers or fewer than two attention layers")
    kinds = cfg["layer_types"]
    if SLIDING in kinds:
        window = cfg.get("sliding_window")
        if not _is_valid_int(window) or window <= 0:
            refuse("its config.json has no usable sliding_window")
        local_theta = cfg.get("rope_local_base_freq")
        if not positive(local_theta) or not _is_finite_positive(local_theta):
            refuse("its config.json has no usable base of RoPE")
        local_pct = cfg.get("local_rotary_pct", 1.0)
        if not _is_finite_positive(local_pct) or float(local_pct) != 1.0:
            refuse("it turns its local layers' heads by RoPE in a way the engine does not know")
    theta = cfg.get("rope_theta")
    prop = cfg.get("rope_proportion")
    if (
        not positive(theta)
        or not _is_finite_positive(theta)
        or not positive(prop)
        or not _is_finite_positive(prop)
        or float(prop) > 1.0
        or lfm3_rotary(cfg) < 2
    ):
        refuse("it turns its heads by RoPE in a way the engine does not know")


def lfm3_sources(
    d: _HeadDims,
    prefix: str,
    rotary: int,
) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    """T619: LiquidAI/LFM3 tensor names. q, k, q_norm, k_norm are permuted across the whole head so proportional RoPE
    rotates the first rotary interleaved pairs with full-head frequencies and leaves the rest unrotated."""
    n_heads = getattr(d, "n_heads", None)
    n_kv_heads = getattr(d, "n_kv_heads", None)
    if not _is_valid_int(n_heads) or n_heads <= 0 or not _is_valid_int(n_kv_heads) or n_kv_heads <= 0:
        raise ValueError("LFM3 sources require positive integer n_heads and n_kv_heads.")

    def _layer(name: str, transform: tuple[Any, ...] | None = None) -> tuple[str, tuple[Any, ...] | None]:
        return ("model.layers.{}." + name + ".weight", transform)

    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": _layer("operator_norm"),
        "wq": _layer("self_attn.q_proj", ("permute", n_heads)),
        "wk": _layer("self_attn.k_proj", ("permute", n_kv_heads)),
        "wv": _layer("self_attn.v_proj"),
        "wo": _layer("self_attn.o_proj"),
        "head_gate": _layer("self_attn.gate_proj"),
        "q_norm": _layer("self_attn.q_norm", ("permute", 1)),
        "k_norm": _layer("self_attn.k_norm", ("permute", 1)),
        "win": _layer("conv.in_proj"),
        "conv": _layer("conv.conv", ("taps",)),
        "wout": _layer("conv.out_proj"),
        "rms_att_post_weight": _layer("post_operator_norm"),
        "rms_ffn_weight": _layer("ffn_norm"),
        "w1": _layer("feed_forward.w1"),
        "w2": _layer("feed_forward.w2"),
        "w3": _layer("feed_forward.w3"),
        "rms_ffn_post_weight": _layer("post_ffn_norm"),
        "rms_final_weight": ("model.embedding_norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def lfm3_table(
    config: Mapping[str, Any],
    header: Sequence[int],
    which: int,
) -> npt.NDArray[np.float64]:
    """The cos (which 0) or sin (1) RoPE table of a float32/float16 LFM3 file: proportional partial RoPE of the
    full-attention layers (frequencies of head_dim, truncated to rotary // 2)."""
    cfg = _require_config_mapping(config)
    if not _is_valid_int(which) or which not in (0, 1):
        raise ValueError(f"which must be 0 (cos) or 1 (sin), got {which!r}.")
    if not isinstance(header, Sequence) or isinstance(header, (str, bytes, bytearray)) or len(header) < 7:
        raise ValueError("header must be a sequence with at least 7 integer entries.")
    seq_len = header[6]
    if not _is_valid_int(seq_len) or seq_len <= 0:
        raise ValueError(f"header[6] (seq_len) must be a positive integer, got {seq_len!r}.")
    theta = cfg.get("rope_theta")
    if not _is_finite_positive(theta):
        raise ValueError(f"config['rope_theta'] must be a finite positive number, got {theta!r}.")
    size = head_size(cfg)
    rot = lfm3_rotary(cfg)
    if rot < 2 or rot > size:
        raise ValueError(f"Computed rotary dimension {rot} is out of bounds for head_dim {size}.")
    angles = np.arange(seq_len, dtype=np.float64)[:, None] * rope_frequencies(size, float(theta))[: rot // 2]
    table = np.zeros((seq_len, size // 2), dtype=np.float64)
    table[:, : rot // 2] = (np.cos if which == 0 else np.sin)(angles)
    return table


LFM3: Final[Family] = Family(
    "LFM3",
    "lfm3",
    lfm3_sources,
    lfm3_check,
    before=lfm3_config,
    form={"convolution": lfm3_convolution},
    options=lfm3_options,
    free_heads=True,
    table=lfm3_table,
)
