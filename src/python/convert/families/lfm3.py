# convert/families/lfm3.py (T619, T1519, T3056): Liquid AI's LFM3 (config.json's model_type "lfm3"), as engine/layout.py's "lfm3".
# An LFM2's short-convolution and attention layers, with a per-head sigmoid output gate on attention (gate_proj, as a
# Spark-X2.5's head_gate), sandwich RMSNorms after each operator and FFN (post_operator_norm, post_ffn_norm, as a
# Gemma 3's), sliding-attention local layers (window 256, theta 1e4), and proportional partial RoPE on full-attention
# layers (partial_rotary_factor 0.5, theta 1e6).
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Protocol, TypeGuard, cast

import numpy as np
import numpy.typing as npt
from engine.layers import rope_frequencies

from convert.families.family import Family, head_size, positive, refuse
from convert.families.llama import check, gguf_config
from convert.families.local import FULL, SLIDING, by_kind, local_agrees, local_options, scaling_of, without_rope

THETA: Final[float] = 1000000.0
LOCAL_THETA: Final[float] = 10000.0
PART: Final[float] = 1.0
DEFAULT_GGUF_PROPORTION: Final[float] = 0.5
VALID_LAYER_TYPES: Final[frozenset[str]] = frozenset({"conv", FULL, SLIDING})


class _HeadDims(Protocol):
    n_heads: int
    n_kv_heads: int


def _require_config_mapping(config: object) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("This model cannot be converted: its config.json is not a mapping.")
    return cast(Mapping[str, Any], config)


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
    full: Mapping[str, Any] = full_raw if isinstance(cast(object, full_raw), Mapping) else {}
    sliding: Mapping[str, Any] = sliding_raw if isinstance(cast(object, sliding_raw), Mapping) else {}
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
    raw_kinds = cfg.get("layer_types")
    num_layers = cfg.get("num_hidden_layers")
    kinds_list: list[Any] | None = cast(list[Any], raw_kinds) if isinstance(raw_kinds, list) else None
    if (
        kinds_list is None
        or not _is_valid_int(num_layers)
        or num_layers <= 0
        or len(kinds_list) != num_layers
        or any(not isinstance(kind, str) or kind not in VALID_LAYER_TYPES for kind in kinds_list)
    ):
        raise ValueError(
            "This model cannot be converted: its layers are not convolution, sliding-attention and "
            "full-attention layers, one kind for every layer."
        )
    taps = cfg.get("conv_L_cache", 7)
    if not _is_valid_int(taps) or taps < 2:
        raise ValueError("This model cannot be converted: its config.json has no usable conv_L_cache.")
    return {"layers": "".join("c" if kind == "conv" else "a" for kind in kinds_list), "taps": taps}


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
    raw_header = cast(object, header)
    if not isinstance(raw_header, Sequence) or isinstance(raw_header, (str, bytes, bytearray)) or len(header) < 7:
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


# ---- a GGUF of an LFM3 (T3056)
def lfm3_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T3056: llama.cpp metadata for LFM3 (`general.architecture = "lfm3"`).
    Convolution layers have `attention.head_count_kv == 0`, attention layers have a shared positive KV head count,
    and `attention.sliding_window_pattern` marks which attention layers use sliding-window attention (True) vs
    full attention (False). Proportional partial RoPE on full-attention layers is carried in `rope_freqs.weight`
    (validated by `lfm3_rope_freqs`) while `rope.dimension_count` is `head_dim`."""
    if not callable(key):
        raise TypeError(f"GGUF key accessor must be callable, got {type(key).__name__}")
    config: dict[str, Any] = gguf_config(key, tensors)
    raw_groups = key("attention.head_count_kv")
    block_count = key("block_count")
    if isinstance(raw_groups, list):
        groups: list[Any] = cast(list[Any], raw_groups)
        if _is_valid_int(block_count) and block_count > 0 and len(groups) != block_count:
            raise ValueError(
                f"This GGUF holds an LFM3 with {len(groups)} attention.head_count_kv entries "
                f"for {block_count} blocks."
            )
    else:
        n_blocks = block_count if _is_valid_int(block_count) and block_count > 0 else 0
        groups = [raw_groups] * n_blocks

    if not groups or not all(_is_valid_int(count) and count >= 0 for count in groups):
        raise ValueError(
            "This GGUF holds an LFM3 whose attention.head_count_kv entries are not non-negative integers."
        )
    attending = sorted({count for count in groups if count > 0})
    if len(attending) != 1:
        raise ValueError(
            f"This GGUF holds an LFM3 whose attention layers have {attending or 'no'} key-value "
            f"heads, not one number for all of them."
        )

    window = key("attention.sliding_window")
    pattern = key("attention.sliding_window_pattern")
    if pattern is None:
        layer_types = [FULL if count > 0 else "conv" for count in groups]
    elif isinstance(pattern, list):
        pattern_list = cast(list[Any], pattern)
        if len(pattern_list) != len(groups):
            raise ValueError(
                f"This GGUF holds an LFM3 with {len(pattern_list)} attention.sliding_window_pattern entries "
                f"for {len(groups)} blocks."
            )
        layer_types: list[str] = []
        for idx, (count, is_sliding) in enumerate(zip(groups, pattern_list, strict=True)):
            if count == 0:
                if is_sliding:
                    raise ValueError(
                        f"This GGUF holds an LFM3 whose convolution layer {idx} is marked as sliding-window attention."
                    )
                layer_types.append("conv")
            else:
                layer_types.append(SLIDING if is_sliding else FULL)
    elif _is_valid_int(pattern) and pattern > 0:
        layer_types = [
            "conv" if count == 0 else (SLIDING if window and (idx % pattern) < pattern - 1 else FULL)
            for idx, count in enumerate(groups)
        ]
    else:
        raise ValueError(
            f"Invalid GGUF attention.sliding_window_pattern: expected bool list or positive int, got {pattern!r}"
        )

    raw_theta = key("rope.freq_base", THETA)
    if not _is_finite_positive(raw_theta):
        raise ValueError(f"Invalid GGUF rope.freq_base: expected finite positive number, got {raw_theta!r}")
    rope_theta = float(raw_theta)

    raw_local_theta = key("rope.freq_base_swa", LOCAL_THETA)
    if raw_local_theta is None:
        rope_local_base_freq = LOCAL_THETA
    elif not _is_finite_positive(raw_local_theta):
        raise ValueError(f"Invalid GGUF rope.freq_base_swa: expected finite positive number, got {raw_local_theta!r}")
    else:
        rope_local_base_freq = float(raw_local_theta)

    l_cache = key("shortconv.l_cache")
    if l_cache is not None and (not _is_valid_int(l_cache) or l_cache < 2):
        raise ValueError(f"Invalid GGUF shortconv.l_cache: expected int >= 2, got {l_cache!r}")

    raw_head_dim = config.get("head_dim")
    if _is_valid_int(raw_head_dim) and raw_head_dim > 0:
        size = raw_head_dim
    else:
        hidden = config.get("hidden_size")
        heads = config.get("num_attention_heads")
        size = hidden // heads if _is_valid_int(hidden) and _is_valid_int(heads) and heads > 0 else 0

    raw_dim_count = key("rope.dimension_count")
    if raw_dim_count is not None and (not _is_valid_int(raw_dim_count) or raw_dim_count <= 0):
        raise ValueError(f"Invalid GGUF rope.dimension_count: expected positive int, got {raw_dim_count!r}")
    if "rope_freqs.weight" in tensors:
        if size > 0 and _is_valid_int(raw_dim_count) and 0 < raw_dim_count < size:
            rope_proportion = raw_dim_count / size
        else:
            rope_proportion = DEFAULT_GGUF_PROPORTION
    elif size > 0 and _is_valid_int(raw_dim_count):
        rope_proportion = raw_dim_count / size
    else:
        rope_proportion = PART

    raw_swa_dim = key("rope.dimension_count_swa")
    if raw_swa_dim is not None:
        if not _is_valid_int(raw_swa_dim) or raw_swa_dim <= 0:
            raise ValueError(f"Invalid GGUF rope.dimension_count_swa: expected positive int, got {raw_swa_dim!r}")
        local_rotary_pct = raw_swa_dim / size if size > 0 else PART
    else:
        local_rotary_pct = PART

    has_conv_bias = any(name.endswith(".shortconv.conv.bias") for name in tensors)
    config.update(
        num_key_value_heads=attending[0],
        layer_types=layer_types,
        sliding_window=window,
        norm_eps=config["rms_norm_eps"],
        rope_theta=rope_theta,
        rope_local_base_freq=rope_local_base_freq,
        rope_proportion=rope_proportion,
        local_rotary_pct=local_rotary_pct,
        use_sandwich_norm=True,
        conv_bias=has_conv_bias,
        **({"conv_L_cache": l_cache} if l_cache is not None else {}),
    )
    return config


def lfm3_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """T3056: GGUF stores shortconv.conv.weight without its singleton channel axis ((channels, taps) vs HF's
    (channels, 1, taps)); q/k/q_norm/k_norm are stored in Hugging Face order with unshifted RMSNorm weights."""
    _require_config_mapping(config)
    return {"shortconv.conv.weight": {"axis": 1}}


def lfm3_rope_freqs(config: Mapping[str, Any]) -> npt.NDArray[np.float64]:
    """T3056: llama.cpp's rope_freqs.weight for LFM3 proportional partial RoPE on full-attention layers:
    1.0 for each rotated pair and 1e30 for each unrotated tail pair."""
    cfg = lfm3_config(_require_config_mapping(config))
    size = head_size(cfg)
    turned = lfm3_rotary(cfg) // 2
    return np.array([1.0] * turned + [1e30] * (size // 2 - turned), dtype=np.float64)


def lfm3_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """T3056: properties a GGUF and original config.json must agree on that no tensor shape shows:
    convolution layer layout & taps, sliding-attention layers/window/base, and FFN width.
    (Full-attention RoPE proportion is validated by `lfm3_rope_freqs` as `rope_freqs.weight` streams past.)"""
    own_cfg = lfm3_config(_require_config_mapping(own))
    ref_cfg = lfm3_config(_require_config_mapping(config))
    return [
        ("convolution layers", lfm3_convolution(own_cfg), lfm3_convolution(ref_cfg)),
        local_agrees(own_cfg, ref_cfg),
        ("size of the FFN", own_cfg.get("intermediate_size"), ref_cfg.get("intermediate_size")),
    ]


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
    gguf="lfm3",
    gguf_config=lfm3_gguf_config,
    gguf_marks=lfm3_gguf_marks,
    agrees=lfm3_agrees,
    gguf_rope_freqs=lfm3_rope_freqs,
    gguf_names=(
        {
            "token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.embedding_norm.weight",
            "token_embd_norm.weight": "model.embedding_norm.weight",
            "output.weight": "lm_head.weight",
        },
        "model.layers.{}.",
        {
            "attn_norm": "operator_norm",
            "post_attention_norm": "post_operator_norm",
            "ffn_norm": "ffn_norm",
            "post_ffw_norm": "post_ffn_norm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj",
            "attn_gate": "self_attn.gate_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "ffn_gate": "feed_forward.w1",
            "ffn_down": "feed_forward.w2",
            "ffn_up": "feed_forward.w3",
            "shortconv.in_proj.weight": "conv.in_proj.weight",
            "shortconv.conv.weight": "conv.conv.weight",
            "shortconv.out_proj.weight": "conv.out_proj.weight",
        },
    ),
)
