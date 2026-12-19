"""Gemma 3 text & multimodal family definitions and config/GGUF adapters (T261, T613, T1515).

Google's Gemma 3 (transformers' ``model_type`` ``"gemma3_text"`` and ``"gemma3"``): Qwen3-style attention
and a gated FFN with a norm behind each as well as in front, GELU in the gate, and local sliding-window
layers (``engine/layers.py`` holds the runtime rule).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Mapping
from typing import Any, Final, Protocol, TypeGuard, cast

from convert.families.family import Family, f32, finite, head_size, positive, refuse
from convert.families.llama import gguf_config
from convert.families.local import (
    FULL,
    SLIDING,
    by_kind,
    local_agrees,
    local_check,
    local_options,
    rope_type,
    without_rope,
)

# (what transformers' Gemma3TextConfig says where a config.json says nothing)
THETA: Final[float] = 1000000.0
LOCAL_THETA: Final[float] = 10000.0
PATTERN: Final[int] = 6
DEFAULT_HEAD_DIM: Final[int] = 256
DEFAULT_RMS_NORM_EPS: Final[float] = 1e-6
MAX_LAYERS: Final[int] = 4096


class _Dims(Protocol):
    dim: int
    n_heads: int
    n_kv_heads: int
    shared: bool


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_positive_float(value: Any, label: str) -> float:
    if not positive(value):
        refuse(f"its {label} is {value!r}, not a positive finite number")
    return float(value)


def _scaled_rope(said: Mapping[str, Any]) -> dict[str, Any] | None:
    if rope_type(said) == "default":
        return None
    return {key: value for key, value in said.items() if key != "rope_theta"}


def language_model(config: Mapping[str, Any]) -> dict[str, Any]:
    """T613: config.json of the whole model (gemma3: Gemma3ForConditionalGeneration, the 4B and up, the language model
    and its tower of sight): the language model's alone, its text_config, which is a Gemma 3's above. The tokens it
    begins and ends with are said at the whole model's level (the 4B's bos 2 and eos 106, none in its text_config):
    taken where the text_config says none. A config without a text_config stays what it is, and is refused by its name.
    """
    _require_mapping(config, "config")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        return dict(config) if not isinstance(config, dict) else config
    said = {
        key: config[key]
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "tie_word_embeddings")
        if key in config and key not in text
    }
    return {**text, **said, "model_type": "gemma3_text"}


def gemma3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T261: a Gemma 3's config.json by the names the rest of the converter reads, as transformers' Gemma3TextConfig
    reads it (28034545: configuration_gemma3.py, lines 74 to 159). layer_types, or every sliding_window_pattern-th
    layer (6 where none is said) a full-attention one and the others sliding-attention ones: Gemma 3 1B's config.json
    has the pattern and no list. The two bases of RoPE as rope_theta (the full-attention layers') and
    rope_local_base_freq, which transformers 5 writes as one rope_parameters with a dict for each kind of layer
    (normalize() reads a rope_parameters as one model's, and would find no theta there). A kind of RoPE that is not
    the plain one stays as a rope_scaling, which check_config() refuses. T613: the full-attention layers' RoPE may be
    scaled (the 4B's and up: linear, 8 times slower), and is their rope_scaling (transformers' Gemma3RotaryEmbedding
    turns the sliding-attention layers by their base alone, whatever rope_scaling says); one of the sliding-attention
    layers' (transformers 5 may write one) is local_rope_scaling, which gemma3_check() refuses: the engine turns the
    local layers unscaled (engine/tensors.py's local_tables()). The embedding is the classifier unless the
    config.json says otherwise, the epsilon of every RMSNorm is 1e-6 and a head is 256 where none is said.
    Twice is once: what it writes it reads back as it is."""
    _require_mapping(config, "config")
    layers, kinds = config.get("num_hidden_layers"), config.get("layer_types")
    if kinds is None and _is_strict_int(layers) and 0 <= layers <= MAX_LAYERS:
        pattern = config.get("sliding_window_pattern", config.get("_sliding_window_pattern", PATTERN))
        if _is_strict_int(pattern) and pattern > 0:
            kinds = [SLIDING if (layer + 1) % pattern else FULL for layer in range(layers)]
    of = by_kind(config)
    full_rope = of(FULL)
    sliding_rope = of(SLIDING)
    scaling = _scaled_rope(full_rope) or config.get("rope_scaling")
    local_scaling = _scaled_rope(sliding_rope)
    raw_head_dim = config.get("head_dim")
    head_dim = DEFAULT_HEAD_DIM if raw_head_dim is None else raw_head_dim
    return {
        **without_rope(config),
        "layer_types": kinds,
        **({"rope_scaling": scaling} if scaling else {}),
        **({"local_rope_scaling": local_scaling} if local_scaling else {}),
        "rope_theta": (full_rope or {}).get("rope_theta", config.get("rope_theta", THETA)),
        "rope_local_base_freq": (sliding_rope or {}).get("rope_theta", config.get("rope_local_base_freq", LOCAL_THETA)),
        "tie_word_embeddings": config.get("tie_word_embeddings", True),
        "rms_norm_eps": config.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS),
        "head_dim": head_dim,
    }


def gemma3_check(config: Mapping[str, Any]) -> None:
    """T261, T3008: what transformers' Gemma3 computes and the engine has not (scores capped by a tanh, or the logits;
    attention in both directions; a non-positive query_pre_attn_scalar), and a config.json that does not say its layers."""
    _require_mapping(config, "config")
    if config.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        refuse(f"its activation is {config['hidden_activation']}, not gelu_pytorch_tanh")
    if config.get("attention_bias"):
        refuse("its layers have biases")
    if config.get("attn_logit_softcapping") or config.get("final_logit_softcapping"):
        refuse("it caps its attention's scores or its logits")
    if config.get("use_bidirectional_attention"):
        refuse("it attends in both directions")
    # T613: of RoPE's scalings, the linear one alone (the 4B's and up), and of the full-attention layers alone
    rope_scaling = config.get("rope_scaling")
    if rope_scaling:
        if not isinstance(rope_scaling, Mapping):
            refuse(f"its rope_scaling is {type(rope_scaling).__name__}, not a mapping")
        rope_scaling_map = cast(Mapping[str, Any], rope_scaling)
        kind = rope_scaling_map.get("rope_type", rope_scaling_map.get("type"))
        if kind != "linear":
            refuse(f"it uses RoPE scaling of the {kind} kind")
    if config.get("local_rope_scaling"):
        refuse("it scales the RoPE of its sliding-attention layers")
    local_check(config)
    try:
        head = head_size(config)
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        refuse(f"its attention head size cannot be determined ({exc})")
    if not positive(head):
        refuse(f"its attention head size is {head!r}, not a positive number")
    scalar = config.get("query_pre_attn_scalar", head)
    if not positive(scalar):
        refuse("its config.json has no usable query_pre_attn_scalar")


def gemma3_scale(config: Mapping[str, Any]) -> float:
    """T3008: what q_norm's weight is multiplied by so the engine's 1 / sqrt(head_dim) attention scaling matches
    transformers' 1 / sqrt(query_pre_attn_scalar): sqrt(head_dim / query_pre_attn_scalar) (1.0 when equal;
    sqrt(128 / 168) for Gemma 3 27B). Folded into q_norm (f32 vector applied after RMSNorm and before linear RoPE)."""
    _require_mapping(config, "config")
    try:
        head = head_size(config)
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        refuse(f"its attention head size cannot be determined ({exc})")
    if not positive(head):
        refuse(f"its attention head size is {head!r}, not a positive number")
    raw_scalar = config.get("query_pre_attn_scalar", head)
    if not positive(raw_scalar):
        refuse("its config.json has no usable query_pre_attn_scalar")
    if float(raw_scalar) == float(head):
        return 1.0
    scale = math.sqrt(float(head) / float(raw_scalar))
    if not math.isfinite(scale) or scale <= 0:
        refuse("its config.json has no usable attention scale")
    return scale


def gemma3_prefix(source: Container[str]) -> str:
    """T613: what stands in front of the language model's names: "model." (a Gemma3ForCausalLM, the 270M's and the 1B's,
    and a GGUF's names), or the whole model's (a Gemma3ForConditionalGeneration's, the 4B's and up) as transformers 4.51
    saved it ("language_model.model.", unsloth's copies) or as it saves it from 4.52 on ("model.language_model.")."""
    if not isinstance(cast(object, source), Container):
        raise TypeError(f"source must be a container of tensor names, got {type(source).__name__}")
    return next(
        (prefix for prefix in ("language_model.model.", "model.language_model.") if prefix + "embed_tokens.weight" in source),
        "model.",
    )


def gemma3_sources(d: _Dims, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """T261: by transformers' names of a Gemma3ForCausalLM (prefix: gemma3_prefix()'s; T613: the whole model's
    language model by the same names after its own, and the tower of sight is never read: no row names it). Every
    norm's weight is stored around zero (the model multiplies by 1 + weight); q and k, and the norms of their heads,
    are turned as a Qwen3's.
    The model multiplies the embedding's row by sqrt(dim), and the engine has no such step: the table is written
    multiplied (in float32, as transformers multiplies it, a piece at a time). Where the table is the classifier too,
    the logits would then be sqrt(dim) times the model's, and the last norm's weight is divided by it:
    (sqrt(dim) E) (n (1 + w) / sqrt(dim)) = E (n (1 + w)), the same logits. (T253 refused a Granite whose embedding has
    a multiplier, since no scaling of the one table is right for both of its uses; with the norm in between it is.)"""
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"prefix must be str, got {type(prefix).__name__}")
    if not positive(d.dim):
        raise ValueError(f"d.dim must be a positive finite number, got {d.dim!r}")
    if not _is_strict_int(d.n_heads) or d.n_heads <= 0:
        raise ValueError(f"d.n_heads must be a positive int, got {d.n_heads!r}")
    if not _is_strict_int(d.n_kv_heads) or d.n_kv_heads <= 0:
        raise ValueError(f"d.n_kv_heads must be a positive int, got {d.n_kv_heads!r}")

    one: tuple[str] = ("one",)
    scale = math.sqrt(d.dim)

    def of(name: str, transform: Any = None) -> tuple[str, Any]:
        return (prefix + "layers.{}." + name + ".weight", transform)

    head_norm = (("permute", 1), one)
    return {
        "token_embedding_table": (prefix + "embed_tokens.weight", ("scale", scale)),
        "rms_att_weight": of("input_layernorm", one),
        "wq": of("self_attn.q_proj", ("permute", d.n_heads)),
        "wk": of("self_attn.k_proj", ("permute", d.n_kv_heads)),
        "wv": of("self_attn.v_proj"),
        "wo": of("self_attn.o_proj"),
        "q_norm": of("self_attn.q_norm", head_norm),
        "k_norm": of("self_attn.k_norm", head_norm),
        "rms_att_post_weight": of("post_attention_layernorm", one),
        "rms_ffn_weight": of("pre_feedforward_layernorm", one),
        "w1": of("mlp.gate_proj"),
        "w2": of("mlp.down_proj"),
        "w3": of("mlp.up_proj"),
        "rms_ffn_post_weight": of("post_feedforward_layernorm", one),
        "rms_final_weight": (prefix + "norm.weight", (one, ("scale", 1.0 / scale)) if d.shared else one),
        # (T613: the whole model's own classifier is lm_head.weight as transformers 4.52 saves it. Of transformers
        # 4.51's names it would be language_model.lm_head.weight, which checkpoint_header() does not look for:
        # every published one shares the embedding, and the 4.51 copies have none)
        "wcls": ("lm_head.weight", None),
    }


# ---- a GGUF of a Gemma 3
def gemma3_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """T261: what llama.cpp says of a Gemma 3's layers (conversion/gemma.py's Gemma3Model and src/models/gemma3.cpp at
    4413a192), by config.json's names: the window as attention.sliding_window (none: every layer attends all the
    positions), which layers have it as attention.sliding_window_pattern (a list of yes and no, a layer each, or a
    number, 6 where the GGUF says none: every sixth layer is a full-attention one), the full-attention layers' base of
    RoPE as rope.freq_base and the others' as rope.freq_base_swa (1e4 where it says none), a cap of the logits where it
    has one. llama.cpp divides the scores by the root of a head's size (but in a model of 62 layers, the 27B)."""
    if not callable(key):
        raise TypeError(f"key must be callable, got {type(key).__name__}")
    raw_layers = key("block_count")
    if raw_layers is None:
        layers = 0
    elif _is_strict_int(raw_layers) and 0 <= raw_layers <= MAX_LAYERS:
        layers = raw_layers
    else:
        refuse(f"its GGUF block_count is {raw_layers!r}, not a valid layer count")
    window = key("attention.sliding_window")
    pattern = key("attention.sliding_window_pattern", PATTERN)
    if isinstance(pattern, list):
        pattern_list = cast(list[Any], pattern)
        if len(pattern_list) > MAX_LAYERS:
            refuse(f"its GGUF sliding_window_pattern length {len(pattern_list)} exceeds {MAX_LAYERS}")
        kinds = [SLIDING if here else FULL for here in pattern_list]
    else:
        if not _is_strict_int(pattern) or pattern <= 0:
            refuse(f"its GGUF sliding_window_pattern is {pattern!r}, not a positive integer or list")
        kinds = [SLIDING if window and (layer % pattern) < pattern - 1 else FULL for layer in range(layers)]
    rope_theta = _parse_positive_float(key("rope.freq_base", THETA), "GGUF rope.freq_base")
    rope_local_base_freq = _parse_positive_float(key("rope.freq_base_swa", LOCAL_THETA), "GGUF rope.freq_base_swa")
    config = gguf_config(key, tensors)
    raw_head = config.get("head_dim")
    size: Any = DEFAULT_HEAD_DIM if raw_head is None else raw_head
    if layers == 62:
        hidden_size = config.get("hidden_size")
        num_heads = config.get("num_attention_heads")
        if (
            not _is_strict_int(hidden_size)
            or hidden_size <= 0
            or not _is_strict_int(num_heads)
            or num_heads <= 0
        ):
            refuse("its GGUF metadata has no usable hidden_size/num_attention_heads for 62-layer query_pre_attn_scalar")
        scalar: Any = hidden_size // num_heads
    else:
        scalar = size
    config.update(
        layer_types=kinds,
        sliding_window=window,
        rope_theta=rope_theta,
        rope_local_base_freq=rope_local_base_freq,
        query_pre_attn_scalar=scalar,
        final_logit_softcapping=key("final_logit_softcapping"),
        hidden_activation="gelu_pytorch_tanh",
    )
    config.pop("hidden_act", None)
    return config


# T261: llama.cpp writes a Gemma 3's norms with the 1 added that the model adds to them (Gemma3Model's norm_shift:
# every tensor whose name ends in norm.weight), a step of the plan that is done already: these, by its names. Nothing
# else of a Gemma 3 is stored another way than the original has it: q and k in Hugging Face's order, and the embedding
# as it is (llama.cpp multiplies the row at run time)
GEMMA3_NORMS: Final[tuple[str, ...]] = (
    "output_norm.weight",
    "attn_norm.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "post_ffw_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
)


def gemma3_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    _require_mapping(config, "config")
    return {name: {"done": "one"} for name in GEMMA3_NORMS}


def linear_scaling(config: Mapping[str, Any]) -> tuple[Any, float] | None:
    """T613: the full-attention layers' linear RoPE scaling (its factor, as a GGUF holds a number), or None."""
    _require_mapping(config, "config")
    raw_scaling = config.get("rope_scaling")
    if not raw_scaling:
        return None
    if not isinstance(raw_scaling, Mapping):
        refuse(f"its rope_scaling is {type(raw_scaling).__name__}, not a mapping")
    scaling_map = cast(Mapping[str, Any], raw_scaling)
    raw_factor = scaling_map.get("factor", 1.0)
    if not finite(raw_factor):
        refuse(f"its rope_scaling factor is {raw_factor!r}, not a finite number")
    return (scaling_map.get("rope_type", scaling_map.get("type")), f32(raw_factor))


def gemma3_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    # T261: which layers are local ones, their window and their base, which are no tensor; and a cap of the logits,
    # which the engine has not (a GGUF with one would go through as the original without). T613: and the scaling of the
    # full-attention layers' RoPE (llama.cpp's rope.scaling.type and factor: the 4B's linear, 8)
    _require_mapping(own, "own")
    _require_mapping(config, "config")
    return [
        local_agrees(own, config),
        ("cap of the logits", own.get("final_logit_softcapping") or None, config.get("final_logit_softcapping") or None),
        ("RoPE scaling", linear_scaling(own), linear_scaling(config)),
    ]


def _whole_gemma3_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return gemma3_config(language_model(config))


# T261: its GGUF by transformers' names of it. llama.cpp calls the norm behind the attention post_attention_norm and the
# one behind the FFN post_ffw_norm; ffn_norm is the one in front of the FFN (transformers' pre_feedforward_layernorm,
# where a Llama's ffn_norm is its post_attention_layernorm)
GEMMA3: Final[Family] = Family(
    "Gemma 3",
    "gemma3",
    gemma3_sources,
    gemma3_check,
    before=gemma3_config,
    options=local_options,
    scale=gemma3_scale,
    prefix=gemma3_prefix,
    free_heads=True,
    scaled=True,
    gguf="gemma3",
    gguf_config=gemma3_gguf_config,
    gguf_marks=gemma3_gguf_marks,
    agrees=gemma3_agrees,
    gguf_names=(
        {
            "token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
        },
        "model.layers.{}.",
        {
            "attn_norm": "input_layernorm",
            "post_attention_norm": "post_attention_layernorm",
            "ffn_norm": "pre_feedforward_layernorm",
            "post_ffw_norm": "post_feedforward_layernorm",
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "ffn_gate": "mlp.gate_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
        },
    ),
)
# T613: config.json of the whole model as it is published (gemma3: Gemma3ForConditionalGeneration, the 4B and up, its
# language model and its tower of sight): its text_config is the Gemma 3 above. (Its GGUF says gemma3, and is the
# language model's alone: the converter's model_type of it is gemma3_text; the tower is a GGUF of its own, mmproj)
GEMMA3_WHOLE: Final[Family] = GEMMA3._replace(renamed=True, before=_whole_gemma3_before, gguf=None)
