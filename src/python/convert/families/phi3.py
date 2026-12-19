# A Phi-3 (T258: Microsoft's Phi-3 mini and Phi-4 mini, transformers' model_type "phi3"): a Llama whose q, k and v are
# one matrix (qkv_proj: q's rows, then k's, then v's) and whose gate and up of the FFN are another (gate_up_proj: the
# gate's rows, then the up's), which the converter cuts as it does a PLaMo 3's. Its RoPE may turn the first values of
# each head only (partial_rotary_factor, Phi-4 mini's 0.75; transformers' Phi3RotaryEmbedding and apply_rotary_pos_emb
# of 5.16.1, the form), so its layout is the Llama's with that (engine/layout.py's "phi3"). transformers masks a
# sliding window of the last sliding_window positions where config.json says one (Phi-3 mini 4k's 2047): a context no
# longer than the window attends the very same positions, so the context is cut to it, as a Mistral v0.1's is.
# T3057: GGUF mapping supports both native general.architecture="phi3" (fused attn_qkv and fused ffn_up or unfused
# variants) and llama-exported Phi-4 GGUFs (e.g. unsloth/phi-4-GGUF) paired with HF model_type="phi3" config.json.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Final, TypeGuard, cast

import numpy as np

from convert.families.family import Family, nothing, positive, refuse, rotary_dim
from convert.families.llama import GGUF_NAMES, check, gguf_config

TransformStep = tuple[Any, ...]
SourceSpec = tuple[str, TransformStep | tuple[TransformStep, ...] | None]

_UNFUSED_PREFIX: Final[str] = "unfused:"


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _require_mapping(config: Any) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse("its config is not a mapping")
    return cast(Mapping[str, Any], config)


def phi3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """How much of a head RoPE turns, by the name rotary_dim() reads (partial_rotary_factor at the top of config.json,
    as Phi3Config reads it; 1 where it says none: a Phi-3 mini's). Twice is once."""
    cfg = _require_mapping(config)
    rotary_pct = cfg.get("rotary_pct")
    if rotary_pct is None:
        partial = cfg.get("partial_rotary_factor")
        rotary_pct = 1.0 if partial is None else partial
    return {**cfg, "rotary_pct": rotary_pct}


def phi3_windowed(config: Mapping[str, Any]) -> dict[str, Any]:
    """The context cut to the sliding window, where config.json says one (Phi-3 mini 4k: 2047 of 4096), and (T258.2) a
    longrope RoPE scaling made what the engine's tables read (phi3_longrope()). Twice is once."""
    cfg = _require_mapping(config)
    window, context = cfg.get("sliding_window"), cfg.get("max_position_embeddings")
    out: Mapping[str, Any] = cfg
    if _is_positive_int(window) and _is_positive_int(context):
        out = {**cfg, "max_position_embeddings": min(context, window)}
    return phi3_longrope(out)


def phi3_longrope(config: Mapping[str, Any]) -> dict[str, Any]:
    """T258.2: a longrope RoPE scaling (Phi-4 mini's, Phi-3.5 mini's) as transformers 5.16.1 reads it
    (_compute_longrope_parameters, standardize_rope_params): the original context is config.json's own
    original_max_position_embeddings where it has one (Phi3Config's field, over the scaling's), the factor the
    scaling's or the ratio of the context to the original one, and the attention factor, by which cos and sin are
    multiplied at every length, the scaling's or sqrt(1 + ln(factor) / ln(original)) (1 where the factor is not past 1:
    Phi-4 mini's 32 makes 1.190). transformers turns by the short factors while the text is within the original context
    and by the long ones past it, the whole text then: the context is cut to the original one, and the scaling the
    engine gets is the short factors, the attention factor and the original context. Twice is once (the attention
    factor is kept from the first time, when the context was not cut yet)."""
    cfg = _require_mapping(config)
    raw_scaling, context = cfg.get("rope_scaling"), cfg.get("max_position_embeddings")
    if not isinstance(raw_scaling, Mapping):
        return dict(cfg)
    scaling = cast(Mapping[str, Any], raw_scaling)
    if scaling.get("rope_type", scaling.get("type")) != "longrope":
        return dict(cfg)

    top_original = cfg.get("original_max_position_embeddings")
    scaling_original = scaling.get("original_max_position_embeddings")
    if top_original is not None:
        original: Any = top_original
    elif scaling_original is not None:
        original = scaling_original
    else:
        original = context

    if not (positive(original) and positive(context)):
        return dict(cfg)  # (phi3_check() refuses it)

    raw_factor = scaling.get("factor")
    factor: Any = context / original if raw_factor is None else raw_factor
    magnitude = scaling.get("attention_factor")
    if magnitude is None and positive(factor):
        if factor <= 1:
            magnitude = 1.0
        elif original > 1:
            computed = math.sqrt(1 + math.log(factor) / math.log(original))
            if math.isfinite(computed):
                magnitude = computed

    made: dict[str, Any] = {
        "rope_type": "longrope",
        "short_factor": scaling.get("short_factor"),
        "attention_factor": magnitude,
        "original_max_position_embeddings": original,
    }
    # (transformers 5's rope_parameters is read again at every normalize(), over the rope_scaling it made the time
    # before: what was worked out stays in it too, or the second reading works the attention factor out of a context
    # already cut to the original one, 1, and a float32 file's RoPE tables lose it)
    rope = cfg.get("rope_parameters")
    kept: dict[str, Any] = (
        {"rope_parameters": {**rope, "attention_factor": magnitude, "original_max_position_embeddings": original}}
        if isinstance(rope, Mapping)
        else {}
    )
    return {
        **cfg,
        "rope_scaling": made,
        "max_position_embeddings": min(context, original),
        "original_max_position_embeddings": original,
        **kept,
    }


def phi3_check(config: Mapping[str, Any]) -> None:
    """A Llama's (silu, no biases), and the bias of the classifier the model's own code may have (lm_head_bias:
    Phi-4 mini's says false). T258.2: and a longrope scaling the engine's tables can read: a short factor for every
    pair RoPE turns, each a number above 0, and an attention factor above 0."""
    cfg = _require_mapping(config)
    check(cfg)
    if cfg.get("lm_head_bias"):
        refuse("its layers have biases")

    if "sliding_window" in cfg and cfg["sliding_window"] is not None:
        if not _is_positive_int(cfg["sliding_window"]):
            refuse(f"its sliding_window ({cfg['sliding_window']!r}) is not a positive integer")

    if "rotary_pct" in cfg and cfg["rotary_pct"] is not None:
        pct = cfg["rotary_pct"]
        if not positive(pct) or float(pct) > 1.0:
            refuse(f"its partial_rotary_factor ({pct!r}) is not in (0, 1]")

    raw_scaling = cfg.get("rope_scaling")
    if raw_scaling is not None and not isinstance(raw_scaling, Mapping):
        refuse("its rope_scaling is not a mapping")
    scaling: Mapping[str, Any] = cast(Mapping[str, Any], raw_scaling) if isinstance(raw_scaling, Mapping) else {}
    if scaling.get("rope_type", scaling.get("type")) == "longrope":
        try:
            turned = rotary_dim(cfg)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            refuse(f"its rotary dimensions are invalid ({exc})")
        if turned < 2:
            refuse("its longrope RoPE scaling has no rotary pairs to turn")
        raw_factors = scaling.get("short_factor")
        factors = cast(list[Any], raw_factors) if isinstance(raw_factors, list) else None
        if factors is None or len(factors) != turned // 2 or not all(positive(f) for f in factors):
            refuse("its longrope RoPE scaling has no short factor for every pair it turns")
        if not positive(scaling.get("attention_factor")) or not positive(scaling.get("original_max_position_embeddings")):
            refuse("its longrope RoPE scaling names no attention factor or no original context")


def phi3_prefix(source: Any) -> str:
    """T3057: Detect unfused QKV (`self_attn.{q,k,v}_proj`) or unfused FFN (`mlp.{gate,up}_proj`) tensors in a
    Phi-3/Phi-4 source (such as a llama-exported Phi-4 GGUF or an unfused phi3 GGUF)."""
    if source is None:
        return ""
    parts: list[str] = []
    if (
        "model.layers.0.self_attn.q_proj.weight" in source
        and "model.layers.0.self_attn.qkv_proj.weight" not in source
    ):
        parts.append("qkv")
    if (
        "model.layers.0.mlp.gate_proj.weight" in source
        and "model.layers.0.mlp.gate_up_proj.weight" not in source
    ):
        parts.append("ffn")
    return f"{_UNFUSED_PREFIX}{','.join(parts)}" if parts else ""


def _unwrap_phi3_prefix(prefix: str) -> tuple[bool, bool]:
    if not prefix.startswith(_UNFUSED_PREFIX):
        return False, False
    tags = set(prefix[len(_UNFUSED_PREFIX) :].split(","))
    return "qkv" in tags, "ffn" in tags


def phi3_sources(d: Any, prefix: str, rotary: int) -> dict[str, SourceSpec]:
    """By transformers' names (Phi3ForCausalLM's). q, k and v are cut out of qkv_proj (or read directly from
    unfused q_proj/k_proj/v_proj when prefix marks unfused QKV), and the first rotary rows of each head of q and k
    interleaved (as a Qwen3.5's, where RoPE turns part of a head; ("heads", 1, …) of the whole head is the Llama's
    "permute"); the gate and the up of gate_up_proj (or unfused gate_proj/up_proj when prefix marks unfused FFN)."""
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"Phi-3 prefix must be a str, got {type(prefix).__name__}.")
    if not _is_non_negative_int(rotary) or rotary % 2 != 0:
        raise ValueError(f"Phi-3 rotary dimension must be a non-negative even integer, got {rotary!r}.")
    for attr in ("q_dim", "kv_dim", "hidden_dim", "n_heads", "n_kv_heads"):
        if not hasattr(d, attr):
            raise TypeError(f"Phi-3 layout dimensions object must define {attr}.")
        val = getattr(d, attr)
        if not _is_positive_int(val):
            raise ValueError(f"Phi-3 layout dimension {attr} must be a positive integer, got {val!r}.")
    if d.q_dim % d.n_heads != 0 or d.kv_dim % d.n_kv_heads != 0:
        raise ValueError(
            f"Phi-3 projection dims must be divisible by head counts (q_dim={d.q_dim}, n_heads={d.n_heads}, "
            f"kv_dim={d.kv_dim}, n_kv_heads={d.n_kv_heads})."
        )
    head_dim = d.q_dim // d.n_heads
    if rotary > head_dim:
        raise ValueError(f"Phi-3 rotary dimension ({rotary}) cannot exceed head_dim ({head_dim}).")

    unfused_qkv, unfused_ffn = _unwrap_phi3_prefix(prefix)
    layer = "model.layers.{}."
    rows, keys, ffn = d.q_dim + 2 * d.kv_dim, d.q_dim + d.kv_dim, d.hidden_dim

    def of(name: str, transform: TransformStep | tuple[TransformStep, ...] | None = None) -> SourceSpec:
        return (layer + name + ".weight", transform)

    qkv_sources: dict[str, SourceSpec] = (
        {
            "wq": of("self_attn.q_proj", ("heads", 1, 0, d.n_heads, rotary)),
            "wk": of("self_attn.k_proj", ("heads", 1, 0, d.n_kv_heads, rotary)),
            "wv": of("self_attn.v_proj"),
        }
        if unfused_qkv
        else {
            "wq": of("self_attn.qkv_proj", (("rows", 0, d.q_dim, rows), ("heads", 1, 0, d.n_heads, rotary))),
            "wk": of("self_attn.qkv_proj", (("rows", d.q_dim, keys, rows), ("heads", 1, 0, d.n_kv_heads, rotary))),
            "wv": of("self_attn.qkv_proj", ("rows", keys, rows, rows)),
        }
    )
    ffn_sources: dict[str, SourceSpec] = (
        {
            "w1": of("mlp.gate_proj"),
            "w3": of("mlp.up_proj"),
        }
        if unfused_ffn
        else {
            "w1": of("mlp.gate_up_proj", ("rows", 0, ffn, 2 * ffn)),
            "w3": of("mlp.gate_up_proj", ("rows", ffn, 2 * ffn, 2 * ffn)),
        }
    )

    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": of("input_layernorm"),
        **qkv_sources,
        "wo": of("self_attn.o_proj"),
        "rms_ffn_weight": of("post_attention_layernorm"),
        "w1": ffn_sources["w1"],
        "w2": of("mlp.down_proj"),
        "w3": ffn_sources["w3"],
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def phi3_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T3057: config.json of a Phi-3/Phi-4 as its GGUF metadata describes it (llama.cpp's Phi3Model):
    Llama's base keys plus partial_rotary_factor (from rope.dimension_count), sliding_window
    (attention.sliding_window), and original_max_position_embeddings (rope.scaling.original_context_length)."""
    if not callable(key):
        raise TypeError(f"Phi-3 GGUF key accessor must be callable, got {type(key).__name__}.")
    if not isinstance(cast(object, tensors), Mapping):
        raise TypeError(f"Phi-3 GGUF tensors must be a mapping, got {type(tensors).__name__}.")

    config: dict[str, Any] = gguf_config(key, tensors)
    dim = config.get("hidden_size")
    heads = config.get("num_attention_heads")
    key_len = config.get("head_dim")
    eff_head_dim: int | None = None
    if _is_positive_int(key_len):
        eff_head_dim = key_len
    elif _is_positive_int(dim) and _is_positive_int(heads) and dim % heads == 0:
        eff_head_dim = dim // heads

    rope_dims = key("rope.dimension_count")
    if rope_dims is not None and eff_head_dim is not None:
        if not _is_positive_int(rope_dims) or rope_dims > eff_head_dim:
            refuse(f"its GGUF rope.dimension_count ({rope_dims!r}) is not in (0, {eff_head_dim}]")
        factor = rope_dims / eff_head_dim
        config["partial_rotary_factor"] = factor
        config["rotary_pct"] = factor

    window = key("attention.sliding_window")
    if _is_positive_int(window):
        config["sliding_window"] = window

    orig_ctx = key("rope.scaling.original_context_length")
    if _is_positive_int(orig_ctx):
        config["original_max_position_embeddings"] = orig_ctx

    return config


def phi3_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """T3057: What a Phi-3/Phi-4 GGUF (native phi3 or llama-exported Phi-4) and config.json must agree on
    besides shared dimensions/layers/heads: the number of rotated dimensions per head."""
    own_cfg = _require_mapping(own)
    ref_cfg = _require_mapping(config)
    try:
        own_rot = rotary_dim(own_cfg)
        ref_rot = rotary_dim(ref_cfg)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []
    return [("number of rotated values of a head", own_rot, ref_rot)]


def validate_phi3_layer_tensors(
    tensors: Mapping[str, Any],
    layer: int,
    *,
    dim: int,
    q_dim: int,
    kv_dim: int,
    hidden_dim: int,
) -> None:
    """Validate presence, shapes, numeric dtypes, and finiteness of fused and unfused Phi-3 layer tensors."""
    if not isinstance(cast(object, tensors), Mapping):
        raise TypeError(f"Phi-3 tensors must be a mapping, got {type(tensors).__name__}.")
    if not _is_non_negative_int(layer):
        raise ValueError(f"Phi-3 layer index must be a non-negative integer, got {layer!r}.")
    for label, val in (("dim", dim), ("q_dim", q_dim), ("kv_dim", kv_dim), ("hidden_dim", hidden_dim)):
        if not _is_positive_int(val):
            raise ValueError(f"Phi-3 {label} must be a positive integer, got {val!r}.")

    prefix = f"model.layers.{layer}."
    expected: dict[str, tuple[int, ...]] = {
        prefix + "input_layernorm.weight": (dim,),
        prefix + "self_attn.qkv_proj.weight": (q_dim + 2 * kv_dim, dim),
        prefix + "self_attn.o_proj.weight": (dim, q_dim),
        prefix + "post_attention_layernorm.weight": (dim,),
        prefix + "mlp.gate_up_proj.weight": (2 * hidden_dim, dim),
        prefix + "mlp.down_proj.weight": (dim, hidden_dim),
    }
    for name, want_shape in expected.items():
        if name not in tensors:
            raise ValueError(f"Missing Phi-3 layer tensor: {name}.")
        arr = np.asarray(tensors[name])
        if arr.dtype == np.bool_ or not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            raise ValueError(f"Phi-3 tensor {name} must be numeric, got dtype {arr.dtype}.")
        if arr.shape != want_shape:
            raise ValueError(f"Phi-3 tensor {name} has shape {arr.shape}, expected {want_shape}.")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Phi-3 tensor {name} contains non-finite values.")


# T3057: llama.cpp's phi3 stores qkv_proj as attn_qkv (in HF non-interleaved NEOX RoPE order, not turned) and
# gate_up_proj as ffn_up (or unfused ffn_gate + ffn_up, handled in gguf_mapping.py).
PHI3_GGUF_LAYER: Final[dict[str, str]] = {
    "attn_norm": "input_layernorm",
    "attn_qkv": "self_attn.qkv_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_norm": "post_attention_layernorm",
    "ffn_up": "mlp.gate_up_proj",
    "ffn_down": "mlp.down_proj",
}

PHI3: Final[Family] = Family(
    "Phi-3",
    "phi3",
    phi3_sources,
    phi3_check,
    before=phi3_config,
    after=phi3_windowed,
    prefix=phi3_prefix,
    scaled=True,
    scalings=("longrope",),
    gguf="phi3",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", PHI3_GGUF_LAYER),
    gguf_config=phi3_gguf_config,
    gguf_marks=nothing,
    agrees=phi3_agrees,
)
