"""Meta Muse Glimmer 1.5 (`muse_glimmer_text` / `muse_glimmer`, GGUF `muse-glimmer`) family definition (T3166).

Meta's Muse Glimmer 1.5 (e.g. Muse-Glimmer-1.5-30B):
- Gemma 3-style sandwich centered RMSNorms (`1 + weight` on `input_layernorm`, `post_attention_layernorm`,
  `pre_feedforward_layernorm`, `post_feedforward_layernorm`; plain RMSNorm on final `norm.weight`)
- Weightless row-wise RMSNorm on token embeddings (`MuseGlimmerTextNormedEmbedding`), folded at conversion
  time via the piecewise `("row_rmsnorm", rms_norm_eps)` transform
- Weightless QK-Norm with `qk_scale_factor` on queries (synthesized as constant `q_norm` / `k_norm` rows for
  safetensors; read directly from `attn_q_norm` / `attn_k_norm` in GGUF)
- Per-element sigmoid attention output gate (`self_attn.gate_proj` -> `wg`) before `o_proj`
- Hybrid 3:1 sliding-window attention (RoPE, `sliding_window=2048`, `rope_theta=500000`) and full-attention
  NoPE layers (`layer_rope_theta[i] == 0` -> `unturned`)
- Dense SwiGLU FFN (`hidden_activation="silu"`)
- Output logit scaling (`output_multiplier`, folded into `rms_final_weight` for Python/WASM/WebGPU parity)
  followed by `final_logit_softcapping` (`softcap=20.0`).
"""
from __future__ import annotations

from collections.abc import Callable, Container, Mapping
from typing import Any, Final, TypeGuard, cast

from convert.families.family import Family, f32, finite, positive, refuse
from convert.families.llama import gguf_config, gguf_turned
from convert.families.local import (
    FULL,
    SLIDING,
    by_kind,
    local_agrees,
    local_check,
    local_options,
    without_rope,
)

THETA: Final[float] = 500000.0
PATTERN: Final[int] = 4
DEFAULT_WINDOW: Final[int] = 2048
DEFAULT_HEAD_DIM: Final[int] = 128
DEFAULT_RMS_NORM_EPS: Final[float] = 1e-5
DEFAULT_QK_SCALE: Final[float] = 3.87
DEFAULT_OUTPUT_MULTIPLIER: Final[float] = 1.0
MAX_LAYERS: Final[int] = 4096

# llama.cpp's MuseGlimmer converter folds `+1` into the 4 per-layer centered RMSNorms
# (output_norm.weight is plain MuseGlimmerRMSNorm without +1).
MUSE_GLIMMER_CENTERED_NORMS: Final[tuple[str, ...]] = (
    "attn_norm.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "post_ffw_norm.weight",
)


def _require_mapping(value: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], value)


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_positive_float(value: Any, label: str) -> float:
    if not positive(value):
        refuse(f"its {label} is {value!r}, not a positive finite number")
    return float(value)


def muse_glimmer_language_model(config: Mapping[str, Any]) -> dict[str, Any]:
    """Unwrap `MuseGlimmerForConditionalGeneration` (`model_type="muse_glimmer"`) to its `text_config`."""
    cfg = _require_mapping(config)
    text = cfg.get("text_config")
    if not isinstance(text, Mapping):
        return dict(cfg)
    inherited = {
        key: cfg[key]
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "tie_word_embeddings")
        if key in cfg and key not in text
    }
    return {**text, **inherited, "model_type": "muse_glimmer_text"}


def muse_glimmer_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize Muse Glimmer 1.5 text config keys. Idempotent."""
    cfg = _require_mapping(config)
    layers = cfg.get("num_hidden_layers")
    kinds = cfg.get("layer_types")
    if kinds is None and _is_strict_int(layers) and 0 <= layers <= MAX_LAYERS:
        pattern = cfg.get("sliding_window_pattern", PATTERN)
        if _is_strict_int(pattern) and pattern > 0:
            kinds = [SLIDING if (layer + 1) % pattern else FULL for layer in range(layers)]

    # Extract rope_theta from either flat `rope_parameters={"rope_theta": ...}`,
    # nested per-kind `rope_parameters`, `layer_rope_theta`, or `rope_theta`.
    raw_rp = cfg.get("rope_parameters")
    flat_theta: Any = cast(Mapping[str, Any], raw_rp).get("rope_theta") if isinstance(raw_rp, Mapping) else None
    of = by_kind(cfg)
    sliding_theta = of(SLIDING).get("rope_theta")
    full_theta = of(FULL).get("rope_theta")
    layer_thetas = cfg.get("layer_rope_theta")
    first_pos_theta: float | None = None
    if isinstance(layer_thetas, list):
        for val in cast(list[Any], layer_thetas):
            if positive(val):
                first_pos_theta = float(val)
                break

    rope_theta = (
        flat_theta
        if positive(flat_theta)
        else sliding_theta
        if positive(sliding_theta)
        else full_theta
        if positive(full_theta)
        else cfg.get("rope_theta")
        if positive(cfg.get("rope_theta"))
        else first_pos_theta
        if first_pos_theta is not None
        else THETA
    )
    local_theta = (
        cfg.get("rope_local_base_freq")
        if positive(cfg.get("rope_local_base_freq"))
        else rope_theta
    )

    raw_head_dim = cfg.get("head_dim")
    if raw_head_dim is None:
        hidden = cfg.get("hidden_size")
        heads = cfg.get("num_attention_heads")
        if _is_strict_int(hidden) and _is_strict_int(heads) and heads > 0 and hidden % heads == 0:
            head_dim: Any = hidden // heads
        else:
            head_dim = DEFAULT_HEAD_DIM
    else:
        head_dim = raw_head_dim

    return {
        **without_rope(cfg),
        "layer_types": kinds,
        "sliding_window": cfg.get("sliding_window", DEFAULT_WINDOW),
        "rope_theta": rope_theta,
        "rope_local_base_freq": local_theta,
        # Because token embeddings apply row-wise RMSNorm while lm_head uses un-normed weights,
        # the runtime checkpoint always keeps token_embedding_table and wcls separate.
        "tie_word_embeddings": False,
        "rms_norm_eps": cfg.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS),
        "head_dim": head_dim,
        "hidden_activation": cfg.get("hidden_activation", cfg.get("hidden_act", "silu")),
        "qk_scale_factor": cfg.get("qk_scale_factor", DEFAULT_QK_SCALE),
        "output_multiplier": cfg.get("output_multiplier", DEFAULT_OUTPUT_MULTIPLIER),
    }


def muse_glimmer_unturned(config: Mapping[str, Any]) -> list[int]:
    """Return 0-based indices of NoPE layers (where `layer_rope_theta[i] == 0`, or `full_attention` layers)."""
    cfg = _require_mapping(config)
    layer_thetas = cfg.get("layer_rope_theta")
    if isinstance(layer_thetas, (list, tuple)):
        return [
            idx
            for idx, theta in enumerate(cast(list[Any] | tuple[Any, ...], layer_thetas))
            if not positive(theta)
        ]
    kinds = cfg.get("layer_types")
    if isinstance(kinds, (list, tuple)):
        return [
            idx
            for idx, kind in enumerate(cast(list[Any] | tuple[Any, ...], kinds))
            if kind == FULL
        ]
    return []


def muse_glimmer_check(config: Mapping[str, Any]) -> None:
    """Validate Muse Glimmer 1.5 configuration."""
    cfg = _require_mapping(config)
    act = cfg.get("hidden_activation", "silu")
    if act != "silu":
        refuse(f"its activation is {act}, not silu")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        refuse("its layers have biases")
    qk_scale = cfg.get("qk_scale_factor", DEFAULT_QK_SCALE)
    if not positive(qk_scale):
        refuse("its config.json has no usable qk_scale_factor")
    out_mult = cfg.get("output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)
    if not positive(out_mult):
        refuse("its config.json has no usable output_multiplier")
    softcap = cfg.get("final_logit_softcapping")
    if softcap is not None and not positive(softcap):
        refuse("its config.json has no usable final_logit_softcapping")
    local_check(cfg)


def muse_glimmer_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Engine options for Muse Glimmer 1.5: `local` SWA layers, `unturned` NoPE layers, and `softcap`."""
    cfg = _require_mapping(config)
    opts: dict[str, Any] = dict(local_options(cfg))
    unturned = muse_glimmer_unturned(cfg)
    if unturned:
        opts["unturned"] = unturned
    softcap = cfg.get("final_logit_softcapping")
    if softcap is not None:
        if not positive(softcap):
            refuse("its config.json has no usable final_logit_softcapping")
        opts["softcap"] = float(softcap)
    return opts


def muse_glimmer_prefix(source: Container[str]) -> str:
    """Detect tensor name prefix for standalone text vs VLM checkpoints."""
    if not isinstance(cast(object, source), Container):
        raise TypeError(f"source must be a container of tensor names, got {type(source).__name__}")
    return next(
        (
            prefix
            for prefix in ("model.language_model.", "language_model.model.")
            if prefix + "embed_tokens.weight" in source
        ),
        "model.",
    )


def muse_glimmer_sources(d: Any, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """Map Muse Glimmer 1.5 checkpoint rows to HF/GGUF tensor names and transforms."""
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"prefix must be str, got {type(prefix).__name__}")
    if not _is_strict_int(d.n_heads) or d.n_heads <= 0:
        raise ValueError(f"d.n_heads must be a positive int, got {d.n_heads!r}")
    if not _is_strict_int(d.n_kv_heads) or d.n_kv_heads <= 0:
        raise ValueError(f"d.n_kv_heads must be a positive int, got {d.n_kv_heads!r}")

    one: tuple[str] = ("one",)

    def of(name: str, transform: Any = None) -> tuple[str, Any]:
        return (prefix + "layers.{}." + name + ".weight", transform)

    return {
        "token_embedding_table": (prefix + "embed_tokens.weight", ("row_rmsnorm", DEFAULT_RMS_NORM_EPS)),
        "rms_att_weight": of("input_layernorm", one),
        "wq": of("self_attn.q_proj", ("permute", d.n_heads)),
        "wg": of("self_attn.gate_proj"),
        "wk": of("self_attn.k_proj", ("permute", d.n_kv_heads)),
        "wv": of("self_attn.v_proj"),
        "wo": of("self_attn.o_proj"),
        "q_norm": of("self_attn.q_norm", ("permute", 1)),
        "k_norm": of("self_attn.k_norm", ("permute", 1)),
        "rms_att_post_weight": of("post_attention_layernorm", one),
        "rms_ffn_weight": of("pre_feedforward_layernorm", one),
        "w1": of("mlp.gate_proj"),
        "w2": of("mlp.down_proj"),
        "w3": of("mlp.up_proj"),
        "rms_ffn_post_weight": of("post_feedforward_layernorm", one),
        "rms_final_weight": (prefix + "norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def muse_glimmer_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """Read `muse-glimmer.*` GGUF metadata (llama.cpp `src/models/muse-glimmer.cpp`) into converter config."""
    if not callable(key):
        raise TypeError(f"key must be callable, got {type(key).__name__}")
    raw_layers = key("block_count")
    if raw_layers is None:
        layers = 0
    elif _is_strict_int(raw_layers) and 0 <= raw_layers <= MAX_LAYERS:
        layers = raw_layers
    else:
        refuse(f"its GGUF block_count is {raw_layers!r}, not a valid layer count")

    window = key("attention.sliding_window", DEFAULT_WINDOW)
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
    rope_local_base_freq = _parse_positive_float(
        key("rope.freq_base_swa", rope_theta), "GGUF rope.freq_base_swa"
    )
    logit_scale = key("logit_scale")
    output_multiplier = (
        _parse_positive_float(logit_scale, "GGUF logit_scale")
        if logit_scale is not None
        else DEFAULT_OUTPUT_MULTIPLIER
    )
    softcap = key("final_logit_softcapping")

    config = gguf_config(key, tensors)
    config.update(
        layer_types=kinds,
        layer_rope_theta=[rope_local_base_freq if kind == SLIDING else 0 for kind in kinds],
        sliding_window=window,
        rope_theta=rope_theta,
        rope_local_base_freq=rope_local_base_freq,
        output_multiplier=output_multiplier,
        final_logit_softcapping=softcap,
        hidden_activation="silu",
        tie_word_embeddings=False,
    )
    config.pop("hidden_act", None)
    return config


def muse_glimmer_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """GGUF tensor marks for `muse-glimmer`:
    - `attn_q` / `attn_k` use llama.cpp normal RoPE (`LLAMA_ROPE_TYPE_NORM`), so mark as `turned`.
    - The 4 centered layer norms already have `+1` folded in by llama.cpp (`done: "one"`).
    - `output_norm.weight` is plain RMSNorm (no `+1`).
    """
    cfg = _require_mapping(config)
    marks: dict[str, dict[str, Any]] = dict(gguf_turned(cfg))
    for name in MUSE_GLIMMER_CENTERED_NORMS:
        marks[name] = {"done": "one"}
    return marks


def muse_glimmer_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    """Check agreement between GGUF metadata and HF config.json on SWA, NoPE, softcap, and logit scale."""
    own_cfg = _require_mapping(own, "own")
    hf_cfg = _require_mapping(config, "config")
    own_mult = own_cfg.get("output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)
    hf_mult = hf_cfg.get("output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)
    own_cap = own_cfg.get("final_logit_softcapping")
    hf_cap = hf_cfg.get("final_logit_softcapping")
    return [
        local_agrees(own_cfg, hf_cfg),
        ("NoPE layers", muse_glimmer_unturned(own_cfg), muse_glimmer_unturned(hf_cfg)),
        ("cap of the logits", f32(own_cap) if finite(own_cap) else None, f32(hf_cap) if finite(hf_cap) else None),
        ("output multiplier", f32(own_mult) if finite(own_mult) else None, f32(hf_mult) if finite(hf_mult) else None),
    ]


def _whole_muse_glimmer_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return muse_glimmer_before(muse_glimmer_language_model(config))


MUSE_GLIMMER: Final[Family] = Family(
    "Muse Glimmer",
    "muse_glimmer",
    muse_glimmer_sources,
    muse_glimmer_check,
    before=muse_glimmer_before,
    options=muse_glimmer_options,
    prefix=muse_glimmer_prefix,
    free_heads=True,
    scaled=False,
    gguf="muse-glimmer",
    gguf_config=muse_glimmer_gguf_config,
    gguf_marks=muse_glimmer_gguf_marks,
    agrees=muse_glimmer_agrees,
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
            "attn_gate": "self_attn.gate_proj",
            "attn_q_norm": "self_attn.q_norm",
            "attn_k_norm": "self_attn.k_norm",
            "ffn_gate": "mlp.gate_proj",
            "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj",
        },
    ),
)

MUSE_GLIMMER_WHOLE: Final[Family] = MUSE_GLIMMER._replace(
    renamed=True,
    before=_whole_muse_glimmer_before,
    gguf=None,
)
