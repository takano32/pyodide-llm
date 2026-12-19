"""T3063: Cohere / Command-R / Command-R+ (`cohere`) and Command-R7B / Command-A (`cohere2`) converter families.

Architectural highlights:
- `cohere` (Command-R / Command-R+, GGUF `general.architecture = "command-r"`):
  - Parallel Attention + SwiGLU MLP sharing a single bias-free LayerNorm (`input_layernorm.weight`, no `post_attention_layernorm`)
  - Optional per-head QK LayerNorm (`self_attn.q_norm.weight`, `self_attn.k_norm.weight`, bias-free)
  - Interleaved (adjacent-pair) RoPE natively in both Hugging Face safetensors and llama.cpp GGUF
  - Output `logit_scale` multiplier applied to final logits
- `cohere2` (Command-R7B / Command-A, GGUF `general.architecture = "cohere2"`):
  - All `cohere` features plus hybrid sliding-window local attention (with RoPE) and global full-attention NoPE layers
    (`sliding_window_pattern`, default every 4th layer is global NoPE)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeGuard, cast

from convert.families.family import Family, f32, nothing, positive, refuse
from convert.families.gpt2 import layer_norm_agrees
from convert.families.llama import gguf_config, has_bias, has_qk_norm
from convert.families.local import FULL, SLIDING, local_agrees, local_check, local_options

DEFAULT_ROPE_THETA: float = 10000.0
DEFAULT_LAYER_NORM_EPS: float = 1e-5
DEFAULT_LOGIT_SCALE: float = 1.0
DEFAULT_SLIDING_WINDOW: int = 4096
DEFAULT_SLIDING_WINDOW_PATTERN: int = 4
MAX_LAYERS: int = 4096

COHERE_GGUF_NAMES: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

COHERE_GGUF_LAYER: dict[str, str] = {
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def cohere_sources(
    d: Any,
    prefix: str,
    rotary: int | None,
) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    """Tensor source mapping for Cohere / Cohere2.

    Cohere and Cohere2 use interleaved (adjacent-pair) RoPE natively in both Hugging Face safetensors
    and llama.cpp GGUF, so `wq`, `wk`, `q_norm`, and `k_norm` require no head permutation.
    """
    layer = "model.layers.{}."
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": (layer + "input_layernorm.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", None),
        "wk": (layer + "self_attn.k_proj.weight", None),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
        "bq": (layer + "self_attn.q_proj.bias", None),
        "bk": (layer + "self_attn.k_proj.bias", None),
        "bv": (layer + "self_attn.v_proj.bias", None),
        "q_norm": (layer + "self_attn.q_norm.weight", None),
        "k_norm": (layer + "self_attn.k_norm.weight", None),
    }


def cohere_found(source: Any) -> dict[str, bool]:
    """Detect optional Q/K/V biases and per-head QK LayerNorm tensors in the checkpoint."""
    return {"bias": has_bias(source), "qk_norm": has_qk_norm(source)}


def cohere_after(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `cohere` config.json fields after shared RoPE normalization. Idempotent."""
    cfg = _require_mapping(config)
    raw_eps = cfg.get("layer_norm_eps")
    if raw_eps is None:
        raw_eps = cfg.get("rms_norm_eps", DEFAULT_LAYER_NORM_EPS)
    raw_scale = cfg.get("logit_scale")
    logit_scale: Any = DEFAULT_LOGIT_SCALE if raw_scale is None else raw_scale
    raw_parallel = cfg.get("use_parallel_residual")
    parallel = True if raw_parallel is None else bool(raw_parallel)
    raw_tie = cfg.get("tie_word_embeddings")
    tie = True if raw_tie is None else bool(raw_tie)
    raw_theta = cfg.get("rope_theta")
    theta: Any = DEFAULT_ROPE_THETA if raw_theta is None else raw_theta
    return {
        **cfg,
        "layer_norm_eps": raw_eps,
        "rms_norm_eps": raw_eps,
        "logit_scale": logit_scale,
        "use_parallel_residual": parallel,
        "tie_word_embeddings": tie,
        "rope_theta": theta,
    }


def cohere_check(config: Mapping[str, Any]) -> None:
    """Validate `cohere` config.json constraints."""
    cfg = _require_mapping(config)
    act = cfg.get("hidden_act", "silu")
    if act != "silu":
        refuse(f"its activation is {act}, not silu")
    if cfg.get("mlp_bias"):
        refuse("its MLP layers have biases")
    if not positive(cfg.get("logit_scale", DEFAULT_LOGIT_SCALE)):
        refuse("its config.json has no usable logit_scale")
    if not positive(cfg.get("layer_norm_eps", DEFAULT_LAYER_NORM_EPS)):
        refuse("its config.json has no usable layer_norm_eps")


def cohere_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Engine options for `cohere`: parallel residual, optional logit_scale, and non-default LayerNorm eps."""
    cfg = _require_mapping(config)
    opts: dict[str, Any] = {
        "parallel_residual": bool(cfg.get("use_parallel_residual", True)),
    }
    raw_scale = cfg.get("logit_scale", DEFAULT_LOGIT_SCALE)
    if positive(raw_scale) and float(raw_scale) != 1.0:
        opts["logit_scale"] = float(raw_scale)
    raw_eps = cfg.get("layer_norm_eps", cfg.get("rms_norm_eps", DEFAULT_LAYER_NORM_EPS))
    if positive(raw_eps):
        eps = float(f"{float(raw_eps):.6g}")
        if eps != DEFAULT_LAYER_NORM_EPS:
            opts["rms_norm_eps"] = eps
    return opts


def cohere_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """Read `command-r` GGUF metadata into normalized `cohere` config keys."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config = gguf_config(key, tensors)
    raw_eps = key("attention.layer_norm_epsilon", key("attention.layer_norm_rms_epsilon", DEFAULT_LAYER_NORM_EPS))
    eps = DEFAULT_LAYER_NORM_EPS if raw_eps is None else float(raw_eps)
    raw_scale = key("logit_scale")
    logit_scale = DEFAULT_LOGIT_SCALE if raw_scale is None or float(raw_scale) == 0.0 else float(raw_scale)
    raw_parallel = key("use_parallel_residual", True)
    parallel = True if raw_parallel is None else bool(raw_parallel)
    config.update(
        {
            "layer_norm_eps": eps,
            "rms_norm_eps": eps,
            "logit_scale": logit_scale,
            "use_parallel_residual": parallel,
            "use_qk_norm": "blk.0.attn_q_norm.weight" in tensors,
            "hidden_act": "silu",
        }
    )
    return config


def cohere_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify GGUF metadata agrees with config.json on LayerNorm eps, logit_scale, and parallel residual."""
    own_cfg = _require_mapping(own, "Cohere GGUF config")
    ref_cfg = _require_mapping(config, "Cohere config")
    return [
        *layer_norm_agrees(own_cfg, ref_cfg),
        (
            "logit scale",
            f32(own_cfg.get("logit_scale", DEFAULT_LOGIT_SCALE)),
            f32(ref_cfg.get("logit_scale", DEFAULT_LOGIT_SCALE)),
        ),
        (
            "parallel residual",
            bool(own_cfg.get("use_parallel_residual", True)),
            bool(ref_cfg.get("use_parallel_residual", True)),
        ),
    ]


# ---- Cohere2 (Command-R7B / Command-A): sliding-window local RoPE + global NoPE layers


def cohere2_unturned(config: Mapping[str, Any]) -> list[int]:
    """Return global (full-attention) layer indices in Cohere2 where RoPE is disabled (NoPE)."""
    cfg = _require_mapping(config)
    raw_types = cfg.get("layer_types")
    if not isinstance(raw_types, (list, tuple)):
        return []
    return [idx for idx, kind in enumerate(cast(list[Any] | tuple[Any, ...], raw_types)) if kind == FULL]


def cohere2_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `cohere2` config.json before shared RoPE normalization.

    Populates `layer_types` from `sliding_window_pattern` (default 4: every 4th layer is global NoPE
    `full_attention`, all others are `sliding_attention` with RoPE) and defaults `sliding_window`.
    Idempotent.
    """
    cfg = _require_mapping(config)
    out: dict[str, Any] = dict(cfg)
    raw_pattern = out.get("sliding_window_pattern")
    pattern = DEFAULT_SLIDING_WINDOW_PATTERN if raw_pattern is None else raw_pattern
    out["sliding_window_pattern"] = pattern
    layers = out.get("num_hidden_layers")
    if out.get("layer_types") is None and _is_non_bool_int(layers):
        if layers > MAX_LAYERS:
            refuse(f"its config.json has too many layers ({layers})")
        if layers >= 0 and _is_non_bool_int(pattern) and pattern > 0:
            out["layer_types"] = [
                FULL if (layer + 1) % pattern == 0 else SLIDING for layer in range(layers)
            ]
    if out.get("sliding_window") is None:
        out["sliding_window"] = DEFAULT_SLIDING_WINDOW
    return out


def cohere2_after(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `cohere2` config.json after shared RoPE normalization."""
    cfg = cohere_after(_require_mapping(config))
    raw_local = cfg.get("rope_local_base_freq")
    return {
        **cfg,
        "rope_local_base_freq": cfg.get("rope_theta", DEFAULT_ROPE_THETA) if raw_local is None else raw_local,
    }


def cohere2_check(config: Mapping[str, Any]) -> None:
    """Validate `cohere2` config.json constraints including sliding-window + global NoPE layout."""
    cfg = _require_mapping(config)
    cohere_check(cfg)
    pattern = cfg.get("sliding_window_pattern", DEFAULT_SLIDING_WINDOW_PATTERN)
    if not _is_non_bool_int(pattern) or pattern <= 0:
        refuse("its config.json has no usable sliding_window_pattern")
    local_check(cfg)


def cohere2_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Engine options for `cohere2`: Cohere options + sliding-window local layers + global NoPE unturned layers."""
    cfg = _require_mapping(config)
    opts = cohere_options(cfg)
    opts.update(local_options(cfg))
    unturned = cohere2_unturned(cfg)
    if unturned:
        opts["unturned"] = unturned
    return opts


def cohere2_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """Read `cohere2` GGUF metadata into normalized `cohere2` config keys."""
    config = cohere_gguf_config(key, tensors)
    raw_window = key("attention.sliding_window", key("sliding_window", DEFAULT_SLIDING_WINDOW))
    raw_pattern = key("attention.sliding_window_pattern", key("sliding_window_pattern", DEFAULT_SLIDING_WINDOW_PATTERN))
    pattern = DEFAULT_SLIDING_WINDOW_PATTERN if raw_pattern is None else raw_pattern
    config["sliding_window"] = DEFAULT_SLIDING_WINDOW if raw_window is None else raw_window
    config["sliding_window_pattern"] = pattern
    config["rope_local_base_freq"] = config["rope_theta"]
    raw_layers = config.get("num_hidden_layers")
    if _is_non_bool_int(raw_layers) and 0 <= raw_layers <= MAX_LAYERS and _is_non_bool_int(pattern) and pattern > 0:
        config["layer_types"] = [
            FULL if (layer + 1) % pattern == 0 else SLIDING for layer in range(raw_layers)
        ]
    return config


def cohere2_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify `cohere2` GGUF metadata agrees with config.json on Cohere settings, local layers, and global NoPE."""
    own_cfg = _require_mapping(own, "Cohere2 GGUF config")
    ref_cfg = _require_mapping(config, "Cohere2 config")
    return [
        *cohere_agrees(own_cfg, ref_cfg),
        local_agrees(own_cfg, ref_cfg),
        ("global NoPE layers", cohere2_unturned(own_cfg), cohere2_unturned(ref_cfg)),
    ]


COHERE = Family(
    "Cohere",
    "cohere",
    cohere_sources,
    cohere_check,
    after=cohere_after,
    found=cohere_found,
    options=cohere_options,
    free_heads=True,
    scaled=True,
    gguf="command-r",
    gguf_names=(COHERE_GGUF_NAMES, "model.layers.{}.", COHERE_GGUF_LAYER),
    gguf_config=cohere_gguf_config,
    gguf_marks=nothing,
    agrees=cohere_agrees,
)

COHERE2 = COHERE._replace(
    title="Cohere2",
    arch="cohere2",
    before=cohere2_before,
    after=cohere2_after,
    check=cohere2_check,
    options=cohere2_options,
    gguf="cohere2",
    gguf_config=cohere2_gguf_config,
    agrees=cohere2_agrees,
)
