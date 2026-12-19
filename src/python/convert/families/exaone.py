"""EXAONE 3.0/3.5 (`exaone`) and EXAONE 4.0 (`exaone4`) family definitions (T3065).

LG AI Research's EXAONE families:
- `exaone` (EXAONE 3.0 / 3.5): GPT-2-style `transformer.h.*` safetensors naming with RMSNorm,
  SwiGLU FFN (`c_fc_0` gate, `c_fc_1` up, `c_proj` down), GQA, and RoPE (including Llama 3 scaling).
  Executes on the standard `llama` engine layout (`gguf="exaone"`).
- `exaone4` (EXAONE 4.0): Llama-style `model.layers.*` naming with pure Post-Norm RMSNorm
  (`post_attention_layernorm` and `post_feedforward_layernorm` only, no pre-norms), QK-Norm on
  query/key heads, SwiGLU FFN, and optional hybrid sliding-window (RoPE) / global (NoPE) layers
  (`arch="exaone4"`, `gguf="exaone4"`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final, TypeGuard, cast

from convert.families.family import Family, nothing, positive, refuse
from convert.families.llama import check as llama_check
from convert.families.llama import gguf_config
from convert.families.local import FULL, SLIDING, local, local_agrees, local_check, local_options

THETA: Final[float] = 1000000.0
DEFAULT_RMS_NORM_EPS: Final[float] = 1e-5
DEFAULT_PATTERN: Final[int] = 4
MAX_LAYERS: Final[int] = 4096


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


# ---- EXAONE 3.0 / 3.5 (`exaone`) ----


def exaone_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize EXAONE 3.0/3.5 config keys (`num_layers`, `layer_norm_epsilon`, `activation_function`)
    to standard converter names. Idempotent."""
    cfg = _require_mapping(config)
    out = dict(cfg)
    if "num_hidden_layers" not in out and "num_layers" in out:
        out["num_hidden_layers"] = out["num_layers"]
    if "rms_norm_eps" not in out:
        out["rms_norm_eps"] = out.get("layer_norm_epsilon", DEFAULT_RMS_NORM_EPS)
    if "hidden_act" not in out:
        out["hidden_act"] = out.get("activation_function", "silu")
    if "tie_word_embeddings" not in out:
        out["tie_word_embeddings"] = False
    return out


def exaone_sources(d: Any, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """EXAONE 3.0/3.5 GPT-2-style `transformer.h.*` safetensors mapping onto the `llama` layout."""
    layer = "transformer.h.{}."
    return {
        "token_embedding_table": ("transformer.wte.weight", None),
        "rms_att_weight": (layer + "ln_1.weight", None),
        "wq": (layer + "attn.attention.q_proj.weight", ("permute", d.n_heads)),
        "wk": (layer + "attn.attention.k_proj.weight", ("permute", d.n_kv_heads)),
        "wv": (layer + "attn.attention.v_proj.weight", None),
        "wo": (layer + "attn.attention.out_proj.weight", None),
        "rms_ffn_weight": (layer + "ln_2.weight", None),
        "w1": (layer + "mlp.c_fc_0.weight", None),
        "w2": (layer + "mlp.c_proj.weight", None),
        "w3": (layer + "mlp.c_fc_1.weight", None),
        "rms_final_weight": ("transformer.ln_f.weight", None),
        "wcls": ("lm_head.weight", None),
    }


EXAONE_GGUF_NAMES: dict[str, str] = {
    "token_embd.weight": "transformer.wte.weight",
    "output_norm.weight": "transformer.ln_f.weight",
    "output.weight": "lm_head.weight",
}
EXAONE_GGUF_LAYER: dict[str, str] = {
    "attn_norm": "ln_1",
    "ffn_norm": "ln_2",
    "attn_q": "attn.attention.q_proj",
    "attn_k": "attn.attention.k_proj",
    "attn_v": "attn.attention.v_proj",
    "attn_output": "attn.attention.out_proj",
    "ffn_gate": "mlp.c_fc_0",
    "ffn_up": "mlp.c_fc_1",
    "ffn_down": "mlp.c_proj",
}

EXAONE: Family = Family(
    "EXAONE",
    "exaone",
    exaone_sources,
    llama_check,
    before=exaone_before,
    free_heads=True,
    scaled=True,
    gguf="exaone",
    gguf_names=(EXAONE_GGUF_NAMES, "transformer.h.{}.", EXAONE_GGUF_LAYER),
    gguf_config=gguf_config,
    gguf_marks=nothing,
)


# ---- EXAONE 4.0 (`exaone4`) ----


def _layer_types_from_pattern(n_layers: int, pattern: Any) -> list[str]:
    """Resolve EXAONE 4.0 `sliding_window_pattern` (int, 'LLLG'-style str, or None/0) to `layer_types`."""
    if pattern is None or pattern == 0:
        return [FULL] * n_layers
    if _is_strict_int(pattern) and pattern > 0:
        return [SLIDING if (i + 1) % pattern != 0 else FULL for i in range(n_layers)]
    if isinstance(pattern, str) and pattern:
        upper = pattern.upper()
        if any(ch not in ("L", "G") for ch in upper):
            refuse(f"its sliding_window_pattern {pattern!r} contains characters other than 'L' and 'G'")
        kinds = [SLIDING if upper[i % len(upper)] == "L" else FULL for i in range(n_layers)]
        if kinds:
            kinds[-1] = FULL
        return kinds
    refuse(f"its config.json has no usable sliding_window_pattern ({pattern!r})")


def exaone4_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize EXAONE 4.0 config (`sliding_window`, `sliding_window_pattern`, `layer_types`). Idempotent."""
    cfg = _require_mapping(config)
    layers = cfg.get("num_hidden_layers")
    window = cfg.get("sliding_window")
    kinds = cfg.get("layer_types")
    if kinds is None and _is_strict_int(layers):
        if layers > MAX_LAYERS:
            refuse(f"its config.json has too many layers ({layers})")
        if layers >= 0:
            if window is None:
                kinds = [FULL] * layers
            else:
                pattern = cfg.get("sliding_window_pattern", DEFAULT_PATTERN)
                kinds = _layer_types_from_pattern(layers, pattern)
    return {
        **cfg,
        "layer_types": kinds,
        "sliding_window": window,
        "tie_word_embeddings": cfg.get("tie_word_embeddings", False),
        "rms_norm_eps": cfg.get("rms_norm_eps", DEFAULT_RMS_NORM_EPS),
        "hidden_act": cfg.get("hidden_act", "silu"),
    }


def exaone4_after(config: Mapping[str, Any]) -> dict[str, Any]:
    """EXAONE 4.0 sliding-window layers share `rope_theta` (`rope_local_base_freq`)."""
    cfg = _require_mapping(config)
    theta = cfg.get("rope_theta", THETA)
    return {**cfg, "rope_theta": theta, "rope_local_base_freq": theta}


def exaone4_unturned(config: Mapping[str, Any]) -> list[int]:
    """Global NoPE layers for hybrid EXAONE 4.0 models: when `sliding_window` is active,
    full-attention layers skip RoPE (`modeling_exaone4.py`: `if sliding_window is None or is_sliding`)."""
    cfg = _require_mapping(config)
    if cfg.get("sliding_window") is None:
        return []
    kinds = cfg.get("layer_types")
    if not isinstance(kinds, (list, tuple)):
        return []
    return [layer for layer, kind in enumerate(cast(list[Any] | tuple[Any, ...], kinds)) if kind == FULL]


def exaone4_check(config: Mapping[str, Any]) -> None:
    """Validate EXAONE 4.0 configuration: SiLU activation, no biases, valid layer_types & RoPE."""
    cfg = _require_mapping(config)
    if cfg.get("hidden_act", "silu") != "silu":
        refuse(f"its activation is {cfg['hidden_act']}, not silu")
    if cfg.get("mlp_bias") or cfg.get("attention_bias"):
        refuse("its layers have biases")
    rms_eps = cfg.get("rms_norm_eps")
    if rms_eps is not None and not positive(rms_eps):
        refuse("its config.json has no usable rms_norm_eps")
    window = cfg.get("sliding_window")
    if window is not None and (not _is_strict_int(window) or window <= 0):
        refuse("its config.json has no usable sliding_window")
    local_check(cfg)


def exaone4_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Engine options for EXAONE 4.0: `local` for sliding-window layers and `unturned` for global NoPE layers."""
    cfg = _require_mapping(config)
    opts: dict[str, Any] = dict(local_options(cfg))
    unturned = exaone4_unturned(cfg)
    if unturned:
        opts["unturned"] = unturned
    return opts


def exaone4_sources(d: Any, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """EXAONE 4.0 Llama-style safetensors mapping onto the pure Post-Norm `exaone4` layout."""
    layer = "model.layers.{}."
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", ("permute", d.n_heads)),
        "wk": (layer + "self_attn.k_proj.weight", ("permute", d.n_kv_heads)),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "q_norm": (layer + "self_attn.q_norm.weight", ("permute", 1)),
        "k_norm": (layer + "self_attn.k_norm.weight", ("permute", 1)),
        "rms_att_post_weight": (layer + "post_attention_layernorm.weight", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "rms_ffn_post_weight": (layer + "post_feedforward_layernorm.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def exaone4_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """Read EXAONE 4.0 GGUF metadata (`exaone4.*`) into converter config form."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config = gguf_config(key, tensors)
    raw_layers = key("block_count")
    layers = 0 if raw_layers is None else raw_layers
    if not _is_strict_int(layers) or layers < 0 or layers > MAX_LAYERS:
        refuse(f"its GGUF metadata has no usable block_count ({raw_layers!r})")
    window = key("attention.sliding_window")
    if window is not None and (not _is_strict_int(window) or window <= 0):
        window = None
    if window is None:
        layer_types = [FULL] * layers
    else:
        pattern = key("attention.sliding_window_pattern")
        if isinstance(pattern, (list, tuple)):
            layer_types = [SLIDING if bool(flag) else FULL for flag in cast(list[Any] | tuple[Any, ...], pattern)]
        else:
            layer_types = _layer_types_from_pattern(layers, DEFAULT_PATTERN if pattern is None else pattern)
    theta = config.get("rope_theta", THETA)
    config.update(
        layer_types=layer_types,
        sliding_window=window,
        rope_local_base_freq=theta,
    )
    return config


def exaone4_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify GGUF and config.json agree on sliding-window layers and global NoPE layers."""
    own_cfg = _require_mapping(own, "GGUF config")
    ref_cfg = _require_mapping(config)
    return [
        local_agrees(own_cfg, ref_cfg),
        ("layers without RoPE", exaone4_unturned(own_cfg), exaone4_unturned(ref_cfg)),
    ]


EXAONE4_GGUF_NAMES: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
EXAONE4_GGUF_LAYER: dict[str, str] = {
    "post_attention_norm": "post_attention_layernorm",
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
}

EXAONE4: Family = Family(
    "EXAONE 4",
    "exaone4",
    exaone4_sources,
    exaone4_check,
    before=exaone4_before,
    after=exaone4_after,
    options=exaone4_options,
    free_heads=True,
    scaled=True,
    gguf="exaone4",
    gguf_names=(EXAONE4_GGUF_NAMES, "model.layers.{}.", EXAONE4_GGUF_LAYER),
    gguf_config=exaone4_gguf_config,
    gguf_marks=nothing,
    agrees=exaone4_agrees,
)

__all__ = [
    "EXAONE",
    "EXAONE4",
    "EXAONE_GGUF_LAYER",
    "EXAONE_GGUF_NAMES",
    "EXAONE4_GGUF_LAYER",
    "EXAONE4_GGUF_NAMES",
    "exaone_before",
    "exaone_sources",
    "exaone4_after",
    "exaone4_agrees",
    "exaone4_before",
    "exaone4_check",
    "exaone4_gguf_config",
    "exaone4_options",
    "exaone4_sources",
    "exaone4_unturned",
    "local",
]
