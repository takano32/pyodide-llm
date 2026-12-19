"""T3007.4: OpenAI gpt-oss (`gpt_oss` / GGUF `gpt-oss`) converter family.

Architectural highlights (`openai/gpt-oss-20b` / `unsloth/gpt-oss-20b-GGUF`):
- Grouped-Query Attention with explicit `head_dim` (64 Q / 8 KV heads, `head_dim=64`, `hidden_size=2880`)
- Attention Q/K/V/O biases (`bq`, `bk`, `bv`, `bo`)
- Learned per-head attention sinks (`attn_sinks`, `[n_heads]` FP32 per attending layer)
- Alternating sliding-window attention (`sliding_attention` on even layers, `full_attention` on odd layers, window=128)
- YaRN RoPE (`theta=150000`, `factor=32.0`, `original_max_position_embeddings=4096`, `beta_fast=32.0`, `beta_slow=1.0`,
  `truncate=false`, NeoX / rotate_half order in GGUF)
- Sparse Top-K MoE (32 experts, top_k=4) with router bias (`moe_router_bias`), expert biases (`moe_b1`, `moe_b2`,
  `moe_b3`), clipped SwiGLU (`swiglu_limit=7.0`), and native kept `MXFP4` (GGML type 39) expert weights
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeGuard, cast

from engine.layout import moe_form

from convert.families.family import Family, nothing, positive, refuse
from convert.families.llama import GGUF_NAMES, LLAMA, has_bias
from convert.families.local import FULL, SLIDING, local_agrees, local_check, local_options
from convert.families.moe import moe_defaults, moe_from_config, moe_gguf_config, moe_split_prefix, unwrap_split

DEFAULT_SLIDING_WINDOW: int = 128
DEFAULT_ROPE_THETA: float = 150000.0
DEFAULT_RMS_NORM_EPS: float = 1e-5
DEFAULT_SWIGLU_LIMIT: float = 7.0
DEFAULT_BETA_FAST: float = 32.0
DEFAULT_BETA_SLOW: float = 1.0
MAX_LAYERS: int = 4096

# Per-layer GGUF tensor name mapping for `general.architecture == "gpt-oss"`.
# Supports both `post_attention_norm.weight` (used by unsloth/llama.cpp gpt-oss GGUFs) and `ffn_norm.weight`.

def _always_attn_sinks(_config: Any) -> bool:
    return True

GPT_OSS_GGUF_LAYER: dict[str, str] = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_sinks.weight": "self_attn.sinks",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_exps": "mlp.experts.gate_proj",
    "ffn_down_exps": "mlp.experts.down_proj",
    "ffn_up_exps": "mlp.experts.up_proj",
}


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def gpt_oss_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `gpt_oss` config.json keys before shared RoPE normalization.

    Populates alternating `layer_types` (`sliding_attention` even, `full_attention` odd), defaults
    `sliding_window=128`, `rms_norm_eps=1e-5`, `swiglu_limit=7.0`, and maps `experts_per_token` ->
    `num_experts_per_tok` when present. Idempotent (`twice is once`).
    """
    cfg = _require_mapping(config)
    out: dict[str, Any] = dict(cfg)

    if out.get("num_experts_per_tok") is None and out.get("experts_per_token") is not None:
        out["num_experts_per_tok"] = out["experts_per_token"]

    layers = out.get("num_hidden_layers")
    if out.get("layer_types") is None and _is_non_bool_int(layers):
        if layers > MAX_LAYERS:
            refuse(f"its config.json has too many layers ({layers})")
        if layers >= 0:
            out["layer_types"] = [SLIDING if layer % 2 == 0 else FULL for layer in range(layers)]

    if out.get("sliding_window") is None:
        out["sliding_window"] = DEFAULT_SLIDING_WINDOW
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = DEFAULT_RMS_NORM_EPS
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = DEFAULT_ROPE_THETA
    if out.get("swiglu_limit") is None:
        out["swiglu_limit"] = DEFAULT_SWIGLU_LIMIT
    return out


def gpt_oss_after(config: Mapping[str, Any]) -> dict[str, Any]:
    """Populate `intermediate_size` fallback and `rope_local_base_freq` after shared RoPE normalization."""
    cfg = moe_defaults(_require_mapping(config))
    return {**cfg, "rope_local_base_freq": cfg.get("rope_theta", DEFAULT_ROPE_THETA)}


def gpt_oss_moe_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build validated `FORM['moe']` for `gpt_oss` with router/expert biases and clipped SwiGLU."""
    cfg = _require_mapping(config)
    norm_cfg = dict(cfg)
    if norm_cfg.get("num_experts_per_tok") is None and norm_cfg.get("experts_per_token") is not None:
        norm_cfg["num_experts_per_tok"] = norm_cfg["experts_per_token"]
    base = moe_from_config(norm_cfg)
    if base is None:
        refuse("its config.json has no usable MoE configuration")
    raw_limit = cfg.get("swiglu_limit", DEFAULT_SWIGLU_LIMIT)
    if not positive(raw_limit):
        refuse(f"its config.json has no usable swiglu_limit ({raw_limit!r})")
    spec: dict[str, Any] = {
        **base,
        "router_bias": bool(cfg.get("moe_router_bias", True)),
        "expert_bias": bool(cfg.get("moe_expert_bias", True)),
        "swiglu_limit": float(raw_limit),
    }
    raw_alpha = cfg.get("swiglu_alpha")
    if raw_alpha is not None:
        if not positive(raw_alpha):
            refuse(f"its config.json has no usable swiglu_alpha ({raw_alpha!r})")
        spec["swiglu_alpha"] = float(raw_alpha)
    validated = moe_form(spec)
    if validated is None:
        refuse("its config.json has no usable MoE configuration")
    return validated


def gpt_oss_check(config: Mapping[str, Any]) -> None:
    """Validate `gpt_oss` config.json (activation, MoE parameters, and alternating sliding-window layers)."""
    cfg = _require_mapping(config)
    act = cfg.get("hidden_act", "silu")
    if act not in ("silu", "swiglu"):
        refuse(f"its activation is {act}, not silu/swiglu")
    gpt_oss_moe_from_config(cfg)
    local_check(cfg)


def gpt_oss_found(source: Any) -> dict[str, bool]:
    """`gpt_oss` has Q/K/V/O attention biases when present in the source (and no QK-norm)."""
    return {"bias": has_bias(source)}


def gpt_oss_prefix(source: Any) -> str:
    return moe_split_prefix(source, "", "model.layers.0.mlp.experts.0.gate_proj.weight")


def gpt_oss_sources(d: Any, prefix: str, rotary: int) -> dict[str, Any]:
    """Tensor source mapping for `gpt_oss`: Llama attention + `bo` + `attn_sinks` + biased MoE experts."""
    split, base = unwrap_split(prefix)
    sources = dict(LLAMA.sources(d, base, rotary))
    for unused in ("w1", "w2", "w3", "q_norm", "k_norm"):
        sources.pop(unused, None)
    layer = "model.layers.{}."
    exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
    sources.update({
        "bo": (layer + "self_attn.o_proj.bias", None),
        "attn_sinks": (layer + "self_attn.sinks", None),
        "moe_router": (layer + "mlp.gate.weight", None),
        "moe_router_bias": (layer + "mlp.gate.bias", None),
        "moe_w1": (exp + "gate_proj.weight", None),
        "moe_w2": (exp + "down_proj.weight", None),
        "moe_w3": (exp + "up_proj.weight", None),
        "moe_b1": (exp + "gate_proj.bias", None),
        "moe_b2": (exp + "down_proj.bias", None),
        "moe_b3": (exp + "up_proj.bias", None),
    })
    if d.moe and d.moe["shared"] > 0:
        sources.update({
            "moe_shared_w1": (layer + "mlp.shared_expert.gate_proj.weight", None),
            "moe_shared_w2": (layer + "mlp.shared_expert.down_proj.weight", None),
            "moe_shared_w3": (layer + "mlp.shared_expert.up_proj.weight", None),
        })
    return sources


def gpt_oss_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """Read `gpt-oss` GGUF metadata (`gpt-oss.*` keys) into normalized `gpt_oss` config keys."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config = moe_gguf_config(key, tensors)

    theta = float(key("rope.freq_base", DEFAULT_ROPE_THETA))
    config["rope_theta"] = theta
    config["rope_local_base_freq"] = theta

    window = key("attention.sliding_window", key("sliding_window", DEFAULT_SLIDING_WINDOW))
    config["sliding_window"] = window

    raw_layers = config.get("num_hidden_layers")
    if _is_non_bool_int(raw_layers) and 0 <= raw_layers <= MAX_LAYERS:
        config["layer_types"] = [SLIDING if layer % 2 == 0 else FULL for layer in range(raw_layers)]

    if config.get("rms_norm_eps") is None:
        config["rms_norm_eps"] = DEFAULT_RMS_NORM_EPS

    config["attention_bias"] = "blk.0.attn_q.bias" in tensors
    config["attn_sinks"] = True
    config["moe_router_bias"] = True
    config["moe_expert_bias"] = True

    raw_limit = key("ffn.swiglu_limit", key("swiglu_limit", DEFAULT_SWIGLU_LIMIT))
    config["swiglu_limit"] = float(raw_limit) if raw_limit is not None else DEFAULT_SWIGLU_LIMIT

    scaling = config.get("rope_scaling")
    if isinstance(scaling, dict):
        scaling_dict = cast(dict[str, Any], scaling)
        if scaling_dict.get("rope_type", scaling_dict.get("type")) == "yarn":
            scaling_dict.setdefault("beta_fast", DEFAULT_BETA_FAST)
            scaling_dict.setdefault("beta_slow", DEFAULT_BETA_SLOW)
            scaling_dict["truncate"] = bool(key("rope.scaling.yarn_truncate", False))

    return config


def gpt_oss_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify GGUF and config.json agree on alternating sliding-window layers, window size, and RoPE base."""
    own_cfg = _require_mapping(own, "GGUF config")
    ref_cfg = _require_mapping(config)
    return [local_agrees(own_cfg, ref_cfg)]


GPT_OSS: Family = Family(
    "gpt-oss",
    "gpt_oss",
    gpt_oss_sources,
    gpt_oss_check,
    before=gpt_oss_before,
    after=gpt_oss_after,
    form={"moe": gpt_oss_moe_from_config, "attn_sinks": _always_attn_sinks},
    found=gpt_oss_found,
    options=local_options,
    prefix=gpt_oss_prefix,
    free_heads=True,
    scaled=True,
    gguf="gpt-oss",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", GPT_OSS_GGUF_LAYER),
    gguf_config=gpt_oss_gguf_config,
    gguf_marks=nothing,
    agrees=gpt_oss_agrees,
)
