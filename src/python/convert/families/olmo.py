# AI2 OLMo / OLMo 2 / OLMo 3 / OLMoE families (T3064):
# - olmo  (OlmoForCausalLM, GGUF "olmo"): non-parametric LayerNorm (no norm weights/biases), optional clip_qkv,
#         SwiGLU FFN, RoPE.
# - olmo2 (Olmo2ForCausalLM / Olmo3ForCausalLM, GGUF "olmo2"): Post-Norm RMSNorm (post_attention_layernorm &
#         post_feedforward_layernorm, no pre-norms), full-width QK-Norm (q_dim / kv_dim), SwiGLU FFN, RoPE.
# - olmoe (OlmoeForCausalLM, GGUF "olmoe"): Pre-Norm RMSNorm, full-width QK-Norm (q_dim / kv_dim),
#         Sparse MoE SwiGLU FFN (64-expert Top-8 default, norm_topk_prob=False default), optional clip_qkv, RoPE.
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from convert.families.family import Family, f32, nothing, positive, refuse
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, check, gguf_config, has_bias
from convert.families.moe import (
    GGUF_MOE_LAYER,
    moe_check,
    moe_defaults,
    moe_from_config,
    moe_gguf_config,
    moe_split_prefix,
    unwrap_split,
)

OLMO2_DEFAULT_EPS: float = 1e-6
OLMOE_DEFAULT_EXPERTS: int = 64
OLMOE_DEFAULT_TOP_K: int = 8


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def _clip_qkv_value(config: Mapping[str, Any]) -> float | None:
    """Validate optional `clip_qkv` (None/0 disabled, else positive finite float)."""
    raw = config.get("clip_qkv")
    if raw is None:
        return None
    if not positive(raw):
        refuse(f"its config.json has no usable clip_qkv ({raw!r})")
    return float(raw)


def olmo_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """Optional engine runtime options for OLMo 1 / OLMoE (`clip_qkv`)."""
    cfg = _require_mapping(config)
    clip = _clip_qkv_value(cfg)
    return {"clip_qkv": clip} if clip is not None else {}


def olmo_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify GGUF and config.json agree on optional `clip_qkv`."""
    own_cfg = _require_mapping(own, "GGUF config")
    ref_cfg = _require_mapping(config)
    own_clip = _clip_qkv_value(own_cfg)
    ref_clip = _clip_qkv_value(ref_cfg)
    return [(
        "QKV clip threshold",
        f32(own_clip) if own_clip is not None else None,
        f32(ref_clip) if ref_clip is not None else None,
    )]


# ---- OLMo 1 (non-parametric LayerNorm, optional clip_qkv, SwiGLU, RoPE) ----

def olmo_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    layer = "model.layers.{}."
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", ("permute", d.n_heads)),
        "wk": (layer + "self_attn.k_proj.weight", ("permute", d.n_kv_heads)),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "bq": (layer + "self_attn.q_proj.bias", ("permute", d.n_heads)),
        "bk": (layer + "self_attn.k_proj.bias", ("permute", d.n_kv_heads)),
        "bv": (layer + "self_attn.v_proj.bias", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def olmo_check(config: Mapping[str, Any]) -> None:
    cfg = _require_mapping(config)
    check(cfg, biased=True)
    _clip_qkv_value(cfg)


def olmo_found(source: Any) -> dict[str, bool]:
    return {"bias": bool(has_bias(source))}


def olmo_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = gguf_config(key, tensors)
    clamp = key("attention.clamp_kqv")
    if clamp is not None and positive(clamp):
        config["clip_qkv"] = float(clamp)
    eps = key("attention.layer_norm_epsilon")
    if eps is not None and positive(eps):
        config["rms_norm_eps"] = float(eps)
    return config


OLMO_GGUF_NAMES: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
}
OLMO_GGUF_LAYER: dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}

OLMO: Family = Family(
    "OLMo",
    "olmo",
    olmo_sources,
    olmo_check,
    found=olmo_found,
    options=olmo_options,
    free_heads=True,
    scaled=True,
    gguf="olmo",
    gguf_names=(OLMO_GGUF_NAMES, "model.layers.{}.", OLMO_GGUF_LAYER),
    gguf_config=olmo_gguf_config,
    gguf_marks=nothing,
    agrees=olmo_agrees,
)


# ---- OLMo 2 / OLMo 3 (Post-Norm RMSNorm + full-width QK-Norm, SwiGLU, RoPE) ----

def olmo2_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    layer = "model.layers.{}."
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", ("permute", d.n_heads)),
        "wk": (layer + "self_attn.k_proj.weight", ("permute", d.n_kv_heads)),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        # OLMo 2 / OLMo 3 normalize the full q_dim / kv_dim vectors before head split & RoPE;
        # permute in lockstep with wq/wk so interleaved RoPE pairs stay aligned with their weights.
        "q_norm": (layer + "self_attn.q_norm.weight", ("permute", d.n_heads)),
        "k_norm": (layer + "self_attn.k_norm.weight", ("permute", d.n_kv_heads)),
        "rms_att_post_weight": (layer + "post_attention_layernorm.weight", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "rms_ffn_post_weight": (layer + "post_feedforward_layernorm.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def olmo2_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _require_mapping(config)
    if cfg.get("rms_norm_eps") is None:
        return {**cfg, "rms_norm_eps": OLMO2_DEFAULT_EPS}
    return dict(cfg)


def olmo2_check(config: Mapping[str, Any]) -> None:
    cfg = _require_mapping(config)
    check(cfg)


def olmo2_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = gguf_config(key, tensors)
    if config.get("rms_norm_eps") is None:
        config["rms_norm_eps"] = OLMO2_DEFAULT_EPS
    return config


OLMO2_GGUF_LAYER: dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "post_ffw_norm": "post_feedforward_layernorm",
}

OLMO2: Family = Family(
    "OLMo 2",
    "olmo2",
    olmo2_sources,
    olmo2_check,
    after=olmo2_defaults,
    free_heads=True,
    scaled=True,
    gguf="olmo2",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", OLMO2_GGUF_LAYER),
    gguf_config=olmo2_gguf_config,
    gguf_marks=nothing,
)


# ---- OLMoE (64-expert Top-8 Sparse MoE + full-width QK-Norm, Pre-Norm RMSNorm, SwiGLU, RoPE) ----

def olmoe_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = moe_defaults(dict(_require_mapping(config)))
    if cfg.get("num_experts") is None and cfg.get("num_local_experts") is None:
        cfg["num_experts"] = OLMOE_DEFAULT_EXPERTS
    if cfg.get("num_experts_per_tok") is None:
        cfg["num_experts_per_tok"] = OLMOE_DEFAULT_TOP_K
    if "norm_topk_prob" not in cfg or cfg["norm_topk_prob"] is None:
        cfg["norm_topk_prob"] = False
    return cfg


def olmoe_prefix(source: Any) -> str:
    return moe_split_prefix(source, "", "model.layers.0.mlp.experts.0.gate_proj.weight")


def olmoe_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    split, _ = unwrap_split(prefix)
    layer = "model.layers.{}."
    exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
    sources: dict[str, tuple[str, Any]] = {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": (layer + "input_layernorm.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", ("permute", d.n_heads)),
        "wk": (layer + "self_attn.k_proj.weight", ("permute", d.n_kv_heads)),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "q_norm": (layer + "self_attn.q_norm.weight", ("permute", d.n_heads)),
        "k_norm": (layer + "self_attn.k_norm.weight", ("permute", d.n_kv_heads)),
        "rms_ffn_weight": (layer + "post_attention_layernorm.weight", None),
        "moe_router": (layer + "mlp.gate.weight", None),
        "moe_w1": (exp + "gate_proj.weight", None),
        "moe_w2": (exp + "down_proj.weight", None),
        "moe_w3": (exp + "up_proj.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
    }
    if d.moe and d.moe["shared"] > 0:
        sources.update({
            "moe_shared_w1": (layer + "mlp.shared_expert.gate_proj.weight", None),
            "moe_shared_w2": (layer + "mlp.shared_expert.down_proj.weight", None),
            "moe_shared_w3": (layer + "mlp.shared_expert.up_proj.weight", None),
        })
    return sources


def olmoe_check(config: Mapping[str, Any]) -> None:
    cfg = _require_mapping(config)
    moe_check(cfg)
    _clip_qkv_value(cfg)


def olmoe_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = moe_gguf_config(key, tensors)
    if key("expert_weights_norm") is None:
        config["norm_topk_prob"] = False
    clamp = key("attention.clamp_kqv")
    if clamp is not None and positive(clamp):
        config["clip_qkv"] = float(clamp)
    return config


OLMOE_GGUF_LAYER: dict[str, str] = {
    **{k: v for k, v in GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    **GGUF_MOE_LAYER,
}

OLMOE: Family = Family(
    "OLMoE",
    "olmoe",
    olmoe_sources,
    olmoe_check,
    after=olmoe_defaults,
    form={"moe": moe_from_config},
    options=olmo_options,
    prefix=olmoe_prefix,
    free_heads=True,
    scaled=True,
    gguf="olmoe",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", OLMOE_GGUF_LAYER),
    gguf_config=olmoe_gguf_config,
    gguf_marks=nothing,
    agrees=olmo_agrees,
)
