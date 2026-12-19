"""T3062: GLM-4 / GLM-4.5 / GLM-4 MoE (`glm4`, legacy `chatglm`, and `glm4_moe`) converter families.

Architectural highlights:
- `glm4` (GLM-4-9B / GLM-4-32B):
  - Grouped-Query Attention with explicit `head_dim` support (`free_heads=True`)
  - Partial RoPE (`partial_rotary_factor=0.5` by default; rotates first half of each head)
  - Optional Q/K/V attention biases (`attention_bias=True` by default, detected from source tensors)
  - Optional Post-Attention & Post-MLP RMSNorms (`post_self_attn_layernorm`, `post_mlp_layernorm` ->
    `rms_att_post_weight`, `rms_ffn_post_weight`, detected from source tensors)
  - SwiGLU FFN (`hidden_act="silu"`)
  - GGUF mapping: `general.architecture == "glm4"`
- `chatglm` (legacy GLM-4 alias):
  - Normalizes legacy ChatGLM config fields (`num_layers`, `ffn_hidden_size`, `multi_query_group_num`,
    `padded_vocab_size`, `seq_length`, `kv_channels`, `layernorm_epsilon`, `add_qkv_bias`, `rope_ratio`)
    and rewrites `model_type` to `"glm4"`.
- `glm4_moe` (GLM-4.5 / GLM-4.5-Air):
  - Partial RoPE (`partial_rotary_factor=0.5` by default), optional QKV bias & QK-Norm (`use_qk_norm`),
    optional Post-Attention/Post-MLP RMSNorms
  - Sparse Top-K MoE (`n_routed_experts` / `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`)
    with shared expert (`n_shared_experts` / `shared_expert_intermediate_size`), Sigmoid router
    (`router="sigmoid"`), and `routed_scaling_factor`
  - Supports both split per-expert safetensors (`mlp.experts.{e}.*`) and fused 3D expert tensors
    (`mlp.experts.*`), as well as both `mlp.shared_experts.*` (HF plural) and `mlp.shared_expert.*` (singular/GGUF)
  - GGUF mapping: `general.architecture == "glm4moe"`
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeGuard, cast

from engine.layout import moe_form

from convert.families.family import Family, nothing, positive, refuse, rotary_dim
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, check, gguf_config, has_bias, has_qk_norm
from convert.families.moe import GGUF_MOE_LAYER, moe_defaults, moe_from_config, moe_gguf_config

DEFAULT_PARTIAL_ROTARY_FACTOR: float = 0.5
DEFAULT_ROPE_THETA: float = 10000.0
DEFAULT_RMS_NORM_EPS: float = 1e-5
DEFAULT_ROUTED_SCALING_FACTOR: float = 1.0

# Per-layer GGUF tensor name mapping for `general.architecture == "glm4"`.
GLM4_GGUF_LAYER: dict[str, str] = {
    **GGUF_LAYER,
    "post_attention_norm": "post_self_attn_layernorm",
    "post_ffw_norm": "post_mlp_layernorm",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
}

# Per-layer GGUF tensor name mapping for `general.architecture == "glm4moe"`.
GLM4_MOE_GGUF_LAYER: dict[str, str] = {
    **{k: v for k, v in GLM4_GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    **GGUF_MOE_LAYER,
}


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def has_post_norm(source: Any) -> bool:
    """Whether this GLM-4 checkpoint includes Post-Attention and Post-MLP RMSNorm weights."""
    return (
        "model.layers.0.post_self_attn_layernorm.weight" in source
        and "model.layers.0.post_mlp_layernorm.weight" in source
    )


def glm4_found(source: Any) -> dict[str, bool]:
    """Detect optional Q/K/V biases, QK-Norm, and Post-Attention / Post-MLP RMSNorms from source tensors."""
    return {
        "bias": has_bias(source),
        "qk_norm": has_qk_norm(source),
        "post_norm": has_post_norm(source),
    }


def glm4_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize GLM-4 config.json keys before shared RoPE normalization.

    Sets default `rotary_pct` from `partial_rotary_factor` (default 0.5), `rms_norm_eps` (1e-5),
    and `rope_theta` (10000.0). Idempotent (`twice is once`).
    """
    cfg = _require_mapping(config)
    out: dict[str, Any] = dict(cfg)

    if out.get("rotary_pct") is None:
        partial = out.get("partial_rotary_factor")
        out["rotary_pct"] = DEFAULT_PARTIAL_ROTARY_FACTOR if partial is None else partial
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = DEFAULT_RMS_NORM_EPS
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = DEFAULT_ROPE_THETA
    return out


def chatglm_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize legacy `chatglm` (GLM-4) config fields and rewrite `model_type` to `"glm4"`."""
    cfg = _require_mapping(config)
    out: dict[str, Any] = dict(cfg)

    legacy_aliases = (
        ("num_layers", "num_hidden_layers"),
        ("ffn_hidden_size", "intermediate_size"),
        ("multi_query_group_num", "num_key_value_heads"),
        ("padded_vocab_size", "vocab_size"),
        ("seq_length", "max_position_embeddings"),
        ("kv_channels", "head_dim"),
        ("layernorm_epsilon", "rms_norm_eps"),
        ("add_qkv_bias", "attention_bias"),
    )
    for legacy_key, canonical_key in legacy_aliases:
        if out.get(canonical_key) is None and out.get(legacy_key) is not None:
            out[canonical_key] = out[legacy_key]

    if "rope_theta" not in out and "rope_parameters" not in out:
        rope_ratio = out.get("rope_ratio")
        if positive(rope_ratio):
            out["rope_theta"] = DEFAULT_ROPE_THETA * float(rope_ratio)

    out["model_type"] = "glm4"
    return glm4_before(out)


def glm4_check(config: Mapping[str, Any]) -> None:
    """Validate GLM-4 config.json (SiLU activation, optional attention bias, partial RoPE factor)."""
    cfg = _require_mapping(config)
    check(cfg, biased=True)
    pct = cfg.get("rotary_pct", DEFAULT_PARTIAL_ROTARY_FACTOR)
    if not positive(pct) or float(pct) > 1.0:
        refuse(f"its partial_rotary_factor ({pct!r}) is not in (0, 1]")
    try:
        turned = rotary_dim(cfg)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        refuse(f"its rotary dimensions are invalid ({exc})")
    if turned < 2:
        refuse("its partial RoPE configuration has no rotary pairs to turn")


def glm4_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    """Tensor source mapping for dense `glm4`: partial-RoPE Q/K/biases/norms + optional post-norms."""
    layer = "model.layers.{}."
    q_turn = ("heads", 1, 0, d.n_heads, rotary)
    k_turn = ("heads", 1, 0, d.n_kv_heads, rotary)
    norm_turn = ("heads", 1, 0, 1, rotary)
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": (layer + "input_layernorm.weight", None),
        "wq": (layer + "self_attn.q_proj.weight", q_turn),
        "wk": (layer + "self_attn.k_proj.weight", k_turn),
        "wv": (layer + "self_attn.v_proj.weight", None),
        "wo": (layer + "self_attn.o_proj.weight", None),
        "rms_att_post_weight": (layer + "post_self_attn_layernorm.weight", None),
        "rms_ffn_weight": (layer + "post_attention_layernorm.weight", None),
        "w1": (layer + "mlp.gate_proj.weight", None),
        "w2": (layer + "mlp.down_proj.weight", None),
        "w3": (layer + "mlp.up_proj.weight", None),
        "rms_ffn_post_weight": (layer + "post_mlp_layernorm.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("lm_head.weight", None),
        "bq": (layer + "self_attn.q_proj.bias", q_turn),
        "bk": (layer + "self_attn.k_proj.bias", k_turn),
        "bv": (layer + "self_attn.v_proj.bias", None),
        "q_norm": (layer + "self_attn.q_norm.weight", norm_turn),
        "k_norm": (layer + "self_attn.k_norm.weight", norm_turn),
    }


def glm4_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """Read `glm4` GGUF metadata (`glm4.*` keys) into normalized `glm4` config keys."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config: dict[str, Any] = gguf_config(key, tensors)
    if config.get("rms_norm_eps") is None:
        config["rms_norm_eps"] = DEFAULT_RMS_NORM_EPS

    rope_dim = key("rope.dimension_count")
    dim = config.get("hidden_size")
    heads = config.get("num_attention_heads")
    raw_head = config.get("head_dim")
    h_dim = raw_head if _is_non_bool_int(raw_head) and raw_head > 0 else (
        dim // heads if _is_non_bool_int(dim) and _is_non_bool_int(heads) and heads > 0 else None
    )
    if _is_non_bool_int(rope_dim) and rope_dim > 0 and h_dim:
        pct = float(rope_dim) / float(h_dim)
        config["partial_rotary_factor"] = pct
        config["rotary_pct"] = pct
    else:
        config["partial_rotary_factor"] = DEFAULT_PARTIAL_ROTARY_FACTOR
        config["rotary_pct"] = DEFAULT_PARTIAL_ROTARY_FACTOR

    config["attention_bias"] = "blk.0.attn_q.bias" in tensors
    return config


def glm4_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """Verify GGUF and config.json agree on partial RoPE rotary width."""
    own_cfg = glm4_before(_require_mapping(own, "GGUF config"))
    ref_cfg = glm4_before(_require_mapping(config))
    return [("rotary width", rotary_dim(own_cfg), rotary_dim(ref_cfg))]


# ---- GLM-4 MoE (`glm4_moe` / GLM-4.5)

# llama.cpp `enum llama_expert_gating_func_type` numeric codes.
_GATING_FUNC_CODES: dict[int, str] = {
    1: "softmax",  # LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX
    2: "sigmoid",  # LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
}
_UNSUPPORTED_GATING_FUNC_CODES: dict[int, str] = {
    0: "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE",
    3: "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT",
}
_GATING_FUNC_ALIASES: dict[str, str] = {
    "softmax": "softmax",
    "llama_expert_gating_func_type_softmax": "softmax",
    "gating_func_type_softmax": "softmax",
    "sigmoid": "sigmoid",
    "llama_expert_gating_func_type_sigmoid": "sigmoid",
    "gating_func_type_sigmoid": "sigmoid",
}
_UNSUPPORTED_GATING_FUNC_ALIASES: dict[str, str] = {
    "none": "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE",
    "llama_expert_gating_func_type_none": "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE",
    "gating_func_type_none": "LLAMA_EXPERT_GATING_FUNC_TYPE_NONE",
    "softmax_weight": "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT",
    "llama_expert_gating_func_type_softmax_weight": "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT",
    "gating_func_type_softmax_weight": "LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT",
}


def _parse_gating_func(raw: Any, default: str = "sigmoid") -> str:
    """Normalize llama.cpp `expert_gating_func` codes or string aliases to 'softmax' or 'sigmoid'.

    Recognizes `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX` (1) and
    `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` (2), along with their case-insensitive
    string names and enum aliases. Rejects known unsupported enum values
    (`NONE`=0, `SOFTMAX_WEIGHT`=3) and any unrecognized value with a clear diagnostic.
    """
    if raw is None:
        return default
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw in _GATING_FUNC_CODES:
            return _GATING_FUNC_CODES[raw]
        if raw in _UNSUPPORTED_GATING_FUNC_CODES:
            name = _UNSUPPORTED_GATING_FUNC_CODES[raw]
            refuse(
                f"its GGUF expert_gating_func ({raw!r}, {name}) is not supported "
                "(supported: 1/'softmax', 2/'sigmoid')"
            )
        refuse(
            f"its GGUF expert_gating_func ({raw!r}) is not supported "
            "(supported: 1/'softmax', 2/'sigmoid')"
        )
    if isinstance(raw, str):
        cleaned = raw.strip().lower().replace("-", "_")
        if cleaned in _GATING_FUNC_ALIASES:
            return _GATING_FUNC_ALIASES[cleaned]
        if cleaned in _UNSUPPORTED_GATING_FUNC_ALIASES:
            name = _UNSUPPORTED_GATING_FUNC_ALIASES[cleaned]
            refuse(
                f"its GGUF expert_gating_func ({raw!r}, {name}) is not supported "
                "(supported: 1/'softmax', 2/'sigmoid')"
            )
        if cleaned.lstrip("+-").isdigit():
            try:
                code = int(cleaned)
            except ValueError:
                pass
            else:
                return _parse_gating_func(code, default=default)
    refuse(
        f"its MoE router ({raw!r}) is not supported "
        "(expected 1/'softmax' or 2/'sigmoid')"
    )


def glm4_moe_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `glm4_moe` config.json keys before shared RoPE normalization.

    Maps Hugging Face `Glm4MoeConfig` fields (`n_routed_experts`, `n_shared_experts`,
    `routed_scaling_factor`, `scoring_func`) into canonical converter keys. Idempotent.
    """
    out = glm4_before(config)

    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]

    n_shared = out.get("num_shared_experts")
    if (
        _is_non_bool_int(n_shared)
        and n_shared > 0
        and out.get("shared_expert_intermediate_size") is None
    ):
        base_dim = out.get("moe_intermediate_size") or out.get("intermediate_size")
        if _is_non_bool_int(base_dim) and base_dim > 0:
            out["shared_expert_intermediate_size"] = base_dim * n_shared

    if out.get("router_type") is None:
        out["router_type"] = out.get("scoring_func") or "sigmoid"
    if out.get("norm_topk_prob") is None:
        out["norm_topk_prob"] = True
    if out.get("routed_scaling_factor") is None:
        out["routed_scaling_factor"] = DEFAULT_ROUTED_SCALING_FACTOR
    return out


def glm4_moe_from_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build validated `FORM['moe']` for `glm4_moe` (shared expert + sigmoid router + routed_scaling_factor)."""
    cfg = _require_mapping(config)
    norm_cfg = dict(cfg)
    if norm_cfg.get("num_experts") is None and norm_cfg.get("n_routed_experts") is not None:
        norm_cfg["num_experts"] = norm_cfg["n_routed_experts"]
    if norm_cfg.get("num_shared_experts") is None and norm_cfg.get("n_shared_experts") is not None:
        norm_cfg["num_shared_experts"] = norm_cfg["n_shared_experts"]
    base = moe_from_config(norm_cfg)
    if base is None:
        refuse("its config.json has no usable MoE configuration")

    router = _parse_gating_func(cfg.get("router_type", cfg.get("scoring_func")), default="sigmoid")
    raw_scale = cfg.get("routed_scaling_factor", DEFAULT_ROUTED_SCALING_FACTOR)
    if not positive(raw_scale):
        refuse(f"its config.json has no usable routed_scaling_factor ({raw_scale!r})")

    spec: dict[str, Any] = {
        **base,
        "router": router,
        "routed_scaling_factor": float(raw_scale),
    }
    validated = moe_form(spec)
    if validated is None:
        refuse("its config.json has no usable MoE configuration")
    return validated


def glm4_moe_check(config: Mapping[str, Any]) -> None:
    """Validate `glm4_moe` config.json (GLM-4 attention/partial RoPE + MoE router/expert settings)."""
    glm4_check(config)
    glm4_moe_from_config(config)


def glm4_moe_prefix(source: Any) -> str:
    """Detect split per-expert tensors (`experts.{e}.*`) and plural `shared_experts.*` naming."""
    parts: list[str] = []
    if "model.layers.0.mlp.experts.0.gate_proj.weight" in source:
        parts.append("split")
    if "model.layers.0.mlp.shared_experts.gate_proj.weight" in source:
        parts.append("shared_plural")
    return ":".join(parts) + (":" if parts else "")


def glm4_moe_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    """Tensor source mapping for `glm4_moe`: GLM-4 attention/norms + sparse MoE + shared expert."""
    split = "split:" in prefix
    shared_attr = "shared_experts" if "shared_plural:" in prefix else "shared_expert"

    sources = dict(glm4_sources(d, "", rotary))
    for dense in ("w1", "w2", "w3"):
        sources.pop(dense, None)

    layer = "model.layers.{}."
    exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
    sources.update({
        "moe_router": (layer + "mlp.gate.weight", None),
        "moe_w1": (exp + "gate_proj.weight", None),
        "moe_w2": (exp + "down_proj.weight", None),
        "moe_w3": (exp + "up_proj.weight", None),
    })
    if d.moe and d.moe["shared"] > 0:
        sources.update({
            "moe_shared_w1": (layer + f"mlp.{shared_attr}.gate_proj.weight", None),
            "moe_shared_w2": (layer + f"mlp.{shared_attr}.down_proj.weight", None),
            "moe_shared_w3": (layer + f"mlp.{shared_attr}.up_proj.weight", None),
        })
    return sources


def glm4_moe_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """Read `glm4moe` GGUF metadata (`glm4moe.*` keys) into normalized `glm4_moe` config keys."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config = moe_gguf_config(key, tensors, base_fn=glm4_gguf_config)
    config["router_type"] = _parse_gating_func(key("expert_gating_func"), default="sigmoid")
    raw_scale = key("expert_weights_scale", DEFAULT_ROUTED_SCALING_FACTOR)
    config["routed_scaling_factor"] = float(raw_scale) if raw_scale is not None else DEFAULT_ROUTED_SCALING_FACTOR
    return config


GLM4: Family = Family(
    "GLM-4",
    "glm4",
    glm4_sources,
    glm4_check,
    before=glm4_before,
    found=glm4_found,
    free_heads=True,
    scaled=True,
    gguf="glm4",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", GLM4_GGUF_LAYER),
    gguf_config=glm4_gguf_config,
    gguf_marks=nothing,
    agrees=glm4_agrees,
)

CHATGLM: Family = GLM4._replace(
    title="GLM-4",
    renamed=True,
    before=chatglm_before,
    gguf=None,
)

GLM4_MOE: Family = Family(
    "GLM-4 MoE",
    "glm4_moe",
    glm4_moe_sources,
    glm4_moe_check,
    before=glm4_moe_before,
    after=moe_defaults,
    form={"moe": glm4_moe_from_config},
    found=glm4_found,
    prefix=glm4_moe_prefix,
    free_heads=True,
    scaled=True,
    gguf="glm4moe",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", GLM4_MOE_GGUF_LAYER),
    gguf_config=glm4_moe_gguf_config,
    gguf_marks=nothing,
    agrees=glm4_agrees,
)
