"""T3100: 2025-2026 frontier LLM converter families (wave 2).

Covers:
- `qwen3_next`: Qwen3-Next (hybrid Gated DeltaNet linear attention + full gated attention + sparse MoE).
- `kimi_k2`: Moonshot AI Kimi K2 (DeepSeek-V3-style MLA + sparse MoE with 384 routed / 8 active / 1 shared experts).
- `glm4_5`: Z.ai GLM-4.5 (sparse MoE + partial RoPE + optional QK-norm + shared experts).
- `bailing_moe`: Ant Group Ling / Bailing MoE (GQA + sparse MoE + shared experts + optional QK-norm).
- `step3`: StepFun Step-3 (GQA/MLA + MoE with optional multimodal `text_config` wrapper).
- `dots1`: Rednote dots.llm1 (sparse MoE + shared experts + optional QK-norm).
- `grok`: xAI Grok-1 / Grok-2 (GQA + MoE + embedding/logit multipliers + soft-capped attention).
- `cohere3`: Cohere Command-A / Cohere3 (parallel residual, sliding-window local RoPE + global NoPE, logit_scale).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.families.cohere import COHERE2
from convert.families.deepseek_mla import convert_mla_weights, extract_mla_config
from convert.families.family import Family, positive, refuse
from convert.families.glm4 import GLM4
from convert.families.llama import LLAMA, check, gguf_config

Float32Array = NDArray[np.float32]

__all__ = (
    "BAILING_MOE",
    "COHERE3",
    "DOTS1",
    "GLM4_5",
    "GROK",
    "KIMI_K2",
    "QWEN3_NEXT",
    "STEP3",
    "convert_bailing_moe_weights",
    "convert_dots1_weights",
    "convert_grok_layer_weights",
    "convert_kimi_k2_layer_weights",
    "convert_qwen3_next_layer_weights",
    "extract_bailing_moe_config",
    "extract_cohere3_config",
    "extract_dots1_config",
    "extract_glm4_5_config",
    "extract_grok_config",
    "extract_kimi_k2_config",
    "extract_qwen3_next_config",
    "extract_step3_config",
    "resolve_cohere3_layer_types",
    "resolve_qwen3_next_layer_types",
    "step3_before",
)


def _require_mapping(value: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        refuse(f"its {label} is not a mapping")
    return value


def _strict_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        refuse(f"{label} must be an integer, got {value!r}")
    parsed = int(value)
    if min_value is not None and parsed < min_value:
        refuse(f"{label} must be >= {min_value}, got {parsed}")
    return parsed


def _optional_positive_int(config: Mapping[str, Any], key: str, default: int | None = None) -> int | None:
    raw = config.get(key)
    if raw is None:
        return default
    return _strict_int(raw, key, min_value=1)


def _optional_positive_float(config: Mapping[str, Any], key: str, default: float) -> float:
    raw = config.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        refuse(f"{key} must be a number, got {raw!r}")
    val = float(raw)
    if not np.isfinite(val) or val <= 0.0:
        refuse(f"{key} must be finite and > 0, got {raw!r}")
    return val


def _pick_tensor(tensors: Mapping[str, ArrayLike], candidates: tuple[str, ...]) -> Float32Array | None:
    for name in candidates:
        if name in tensors:
            arr = np.asarray(tensors[name], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Tensor {name!r} contains non-finite values")
            return np.ascontiguousarray(arr, dtype=np.float32)
    return None


def _default_rope_and_eps(
    config: Mapping[str, Any],
    *,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
) -> dict[str, Any]:
    out = dict(_require_mapping(config))
    if out.get("rms_norm_eps") is None:
        out["rms_norm_eps"] = rms_norm_eps
    if "rope_theta" not in out and "rope_parameters" not in out:
        out["rope_theta"] = rope_theta
    return out


def _moe_gguf_base(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = gguf_config(key, tensors)
    expert_count = key("expert_count")
    if expert_count is not None:
        cfg["n_routed_experts"] = int(expert_count)
    used_count = key("expert_used_count")
    if used_count is not None:
        cfg["num_experts_per_tok"] = int(used_count)
    shared_count = key("expert_shared_count")
    if shared_count is not None:
        cfg["n_shared_experts"] = int(shared_count)
    ff_exp = key("expert_feed_forward_length")
    if ff_exp is not None:
        cfg["moe_intermediate_size"] = int(ff_exp)
    return cfg


def _extract_moe_fields(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_routed_experts": int(cfg.get("n_routed_experts") or cfg.get("num_experts") or cfg.get("num_local_experts") or 0),
        "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or cfg.get("moe_k") or 0),
        "n_shared_experts": int(cfg.get("n_shared_experts") or cfg.get("num_shared_experts") or 0),
        "moe_intermediate_size": _optional_positive_int(cfg, "moe_intermediate_size"),
        "shared_expert_intermediate_size": _optional_positive_int(cfg, "shared_expert_intermediate_size"),
    }


def _map_standard_moe_tensors(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int,
) -> dict[str, Float32Array]:
    hf = f"model.layers.{layer_idx}.mlp."
    gguf = f"blk.{layer_idx}."
    out: dict[str, Float32Array] = {}
    mapping = {
        "moe_router": (f"{hf}gate.weight", f"{gguf}ffn_gate_inp.weight"),
        "moe_router_bias": (f"{hf}gate.e_score_correction_bias", f"{gguf}exp_probs_b.bias"),
        "moe_shared_w1": (f"{hf}shared_experts.gate_proj.weight", f"{hf}shared_expert.gate_proj.weight", f"{gguf}ffn_gate_shexp.weight"),
        "moe_shared_w2": (f"{hf}shared_experts.down_proj.weight", f"{hf}shared_expert.down_proj.weight", f"{gguf}ffn_down_shexp.weight"),
        "moe_shared_w3": (f"{hf}shared_experts.up_proj.weight", f"{hf}shared_expert.up_proj.weight", f"{gguf}ffn_up_shexp.weight"),
        "moe_shared_gate": (f"{hf}shared_expert_gate.weight", f"{gguf}ffn_gate_inp_shexp.weight"),
    }
    for key, candidates in mapping.items():
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


# ---------------------------------------------------------------------------
# Qwen3-Next (hybrid Gated DeltaNet linear attention + full gated attention + MoE)
# ---------------------------------------------------------------------------


def _qwen3_next_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=10000000.0, rms_norm_eps=1e-6)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("full_attention_interval") is None:
        out["full_attention_interval"] = 4
    if out.get("partial_rotary_factor") is None:
        out["partial_rotary_factor"] = 0.25
    return out


def resolve_qwen3_next_layer_types(config: Mapping[str, Any], n_layers: int | None = None) -> list[str]:
    """Resolve per-layer attention type (`'linear_attention'` or `'full_attention'`) for Qwen3-Next."""
    cfg = _require_mapping(config)
    layers = _strict_int(
        n_layers if n_layers is not None else cfg.get("num_hidden_layers", 0),
        "num_hidden_layers",
        min_value=1,
    )
    raw_types = cfg.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) == layers:
        return [
            "full_attention" if str(kind) in ("full", "full_attention", "attention") else "linear_attention"
            for kind in raw_types
        ]
    interval = _strict_int(cfg.get("full_attention_interval", 4), "full_attention_interval", min_value=1)
    return ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]


def extract_qwen3_next_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Qwen3-Next hybrid Gated DeltaNet + MoE configuration."""
    cfg = _qwen3_next_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 10000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "partial_rotary_factor": _optional_positive_float(cfg, "partial_rotary_factor", 0.25),
        "full_attention_interval": _strict_int(cfg.get("full_attention_interval", 4), "full_attention_interval", min_value=1),
        "layer_types": resolve_qwen3_next_layer_types(cfg, n_layers),
        "linear_conv_kernel_dim": _strict_int(cfg.get("linear_conv_kernel_dim", 4), "linear_conv_kernel_dim", min_value=1),
        "linear_key_head_dim": _optional_positive_int(cfg, "linear_key_head_dim"),
        "linear_value_head_dim": _optional_positive_int(cfg, "linear_value_head_dim"),
        "linear_num_key_heads": _optional_positive_int(cfg, "linear_num_key_heads"),
        "linear_num_value_heads": _optional_positive_int(cfg, "linear_num_value_heads"),
        **_extract_moe_fields(cfg),
    }


def convert_qwen3_next_layer_weights(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Map Qwen3-Next Gated DeltaNet / QK-norm / MoE tensors (HF or GGUF) to canonical keys."""
    hf_attn = f"model.layers.{layer_idx}.self_attn."
    hf_lin = f"model.layers.{layer_idx}.linear_attn."
    gguf = f"blk.{layer_idx}."
    out = _map_standard_moe_tensors(tensors, layer_idx=layer_idx)
    mapping = {
        "q_norm": (f"{hf_attn}q_norm.weight", f"{gguf}attn_q_norm.weight"),
        "k_norm": (f"{hf_attn}k_norm.weight", f"{gguf}attn_k_norm.weight"),
        "linear_qkv": (f"{hf_lin}in_proj_qkvz.weight", f"{gguf}attn_qkv.weight"),
        "linear_out": (f"{hf_lin}out_proj.weight", f"{gguf}ssm_out.weight"),
        "linear_conv1d": (f"{hf_lin}conv1d.weight", f"{gguf}ssm_conv1d.weight"),
        "linear_a_log": (f"{hf_lin}A_log", f"{gguf}ssm_a"),
        "linear_dt_bias": (f"{hf_lin}dt_bias", f"{gguf}ssm_dt.bias"),
    }
    for key, candidates in mapping.items():
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


def _qwen3_next_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    interval = key("full_attention_interval")
    if interval is not None:
        cfg["full_attention_interval"] = int(interval)
    conv_k = key("ssm.conv_kernel")
    if conv_k is not None:
        cfg["linear_conv_kernel_dim"] = int(conv_k)
    return cfg


QWEN3_NEXT: Family = LLAMA._replace(
    title="Qwen3-Next",
    arch="qwen3_next",
    before=_qwen3_next_before,
    gguf="qwen3next",
    gguf_config=_qwen3_next_gguf_config,
)


# ---------------------------------------------------------------------------
# Kimi K2 (DeepSeek-V3-style MLA + large sparse MoE)
# ---------------------------------------------------------------------------


def _kimi_k2_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=50000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]
    if out.get("routed_scaling_factor") is None:
        out["routed_scaling_factor"] = 2.827
    return out


def extract_kimi_k2_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical MLA + MoE dimensions for Moonshot AI Kimi K2."""
    cfg = _kimi_k2_before(config)
    mla = extract_mla_config(cfg)
    return {
        **mla,
        **_extract_moe_fields(cfg),
        "first_k_dense_replace": int(cfg.get("first_k_dense_replace") or 1),
        "routed_scaling_factor": _optional_positive_float(cfg, "routed_scaling_factor", 2.827),
        "n_group": int(cfg.get("n_group") or 1),
        "topk_group": int(cfg.get("topk_group") or 1),
        "norm_topk_prob": bool(cfg.get("norm_topk_prob", True)),
    }


def convert_kimi_k2_layer_weights(
    tensors: Mapping[str, ArrayLike],
    config: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Convert Kimi K2 MLA attention and optional MoE router/shared-expert weights for one layer."""
    k2_cfg = extract_kimi_k2_config(config)
    out = convert_mla_weights(tensors, k2_cfg, layer_idx=layer_idx)
    out.update(_map_standard_moe_tensors(tensors, layer_idx=layer_idx))
    return out


def _kimi_k2_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    for gguf_key, cfg_key in (
        ("attention.kv_lora_rank", "kv_lora_rank"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("expert_weights_scale", "routed_scaling_factor"),
    ):
        val = key(gguf_key)
        if val is not None:
            cfg[cfg_key] = float(val) if cfg_key == "routed_scaling_factor" else int(val)
    return cfg


KIMI_K2: Family = LLAMA._replace(
    title="Kimi K2",
    arch="kimi_k2",
    before=_kimi_k2_before,
    gguf="kimi_k2",
    gguf_config=_kimi_k2_gguf_config,
)


# ---------------------------------------------------------------------------
# GLM-4.5 (sparse MoE + partial RoPE + optional QK-norm + shared experts)
# ---------------------------------------------------------------------------


def _glm4_5_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=1000000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]
    if out.get("partial_rotary_factor") is None:
        out["partial_rotary_factor"] = 0.5
    return out


def extract_glm4_5_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical GLM-4.5 sparse MoE configuration."""
    cfg = _glm4_5_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 1000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "partial_rotary_factor": _optional_positive_float(cfg, "partial_rotary_factor", 0.5),
        "use_qk_norm": bool(cfg.get("use_qk_norm", False)),
        "first_k_dense_replace": int(cfg.get("first_k_dense_replace") or 0),
        "routed_scaling_factor": _optional_positive_float(cfg, "routed_scaling_factor", 1.0),
        "norm_topk_prob": bool(cfg.get("norm_topk_prob", True)),
        **_extract_moe_fields(cfg),
    }


def _glm4_5_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    leading_dense = key("leading_dense_block_count")
    if leading_dense is not None:
        cfg["first_k_dense_replace"] = int(leading_dense)
    return cfg


GLM4_5: Family = LLAMA._replace(
    title="GLM-4.5",
    arch="glm4_5",
    sources=GLM4.sources,
    found=GLM4.found,
    before=_glm4_5_before,
    gguf="glm4_5",
    gguf_names=GLM4.gguf_names,
    gguf_config=_glm4_5_gguf_config,
    gguf_marks=GLM4.gguf_marks,
)


# ---------------------------------------------------------------------------
# Bailing MoE / Ling (Ant Group)
# ---------------------------------------------------------------------------


def _bailing_moe_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=600000.0, rms_norm_eps=1e-6)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]
    if out.get("use_qkv_bias") is not None and out.get("attention_bias") is None:
        out["attention_bias"] = bool(out["use_qkv_bias"])
    return out


def _bailing_moe_check(config: Mapping[str, Any]) -> None:
    check(config, biased=bool(config.get("use_qkv_bias", False) or config.get("attention_bias", False)))


def extract_bailing_moe_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Ant Group Bailing MoE / Ling configuration."""
    cfg = _bailing_moe_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 600000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "use_qkv_bias": bool(cfg.get("use_qkv_bias", cfg.get("attention_bias", False))),
        "use_qk_norm": bool(cfg.get("use_qk_norm", False)),
        "first_k_dense_replace": int(cfg.get("first_k_dense_replace") or 0),
        "routed_scaling_factor": _optional_positive_float(cfg, "routed_scaling_factor", 1.0),
        **_extract_moe_fields(cfg),
    }


def convert_bailing_moe_weights(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Map Bailing MoE attention QKV/norm and MoE router/shared-expert tensors to canonical keys."""
    hf_attn = f"model.layers.{layer_idx}.attention."
    hf_self = f"model.layers.{layer_idx}.self_attn."
    gguf = f"blk.{layer_idx}."
    out = _map_standard_moe_tensors(tensors, layer_idx=layer_idx)
    mapping = {
        "qkv": (f"{hf_attn}query_key_value.weight", f"{hf_self}qkv_proj.weight", f"{gguf}attn_qkv.weight"),
        "wo": (f"{hf_attn}dense.weight", f"{hf_self}o_proj.weight", f"{gguf}attn_output.weight"),
        "q_norm": (f"{hf_attn}query_layernorm.weight", f"{hf_self}q_norm.weight", f"{gguf}attn_q_norm.weight"),
        "k_norm": (f"{hf_attn}key_layernorm.weight", f"{hf_self}k_norm.weight", f"{gguf}attn_k_norm.weight"),
    }
    for key, candidates in mapping.items():
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


BAILING_MOE: Family = LLAMA._replace(
    title="Bailing MoE",
    arch="bailing_moe",
    before=_bailing_moe_before,
    check=_bailing_moe_check,
    gguf="bailingmoe",
    gguf_config=_moe_gguf_base,
)


# ---------------------------------------------------------------------------
# Step-3 (StepFun, optional multimodal `text_config` wrapper)
# ---------------------------------------------------------------------------


def step3_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Lift nested `text_config` if present and apply Step-3 defaults."""
    cfg = _require_mapping(config)
    text = cfg.get("text_config")
    base = {**text, "model_type": "step3"} if isinstance(text, Mapping) else dict(cfg)
    out = _default_rope_and_eps(base, rope_theta=5000000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("moe_num_experts") is not None:
        out["num_experts"] = out["moe_num_experts"]
    if out.get("num_experts_per_tok") is None and out.get("moe_top_k") is not None:
        out["num_experts_per_tok"] = out["moe_top_k"]
    return out


def extract_step3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Step-3 configuration (supports both text-only and VL wrapper configs)."""
    cfg = step3_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 5000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "use_mla": bool(cfg.get("use_mla", False)),
        "moe_layers_enum": cfg.get("moe_layers_enum"),
        **_extract_moe_fields(cfg),
    }


STEP3: Family = LLAMA._replace(
    title="Step-3",
    arch="step3",
    before=step3_before,
    gguf="step3",
    gguf_config=_moe_gguf_base,
)


# ---------------------------------------------------------------------------
# dots.llm1 (Rednote sparse MoE)
# ---------------------------------------------------------------------------


def _dots1_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=1000000.0, rms_norm_eps=1e-6)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]
    return out


def extract_dots1_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical dots.llm1 sparse MoE configuration."""
    cfg = _dots1_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 1000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "first_k_dense_replace": int(cfg.get("first_k_dense_replace") or 0),
        "routed_scaling_factor": _optional_positive_float(cfg, "routed_scaling_factor", 1.0),
        "n_group": int(cfg.get("n_group") or 1),
        "topk_group": int(cfg.get("topk_group") or 1),
        "norm_topk_prob": bool(cfg.get("norm_topk_prob", True)),
        **_extract_moe_fields(cfg),
    }


def convert_dots1_weights(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Map dots.llm1 QK-norm and MoE router/shared-expert tensors (HF or GGUF) to canonical keys."""
    hf_attn = f"model.layers.{layer_idx}.self_attn."
    gguf = f"blk.{layer_idx}."
    out = _map_standard_moe_tensors(tensors, layer_idx=layer_idx)
    for key, candidates in (
        ("q_norm", (f"{hf_attn}q_norm.weight", f"{gguf}attn_q_norm.weight")),
        ("k_norm", (f"{hf_attn}k_norm.weight", f"{gguf}attn_k_norm.weight")),
    ):
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


DOTS1: Family = LLAMA._replace(
    title="dots.llm1",
    arch="dots1",
    before=_dots1_before,
    gguf="dots1",
    gguf_config=_moe_gguf_base,
)


# ---------------------------------------------------------------------------
# Grok-1 / Grok-2 (xAI: GQA + MoE + multipliers + soft-capped attention)
# ---------------------------------------------------------------------------


def _grok_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=10000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("num_local_experts") is not None:
        out["num_experts"] = out["num_local_experts"]
    if out.get("hidden_act") is None:
        out["hidden_act"] = "gelu"
    return out


def extract_grok_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical xAI Grok-1 / Grok-2 configuration."""
    cfg = _grok_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    max_attn_value = cfg.get("max_attn_value")
    if max_attn_value is not None and not positive(max_attn_value):
        refuse(f"max_attn_value must be positive, got {max_attn_value!r}")
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 10000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "embedding_multiplier_scale": _optional_positive_float(cfg, "embedding_multiplier_scale", 78.38367176906169),
        "output_multiplier_scale": _optional_positive_float(cfg, "output_multiplier_scale", 0.5773502691896257),
        "attn_output_multiplier": _optional_positive_float(cfg, "attn_output_multiplier", 0.08838834764831845),
        "max_attn_value": float(max_attn_value) if max_attn_value is not None else 30.0,
        **_extract_moe_fields(cfg),
    }


def convert_grok_layer_weights(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Map Grok-1 / Grok-2 MoE router and post-norm tensors (HF or GGUF) to canonical keys."""
    hf = f"model.layers.{layer_idx}."
    gguf = f"blk.{layer_idx}."
    out = _map_standard_moe_tensors(tensors, layer_idx=layer_idx)
    mapping = {
        "post_attn_norm": (f"{hf}post_attention_layernorm.weight", f"{gguf}attn_post_norm.weight"),
        "post_ffn_norm": (f"{hf}post_feedforward_layernorm.weight", f"{gguf}ffn_post_norm.weight"),
        "moe_router": (f"{hf}block_sparse_moe.gate.weight", f"{hf}mlp.gate.weight", f"{gguf}ffn_gate_inp.weight"),
    }
    for key, candidates in mapping.items():
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


def _grok_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    cap = key("attention.clamp_kqv")
    if cap is not None:
        cfg["max_attn_value"] = float(cap)
    return cfg


GROK: Family = LLAMA._replace(
    title="Grok",
    arch="grok",
    before=_grok_before,
    gguf="grok",
    gguf_config=_grok_gguf_config,
)


# ---------------------------------------------------------------------------
# Cohere3 (Command-A: parallel residual + sliding-window local RoPE + global NoPE)
# ---------------------------------------------------------------------------


def _cohere3_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=50000.0, rms_norm_eps=1e-5)
    if out.get("sliding_window_pattern") is None:
        out["sliding_window_pattern"] = 4
    if out.get("sliding_window") is None:
        out["sliding_window"] = 4096
    if out.get("use_parallel_residual") is None:
        out["use_parallel_residual"] = True
    if out.get("logit_scale") is None:
        out["logit_scale"] = 1.0
    return out


def resolve_cohere3_layer_types(config: Mapping[str, Any], n_layers: int | None = None) -> list[str]:
    """Resolve per-layer attention kind (`'sliding_attention'` or `'full_attention'`) for Cohere3 (Command-A)."""
    cfg = _require_mapping(config)
    layers = _strict_int(
        n_layers if n_layers is not None else cfg.get("num_hidden_layers", 0),
        "num_hidden_layers",
        min_value=1,
    )
    raw = cfg.get("layer_types")
    if isinstance(raw, list) and len(raw) == layers:
        return [
            "full_attention" if str(kind) in ("full", "full_attention", "global") else "sliding_attention"
            for kind in raw
        ]
    pattern = _strict_int(cfg.get("sliding_window_pattern", 4), "sliding_window_pattern", min_value=1)
    return ["full_attention" if (i + 1) % pattern == 0 else "sliding_attention" for i in range(layers)]


def extract_cohere3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Cohere3 (Command-A) configuration."""
    cfg = _cohere3_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 50000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", cfg.get("layer_norm_eps", 1e-5))),
        "logit_scale": _optional_positive_float(cfg, "logit_scale", 1.0),
        "use_parallel_residual": bool(cfg.get("use_parallel_residual", True)),
        "sliding_window": _strict_int(cfg.get("sliding_window", 4096), "sliding_window", min_value=1),
        "sliding_window_pattern": _strict_int(cfg.get("sliding_window_pattern", 4), "sliding_window_pattern", min_value=1),
        "layer_types": resolve_cohere3_layer_types(cfg, n_layers),
        "use_qk_norm": bool(cfg.get("use_qk_norm", True)),
    }


def _cohere3_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = gguf_config(key, tensors)
    raw_scale = key("logit_scale")
    if raw_scale is not None and float(raw_scale) > 0.0:
        cfg["logit_scale"] = float(raw_scale)
    raw_window = key("attention.sliding_window")
    if raw_window is not None:
        cfg["sliding_window"] = int(raw_window)
    raw_pattern = key("attention.sliding_window_pattern")
    if raw_pattern is not None:
        cfg["sliding_window_pattern"] = int(raw_pattern)
    return cfg


COHERE3: Family = LLAMA._replace(
    title="Cohere3",
    arch="cohere3",
    sources=COHERE2.sources,
    found=COHERE2.found,
    before=_cohere3_before,
    gguf="cohere3",
    gguf_names=COHERE2.gguf_names,
    gguf_config=_cohere3_gguf_config,
    gguf_marks=COHERE2.gguf_marks,
)
