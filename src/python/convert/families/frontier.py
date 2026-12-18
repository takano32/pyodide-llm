"""T3069: Emerging frontier open LLM converter families.

Covers:
- `moonlight` / `kimi_vl`: Moonshot AI Moonlight-16B-A3B and Kimi-VL text backbone (MLA + MoE).
- `ernie4_5` / `ernie4_5_moe`: Baidu ERNIE 4.5 dense and sparse MoE models.
- `seed_oss`: ByteDance Seed-OSS (GQA with optional attention/MLP biases).
- `hunyuan`: Tencent Hunyuan-Large / Hunyuan-A13B (Cross-Layer Attention + optional MoE).
- `minimax`: MiniMax-01 / MiniMax-M1 (hybrid Lightning Attention + full softmax attention + MoE).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.families.deepseek_mla import convert_mla_weights, extract_mla_config
from convert.families.family import Family, positive, refuse
from convert.families.llama import LLAMA, check, gguf_config

Float32Array = NDArray[np.float32]

__all__ = (
    "ERNIE45",
    "ERNIE45_MOE",
    "HUNYUAN",
    "KIMI_VL",
    "MINIMAX",
    "MOONLIGHT",
    "SEED_OSS",
    "convert_ernie45_moe_weights",
    "convert_moonlight_layer_weights",
    "extract_ernie45_config",
    "extract_hunyuan_config",
    "extract_minimax_config",
    "extract_moonlight_config",
    "extract_seed_oss_config",
    "kimi_vl_before",
    "resolve_hunyuan_cla_map",
    "resolve_minimax_attn_types",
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


# ---------------------------------------------------------------------------
# Moonlight / Kimi-VL text backbone (MLA + MoE)
# ---------------------------------------------------------------------------

def _moonlight_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=50000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("n_routed_experts") is not None:
        out["num_experts"] = out["n_routed_experts"]
    if out.get("num_shared_experts") is None and out.get("n_shared_experts") is not None:
        out["num_shared_experts"] = out["n_shared_experts"]
    return out


def kimi_vl_before(config: Mapping[str, Any]) -> dict[str, Any]:
    """Lift `text_config` from a Kimi-VL multimodal config into `model_type='moonlight'`."""
    cfg = _require_mapping(config)
    text = cfg.get("text_config")
    if not isinstance(text, Mapping):
        return dict(cfg)
    merged = {**text, "model_type": "moonlight"}
    return _moonlight_before(merged)


def _moonlight_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    kv_lora = key("attention.kv_lora_rank")
    if kv_lora is not None:
        cfg["kv_lora_rank"] = int(kv_lora)
    q_lora = key("attention.q_lora_rank")
    if q_lora is not None:
        cfg["q_lora_rank"] = int(q_lora)
    return cfg


def extract_moonlight_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical MLA + MoE dimensions for Moonlight / Kimi-VL text backbones."""
    cfg = _moonlight_before(config)
    mla = extract_mla_config(cfg)
    return {
        **mla,
        "n_routed_experts": _optional_positive_int(cfg, "n_routed_experts")
        or _optional_positive_int(cfg, "num_experts", 0),
        "n_shared_experts": int(cfg.get("n_shared_experts") or cfg.get("num_shared_experts") or 0),
        "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or 0),
        "moe_intermediate_size": _optional_positive_int(cfg, "moe_intermediate_size"),
        "first_k_dense_replace": int(cfg.get("first_k_dense_replace") or 0),
        "routed_scaling_factor": float(cfg.get("routed_scaling_factor", 1.0)),
    }


def convert_moonlight_layer_weights(
    tensors: Mapping[str, ArrayLike],
    config: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Convert Moonlight / Kimi-VL MLA attention and optional MoE router weights for one layer."""
    mla_cfg = extract_moonlight_config(config)
    out = convert_mla_weights(tensors, mla_cfg, layer_idx=layer_idx)
    hf_mlp = f"model.layers.{layer_idx}.mlp."
    gguf_mlp = f"blk.{layer_idx}."
    router = _pick_tensor(tensors, (f"{hf_mlp}gate.weight", f"{gguf_mlp}ffn_gate_inp.weight"))
    if router is not None:
        out["moe_router"] = router
    return out


MOONLIGHT: Family = LLAMA._replace(
    title="Moonlight",
    arch="moonlight",
    before=_moonlight_before,
    gguf="moonlight",
    gguf_config=_moonlight_gguf_config,
)

KIMI_VL: Family = MOONLIGHT._replace(
    title="Kimi-VL",
    arch="kimi_vl",
    renamed=True,
    before=kimi_vl_before,
    gguf=None,
)


# ---------------------------------------------------------------------------
# ERNIE 4.5 / ERNIE 4.5 MoE
# ---------------------------------------------------------------------------

def _ernie45_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=500000.0, rms_norm_eps=1e-5)
    if out.get("use_bias") is not None and out.get("attention_bias") is None:
        out["attention_bias"] = bool(out["use_bias"])
    if out.get("num_experts") is None and out.get("moe_num_experts") is not None:
        out["num_experts"] = out["moe_num_experts"]
    if out.get("num_experts_per_tok") is None and out.get("moe_k") is not None:
        out["num_experts_per_tok"] = out["moe_k"]
    if out.get("num_shared_experts") is None and out.get("moe_num_shared_experts") is not None:
        out["num_shared_experts"] = out["moe_num_shared_experts"]
    return out


def _ernie45_check(config: Mapping[str, Any]) -> None:
    check(config, biased=bool(config.get("use_bias", False) or config.get("attention_bias", False)))


def extract_ernie45_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical ERNIE 4.5 / ERNIE 4.5 MoE configuration."""
    cfg = _ernie45_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    head_dim = _optional_positive_int(cfg, "head_dim", dim // n_heads)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "rope_theta": float(cfg.get("rope_theta", 500000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "use_bias": bool(cfg.get("use_bias", cfg.get("attention_bias", False))),
        "moe_num_experts": int(cfg.get("moe_num_experts") or cfg.get("num_experts") or 0),
        "moe_k": int(cfg.get("moe_k") or cfg.get("num_experts_per_tok") or 0),
        "moe_num_shared_experts": int(cfg.get("moe_num_shared_experts") or cfg.get("num_shared_experts") or 0),
        "moe_intermediate_size": _optional_positive_int(cfg, "moe_intermediate_size"),
        "moe_layer_start_index": int(cfg.get("moe_layer_start_index", 0)),
        "moe_layer_interval": _strict_int(cfg.get("moe_layer_interval", 1), "moe_layer_interval", min_value=1),
    }


def convert_ernie45_moe_weights(
    tensors: Mapping[str, ArrayLike],
    *,
    layer_idx: int = 0,
) -> dict[str, Float32Array]:
    """Map ERNIE 4.5 MoE router and shared-expert tensors (HF or GGUF names) to canonical keys."""
    hf = f"model.layers.{layer_idx}.mlp."
    gguf = f"blk.{layer_idx}."
    out: dict[str, Float32Array] = {}
    mapping = {
        "moe_router": (f"{hf}gate.weight", f"{gguf}ffn_gate_inp.weight"),
        "moe_router_bias": (f"{hf}gate.e_score_correction_bias", f"{gguf}exp_probs_b.bias"),
        "moe_shared_w1": (f"{hf}shared_experts.gate_proj.weight", f"{gguf}ffn_gate_shexp.weight"),
        "moe_shared_w2": (f"{hf}shared_experts.down_proj.weight", f"{gguf}ffn_down_shexp.weight"),
        "moe_shared_w3": (f"{hf}shared_experts.up_proj.weight", f"{gguf}ffn_up_shexp.weight"),
    }
    for key, candidates in mapping.items():
        tensor = _pick_tensor(tensors, candidates)
        if tensor is not None:
            out[key] = tensor
    return out


ERNIE45: Family = LLAMA._replace(
    title="ERNIE 4.5",
    arch="ernie4_5",
    before=_ernie45_before,
    check=_ernie45_check,
    gguf="ernie4_5",
)

ERNIE45_MOE: Family = LLAMA._replace(
    title="ERNIE 4.5 MoE",
    arch="ernie4_5_moe",
    before=_ernie45_before,
    check=_ernie45_check,
    gguf="ernie4_5-moe",
    gguf_config=_moe_gguf_base,
)


# ---------------------------------------------------------------------------
# Seed-OSS
# ---------------------------------------------------------------------------

def _seed_oss_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return _default_rope_and_eps(config, rope_theta=10000000.0, rms_norm_eps=1e-6)


def _seed_oss_check(config: Mapping[str, Any]) -> None:
    check(config, biased=bool(config.get("attention_bias", False)))


def extract_seed_oss_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Seed-OSS configuration."""
    cfg = _seed_oss_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    head_dim = _optional_positive_int(cfg, "head_dim", dim // n_heads)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1),
        "head_dim": head_dim,
        "rope_theta": float(cfg.get("rope_theta", 10000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "attention_bias": bool(cfg.get("attention_bias", False)),
        "attention_out_bias": bool(cfg.get("attention_out_bias", False)),
    }


SEED_OSS: Family = LLAMA._replace(
    title="Seed-OSS",
    arch="seed_oss",
    before=_seed_oss_before,
    check=_seed_oss_check,
    gguf="seed_oss",
)


# ---------------------------------------------------------------------------
# Hunyuan (Cross-Layer Attention / MoE)
# ---------------------------------------------------------------------------

def _hunyuan_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=1000000.0, rms_norm_eps=1e-5)
    if out.get("num_experts_per_tok") is None and out.get("moe_topk") is not None:
        raw_topk = out["moe_topk"]
        out["num_experts_per_tok"] = raw_topk[0] if isinstance(raw_topk, list) and raw_topk else raw_topk
    if out.get("num_shared_experts") is None and out.get("num_shared_expert") is not None:
        raw_shared = out["num_shared_expert"]
        out["num_shared_experts"] = raw_shared[0] if isinstance(raw_shared, list) and raw_shared else raw_shared
    return out


def resolve_hunyuan_cla_map(config: Mapping[str, Any], n_layers: int | None = None) -> list[int]:
    """Return KV source layer index per layer for Hunyuan Cross-Layer Attention (CLA).

    When `use_cla` is false (or `cla_share_factor <= 1`), each layer owns its own KV (`[0, 1, ...]`).
    Otherwise, every block of `cla_share_factor` layers shares the KV of the block's first layer.
    """
    cfg = _require_mapping(config)
    layers = _strict_int(n_layers if n_layers is not None else cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    use_cla = bool(cfg.get("use_cla", False))
    factor = _strict_int(cfg.get("cla_share_factor", 1), "cla_share_factor", min_value=1)
    if not use_cla or factor <= 1:
        return list(range(layers))
    return [(i // factor) * factor for i in range(layers)]


def extract_hunyuan_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical Hunyuan CLA / MoE configuration."""
    cfg = _hunyuan_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    cla_map = resolve_hunyuan_cla_map(cfg, n_layers)
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rope_theta": float(cfg.get("rope_theta", 1000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "use_cla": bool(cfg.get("use_cla", False)),
        "cla_share_factor": _strict_int(cfg.get("cla_share_factor", 1), "cla_share_factor", min_value=1),
        "cla_kv_sources": cla_map,
        "use_qk_norm": bool(cfg.get("use_qk_norm", False)),
        "num_experts": int(cfg.get("num_experts") or 0),
        "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or 0),
        "num_shared_experts": int(cfg.get("num_shared_experts") or 0),
    }


def _hunyuan_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    cla = key("attention.cla_share_factor")
    if cla is not None and int(cla) > 1:
        cfg["use_cla"] = True
        cfg["cla_share_factor"] = int(cla)
    return cfg


HUNYUAN: Family = LLAMA._replace(
    title="Hunyuan",
    arch="hunyuan",
    before=_hunyuan_before,
    gguf="hunyuan",
    gguf_config=_hunyuan_gguf_config,
)


# ---------------------------------------------------------------------------
# MiniMax-01 / MiniMax-M1 (Lightning Attention + Full Attention + MoE)
# ---------------------------------------------------------------------------

def _minimax_before(config: Mapping[str, Any]) -> dict[str, Any]:
    out = _default_rope_and_eps(config, rope_theta=10000000.0, rms_norm_eps=1e-5)
    if out.get("num_experts") is None and out.get("num_local_experts") is not None:
        out["num_experts"] = out["num_local_experts"]
    return out


def resolve_minimax_attn_types(config: Mapping[str, Any], n_layers: int | None = None) -> list[str]:
    """Resolve per-layer attention kind (`'lightning'` or `'full'`) for MiniMax-01 / M1.

    Hugging Face `MiniMaxText01Config` uses `attn_type_list` with `0` for Lightning Attention
    and `1` for standard softmax attention. Defaults to 7 Lightning : 1 full repeating blocks.
    """
    cfg = _require_mapping(config)
    layers = _strict_int(
        n_layers if n_layers is not None else cfg.get("num_hidden_layers", 0),
        "num_hidden_layers",
        min_value=1,
    )
    raw = cfg.get("attn_type_list")
    if isinstance(raw, list) and len(raw) == layers:
        return ["full" if int(kind) == 1 else "lightning" for kind in raw]
    raw_types = cfg.get("layer_types")
    if isinstance(raw_types, list) and len(raw_types) == layers:
        return ["full" if str(kind) in ("full", "full_attention", "softmax") else "lightning" for kind in raw_types]
    return ["full" if (i + 1) % 8 == 0 else "lightning" for i in range(layers)]


def extract_minimax_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical MiniMax-01 / M1 hybrid Lightning Attention + MoE configuration."""
    cfg = _minimax_before(config)
    dim = _strict_int(cfg.get("hidden_size", 0), "hidden_size", min_value=1)
    n_heads = _strict_int(cfg.get("num_attention_heads", 0), "num_attention_heads", min_value=1)
    n_kv_heads = _strict_int(cfg.get("num_key_value_heads", n_heads), "num_key_value_heads", min_value=1)
    n_layers = _strict_int(cfg.get("num_hidden_layers", 0), "num_hidden_layers", min_value=1)
    rotary_dim = cfg.get("rotary_dim")
    if rotary_dim is not None and not positive(rotary_dim):
        refuse(f"rotary_dim must be positive, got {rotary_dim!r}")
    return {
        "dim": dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "n_layers": n_layers,
        "head_dim": _optional_positive_int(cfg, "head_dim", dim // n_heads),
        "rotary_dim": int(rotary_dim) if rotary_dim is not None else None,
        "rope_theta": float(cfg.get("rope_theta", 10000000.0)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-5)),
        "attn_types": resolve_minimax_attn_types(cfg, n_layers),
        "num_experts": int(cfg.get("num_local_experts") or cfg.get("num_experts") or 0),
        "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or 0),
        "lightning_block_size": _strict_int(cfg.get("lightning_block_size", 256), "lightning_block_size", min_value=1),
    }


def _minimax_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _moe_gguf_base(key, tensors)
    block = key("attention.lightning_block_size")
    if block is not None:
        cfg["lightning_block_size"] = int(block)
    return cfg


MINIMAX: Family = LLAMA._replace(
    title="MiniMax",
    arch="minimax",
    before=_minimax_before,
    gguf="minimax",
    gguf_config=_minimax_gguf_config,
)
