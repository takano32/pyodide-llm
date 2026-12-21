"""T957.1.1 / T1511 / T3067: DeepSeek-V2 / V3 / R1 / V3.2 Multi-Head Latent Attention (MLA) and MoE family definition and weight conversion."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, TypedDict, cast

import numpy as np
from engine.layout import mla_form, moe_form
from numpy.typing import ArrayLike, NDArray

from convert.families.family import refuse
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, LLAMA
from convert.families.moe import GGUF_MOE_LAYER, moe_gguf_config, unwrap_split


def normalize_deepseek_mla_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3156: Derive MLA `head_dim` (`qk_nope_head_dim + qk_rope_head_dim`) when `head_dim` is omitted and `q_lora_rank` is None.

    DeepSeek-V2-Lite models (e.g. DeepSeek-Coder-V2-Lite-Base) omit `head_dim` and leave `q_lora_rank` as
    `None`, so direct `q_proj.weight` has shape
    `(num_attention_heads * (qk_nope_head_dim + qk_rope_head_dim), hidden_size)` rather than
    `(hidden_size, hidden_size)`. Low-rank Q (`q_lora_rank != None`) and explicit `head_dim` configs are unchanged.
    """
    cfg = dict(config)
    if cfg.get("head_dim") is not None or cfg.get("q_lora_rank") is not None:
        return cfg
    nope = cfg.get("qk_nope_head_dim")
    rope = cfg.get("qk_rope_head_dim")
    if (
        isinstance(nope, int)
        and not isinstance(nope, bool)
        and nope > 0
        and isinstance(rope, int)
        and not isinstance(rope, bool)
        and rope > 0
    ):
        cfg["head_dim"] = nope + rope
    return cfg


DEEPSEEK_MLA_GGUF_LAYER: dict[str, str] = {
    **GGUF_LAYER,
    "attn_q_a": "self_attn.q_a_proj",
    "attn_q_a_norm": "self_attn.q_a_layernorm",
    "attn_q_b": "self_attn.q_b_proj",
    "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
    "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "attn_kv_b": "self_attn.kv_b_proj",
    **GGUF_MOE_LAYER,
    "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
    "ffn_down_shexp": "mlp.shared_experts.down_proj",
    "ffn_up_shexp": "mlp.shared_experts.up_proj",
}


def deepseek_mla_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """T3172: Extract validated FORM['mla'] when DeepSeek MLA dimensions are present in config."""
    kv_rank = config.get("kv_lora_rank")
    nope = config.get("qk_nope_head_dim")
    rope = config.get("qk_rope_head_dim")
    v_dim = config.get("v_head_dim")
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (kv_rank, nope, rope, v_dim)):
        return None
    spec: dict[str, Any] = {
        "kv_lora_rank": kv_rank,
        "qk_nope_head_dim": nope,
        "qk_rope_head_dim": rope,
        "v_head_dim": v_dim,
    }
    q_rank = config.get("q_lora_rank")
    if isinstance(q_rank, int) and not isinstance(q_rank, bool) and q_rank > 0:
        spec["q_lora_rank"] = q_rank
    return mla_form(spec)


def deepseek_moe_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """T3172: Extract validated FORM['moe'] for DeepSeek-V2/V3 hybrid dense+MoE configs."""
    experts = config.get("n_routed_experts", config.get("num_experts"))
    top_k = config.get("num_experts_per_tok")
    expert_dim = config.get("moe_intermediate_size")
    if (
        not isinstance(experts, int)
        or isinstance(experts, bool)
        or experts < 2
        or not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or not isinstance(expert_dim, int)
        or isinstance(expert_dim, bool)
        or expert_dim < 1
    ):
        return None
    raw_shared = config.get("n_shared_experts", config.get("num_shared_experts", 0))
    shared = int(raw_shared) if isinstance(raw_shared, int) and not isinstance(raw_shared, bool) and raw_shared > 0 else 0
    raw_shared_dim = config.get("shared_expert_intermediate_size")
    shared_dim = (
        int(raw_shared_dim)
        if isinstance(raw_shared_dim, int) and not isinstance(raw_shared_dim, bool) and raw_shared_dim > 0
        else (shared * expert_dim if shared > 0 else 0)
    )
    spec: dict[str, Any] = {
        "experts": experts,
        "top_k": top_k,
        "shared": shared,
        "expert_dim": expert_dim,
        "shared_dim": shared_dim,
        "norm_topk": bool(config.get("norm_topk_prob", True)),
    }
    first_k = config.get("first_k_dense_replace")
    if isinstance(first_k, int) and not isinstance(first_k, bool) and first_k > 0:
        spec["dense_layers"] = list(range(first_k))
    scoring = config.get("scoring_func")
    if isinstance(scoring, str) and scoring.strip().lower() in ("softmax", "sigmoid"):
        spec["router"] = scoring.strip().lower()
    scale = config.get("routed_scaling_factor")
    if isinstance(scale, (int, float)) and not isinstance(scale, bool) and float(scale) > 0.0:
        spec["routed_scaling_factor"] = float(scale)
    n_group = config.get("n_group")
    if isinstance(n_group, int) and not isinstance(n_group, bool) and n_group >= 1 and experts % n_group == 0:
        spec["n_group"] = n_group
        topk_group = config.get("topk_group")
        if isinstance(topk_group, int) and not isinstance(topk_group, bool) and 1 <= topk_group <= n_group:
            spec["topk_group"] = topk_group
    return moe_form(spec)


def deepseek_mla_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T3172: Read DeepSeek-V2/V3 MLA and hybrid MoE fields from GGUF metadata."""
    config = moe_gguf_config(key, tensors)
    kv_rank = key("attention.kv_lora_rank")
    q_rank = key("attention.q_lora_rank")
    rope_dim = key("rope.dimension_count")
    key_len = key("attention.key_length")
    val_len = key("attention.value_length")
    if kv_rank is not None:
        config["kv_lora_rank"] = int(kv_rank)
    if q_rank is not None:
        config["q_lora_rank"] = int(q_rank)
    if rope_dim is not None:
        config["qk_rope_head_dim"] = int(rope_dim)
        if key_len is not None and int(key_len) > int(rope_dim):
            config["qk_nope_head_dim"] = int(key_len) - int(rope_dim)
    if val_len is not None:
        config["v_head_dim"] = int(val_len)
    leading_dense = key("leading_dense_block_count")
    if leading_dense is not None:
        config["first_k_dense_replace"] = int(leading_dense)
    shared = config.get("num_shared_experts")
    expert_dim = config.get("moe_intermediate_size")
    if shared and expert_dim and not config.get("shared_expert_intermediate_size"):
        config["shared_expert_intermediate_size"] = int(shared) * int(expert_dim)
    return config


def deepseek_mla_prefix(source: Any) -> str:
    """Detect split per-expert safetensors vs fused 3D expert tensors (checking layer 0 and layer 1)."""
    if (
        "model.layers.0.mlp.experts.0.gate_proj.weight" in source
        or "model.layers.1.mlp.experts.0.gate_proj.weight" in source
    ):
        return "split:"
    return ""


def deepseek_mla_sources(d: Any, prefix: str, rotary: int) -> dict[str, Any]:
    """T3172: Source tensor mapping for DeepSeek MLA + hybrid dense/MoE checkpoints."""
    split, base = unwrap_split(prefix)
    sources = dict(LLAMA.sources(d, base, rotary))
    layer = "model.layers.{}."
    if getattr(d, "mla", None) is not None:
        sources.pop("wk", None)
        sources.pop("wv", None)
        if d.mla.get("q_lora_rank") is not None:
            sources.pop("wq", None)
            sources.update({
                "mla_q_a": (layer + "self_attn.q_a_proj.weight", None),
                "mla_q_a_norm": (layer + "self_attn.q_a_layernorm.weight", None),
                "mla_q_b": (layer + "self_attn.q_b_proj.weight", None),
            })
        sources.update({
            "mla_kv_a_mqa": (layer + "self_attn.kv_a_proj_with_mqa.weight", None),
            "mla_kv_a_norm": (layer + "self_attn.kv_a_layernorm.weight", None),
            "mla_kv_b": (layer + "self_attn.kv_b_proj.weight", None),
        })
    if d.moe is not None:
        if not d.moe.get("dense_layers"):
            for dense in ("w1", "w2", "w3"):
                sources.pop(dense, None)
        exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
        sources.update({
            "moe_router": (layer + "mlp.gate.weight", None),
            "moe_w1": (exp + "gate_proj.weight", None),
            "moe_w2": (exp + "down_proj.weight", None),
            "moe_w3": (exp + "up_proj.weight", None),
        })
        if d.moe["shared"] > 0:
            sources.update({
                "moe_shared_w1": (layer + "mlp.shared_experts.gate_proj.weight", None),
                "moe_shared_w2": (layer + "mlp.shared_experts.down_proj.weight", None),
                "moe_shared_w3": (layer + "mlp.shared_experts.up_proj.weight", None),
            })
    return sources


DEEPSEEK_MLA = LLAMA._replace(
    title="DeepSeek MLA",
    arch="deepseek_v2",
    sources=deepseek_mla_sources,
    prefix=deepseek_mla_prefix,
    form={"mla": deepseek_mla_form, "moe": deepseek_moe_form},
    gguf="deepseek2",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", DEEPSEEK_MLA_GGUF_LAYER),
    gguf_config=deepseek_mla_gguf_config,
    after=normalize_deepseek_mla_config,
)

DEEPSEEK_V3 = LLAMA._replace(
    title="DeepSeek V3",
    arch="deepseek_v3",
    sources=deepseek_mla_sources,
    prefix=deepseek_mla_prefix,
    form={"mla": deepseek_mla_form, "moe": deepseek_moe_form},
    gguf=None,
    after=normalize_deepseek_mla_config,
)


class MlaConfigDict(TypedDict):
    """Canonical DeepSeek MLA configuration extracted from `config.json`."""

    dim: int
    n_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    q_lora_rank: int | None
    rope_theta: float
    rms_norm_eps: float
    max_seq_len: int


class DeepSeekV3ConfigDict(MlaConfigDict):
    """Canonical DeepSeek-V3 / R1 / V3.2 configuration (MLA + Sigmoid Group-TopK MoE + MTP)."""

    n_layers: int
    first_k_dense_replace: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    scoring_func: str
    norm_topk_prob: bool
    num_nextn_predict_layers: int
    fp8_block_size: tuple[int, int] | None


def _parse_int(value: object, field: str, *, use_refuse: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"DeepSeek MLA {field} must be an integer, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return int(cast(int, value))


def _parse_positive_int(value: object, field: str, *, use_refuse: bool = False) -> int:
    parsed = _parse_int(value, field, use_refuse=use_refuse)
    if parsed <= 0:
        msg = f"DeepSeek MLA {field} must be positive, got {parsed}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return parsed


def _parse_non_negative_int(value: object, field: str, *, use_refuse: bool = False) -> int:
    parsed = _parse_int(value, field, use_refuse=use_refuse)
    if parsed < 0:
        msg = f"DeepSeek MLA {field} must be non-negative, got {parsed}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return parsed


def _parse_positive_float(value: object, field: str, *, use_refuse: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        msg = f"DeepSeek MLA {field} must be a finite positive number, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    parsed = float(cast(float, value))
    if not math.isfinite(parsed) or parsed <= 0.0:
        msg = f"DeepSeek MLA {field} must be a finite positive number, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return parsed


def _validate_mla_dimensions(
    *,
    dim: int,
    n_heads: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    q_lora_rank: int | None,
    use_refuse: bool = False,
) -> None:
    def _fail(msg: str) -> None:
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)

    if dim <= 0 or n_heads <= 0:
        _fail("DeepSeek MLA requires positive hidden_size and num_attention_heads")
    if kv_lora_rank <= 0 or qk_nope_head_dim <= 0 or qk_rope_head_dim <= 0 or v_head_dim <= 0:
        _fail(
            "DeepSeek MLA requires positive kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, and v_head_dim"
        )
    if qk_rope_head_dim % 2 != 0:
        _fail("DeepSeek MLA requires even qk_rope_head_dim for decoupled RoPE")
    if q_lora_rank is not None and q_lora_rank <= 0:
        _fail("DeepSeek MLA q_lora_rank must be positive when specified")


def extract_mla_config(config: Mapping[str, Any]) -> MlaConfigDict:
    """Extract and validate DeepSeek MLA dimensions from a Hugging Face `config.json`."""
    if not isinstance(cast(object, config), Mapping):
        refuse("DeepSeek MLA config must be a mapping")

    dim = _parse_int(config.get("hidden_size", 0), "hidden_size", use_refuse=True)
    n_heads = _parse_int(config.get("num_attention_heads", 0), "num_attention_heads", use_refuse=True)
    kv_lora_rank = _parse_int(config.get("kv_lora_rank", 0), "kv_lora_rank", use_refuse=True)
    qk_nope_head_dim = _parse_int(config.get("qk_nope_head_dim", 0), "qk_nope_head_dim", use_refuse=True)
    qk_rope_head_dim = _parse_int(config.get("qk_rope_head_dim", 0), "qk_rope_head_dim", use_refuse=True)
    v_head_dim = _parse_int(config.get("v_head_dim", 0), "v_head_dim", use_refuse=True)
    q_lora_rank_raw = config.get("q_lora_rank")
    q_lora_rank: int | None = (
        _parse_int(q_lora_rank_raw, "q_lora_rank", use_refuse=True) if q_lora_rank_raw is not None else None
    )

    _validate_mla_dimensions(
        dim=dim,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        use_refuse=True,
    )

    rope_theta = _parse_positive_float(config.get("rope_theta", 10000.0), "rope_theta", use_refuse=True)
    rms_norm_eps = _parse_positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps", use_refuse=True)
    max_seq_len = _parse_positive_int(
        config.get("max_position_embeddings", 4096), "max_position_embeddings", use_refuse=True
    )

    return {
        "dim": dim,
        "n_heads": n_heads,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "q_lora_rank": q_lora_rank,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "max_seq_len": max_seq_len,
    }


def _extract_fp8_block_size(config: Mapping[str, Any]) -> tuple[int, int] | None:
    qcfg = config.get("quantization_config")
    if not isinstance(qcfg, Mapping):
        return None
    qcfg_map = cast(Mapping[str, Any], qcfg)
    raw_bs = qcfg_map.get("weight_block_size")
    if raw_bs is None:
        return None
    if not isinstance(raw_bs, (list, tuple)):
        refuse(f"DeepSeek V3 quantization_config.weight_block_size must be a 2-tuple, got {raw_bs!r}")
    bs_seq = cast(list[Any] | tuple[Any, ...], raw_bs)
    if len(bs_seq) != 2:
        refuse(f"DeepSeek V3 quantization_config.weight_block_size must be a 2-tuple, got {raw_bs!r}")
    bh = _parse_positive_int(bs_seq[0], "weight_block_size[0]", use_refuse=True)
    bw = _parse_positive_int(bs_seq[1], "weight_block_size[1]", use_refuse=True)
    return (bh, bw)


def extract_deepseek_v3_config(config: Mapping[str, Any]) -> DeepSeekV3ConfigDict:
    """Extract and validate DeepSeek-V3 / R1 / V3.2 config (MLA + Sigmoid Group-TopK MoE + MTP)."""
    base = extract_mla_config(config)
    n_layers = _parse_positive_int(config.get("num_hidden_layers", 1), "num_hidden_layers", use_refuse=True)
    first_k_dense_replace = _parse_non_negative_int(
        config.get("first_k_dense_replace", 0), "first_k_dense_replace", use_refuse=True
    )
    n_routed_experts = _parse_positive_int(
        config.get("n_routed_experts", config.get("num_experts", 0)), "n_routed_experts", use_refuse=True
    )
    n_shared_experts = _parse_non_negative_int(
        config.get("n_shared_experts", 0), "n_shared_experts", use_refuse=True
    )
    num_experts_per_tok = _parse_positive_int(
        config.get("num_experts_per_tok", 8), "num_experts_per_tok", use_refuse=True
    )
    if num_experts_per_tok > n_routed_experts:
        refuse(
            f"DeepSeek V3 num_experts_per_tok ({num_experts_per_tok}) exceeds n_routed_experts ({n_routed_experts})"
        )
    moe_intermediate_size = _parse_positive_int(
        config.get("moe_intermediate_size", config.get("intermediate_size", 0)),
        "moe_intermediate_size",
        use_refuse=True,
    )
    n_group = _parse_positive_int(config.get("n_group", 1), "n_group", use_refuse=True)
    topk_group = _parse_positive_int(config.get("topk_group", n_group), "topk_group", use_refuse=True)
    if n_routed_experts % n_group != 0:
        refuse(f"DeepSeek V3 n_routed_experts ({n_routed_experts}) must be divisible by n_group ({n_group})")
    if topk_group > n_group:
        refuse(f"DeepSeek V3 topk_group ({topk_group}) must be <= n_group ({n_group})")

    routed_scaling_factor = _parse_positive_float(
        config.get("routed_scaling_factor", 1.0), "routed_scaling_factor", use_refuse=True
    )
    raw_scoring = config.get("scoring_func", "sigmoid")
    if not isinstance(raw_scoring, str) or raw_scoring.strip().lower() not in ("sigmoid", "softmax"):
        refuse(f"DeepSeek V3 scoring_func must be 'sigmoid' or 'softmax', got {raw_scoring!r}")
    scoring_func = raw_scoring.strip().lower()

    norm_topk_prob = bool(config.get("norm_topk_prob", True))
    num_nextn_predict_layers = _parse_non_negative_int(
        config.get("num_nextn_predict_layers", 0), "num_nextn_predict_layers", use_refuse=True
    )
    fp8_block_size = _extract_fp8_block_size(config)

    return {
        **base,
        "n_layers": n_layers,
        "first_k_dense_replace": first_k_dense_replace,
        "n_routed_experts": n_routed_experts,
        "n_shared_experts": n_shared_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
        "n_group": n_group,
        "topk_group": topk_group,
        "routed_scaling_factor": routed_scaling_factor,
        "scoring_func": scoring_func,
        "norm_topk_prob": norm_topk_prob,
        "num_nextn_predict_layers": num_nextn_predict_layers,
        "fp8_block_size": fp8_block_size,
    }


def is_mtp_tensor(name: str, n_layers: int) -> bool:
    """Return True if tensor `name` belongs to a trailing DeepSeek-V3 Multi-Token Prediction (MTP) layer."""
    for prefix in ("model.layers.", "blk."):
        if name.startswith(prefix):
            rest = name[len(prefix) :]
            dot = rest.find(".")
            if dot > 0 and rest[:dot].isdigit():
                return int(rest[:dot]) >= n_layers
    return ".mtp." in name or name.startswith("mtp.")


def dequant_fp8_block(
    weight: ArrayLike,
    scale_inv: ArrayLike,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> NDArray[np.float32]:
    """Dequantize a 2D FP8 block-scaled weight tensor using its `weight_scale_inv` block matrix."""
    w = np.asarray(weight, dtype=np.float32)
    s = np.asarray(scale_inv, dtype=np.float32)
    if w.ndim != 2 or s.ndim != 2:
        raise ValueError(f"Expected 2D weight and scale_inv, got {w.shape} and {s.shape}")
    bh, bw = block_size
    if bh <= 0 or bw <= 0:
        raise ValueError(f"block_size must be positive, got {block_size!r}")
    rows, cols = w.shape
    exp_s_rows = (rows + bh - 1) // bh
    exp_s_cols = (cols + bw - 1) // bw
    if s.shape != (exp_s_rows, exp_s_cols):
        raise ValueError(
            f"scale_inv shape {s.shape} does not match expected {(exp_s_rows, exp_s_cols)} "
            f"for weight {w.shape} and block_size {block_size}"
        )
    if not np.all(np.isfinite(s)):
        raise ValueError("weight_scale_inv contains non-finite values")
    expanded = np.repeat(np.repeat(s, bh, axis=0), bw, axis=1)[:rows, :cols]
    out: NDArray[np.float32] = np.ascontiguousarray(w * expanded, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Dequantized FP8 weight contains non-finite values")
    return out


def _pick_tensor(
    tensors: Mapping[str, ArrayLike],
    candidates: tuple[str, ...],
    *,
    fp8_block_size: tuple[int, int] | None = None,
) -> NDArray[np.float32] | None:
    for name in candidates:
        if name in tensors:
            raw = tensors[name]
            if cast(object, raw) is None:
                raise ValueError(f"Tensor {name!r} is None")
            try:
                arr = np.asarray(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid tensor data for {name!r}: {exc}") from exc
            if arr.dtype == np.bool_ or not (
                np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
            ):
                raise ValueError(f"Tensor {name!r} has non-numeric dtype {arr.dtype}")
            with np.errstate(over="ignore", invalid="ignore"):
                f32: NDArray[np.float32] = np.asarray(arr, dtype=np.float32)
            if not np.all(np.isfinite(f32)):
                raise ValueError(f"Tensor {name!r} contains non-finite values (NaN or Inf)")
            scale_name = f"{name}_scale_inv"
            if scale_name in tensors and cast(object, tensors[scale_name]) is not None:
                bs = fp8_block_size if fp8_block_size is not None else (128, 128)
                return dequant_fp8_block(f32, tensors[scale_name], block_size=bs)
            return f32
    return None


def convert_mla_weights(
    tensors: Mapping[str, ArrayLike],
    mla_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
    fp8_block_size: tuple[int, int] | None = None,
) -> dict[str, NDArray[np.float32]]:
    """Convert Hugging Face or GGUF DeepSeek MLA layer weights into canonical engine tensors.

    Handles:
    - `kv_a_proj_with_mqa` -> split into `w_dkv` `(kv_lora_rank, dim)` and `w_kr` `(qk_rope_head_dim, dim)`
    - `kv_a_layernorm` -> `kv_a_norm` `(kv_lora_rank,)`
    - `kv_b_proj` -> split per head into `w_uk` `(n_heads, qk_nope_head_dim, kv_lora_rank)` and
      `w_uv` `(n_heads, v_head_dim, kv_lora_rank)`
    - `q_proj` (direct) OR `q_a_proj` + `q_a_layernorm` + `q_b_proj` (low-rank Q)
    - `o_proj` -> `w_o` `(dim, n_heads * v_head_dim)`
    - Optional FP8 block scale (`*.weight_scale_inv`) dequantization
    """
    if not isinstance(cast(object, tensors), Mapping):
        raise TypeError("tensors must be a mapping")
    if not isinstance(cast(object, mla_cfg), Mapping):
        raise TypeError("mla_cfg must be a mapping")

    layer_idx_int = _parse_int(layer_idx, "layer_idx")
    if layer_idx_int < 0:
        raise ValueError(f"layer_idx must be non-negative, got {layer_idx_int}")

    required_keys = ("dim", "n_heads", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    for key in required_keys:
        if key not in mla_cfg:
            raise KeyError(f"Missing required MLA config key: {key!r}")

    dim = _parse_int(mla_cfg["dim"], "dim")
    n_heads = _parse_int(mla_cfg["n_heads"], "n_heads")
    kv_lora_rank = _parse_int(mla_cfg["kv_lora_rank"], "kv_lora_rank")
    d_nope = _parse_int(mla_cfg["qk_nope_head_dim"], "qk_nope_head_dim")
    d_rope = _parse_int(mla_cfg["qk_rope_head_dim"], "qk_rope_head_dim")
    d_v = _parse_int(mla_cfg["v_head_dim"], "v_head_dim")
    q_lora_rank_raw = mla_cfg.get("q_lora_rank")
    q_lora_rank: int | None = _parse_int(q_lora_rank_raw, "q_lora_rank") if q_lora_rank_raw is not None else None

    _validate_mla_dimensions(
        dim=dim,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=d_nope,
        qk_rope_head_dim=d_rope,
        v_head_dim=d_v,
        q_lora_rank=q_lora_rank,
    )

    hf = f"model.layers.{layer_idx_int}.self_attn."
    gguf = f"blk.{layer_idx_int}."

    kv_a = _pick_tensor(
        tensors,
        (
            f"{hf}kv_a_proj_with_mqa.weight",
            f"{gguf}attn_kv_a_mqa.weight",
            "kv_a_proj_with_mqa.weight",
        ),
        fp8_block_size=fp8_block_size,
    )
    if kv_a is None:
        raise KeyError(f"Missing kv_a_proj_with_mqa weight for layer {layer_idx_int}")
    expected_kv_a = (kv_lora_rank + d_rope, dim)
    if kv_a.shape != expected_kv_a:
        raise ValueError(f"kv_a_proj_with_mqa shape {kv_a.shape} != expected {expected_kv_a}")

    kv_a_norm = _pick_tensor(
        tensors,
        (
            f"{hf}kv_a_layernorm.weight",
            f"{gguf}attn_kv_a_norm.weight",
            "kv_a_layernorm.weight",
        ),
    )
    if kv_a_norm is None:
        kv_a_norm = np.ones((kv_lora_rank,), dtype=np.float32)
    elif kv_a_norm.shape != (kv_lora_rank,):
        raise ValueError(f"kv_a_layernorm shape {kv_a_norm.shape} != ({kv_lora_rank},)")

    kv_b = _pick_tensor(
        tensors,
        (
            f"{hf}kv_b_proj.weight",
            f"{gguf}attn_kv_b.weight",
            "kv_b_proj.weight",
        ),
        fp8_block_size=fp8_block_size,
    )
    if kv_b is None:
        raise KeyError(f"Missing kv_b_proj weight for layer {layer_idx_int}")
    expected_kv_b = (n_heads * (d_nope + d_v), kv_lora_rank)
    if kv_b.shape != expected_kv_b:
        raise ValueError(f"kv_b_proj shape {kv_b.shape} != expected {expected_kv_b}")

    kv_b_heads = kv_b.reshape(n_heads, d_nope + d_v, kv_lora_rank)
    w_uk: NDArray[np.float32] = np.ascontiguousarray(kv_b_heads[:, :d_nope, :], dtype=np.float32)
    w_uv: NDArray[np.float32] = np.ascontiguousarray(kv_b_heads[:, d_nope:, :], dtype=np.float32)

    w_o = _pick_tensor(
        tensors,
        (
            f"{hf}o_proj.weight",
            f"{gguf}attn_output.weight",
            "o_proj.weight",
        ),
        fp8_block_size=fp8_block_size,
    )
    if w_o is None:
        raise KeyError(f"Missing o_proj weight for layer {layer_idx_int}")
    expected_wo = (dim, n_heads * d_v)
    if w_o.shape != expected_wo:
        raise ValueError(f"o_proj shape {w_o.shape} != expected {expected_wo}")

    out: dict[str, NDArray[np.float32]] = {
        "w_dkv": np.ascontiguousarray(kv_a[:kv_lora_rank, :], dtype=np.float32),
        "w_kr": np.ascontiguousarray(kv_a[kv_lora_rank:, :], dtype=np.float32),
        "kv_a_norm": np.ascontiguousarray(kv_a_norm, dtype=np.float32),
        "kv_b_proj": np.ascontiguousarray(kv_b, dtype=np.float32),
        "w_uk": w_uk,
        "w_uv": w_uv,
        "w_o": np.ascontiguousarray(w_o, dtype=np.float32),
    }

    q_head_dim = d_nope + d_rope
    if q_lora_rank is not None:
        q_a = _pick_tensor(
            tensors,
            (f"{hf}q_a_proj.weight", f"{gguf}attn_q_a.weight", "q_a_proj.weight"),
            fp8_block_size=fp8_block_size,
        )
        q_b = _pick_tensor(
            tensors,
            (f"{hf}q_b_proj.weight", f"{gguf}attn_q_b.weight", "q_b_proj.weight"),
            fp8_block_size=fp8_block_size,
        )
        q_norm = _pick_tensor(
            tensors, (f"{hf}q_a_layernorm.weight", f"{gguf}attn_q_a_norm.weight", "q_a_layernorm.weight")
        )
        if q_a is None or q_b is None:
            raise KeyError(f"Missing q_a_proj or q_b_proj weight for low-rank Q layer {layer_idx_int}")
        if q_a.shape != (q_lora_rank, dim):
            raise ValueError(f"q_a_proj shape {q_a.shape} != ({q_lora_rank}, {dim})")
        if q_b.shape != (n_heads * q_head_dim, q_lora_rank):
            raise ValueError(f"q_b_proj shape {q_b.shape} != ({n_heads * q_head_dim}, {q_lora_rank})")
        if q_norm is None:
            q_norm = np.ones((q_lora_rank,), dtype=np.float32)
        elif q_norm.shape != (q_lora_rank,):
            raise ValueError(f"q_a_layernorm shape {q_norm.shape} != ({q_lora_rank},)")
        out["w_dq"] = np.ascontiguousarray(q_a, dtype=np.float32)
        out["q_a_norm"] = np.ascontiguousarray(q_norm, dtype=np.float32)
        out["w_uq"] = np.ascontiguousarray(q_b, dtype=np.float32)
    else:
        q_proj = _pick_tensor(
            tensors,
            (f"{hf}q_proj.weight", f"{gguf}attn_q.weight", "q_proj.weight"),
            fp8_block_size=fp8_block_size,
        )
        if q_proj is None:
            raise KeyError(f"Missing q_proj weight for layer {layer_idx_int}")
        if q_proj.shape != (n_heads * q_head_dim, dim):
            raise ValueError(f"q_proj shape {q_proj.shape} != ({n_heads * q_head_dim}, {dim})")
        out["w_q"] = np.ascontiguousarray(q_proj, dtype=np.float32)

    return out


def convert_deepseek_v3_layer_weights(
    tensors: Mapping[str, ArrayLike],
    v3_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, NDArray[np.float32]] | None:
    """Convert a single DeepSeek-V3 / R1 / V3.2 layer (MLA + Sigmoid Group-TopK MoE + shared experts).

    Returns `None` for trailing MTP (Multi-Token Prediction) layers where `layer_idx >= n_layers`,
    so callers can safely skip them during conversion.
    """
    layer_idx_int = _parse_non_negative_int(layer_idx, "layer_idx")
    n_layers = _parse_positive_int(v3_cfg["n_layers"], "n_layers")
    if layer_idx_int >= n_layers:
        return None

    fp8_block_size = v3_cfg.get("fp8_block_size")
    out = convert_mla_weights(tensors, v3_cfg, layer_idx=layer_idx_int, fp8_block_size=fp8_block_size)

    dim = _parse_positive_int(v3_cfg["dim"], "dim")
    n_experts = _parse_positive_int(v3_cfg["n_routed_experts"], "n_routed_experts")
    n_shared = _parse_non_negative_int(v3_cfg.get("n_shared_experts", 0), "n_shared_experts")
    moe_h = _parse_positive_int(v3_cfg["moe_intermediate_size"], "moe_intermediate_size")

    hf = f"model.layers.{layer_idx_int}."
    gguf = f"blk.{layer_idx_int}."

    router_w = _pick_tensor(
        tensors,
        (f"{hf}mlp.gate.weight", f"{gguf}ffn_gate_inp.weight"),
        fp8_block_size=fp8_block_size,
    )
    if router_w is None:
        raise KeyError(f"Missing MoE router gate.weight for layer {layer_idx_int}")
    if router_w.shape != (n_experts, dim):
        raise ValueError(f"router gate.weight shape {router_w.shape} != ({n_experts}, {dim})")
    out["moe_router"] = np.ascontiguousarray(router_w, dtype=np.float32)

    router_bias = _pick_tensor(
        tensors,
        (
            f"{hf}mlp.gate.e_score_correction_bias",
            f"{gguf}exp_probs_b.bias",
        ),
    )
    if router_bias is not None:
        if router_bias.shape != (n_experts,):
            raise ValueError(f"e_score_correction_bias shape {router_bias.shape} != ({n_experts},)")
        out["moe_router_bias"] = np.ascontiguousarray(router_bias, dtype=np.float32)

    w1_list: list[NDArray[np.float32]] = []
    w2_list: list[NDArray[np.float32]] = []
    w3_list: list[NDArray[np.float32]] = []
    for eid in range(n_experts):
        w1 = _pick_tensor(
            tensors,
            (f"{hf}mlp.experts.{eid}.gate_proj.weight",),
            fp8_block_size=fp8_block_size,
        )
        w2 = _pick_tensor(
            tensors,
            (f"{hf}mlp.experts.{eid}.down_proj.weight",),
            fp8_block_size=fp8_block_size,
        )
        w3 = _pick_tensor(
            tensors,
            (f"{hf}mlp.experts.{eid}.up_proj.weight",),
            fp8_block_size=fp8_block_size,
        )
        if w1 is None or w2 is None or w3 is None:
            raise KeyError(f"Missing expert {eid} weights for layer {layer_idx_int}")
        if w1.shape != (moe_h, dim) or w3.shape != (moe_h, dim) or w2.shape != (dim, moe_h):
            raise ValueError(
                f"Expert {eid} shapes ({w1.shape}, {w2.shape}, {w3.shape}) do not match "
                f"({moe_h}, {dim}) / ({dim}, {moe_h}) / ({moe_h}, {dim})"
            )
        w1_list.append(w1)
        w2_list.append(w2)
        w3_list.append(w3)

    out["moe_w1"] = np.ascontiguousarray(np.stack(w1_list, axis=0), dtype=np.float32)
    out["moe_w2"] = np.ascontiguousarray(np.stack(w2_list, axis=0), dtype=np.float32)
    out["moe_w3"] = np.ascontiguousarray(np.stack(w3_list, axis=0), dtype=np.float32)

    if n_shared > 0:
        shared_h = moe_h * n_shared
        sw1 = _pick_tensor(
            tensors,
            (f"{hf}mlp.shared_experts.gate_proj.weight", f"{gguf}ffn_gate_shexp.weight"),
            fp8_block_size=fp8_block_size,
        )
        sw2 = _pick_tensor(
            tensors,
            (f"{hf}mlp.shared_experts.down_proj.weight", f"{gguf}ffn_down_shexp.weight"),
            fp8_block_size=fp8_block_size,
        )
        sw3 = _pick_tensor(
            tensors,
            (f"{hf}mlp.shared_experts.up_proj.weight", f"{gguf}ffn_up_shexp.weight"),
            fp8_block_size=fp8_block_size,
        )
        if sw1 is None or sw2 is None or sw3 is None:
            raise KeyError(f"Missing shared_experts weights for layer {layer_idx_int}")
        if sw1.shape != (shared_h, dim) or sw3.shape != (shared_h, dim) or sw2.shape != (dim, shared_h):
            raise ValueError(
                f"shared_experts shapes ({sw1.shape}, {sw2.shape}, {sw3.shape}) do not match "
                f"({shared_h}, {dim}) / ({dim}, {shared_h}) / ({shared_h}, {dim})"
            )
        out["moe_shared_w1"] = np.ascontiguousarray(sw1, dtype=np.float32)
        out["moe_shared_w2"] = np.ascontiguousarray(sw2, dtype=np.float32)
        out["moe_shared_w3"] = np.ascontiguousarray(sw3, dtype=np.float32)

    return out
