# Sparse MoE families (T836.2.1): Qwen3-MoE, Mixtral, and Qwen3.5-MoE.
# Supports both fused 3D per-layer expert tensors (GGUF ffn_*_exps.weight and fused safetensors)
# and split 2D per-expert safetensors (experts.{e}.gate_proj.weight / experts.{e}.w1.weight).
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from engine.layout import moe_form

from convert.families.family import refuse
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, LLAMA, QWEN3, check, gguf_config, gguf_turned
from convert.families.qwen35 import (
    QWEN35,
    QWEN35_GGUF_LAYER,
    qwen35_gguf_config,
    qwen35_prefix,
    qwen35_sources,
)
from convert.families.qwen35 import (
    defaults as qwen35_defaults,
)
from convert.families.qwen35 import (
    language_model as qwen35_language_model,
)

GGUF_MOE_LAYER = {
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_exps": "mlp.experts.gate_proj",
    "ffn_down_exps": "mlp.experts.down_proj",
    "ffn_up_exps": "mlp.experts.up_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
}

MIXTRAL_GGUF_LAYER = {
    **{k: v for k, v in GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    "ffn_gate_inp": "block_sparse_moe.gate",
    "ffn_gate_exps": "block_sparse_moe.experts.w1",
    "ffn_down_exps": "block_sparse_moe.experts.w2",
    "ffn_up_exps": "block_sparse_moe.experts.w3",
}


def moe_from_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build validated FORM['moe'] from a normalized HF or GGUF MoE config."""
    experts = config.get("num_experts", config.get("num_local_experts"))
    top_k = config.get("num_experts_per_tok")
    expert_dim = config.get("moe_intermediate_size") or config.get("intermediate_size")
    shared_dim = int(config.get("shared_expert_intermediate_size") or 0)
    shared = int(config.get("num_shared_experts", 1 if shared_dim > 0 else 0))
    if shared == 0:
        shared_dim = 0
    norm_topk = bool(config.get("norm_topk_prob", True))
    if not isinstance(experts, int) or isinstance(experts, bool) or experts < 2:
        refuse("its config.json has no usable num_experts / num_local_experts")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1 or top_k > experts:
        refuse("its config.json has no usable num_experts_per_tok")
    if not isinstance(expert_dim, int) or isinstance(expert_dim, bool) or expert_dim < 1:
        refuse("its config.json has no usable moe_intermediate_size")
    return moe_form({
        "experts": experts,
        "top_k": top_k,
        "shared": shared,
        "expert_dim": expert_dim,
        "shared_dim": shared_dim,
        "norm_topk": norm_topk,
    })


def moe_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    """Ensure intermediate_size is populated for check_config / checkpoint_header when only moe_intermediate_size is set."""
    if not isinstance(config.get("intermediate_size"), int) or config["intermediate_size"] <= 0:
        fallback = config.get("moe_intermediate_size") or config.get("shared_expert_intermediate_size")
        if isinstance(fallback, int) and fallback > 0:
            return {**config, "intermediate_size": fallback}
    return dict(config)


def moe_check(config: Mapping[str, Any]) -> None:
    check(config)
    moe_from_config(config)


def moe_gguf_config(
    key: Callable[..., Any],
    tensors: Mapping[str, Any],
    base_fn: Callable[[Callable[..., Any], Mapping[str, Any]], dict[str, Any]] = gguf_config,
) -> dict[str, Any]:
    """Read standard + MoE keys from GGUF metadata into normalized HF config keys."""
    config = base_fn(key, tensors)
    experts = key("expert_count")
    top_k = key("expert_used_count")
    expert_dim = key("expert_feed_forward_length") or config.get("intermediate_size")
    shared = key("expert_shared_count")
    shared_dim = key("expert_shared_feed_forward_length")
    if shared is None and shared_dim:
        shared = 1
    if shared_dim is None and "blk.0.ffn_gate_shexp.weight" in tensors:
        shared = 1
        shared_dim = tensors["blk.0.ffn_gate_shexp.weight"]["shape"][0]
    if experts is not None:
        config["num_experts"] = int(experts)
    if top_k is not None:
        config["num_experts_per_tok"] = int(top_k)
    if expert_dim is not None:
        config["moe_intermediate_size"] = int(expert_dim)
        if not config.get("intermediate_size"):
            config["intermediate_size"] = int(expert_dim)
    if shared is not None:
        config["num_shared_experts"] = int(shared)
    if shared_dim is not None:
        config["shared_expert_intermediate_size"] = int(shared_dim)
    norm_topk = key("expert_weights_norm")
    if norm_topk is not None:
        config["norm_topk_prob"] = bool(norm_topk)
    return config


def moe_split_prefix(source: Any, base_prefix: str = "", split_probe: str = "model.layers.0.mlp.experts.0.gate_proj.weight") -> str:
    return f"split:{base_prefix}" if split_probe in source else base_prefix


def unwrap_split(prefix: str) -> tuple[bool, str]:
    if prefix.startswith("split:"):
        return True, prefix[len("split:"):]
    return False, prefix


def qwen3_moe_prefix(source: Any) -> str:
    return moe_split_prefix(source, "", "model.layers.0.mlp.experts.0.gate_proj.weight")


def qwen3_moe_sources(d: Any, prefix: str, rotary: Any) -> dict[str, Any]:
    split, base = unwrap_split(prefix)
    sources = dict(QWEN3.sources(d, base, rotary))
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
            "moe_shared_w1": (layer + "mlp.shared_expert.gate_proj.weight", None),
            "moe_shared_w2": (layer + "mlp.shared_expert.down_proj.weight", None),
            "moe_shared_w3": (layer + "mlp.shared_expert.up_proj.weight", None),
        })
    return sources


def mixtral_prefix(source: Any) -> str:
    return moe_split_prefix(source, "", "model.layers.0.block_sparse_moe.experts.0.w1.weight")


def mixtral_sources(d: Any, prefix: str, rotary: Any) -> dict[str, Any]:
    split, base = unwrap_split(prefix)
    sources = dict(LLAMA.sources(d, base, rotary))
    for dense in ("w1", "w2", "w3"):
        sources.pop(dense, None)
    layer = "model.layers.{}."
    exp = layer + ("block_sparse_moe.experts.{}." if split else "block_sparse_moe.experts.")
    sources.update({
        "moe_router": (layer + "block_sparse_moe.gate.weight", None),
        "moe_w1": (exp + "w1.weight", None),
        "moe_w2": (exp + "w2.weight", None),
        "moe_w3": (exp + "w3.weight", None),
    })
    return sources


def qwen35_moe_language_model(config: dict[str, Any]) -> dict[str, Any]:
    text = config.get("text_config")
    if not isinstance(text, dict):
        return config
    unwrapped = qwen35_language_model(config)
    return {**unwrapped, "model_type": "qwen3_5_moe_text"}


def qwen35_moe_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    return moe_defaults(qwen35_defaults(config))


def qwen35_moe_prefix(source: Any) -> str:
    base = qwen35_prefix(source)
    return moe_split_prefix(source, base, base + "layers.0.mlp.experts.0.gate_proj.weight")


def qwen35_moe_sources(d: Any, prefix: str, rotary: Any) -> dict[str, Any]:
    split, base = unwrap_split(prefix)
    sources = dict(qwen35_sources(d, base, rotary))
    for dense in ("w1", "w2", "w3"):
        sources.pop(dense, None)
    layer = base + "layers.{}."
    exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
    sources.update({
        "moe_router": (layer + "mlp.gate.weight", None),
        "moe_w1": (exp + "gate_proj.weight", None),
        "moe_w2": (exp + "down_proj.weight", None),
        "moe_w3": (exp + "up_proj.weight", None),
    })
    if d.moe and d.moe["shared"] > 0:
        sources.update({
            "moe_shared_w1": (layer + "mlp.shared_expert.gate_proj.weight", None),
            "moe_shared_w2": (layer + "mlp.shared_expert.down_proj.weight", None),
            "moe_shared_w3": (layer + "mlp.shared_expert.up_proj.weight", None),
        })
    return sources


def qwen35_moe_check(config: Mapping[str, Any]) -> None:
    QWEN35.check(config)
    moe_from_config(config)


def _qwen35_moe_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    return moe_gguf_config(key, tensors, base_fn=qwen35_gguf_config)


QWEN3_MOE = QWEN3._replace(
    title="Qwen3 MoE",
    sources=qwen3_moe_sources,
    check=moe_check,
    after=moe_defaults,
    form={"moe": moe_from_config},
    prefix=qwen3_moe_prefix,
    gguf="qwen3moe",
    gguf_names=(
        GGUF_NAMES,
        "model.layers.{}.",
        {**{k: v for k, v in GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")}, "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", **GGUF_MOE_LAYER},
    ),
    gguf_config=moe_gguf_config,
)

MIXTRAL = LLAMA._replace(
    title="Mixtral",
    sources=mixtral_sources,
    check=moe_check,
    after=moe_defaults,
    form={"moe": moe_from_config},
    prefix=mixtral_prefix,
    gguf="mixtral",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", MIXTRAL_GGUF_LAYER),
    gguf_config=moe_gguf_config,
    gguf_marks=gguf_turned,
)

QWEN35_MOE = QWEN35._replace(
    title="Qwen3.5 MoE",
    sources=qwen35_moe_sources,
    check=qwen35_moe_check,
    after=qwen35_moe_defaults,
    form={**QWEN35.form, "moe": moe_from_config},
    prefix=qwen35_moe_prefix,
    gguf="qwen35moe",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", {**{k: v for k, v in QWEN35_GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")}, **GGUF_MOE_LAYER}),
    gguf_config=_qwen35_moe_gguf_config,
)

QWEN35_MOE_WHOLE = QWEN35_MOE._replace(renamed=True, before=qwen35_moe_language_model, gguf=None)

_moe_split_prefix = moe_split_prefix
_unwrap_split = unwrap_split
