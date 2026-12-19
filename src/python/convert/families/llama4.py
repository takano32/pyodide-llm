"""T960.1: Llama 4 (llama4_text) family definition, iRoPE/Chunked Attention config & Shared+Routed MoE weight conversion."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from convert.families.family import refuse
from convert.families.llama import GGUF_LAYER, GGUF_NAMES, LLAMA, check, gguf_config
from convert.families.moe import GGUF_MOE_LAYER, moe_defaults, moe_from_config, moe_gguf_config

LLAMA4_GGUF_LAYER = {
    **{k: v for k, v in GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    **GGUF_MOE_LAYER,
}


def _llama4_split_prefix(source: Mapping[str, Any]) -> str:
    if "model.layers.0.feed_forward.experts.0.gate_proj.weight" in source:
        return "split:feed_forward:"
    if "model.layers.0.feed_forward.router.weight" in source:
        return "feed_forward:"
    if "model.layers.0.mlp.experts.0.gate_proj.weight" in source:
        return "split:"
    return ""


def llama4_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    """Map Llama 4 checkpoint rows (both Hugging Face `feed_forward.*` and `mlp.*`/GGUF layouts)."""
    split = prefix.startswith("split:")
    rest = prefix[len("split:"):] if split else prefix
    use_ff = rest.startswith("feed_forward:")
    base = rest[len("feed_forward:"):] if use_ff else rest

    sources = dict(LLAMA.sources(d, base, rotary))
    if not d.moe:
        return sources

    for dense in ("w1", "w2", "w3"):
        sources.pop(dense, None)

    layer = base + "model.layers.{}." if not base.endswith("model.") else base + "layers.{}."
    if use_ff:
        exp = layer + ("feed_forward.experts.{}." if split else "feed_forward.experts.")
        sources.update({
            "moe_router": (layer + "feed_forward.router.weight", None),
            "moe_w1": (exp + "gate_proj.weight", None),
            "moe_w2": (exp + "down_proj.weight", None),
            "moe_w3": (exp + "up_proj.weight", None),
        })
        if d.moe["shared"] > 0:
            sources.update({
                "moe_shared_w1": (layer + "feed_forward.shared_expert.gate_proj.weight", None),
                "moe_shared_w2": (layer + "feed_forward.shared_expert.down_proj.weight", None),
                "moe_shared_w3": (layer + "feed_forward.shared_expert.up_proj.weight", None),
            })
    else:
        exp = layer + ("mlp.experts.{}." if split else "mlp.experts.")
        sources.update({
            "moe_router": (layer + "mlp.gate.weight", None),
            "moe_w1": (exp + "gate_proj.weight", None),
            "moe_w2": (exp + "down_proj.weight", None),
            "moe_w3": (exp + "up_proj.weight", None),
        })
        if d.moe["shared"] > 0:
            sources.update({
                "moe_shared_w1": (layer + "mlp.shared_expert.gate_proj.weight", None),
                "moe_shared_w2": (layer + "mlp.shared_expert.down_proj.weight", None),
                "moe_shared_w3": (layer + "mlp.shared_expert.up_proj.weight", None),
            })
    return sources


def llama4_check(config: Mapping[str, Any]) -> None:
    check(config)
    moe_from_config(config)


def llama4_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(moe_defaults(config))
    if "num_experts" not in out and "num_local_experts" in out:
        out["num_experts"] = out["num_local_experts"]
    if "moe_intermediate_size" not in out and "intermediate_size" in out:
        out["moe_intermediate_size"] = out["intermediate_size"]
    if "shared_expert_intermediate_size" not in out and out.get("intermediate_size"):
        out["shared_expert_intermediate_size"] = out["intermediate_size"]
    return out


def llama4_gguf_config(key: Any, tensors: Mapping[str, Any]) -> dict[str, Any]:
    config = moe_gguf_config(key, tensors, base_fn=gguf_config)
    chunk = key("attention.chunk_size")
    if chunk is not None:
        config["attention_chunk_size"] = int(chunk)
    return config


LLAMA4 = LLAMA._replace(
    title="Llama 4",
    arch="llama4_text",
    sources=llama4_sources,
    check=llama4_check,
    after=llama4_defaults,
    form={"moe": moe_from_config},
    prefix=_llama4_split_prefix,
    gguf="llama4",
    gguf_names=(GGUF_NAMES, "model.layers.{}.", LLAMA4_GGUF_LAYER),
    gguf_config=llama4_gguf_config,
)


def resolve_nope_layers(config: Mapping[str, Any], n_layers: int) -> list[bool]:
    """Resolve per-layer NoPE flags (`True` = NoPE global attention, `False` = RoPE chunked local attention).

    Follows Hugging Face `Llama4TextConfig`:
    - Explicit `no_rope_layers`: list of 0/1 where `0` = NoPE (no RoPE) and `1` = RoPE.
    - Otherwise `no_rope_layer_interval` (default 4): every interval-th layer `(i + 1) % interval == 0` is NoPE.
    """
    raw = config.get("no_rope_layers")
    if isinstance(raw, (list, tuple)):
        raw_seq = cast(list[Any] | tuple[Any, ...], raw)
        if len(raw_seq) > 0:
            if len(raw_seq) != n_layers:
                refuse(f"Llama 4 no_rope_layers length {len(raw_seq)} != num_hidden_layers {n_layers}")
            return [not bool(v) for v in raw_seq]
    interval = int(config.get("no_rope_layer_interval", 4))
    if interval <= 0:
        return [False] * n_layers
    return [((i + 1) % interval == 0) for i in range(n_layers)]


def resolve_moe_layers(config: Mapping[str, Any], n_layers: int) -> list[bool]:
    """Resolve per-layer MoE flags from `moe_layers` or `interleave_moe_layer_step` (default 1 = all MoE)."""
    raw = config.get("moe_layers")
    if isinstance(raw, (list, tuple)):
        raw_seq = cast(list[Any] | tuple[Any, ...], raw)
        if len(raw_seq) > 0:
            if all(isinstance(v, bool) for v in raw_seq) and len(raw_seq) == n_layers:
                return [bool(v) for v in raw_seq]
            idx_set = {int(v) for v in raw_seq}
            return [i in idx_set for i in range(n_layers)]
    step = int(config.get("interleave_moe_layer_step", 1))
    if step <= 0:
        return [False] * n_layers
    return [((i + 1) % step == 0) for i in range(n_layers)]


def extract_llama4_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate Llama 4 (`llama4_text`) config including iRoPE, Chunked Attention, and Shared+Routed MoE."""
    dim = int(config.get("hidden_size", 0))
    n_layers = int(config.get("num_hidden_layers", 0))
    n_heads = int(config.get("num_attention_heads", 0))
    n_kv_heads = int(config.get("num_key_value_heads", n_heads))
    head_dim = int(config.get("head_dim", dim // n_heads if n_heads > 0 else 0))
    vocab_size = int(config.get("vocab_size", 0))

    if dim <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        refuse("Llama 4 requires positive hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, and head_dim")
    if n_heads % n_kv_heads != 0:
        refuse("Llama 4 requires num_attention_heads divisible by num_key_value_heads")
    if head_dim % 2 != 0:
        refuse("Llama 4 requires even head_dim for RoPE layers")

    chunk_size = int(config.get("attention_chunk_size", 8192))
    if chunk_size <= 0:
        refuse("Llama 4 requires positive attention_chunk_size")

    n_experts = int(config.get("num_local_experts", config.get("num_experts", 0)))
    top_k = int(config.get("num_experts_per_tok", 1))
    expert_dim = int(config.get("moe_intermediate_size", config.get("intermediate_size", 0)))
    dense_dim = int(config.get("intermediate_size_mlp", config.get("intermediate_size", expert_dim)))
    shared_dim = int(config.get("shared_expert_intermediate_size", expert_dim))
    if n_experts < 2:
        refuse("Llama 4 requires num_local_experts >= 2")
    if top_k < 1 or top_k > n_experts:
        refuse("Llama 4 requires 1 <= num_experts_per_tok <= num_local_experts")
    if expert_dim <= 0 or shared_dim <= 0 or dense_dim <= 0:
        refuse("Llama 4 requires positive expert, shared expert, and dense MLP intermediate sizes")

    nope_layers = resolve_nope_layers(config, n_layers)
    moe_layers = resolve_moe_layers(config, n_layers)

    return {
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "max_seq_len": int(config.get("max_position_embeddings", 8192)),
        "rope_theta": float(config.get("rope_theta", 500000.0)),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-5)),
        "attention_chunk_size": chunk_size,
        "nope_layers": nope_layers,
        "use_temperature_tuning": bool(config.get("attn_temperature_tuning", config.get("use_temperature_tuning", True))),
        "floor_scale": float(config.get("floor_scale", 8192.0)),
        "attn_scale": float(config.get("attn_scale", 0.1)),
        "use_qk_norm": bool(config.get("use_qk_norm", False)),
        "n_experts": n_experts,
        "top_k": top_k,
        "expert_dim": expert_dim,
        "shared_dim": shared_dim,
        "dense_dim": dense_dim,
        "moe_layers": moe_layers,
        "router_act": str(config.get("router_act", "sigmoid")),
        "norm_topk_prob": bool(config.get("norm_topk_prob", False)),
    }


def _pick_tensor(tensors: Mapping[str, NDArray[Any]], candidates: tuple[str, ...]) -> NDArray[Any] | None:
    for name in candidates:
        if name in tensors:
            return np.ascontiguousarray(tensors[name], dtype=np.float32)
    return None


def _extract_llama4_attention_weights(
    tensors: Mapping[str, NDArray[Any]],
    *,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    layer_idx: int,
    hf: str,
    gguf: str,
) -> dict[str, Any]:
    att_norm = _pick_tensor(tensors, (f"{hf}input_layernorm.weight", f"{gguf}attn_norm.weight", "input_layernorm.weight"))
    ffn_norm = _pick_tensor(
        tensors,
        (f"{hf}post_attention_layernorm.weight", f"{gguf}ffn_norm.weight", "post_attention_layernorm.weight"),
    )
    if att_norm is None:
        att_norm = np.ones((dim,), dtype=np.float32)
    if ffn_norm is None:
        ffn_norm = np.ones((dim,), dtype=np.float32)

    wq = _pick_tensor(tensors, (f"{hf}self_attn.q_proj.weight", f"{gguf}attn_q.weight", "q_proj.weight"))
    wk = _pick_tensor(tensors, (f"{hf}self_attn.k_proj.weight", f"{gguf}attn_k.weight", "k_proj.weight"))
    wv = _pick_tensor(tensors, (f"{hf}self_attn.v_proj.weight", f"{gguf}attn_v.weight", "v_proj.weight"))
    wo = _pick_tensor(tensors, (f"{hf}self_attn.o_proj.weight", f"{gguf}attn_output.weight", "o_proj.weight"))
    if wq is None or wk is None or wv is None or wo is None:
        raise KeyError(f"Missing attention projection weights for Llama 4 layer {layer_idx}")

    if wq.shape != (n_heads * head_dim, dim):
        raise ValueError(f"q_proj shape {wq.shape} != {(n_heads * head_dim, dim)}")
    if wk.shape != (n_kv_heads * head_dim, dim):
        raise ValueError(f"k_proj shape {wk.shape} != {(n_kv_heads * head_dim, dim)}")
    if wv.shape != (n_kv_heads * head_dim, dim):
        raise ValueError(f"v_proj shape {wv.shape} != {(n_kv_heads * head_dim, dim)}")
    if wo.shape != (dim, n_heads * head_dim):
        raise ValueError(f"o_proj shape {wo.shape} != {(dim, n_heads * head_dim)}")

    return {
        "att_norm": att_norm,
        "ffn_norm": ffn_norm,
        "wq": wq,
        "wk": wk,
        "wv": wv,
        "wo": wo,
    }


def _extract_llama4_routed_experts(
    tensors: Mapping[str, NDArray[Any]],
    *,
    hf: str,
    gguf: str,
    layer_idx: int,
    n_experts: int,
    expert_dim: int,
    dim: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    fused_gate_up = _pick_tensor(
        tensors,
        (f"{hf}feed_forward.experts.gate_up_proj", f"{hf}feed_forward.experts.gate_up_proj.weight"),
    )
    fused_down = _pick_tensor(
        tensors,
        (
            f"{hf}feed_forward.experts.down_proj",
            f"{hf}feed_forward.experts.down_proj.weight",
            f"{hf}mlp.experts.down_proj.weight",
            f"{gguf}ffn_down_exps.weight",
        ),
    )
    if fused_gate_up is not None and fused_down is not None:
        # HF Llama4TextExperts stores gate_up_proj as (n_experts, dim, 2 * expert_dim) or (n_experts, 2 * expert_dim, dim)
        if fused_gate_up.shape == (n_experts, dim, 2 * expert_dim):
            fused_gate_up = np.ascontiguousarray(np.swapaxes(fused_gate_up, 1, 2), dtype=np.float32)
        if fused_gate_up.shape != (n_experts, 2 * expert_dim, dim):
            raise ValueError(f"gate_up_proj shape {fused_gate_up.shape} != {(n_experts, 2 * expert_dim, dim)}")
        expert_w1 = np.ascontiguousarray(fused_gate_up[:, :expert_dim, :], dtype=np.float32)
        expert_w3 = np.ascontiguousarray(fused_gate_up[:, expert_dim:, :], dtype=np.float32)
        if fused_down.shape == (n_experts, expert_dim, dim):
            fused_down = np.ascontiguousarray(np.swapaxes(fused_down, 1, 2), dtype=np.float32)
        if fused_down.shape != (n_experts, dim, expert_dim):
            raise ValueError(f"down_proj shape {fused_down.shape} != {(n_experts, dim, expert_dim)}")
        expert_w2 = fused_down
    else:
        fused_w1 = _pick_tensor(
            tensors,
            (f"{hf}feed_forward.experts.gate_proj.weight", f"{hf}mlp.experts.gate_proj.weight", f"{gguf}ffn_gate_exps.weight"),
        )
        fused_w3 = _pick_tensor(
            tensors,
            (f"{hf}feed_forward.experts.up_proj.weight", f"{hf}mlp.experts.up_proj.weight", f"{gguf}ffn_up_exps.weight"),
        )
        if fused_w1 is not None and fused_w3 is not None and fused_down is not None:
            expert_w1, expert_w2, expert_w3 = fused_w1, fused_down, fused_w3
        else:
            expert_w1, expert_w2, expert_w3 = _stack_split_llama4_experts(tensors, hf, layer_idx, n_experts)

    if expert_w1.shape != (n_experts, expert_dim, dim):
        raise ValueError(f"expert_w1 shape {expert_w1.shape} != {(n_experts, expert_dim, dim)}")
    if expert_w2.shape != (n_experts, dim, expert_dim):
        raise ValueError(f"expert_w2 shape {expert_w2.shape} != {(n_experts, dim, expert_dim)}")
    if expert_w3.shape != (n_experts, expert_dim, dim):
        raise ValueError(f"expert_w3 shape {expert_w3.shape} != {(n_experts, expert_dim, dim)}")
    return expert_w1, expert_w2, expert_w3


def _stack_split_llama4_experts(
    tensors: Mapping[str, NDArray[Any]],
    hf: str,
    layer_idx: int,
    n_experts: int,
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    w1_list: list[NDArray[Any]] = []
    w2_list: list[NDArray[Any]] = []
    w3_list: list[NDArray[Any]] = []
    for e in range(n_experts):
        ew1 = _pick_tensor(
            tensors,
            (f"{hf}feed_forward.experts.{e}.gate_proj.weight", f"{hf}mlp.experts.{e}.gate_proj.weight"),
        )
        ew2 = _pick_tensor(
            tensors,
            (f"{hf}feed_forward.experts.{e}.down_proj.weight", f"{hf}mlp.experts.{e}.down_proj.weight"),
        )
        ew3 = _pick_tensor(
            tensors,
            (f"{hf}feed_forward.experts.{e}.up_proj.weight", f"{hf}mlp.experts.{e}.up_proj.weight"),
        )
        if ew1 is None or ew2 is None or ew3 is None:
            raise KeyError(f"Missing routed expert {e} weights for Llama 4 layer {layer_idx}")
        w1_list.append(ew1)
        w2_list.append(ew2)
        w3_list.append(ew3)
    return (
        np.ascontiguousarray(np.stack(w1_list, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.stack(w2_list, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.stack(w3_list, axis=0), dtype=np.float32),
    )


def _extract_llama4_moe_weights(
    tensors: Mapping[str, NDArray[Any]],
    *,
    hf: str,
    gguf: str,
    layer_idx: int,
    dim: int,
    n_experts: int,
    expert_dim: int,
    shared_dim: int,
) -> dict[str, Any]:
    router = _pick_tensor(
        tensors,
        (
            f"{hf}feed_forward.router.weight",
            f"{hf}mlp.gate.weight",
            f"{gguf}ffn_gate_inp.weight",
            "router.weight",
        ),
    )
    if router is None:
        raise KeyError(f"Missing MoE router weight for Llama 4 layer {layer_idx}")
    if router.shape != (n_experts, dim):
        raise ValueError(f"router shape {router.shape} != {(n_experts, dim)}")

    expert_w1, expert_w2, expert_w3 = _extract_llama4_routed_experts(
        tensors,
        hf=hf,
        gguf=gguf,
        layer_idx=layer_idx,
        n_experts=n_experts,
        expert_dim=expert_dim,
        dim=dim,
    )

    shared_w1 = _pick_tensor(
        tensors,
        (
            f"{hf}feed_forward.shared_expert.gate_proj.weight",
            f"{hf}mlp.shared_expert.gate_proj.weight",
            f"{gguf}ffn_gate_shexp.weight",
        ),
    )
    shared_w2 = _pick_tensor(
        tensors,
        (
            f"{hf}feed_forward.shared_expert.down_proj.weight",
            f"{hf}mlp.shared_expert.down_proj.weight",
            f"{gguf}ffn_down_shexp.weight",
        ),
    )
    shared_w3 = _pick_tensor(
        tensors,
        (
            f"{hf}feed_forward.shared_expert.up_proj.weight",
            f"{hf}mlp.shared_expert.up_proj.weight",
            f"{gguf}ffn_up_shexp.weight",
        ),
    )
    if shared_w1 is None or shared_w2 is None or shared_w3 is None:
        raise KeyError(f"Missing shared expert weights for Llama 4 layer {layer_idx}")
    if shared_w1.shape != (shared_dim, dim) or shared_w2.shape != (dim, shared_dim) or shared_w3.shape != (shared_dim, dim):
        raise ValueError(f"Shared expert shapes invalid at layer {layer_idx}")

    return {
        "router_weight": router,
        "expert_w1": expert_w1,
        "expert_w2": expert_w2,
        "expert_w3": expert_w3,
        "shared_w1": shared_w1,
        "shared_w2": shared_w2,
        "shared_w3": shared_w3,
    }


def _extract_llama4_dense_ffn_weights(
    tensors: Mapping[str, NDArray[Any]],
    *,
    hf: str,
    gguf: str,
    layer_idx: int,
    dim: int,
    dense_dim: int,
) -> dict[str, Any]:
    w1 = _pick_tensor(tensors, (f"{hf}feed_forward.gate_proj.weight", f"{hf}mlp.gate_proj.weight", f"{gguf}ffn_gate.weight"))
    w2 = _pick_tensor(tensors, (f"{hf}feed_forward.down_proj.weight", f"{hf}mlp.down_proj.weight", f"{gguf}ffn_down.weight"))
    w3 = _pick_tensor(tensors, (f"{hf}feed_forward.up_proj.weight", f"{hf}mlp.up_proj.weight", f"{gguf}ffn_up.weight"))
    if w1 is None or w2 is None or w3 is None:
        raise KeyError(f"Missing dense FFN weights for Llama 4 layer {layer_idx}")
    if w1.shape != (dense_dim, dim) or w2.shape != (dim, dense_dim) or w3.shape != (dense_dim, dim):
        raise ValueError(f"Dense FFN shapes invalid at layer {layer_idx}")
    return {"w1": w1, "w2": w2, "w3": w3}


def convert_llama4_layer_weights(
    tensors: Mapping[str, NDArray[Any]],
    llama4_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, Any]:
    """Convert one Llama 4 layer's attention (iRoPE/Chunked) and Shared+Routed MoE weights into canonical tensors."""
    dim = int(llama4_cfg["dim"])
    is_nope = bool(llama4_cfg["nope_layers"][layer_idx])
    is_moe = bool(llama4_cfg["moe_layers"][layer_idx])
    hf = f"model.layers.{layer_idx}."
    gguf = f"blk.{layer_idx}."

    out: dict[str, Any] = {
        "layer_idx": layer_idx,
        "is_nope": is_nope,
        "is_moe": is_moe,
        "chunk_size": None if is_nope else int(llama4_cfg["attention_chunk_size"]),
        **_extract_llama4_attention_weights(
            tensors,
            dim=dim,
            n_heads=int(llama4_cfg["n_heads"]),
            n_kv_heads=int(llama4_cfg["n_kv_heads"]),
            head_dim=int(llama4_cfg["head_dim"]),
            layer_idx=layer_idx,
            hf=hf,
            gguf=gguf,
        ),
    }

    if is_moe:
        out.update(
            _extract_llama4_moe_weights(
                tensors,
                hf=hf,
                gguf=gguf,
                layer_idx=layer_idx,
                dim=dim,
                n_experts=int(llama4_cfg["n_experts"]),
                expert_dim=int(llama4_cfg["expert_dim"]),
                shared_dim=int(llama4_cfg["shared_dim"]),
            )
        )
    else:
        out.update(
            _extract_llama4_dense_ffn_weights(
                tensors,
                hf=hf,
                gguf=gguf,
                layer_idx=layer_idx,
                dim=dim,
                dense_dim=int(llama4_cfg["dense_dim"]),
            )
        )

    return out


def convert_llama4_checkpoint(
    config: Mapping[str, Any],
    tensors: Mapping[str, NDArray[Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a complete Llama 4 checkpoint (embedding, all layers, final norm, lm_head) for engine inference."""
    cfg = extract_llama4_config(config)
    dim = int(cfg["dim"])
    vocab_size = int(cfg["vocab_size"])

    emb = _pick_tensor(tensors, ("model.embed_tokens.weight", "token_embd.weight"))
    if emb is None:
        raise KeyError("Missing model.embed_tokens.weight in Llama 4 checkpoint")
    if vocab_size > 0 and emb.shape != (vocab_size, dim):
        raise ValueError(f"embed_tokens shape {emb.shape} != {(vocab_size, dim)}")

    final_norm = _pick_tensor(tensors, ("model.norm.weight", "output_norm.weight"))
    if final_norm is None:
        final_norm = np.ones((dim,), dtype=np.float32)

    lm_head = _pick_tensor(tensors, ("lm_head.weight", "output.weight"))
    if lm_head is None:
        lm_head = emb

    layers = [
        convert_llama4_layer_weights(tensors, cfg, layer_idx=i)
        for i in range(int(cfg["n_layers"]))
    ]
    return cfg, {
        "embed_tokens": emb,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "layers": layers,
    }
