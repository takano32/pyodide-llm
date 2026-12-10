"""T961.1.1: RWKV-7 (Goose) constant-memory RNN family definition, state layout, and weight conversion."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from convert.families.family import refuse
from convert.families.llama import LLAMA

RWKV7 = LLAMA._replace(
    title="RWKV-7",
    gguf="rwkv7",
)


def extract_rwkv7_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate RWKV-7 (Goose) dimensions and O(1) state layout from config.json."""
    dim = int(config.get("hidden_size", config.get("n_embd", 0)))
    n_layers = int(config.get("num_hidden_layers", config.get("n_layer", 0)))
    head_dim = int(config.get("head_dim", config.get("head_size", 64)))
    n_heads = int(config.get("num_attention_heads", dim // head_dim if head_dim > 0 else 0))
    vocab_size = int(config.get("vocab_size", 0))
    ffn_dim = int(config.get("intermediate_size", config.get("hidden_size_ffn", dim * 4)))
    decay_lora = int(config.get("decay_low_rank_dim", max(4, min(64, dim // 2))))
    a_lora = int(config.get("a_low_rank_dim", max(4, min(64, dim // 2))))
    g_lora = int(config.get("gate_low_rank_dim", max(4, min(64, dim // 2))))

    if dim <= 0 or n_layers <= 0 or head_dim <= 0 or n_heads <= 0:
        refuse("RWKV-7 requires positive hidden_size, num_hidden_layers, head_dim, and num_attention_heads")
    if n_heads * head_dim != dim:
        refuse(f"RWKV-7 requires num_attention_heads ({n_heads}) * head_dim ({head_dim}) == hidden_size ({dim})")
    if ffn_dim <= 0:
        refuse("RWKV-7 requires positive intermediate_size")

    state_floats_per_layer = 2 * dim + n_heads * head_dim * head_dim
    total_state_bytes = n_layers * state_floats_per_layer * 4

    return {
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "ffn_dim": ffn_dim,
        "decay_lora": decay_lora,
        "a_lora": a_lora,
        "g_lora": g_lora,
        "layer_norm_eps": float(config.get("layer_norm_eps", 1e-5)),
        "group_norm_eps": float(config.get("group_norm_eps", 64e-5)),
        "kv_cache_bytes": 0,
        "state_bytes": total_state_bytes,
        "rewindable": False,
    }


def _pick(tensors: Mapping[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    for name in candidates:
        if name in tensors:
            return np.ascontiguousarray(tensors[name], dtype=np.float32)
    return None


def _require(tensors: Mapping[str, np.ndarray], candidates: tuple[str, ...], label: str) -> np.ndarray:
    arr = _pick(tensors, candidates)
    if arr is None:
        raise KeyError(f"Missing RWKV-7 tensor {label} (tried {candidates})")
    return arr


def convert_rwkv7_layer_weights(
    tensors: Mapping[str, np.ndarray],
    rwkv_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, np.ndarray]:
    """Convert one RWKV-7 (Goose) layer's Time-Mixing and Channel-Mixing weights into canonical float32 arrays."""
    dim = int(rwkv_cfg["dim"])
    n_heads = int(rwkv_cfg["n_heads"])
    head_dim = int(rwkv_cfg["head_dim"])
    ffn_dim = int(rwkv_cfg["ffn_dim"])
    decay_lora = int(rwkv_cfg["decay_lora"])
    a_lora = int(rwkv_cfg["a_lora"])
    g_lora = int(rwkv_cfg["g_lora"])

    hf = f"blocks.{layer_idx}."
    alt = f"model.layers.{layer_idx}."

    def req(suffix: str, alt_suffix: str, shape: tuple[int, ...]) -> np.ndarray:
        arr = _require(tensors, (f"{hf}{suffix}", f"{alt}{alt_suffix}", suffix), f"layer {layer_idx} {suffix}")
        if arr.shape != shape:
            raise ValueError(f"RWKV-7 layer {layer_idx} {suffix} shape {arr.shape} != expected {shape}")
        return arr

    def opt(suffix: str, alt_suffix: str, default: np.ndarray) -> np.ndarray:
        arr = _pick(tensors, (f"{hf}{suffix}", f"{alt}{alt_suffix}", suffix))
        if arr is None:
            return np.ascontiguousarray(default, dtype=np.float32)
        if arr.shape != default.shape:
            raise ValueError(f"RWKV-7 layer {layer_idx} {suffix} shape {arr.shape} != expected {default.shape}")
        return arr

    ones_d = np.ones((dim,), dtype=np.float32)
    zeros_d = np.zeros((dim,), dtype=np.float32)

    return {
        # Pre-LayerNorms
        "ln1_w": opt("ln1.weight", "pre_norm.weight", ones_d),
        "ln1_b": opt("ln1.bias", "pre_norm.bias", zeros_d),
        "ln2_w": opt("ln2.weight", "ffn_norm.weight", ones_d),
        "ln2_b": opt("ln2.bias", "ffn_norm.bias", zeros_d),
        # Time-Mixing token shift factors
        "x_r": opt("att.x_r", "attn.x_r", np.full((dim,), 0.5, dtype=np.float32)),
        "x_w": opt("att.x_w", "attn.x_w", np.full((dim,), 0.5, dtype=np.float32)),
        "x_k": opt("att.x_k", "attn.x_k", np.full((dim,), 0.5, dtype=np.float32)),
        "x_v": opt("att.x_v", "attn.x_v", np.full((dim,), 0.5, dtype=np.float32)),
        "x_a": opt("att.x_a", "attn.x_a", np.full((dim,), 0.5, dtype=np.float32)),
        "x_g": opt("att.x_g", "attn.x_g", np.full((dim,), 0.5, dtype=np.float32)),
        # Time-Mixing projections
        "w_r": req("att.receptance.weight", "attn.r_proj.weight", (dim, dim)),
        "w_k": req("att.key.weight", "attn.k_proj.weight", (dim, dim)),
        "w_v": req("att.value.weight", "attn.v_proj.weight", (dim, dim)),
        "w_o": req("att.output.weight", "attn.o_proj.weight", (dim, dim)),
        # Decay low-rank MLP (w0 + w2 @ tanh(w1 @ xw))
        "w0": opt("att.w0", "attn.w0", zeros_d),
        "w1": req("att.w1", "attn.w1", (decay_lora, dim)),
        "w2": req("att.w2", "attn.w2", (dim, decay_lora)),
        # In-context learning rate low-rank MLP (a0 + a2 @ (a1 @ xa))
        "a0": opt("att.a0", "attn.a0", zeros_d),
        "a1": req("att.a1", "attn.a1", (a_lora, dim)),
        "a2": req("att.a2", "attn.a2", (dim, a_lora)),
        # Output gate low-rank MLP (g2 @ sigmoid(g1 @ xg))
        "g1": req("att.g1", "attn.g1", (g_lora, dim)),
        "g2": req("att.g2", "attn.g2", (dim, g_lora)),
        # Key scaling & residual bonus
        "k_k": opt("att.k_k", "attn.k_k", ones_d),
        "k_a": opt("att.k_a", "attn.k_a", ones_d),
        "r_k": opt("att.r_k", "attn.r_k", np.zeros((n_heads, head_dim), dtype=np.float32)),
        # GroupNorm per head
        "ln_x_w": opt("att.ln_x.weight", "attn.g_norm.weight", ones_d),
        "ln_x_b": opt("att.ln_x.bias", "attn.g_norm.bias", zeros_d),
        # Channel-Mixing
        "ffn_x_k": opt("ffn.x_k", "ffn.x_k", np.full((dim,), 0.5, dtype=np.float32)),
        "ffn_key": req("ffn.key.weight", "ffn.key.weight", (ffn_dim, dim)),
        "ffn_value": req("ffn.value.weight", "ffn.value.weight", (dim, ffn_dim)),
    }


def convert_rwkv7_checkpoint(
    config: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a complete RWKV-7 checkpoint into canonical engine weights + O(1) state metadata."""
    cfg = extract_rwkv7_config(config)
    dim = int(cfg["dim"])
    vocab_size = int(cfg["vocab_size"])

    emb = _require(tensors, ("emb.weight", "model.embed_tokens.weight", "token_embd.weight"), "emb.weight")
    if vocab_size > 0 and emb.shape != (vocab_size, dim):
        raise ValueError(f"RWKV-7 emb.weight shape {emb.shape} != {(vocab_size, dim)}")

    ones_d = np.ones((dim,), dtype=np.float32)
    zeros_d = np.zeros((dim,), dtype=np.float32)
    ln_out_w = _pick(tensors, ("ln_out.weight", "model.norm.weight", "output_norm.weight"))
    ln_out_b = _pick(tensors, ("ln_out.bias", "model.norm.bias", "output_norm.bias"))
    head = _pick(tensors, ("head.weight", "lm_head.weight", "output.weight"))
    if ln_out_w is None:
        ln_out_w = ones_d
    if ln_out_b is None:
        ln_out_b = zeros_d
    if head is None:
        head = emb

    layers = [convert_rwkv7_layer_weights(tensors, cfg, layer_idx=i) for i in range(int(cfg["n_layers"]))]
    return cfg, {
        "embed_tokens": emb,
        "ln_out_w": ln_out_w,
        "ln_out_b": ln_out_b,
        "head": head,
        "layers": layers,
    }
