"""T957.1.1: DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) family definition and weight conversion."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from convert.families.family import refuse
from convert.families.llama import LLAMA

DEEPSEEK_MLA = LLAMA._replace(
    title="DeepSeek MLA",
    gguf="deepseek2",
)


def extract_mla_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and validate DeepSeek MLA dimensions from a Hugging Face `config.json`."""
    dim = int(config.get("hidden_size", 0))
    n_heads = int(config.get("num_attention_heads", 0))
    kv_lora_rank = int(config.get("kv_lora_rank", 0))
    qk_nope_head_dim = int(config.get("qk_nope_head_dim", 0))
    qk_rope_head_dim = int(config.get("qk_rope_head_dim", 0))
    v_head_dim = int(config.get("v_head_dim", 0))
    q_lora_rank_raw = config.get("q_lora_rank")
    q_lora_rank = int(q_lora_rank_raw) if q_lora_rank_raw is not None else None

    if dim <= 0 or n_heads <= 0:
        refuse("DeepSeek MLA requires positive hidden_size and num_attention_heads")
    if kv_lora_rank <= 0 or qk_nope_head_dim <= 0 or qk_rope_head_dim <= 0 or v_head_dim <= 0:
        refuse(
            "DeepSeek MLA requires positive kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, and v_head_dim"
        )
    if qk_rope_head_dim % 2 != 0:
        refuse("DeepSeek MLA requires even qk_rope_head_dim for decoupled RoPE")
    if q_lora_rank is not None and q_lora_rank <= 0:
        refuse("DeepSeek MLA q_lora_rank must be positive when specified")

    return {
        "dim": dim,
        "n_heads": n_heads,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "q_lora_rank": q_lora_rank,
        "rope_theta": float(config.get("rope_theta", 10000.0)),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-6)),
        "max_seq_len": int(config.get("max_position_embeddings", 4096)),
    }


def _pick_tensor(tensors: Mapping[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    for name in candidates:
        if name in tensors:
            return np.asarray(tensors[name], dtype=np.float32)
    return None


def convert_mla_weights(
    tensors: Mapping[str, np.ndarray],
    mla_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, np.ndarray]:
    """Convert Hugging Face or GGUF DeepSeek MLA layer weights into canonical engine tensors.

    Handles:
    - `kv_a_proj_with_mqa` -> split into `w_dkv` `(kv_lora_rank, dim)` and `w_kr` `(qk_rope_head_dim, dim)`
    - `kv_a_layernorm` -> `kv_a_norm` `(kv_lora_rank,)`
    - `kv_b_proj` -> split per head into `w_uk` `(n_heads, qk_nope_head_dim, kv_lora_rank)` and
      `w_uv` `(n_heads, v_head_dim, kv_lora_rank)`
    - `q_proj` (direct) OR `q_a_proj` + `q_a_layernorm` + `q_b_proj` (low-rank Q)
    - `o_proj` -> `w_o` `(dim, n_heads * v_head_dim)`
    """
    dim = int(mla_cfg["dim"])
    n_heads = int(mla_cfg["n_heads"])
    kv_lora_rank = int(mla_cfg["kv_lora_rank"])
    d_nope = int(mla_cfg["qk_nope_head_dim"])
    d_rope = int(mla_cfg["qk_rope_head_dim"])
    d_v = int(mla_cfg["v_head_dim"])
    q_lora_rank = mla_cfg.get("q_lora_rank")

    hf = f"model.layers.{layer_idx}.self_attn."
    gguf = f"blk.{layer_idx}."

    kv_a = _pick_tensor(
        tensors,
        (
            f"{hf}kv_a_proj_with_mqa.weight",
            f"{gguf}attn_kv_a_mqa.weight",
            "kv_a_proj_with_mqa.weight",
        ),
    )
    if kv_a is None:
        raise KeyError(f"Missing kv_a_proj_with_mqa weight for layer {layer_idx}")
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
    )
    if kv_b is None:
        raise KeyError(f"Missing kv_b_proj weight for layer {layer_idx}")
    expected_kv_b = (n_heads * (d_nope + d_v), kv_lora_rank)
    if kv_b.shape != expected_kv_b:
        raise ValueError(f"kv_b_proj shape {kv_b.shape} != expected {expected_kv_b}")

    kv_b_heads = kv_b.reshape(n_heads, d_nope + d_v, kv_lora_rank)
    w_uk = np.ascontiguousarray(kv_b_heads[:, :d_nope, :], dtype=np.float32)
    w_uv = np.ascontiguousarray(kv_b_heads[:, d_nope:, :], dtype=np.float32)

    w_o = _pick_tensor(
        tensors,
        (
            f"{hf}o_proj.weight",
            f"{gguf}attn_output.weight",
            "o_proj.weight",
        ),
    )
    if w_o is None:
        raise KeyError(f"Missing o_proj weight for layer {layer_idx}")
    expected_wo = (dim, n_heads * d_v)
    if w_o.shape != expected_wo:
        raise ValueError(f"o_proj shape {w_o.shape} != expected {expected_wo}")

    out: dict[str, np.ndarray] = {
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
        q_a = _pick_tensor(tensors, (f"{hf}q_a_proj.weight", f"{gguf}attn_q_a.weight", "q_a_proj.weight"))
        q_b = _pick_tensor(tensors, (f"{hf}q_b_proj.weight", f"{gguf}attn_q_b.weight", "q_b_proj.weight"))
        q_norm = _pick_tensor(tensors, (f"{hf}q_a_layernorm.weight", f"{gguf}attn_q_a_norm.weight", "q_a_layernorm.weight"))
        if q_a is None or q_b is None:
            raise KeyError(f"Missing q_a_proj or q_b_proj weight for low-rank Q layer {layer_idx}")
        if q_a.shape != (int(q_lora_rank), dim):
            raise ValueError(f"q_a_proj shape {q_a.shape} != ({int(q_lora_rank)}, {dim})")
        if q_b.shape != (n_heads * q_head_dim, int(q_lora_rank)):
            raise ValueError(f"q_b_proj shape {q_b.shape} != ({n_heads * q_head_dim}, {int(q_lora_rank)})")
        if q_norm is None:
            q_norm = np.ones((int(q_lora_rank),), dtype=np.float32)
        out["w_dq"] = np.ascontiguousarray(q_a, dtype=np.float32)
        out["q_a_norm"] = np.ascontiguousarray(q_norm, dtype=np.float32)
        out["w_uq"] = np.ascontiguousarray(q_b, dtype=np.float32)
    else:
        q_proj = _pick_tensor(tensors, (f"{hf}q_proj.weight", f"{gguf}attn_q.weight", "q_proj.weight"))
        if q_proj is None:
            raise KeyError(f"Missing q_proj weight for layer {layer_idx}")
        if q_proj.shape != (n_heads * q_head_dim, dim):
            raise ValueError(f"q_proj shape {q_proj.shape} != ({n_heads * q_head_dim}, {dim})")
        out["w_q"] = np.ascontiguousarray(q_proj, dtype=np.float32)

    return out
