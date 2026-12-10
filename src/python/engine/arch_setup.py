"""T970.3: Canonical Python non-hot-path setup & reference planners for next-gen architectures.

Covers MLA, Llama 4 iRoPE/chunked attention, RWKV-7 state & memory planning,
ERGO MoE routing/residual planning, Sparse Attention GPU routing thresholds,
Gated Residual stream layout, and N-gram PLE hashing & dequantization.
Zero-copy buffer interop integrates with engine.ffi_bridge.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from engine.ffi_bridge import as_zero_copy_array

DEFAULT_PLE_PRIME = 1_000_003

SPARSE_ATTN_GPU_THRESHOLDS = {
    "min_seq_len": 2048,
    "min_blocks": 32,
    "max_selected_ratio": 0.5,
}


# ---- Llama 4 (iRoPE + chunked attention) ----

def nope_temperature_scale(pos: int, floor_scale: float = 8192.0, attn_scale: float = 0.1) -> float:
    """Llama 4 NoPE temperature scaling factor at token position `pos`."""
    return math.log(math.floor((pos + 1) / floor_scale) + 1.0) * attn_scale + 1.0


def chunked_attention_start(pos: int, chunk_size: int) -> int:
    """Start position of the current local attention chunk."""
    if chunk_size <= 0:
        return 0
    return (pos // chunk_size) * chunk_size


# ---- RWKV-7 (linear state & rewind planning) ----

def estimate_rwkv7_memory(
    *,
    layers: int,
    heads: int,
    head_dim: int,
    dim: int,
    seq_len: int,
) -> dict[str, int]:
    """Compare O(1) RWKV-7 recurrent state bytes against equivalent Transformer KV cache."""
    state_bytes_per_layer = heads * head_dim * head_dim * 4 + 2 * dim * 4
    total_state_bytes = layers * state_bytes_per_layer
    transformer_kv_bytes = layers * 2 * seq_len * heads * head_dim * 2
    return {
        "state_bytes_per_layer": state_bytes_per_layer,
        "total_state_bytes": total_state_bytes,
        "transformer_kv_bytes": transformer_kv_bytes,
        "savings_bytes": max(0, transformer_kv_bytes - total_state_bytes),
    }


def can_rewind_rwkv7_position(target_pos: int, current_pos: int, has_snapshot_at_target: bool) -> bool:
    """RWKV-7 cannot rewind without a snapshot unless resetting to 0 or staying at current_pos."""
    if target_pos == current_pos or target_pos == 0:
        return True
    if target_pos < current_pos:
        return has_snapshot_at_target
    return False


# ---- MLA (Multi-Head Latent Attention) ----

def plan_mla_cache(
    *,
    layers: int,
    seq_len: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    elem_bytes: int = 2,
) -> dict[str, int]:
    """Compute compressed latent KV cache layout for MLA."""
    row_dim = kv_lora_rank + qk_rope_head_dim
    bytes_per_layer = seq_len * row_dim * elem_bytes
    return {
        "row_dim": row_dim,
        "bytes_per_layer": bytes_per_layer,
        "total_bytes": layers * bytes_per_layer,
    }


# ---- Sparse Attention routing ----

def should_use_sparse_attn_gpu(
    *,
    seq_len: int,
    block_size: int,
    top_blocks: int,
    has_webgpu: bool,
) -> dict[str, Any]:
    """Decide whether block-sparse attention should run on GPU or CPU."""
    if not has_webgpu:
        return {"use_gpu": False, "reason": "no_webgpu"}
    if block_size <= 0 or seq_len < SPARSE_ATTN_GPU_THRESHOLDS["min_seq_len"]:
        return {"use_gpu": False, "reason": "short_sequence"}
    num_blocks = math.ceil(seq_len / block_size)
    if num_blocks < SPARSE_ATTN_GPU_THRESHOLDS["min_blocks"]:
        return {"use_gpu": False, "reason": "few_blocks"}
    ratio = top_blocks / max(num_blocks, 1)
    if ratio > SPARSE_ATTN_GPU_THRESHOLDS["max_selected_ratio"]:
        return {"use_gpu": False, "reason": "dense_enough"}
    return {"use_gpu": True, "reason": "sparse_gpu_beneficial", "num_blocks": num_blocks, "selected_ratio": ratio}


# ---- ERGO MoE routing ----

def plan_ergo_routing(logits: Sequence[float], top_k: int) -> dict[str, Any]:
    """Top-k softmax routing weights for ERGO MoE layers."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.size == 0 or top_k <= 0:
        return {"indices": [], "weights": []}
    k = min(int(top_k), int(arr.size))
    order = np.argsort(-arr, kind="stable")[:k]
    top_vals = arr[order]
    shifted = top_vals - float(np.max(top_vals))
    exps = np.exp(shifted)
    weights = exps / float(np.sum(exps))
    return {"indices": [int(i) for i in order], "weights": [float(w) for w in weights]}


# ---- Gated Residual streams ----

def plan_gated_residual(*, num_streams: int, dim: int) -> dict[str, int]:
    """Compute multi-stream gated residual buffer layout."""
    if num_streams <= 0 or dim <= 0:
        raise ValueError("num_streams and dim must be positive")
    return {
        "num_streams": num_streams,
        "dim": dim,
        "stream_elements": num_streams * dim,
        "stream_bytes_f32": num_streams * dim * 4,
    }


# ---- N-gram PLE (Per-Layer Embeddings) ----

def ngram_bucket(tokens: Sequence[int], n: int, buckets: int, prime: int = DEFAULT_PLE_PRIME) -> int:
    """Deterministic polynomial rolling hash matching src/runtime/forward/ngram-ple.ts."""
    if buckets <= 0:
        raise ValueError("buckets must be positive")
    tail = tokens[-n:] if n > 0 else ()
    h = 0
    for tok in tail:
        h = ((h * prime) + (int(tok) + 1)) % buckets
    return h


def ple_row_stride(dim: int, quant: str) -> int:
    """Packed byte stride for a single PLE row (4-byte f32 scale + quantized payload)."""
    if quant == "int8":
        return 4 + dim
    if quant == "int4":
        return 4 + (dim + 1) // 2
    raise ValueError(f"Unsupported PLE quant: {quant}")


def dequantize_ple_row(raw_bytes: bytes | bytearray | memoryview, dim: int, quant: str) -> np.ndarray:
    """Zero-copy view dequantization of a packed PLE row using ffi_bridge."""
    buf = as_zero_copy_array(raw_bytes, dtype=np.uint8)
    scale = float(np.frombuffer(buf[:4].tobytes(), dtype=np.float32)[0])
    if quant == "int8":
        q = buf[4 : 4 + dim].view(np.int8).astype(np.float32)
        return q * scale
    if quant == "int4":
        packed = buf[4 : 4 + (dim + 1) // 2]
        out = np.empty(dim, dtype=np.float32)
        lo = (packed & 0x0F).astype(np.int8)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = ((packed >> 4) & 0x0F).astype(np.int8)
        hi = np.where(hi >= 8, hi - 16, hi)
        out[0::2] = lo[: len(out[0::2])] * scale
        if dim > 1:
            out[1::2] = hi[: len(out[1::2])] * scale
        return out
    raise ValueError(f"Unsupported PLE quant: {quant}")
