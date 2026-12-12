"""T970.3 (hardened in T1602): Canonical Python non-hot-path setup & reference planners for next-gen architectures.

Covers MLA, Llama 4 iRoPE/chunked attention, RWKV-7 state & memory planning,
ERGO MoE routing/residual planning, Sparse Attention GPU routing thresholds,
Gated Residual stream layout, and N-gram PLE hashing & dequantization.
Zero-copy buffer interop integrates with engine.ffi_bridge.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from engine.ffi_bridge import as_zero_copy_array

DEFAULT_PLE_PRIME: Final[int] = 1_000_003

SPARSE_ATTN_GPU_THRESHOLDS: Final[dict[str, int | float]] = {
    "min_seq_len": 2048,
    "min_blocks": 32,
    "max_selected_ratio": 0.5,
}


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        if min_value == 1:
            raise ValueError(f"{name} must be positive, got {value}")
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(value: object, name: str, *, min_value: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {numeric}")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {numeric}")
    return numeric


# ---- Llama 4 (iRoPE + chunked attention) ----

def nope_temperature_scale(pos: int, floor_scale: float = 8192.0, attn_scale: float = 0.1) -> float:
    """Llama 4 NoPE temperature scaling factor at token position `pos`."""
    p = _require_int(pos, "pos", min_value=0)
    floor_s = _require_finite_float(floor_scale, "floor_scale", strictly_positive=True)
    attn_s = _require_finite_float(attn_scale, "attn_scale", min_value=0.0)
    return math.log(math.floor((p + 1) / floor_s) + 1.0) * attn_s + 1.0


def chunked_attention_start(pos: int, chunk_size: int) -> int:
    """Start position of the current local attention chunk."""
    p = _require_int(pos, "pos", min_value=0)
    c = _require_int(chunk_size, "chunk_size")
    if c <= 0:
        return 0
    return (p // c) * c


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
    n_layers = _require_int(layers, "layers", min_value=1)
    n_heads = _require_int(heads, "heads", min_value=1)
    h_dim = _require_int(head_dim, "head_dim", min_value=1)
    d_model = _require_int(dim, "dim", min_value=1)
    s_len = _require_int(seq_len, "seq_len", min_value=0)
    state_bytes_per_layer = n_heads * h_dim * h_dim * 4 + 2 * d_model * 4
    total_state_bytes = n_layers * state_bytes_per_layer
    transformer_kv_bytes = n_layers * 2 * s_len * n_heads * h_dim * 2
    return {
        "state_bytes_per_layer": state_bytes_per_layer,
        "total_state_bytes": total_state_bytes,
        "transformer_kv_bytes": transformer_kv_bytes,
        "savings_bytes": max(0, transformer_kv_bytes - total_state_bytes),
    }


def can_rewind_rwkv7_position(target_pos: int, current_pos: int, has_snapshot_at_target: bool) -> bool:
    """RWKV-7 cannot rewind without a snapshot unless resetting to 0 or staying at current_pos."""
    target = _require_int(target_pos, "target_pos", min_value=0)
    current = _require_int(current_pos, "current_pos", min_value=0)
    if target == current or target == 0:
        return True
    if target < current:
        return bool(has_snapshot_at_target)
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
    n_layers = _require_int(layers, "layers", min_value=1)
    s_len = _require_int(seq_len, "seq_len", min_value=0)
    rank = _require_int(kv_lora_rank, "kv_lora_rank", min_value=1)
    rope_dim = _require_int(qk_rope_head_dim, "qk_rope_head_dim", min_value=0)
    e_bytes = _require_int(elem_bytes, "elem_bytes", min_value=1)
    row_dim = rank + rope_dim
    bytes_per_layer = s_len * row_dim * e_bytes
    return {
        "row_dim": row_dim,
        "bytes_per_layer": bytes_per_layer,
        "total_bytes": n_layers * bytes_per_layer,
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
    s_len = _require_int(seq_len, "seq_len", min_value=0)
    b_size = _require_int(block_size, "block_size")
    t_blocks = _require_int(top_blocks, "top_blocks", min_value=0)
    if not has_webgpu:
        return {"use_gpu": False, "reason": "no_webgpu"}
    if b_size <= 0 or s_len < SPARSE_ATTN_GPU_THRESHOLDS["min_seq_len"]:
        return {"use_gpu": False, "reason": "short_sequence"}
    num_blocks = math.ceil(s_len / b_size)
    if num_blocks < SPARSE_ATTN_GPU_THRESHOLDS["min_blocks"]:
        return {"use_gpu": False, "reason": "few_blocks"}
    ratio = t_blocks / max(num_blocks, 1)
    if ratio > SPARSE_ATTN_GPU_THRESHOLDS["max_selected_ratio"]:
        return {"use_gpu": False, "reason": "dense_enough"}
    return {"use_gpu": True, "reason": "sparse_gpu_beneficial", "num_blocks": num_blocks, "selected_ratio": ratio}


# ---- ERGO MoE routing ----

def plan_ergo_routing(logits: Sequence[float], top_k: int) -> dict[str, Any]:
    """Top-k softmax routing weights for ERGO MoE layers."""
    k_req = _require_int(top_k, "top_k")
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"logits must be a 1D sequence, got shape {arr.shape}")
    if arr.size == 0 or k_req <= 0:
        return {"indices": [], "weights": []}
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits must contain only finite values")
    k = min(k_req, int(arr.size))
    order = np.argsort(-arr, kind="stable")[:k]
    top_vals = arr[order]
    shifted = top_vals - float(np.max(top_vals))
    exps = np.exp(shifted)
    weights = exps / float(np.sum(exps))
    return {"indices": [int(i) for i in order], "weights": [float(w) for w in weights]}


# ---- Gated Residual streams ----

def plan_gated_residual(*, num_streams: int, dim: int) -> dict[str, int]:
    """Compute multi-stream gated residual buffer layout."""
    streams = _require_int(num_streams, "num_streams", min_value=1)
    d = _require_int(dim, "dim", min_value=1)
    return {
        "num_streams": streams,
        "dim": d,
        "stream_elements": streams * d,
        "stream_bytes_f32": streams * d * 4,
    }


# ---- N-gram PLE (Per-Layer Embeddings) ----

def ngram_bucket(tokens: Sequence[int], n: int, buckets: int, prime: int = DEFAULT_PLE_PRIME) -> int:
    """Deterministic polynomial rolling hash matching src/runtime/forward/ngram-ple.ts."""
    order = _require_int(n, "n", min_value=0)
    n_buckets = _require_int(buckets, "buckets", min_value=1)
    p = _require_int(prime, "prime", min_value=1)
    tail = tokens[-order:] if order > 0 else ()
    h = 0
    for tok in tail:
        h = ((h * p) + (int(tok) + 1)) % n_buckets
    return h


def ple_row_stride(dim: int, quant: str) -> int:
    """Packed byte stride for a single PLE row (4-byte f32 scale + quantized payload)."""
    d = _require_int(dim, "dim", min_value=1)
    if quant == "int8":
        return 4 + d
    if quant == "int4":
        return 4 + (d + 1) // 2
    raise ValueError(f"Unsupported PLE quant: {quant}")


def dequantize_ple_row(raw_bytes: bytes | bytearray | memoryview, dim: int, quant: str) -> NDArray[np.float32]:
    """Zero-copy view dequantization of a packed PLE row using ffi_bridge."""
    required = ple_row_stride(dim, quant)
    buf = as_zero_copy_array(raw_bytes, dtype=np.uint8)
    if buf.size < required:
        raise ValueError(
            f"PLE row buffer too short: need at least {required} bytes for dim={dim} ({quant}), got {buf.size}."
        )
    scale = float(np.frombuffer(buf[:4].tobytes(), dtype=np.float32)[0])
    if not math.isfinite(scale):
        raise ValueError(f"PLE row scale must be finite, got {scale!r}.")
    if quant == "int8":
        q = buf[4 : 4 + dim].view(np.int8).astype(np.float32)
        return (q * scale).astype(np.float32, copy=False)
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
