"""T1588: 70B-class dry-run conversion plan precision, 64-bit byte totals, shard offset monotonicity, and overflow guards."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.plan import conversion_plan, estimate_conversion_footprint, plan_layout_summary

# Llama-3 70B architecture:
# hidden=8192, intermediate=28672, layers=80, heads=64, kv_heads=8, vocab=128256 (untied -> -128256), seq_len=8192
LLAMA3_70B_HEADER: tuple[int, int, int, int, int, int, int] = (8192, 28672, 80, 64, 8, -128256, 8192)
LLAMA3_70B_128K_HEADER: tuple[int, int, int, int, int, int, int] = (8192, 28672, 80, 64, 8, -128256, 131072)

INT32_MAX = (1 << 31) - 1
UINT32_MAX = (1 << 32) - 1
GIB = 1024 ** 3


def _expected_llama3_70b_params() -> int:
    dim, hidden, n_layers, n_heads, n_kv_heads, neg_vocab, _seq = LLAMA3_70B_HEADER
    vocab = abs(neg_vocab)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    # token_embedding + wcls (untied) + rms_final_weight
    non_layer = vocab * dim + vocab * dim + dim
    # Per layer: rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3
    per_layer = (
        dim
        + dim * dim
        + kv_dim * dim
        + kv_dim * dim
        + dim * dim
        + dim
        + hidden * dim
        + dim * hidden
        + hidden * dim
    )
    return non_layer + n_layers * per_layer


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8", "int6", "ternary", "binary"])
def test_llama3_70b_64bit_footprint_and_offset_monotonicity(dtype: str) -> None:
    est = estimate_conversion_footprint(LLAMA3_70B_HEADER, dtype)
    summary = plan_layout_summary(LLAMA3_70B_HEADER, dtype, shard_bytes=2 * GIB)

    assert est["checkpoint_bytes"] == summary["checkpoint_bytes"]
    assert est["checkpoint_bytes"] > UINT32_MAX, f"{dtype} 70B checkpoint must exceed 4 GiB"
    assert est["largest_tensor_f32_bytes"] == 128256 * 8192 * 4  # 4,202,692,608 bytes (> INT32_MAX)
    assert est["largest_tensor_f32_bytes"] > INT32_MAX
    assert est["peak_memory_bytes"] > est["checkpoint_bytes"]
    assert summary["total_parameters"] == _expected_llama3_70b_params()
    assert summary["total_parameters"] > 70_000_000_000

    # Verify tensor offsets are strictly monotonic and gap-free across 2^31 and 2^32 boundaries
    offsets = summary["tensor_offsets"]
    assert len(offsets) == est["tensor_count"]
    cursor = 28
    crossed_4gib = False
    for _name, offset, size in offsets:
        assert type(offset) is int and type(size) is int
        assert offset == cursor
        assert size >= 0
        cursor += size
        if offset > UINT32_MAX:
            crossed_4gib = True
    assert cursor == summary["checkpoint_bytes"]
    assert crossed_4gib

    # Verify 2 GiB shard offsets are monotonic and cover checkpoint_bytes exactly
    shards = summary["shard_ranges"]
    assert len(shards) >= 5
    shard_cursor = 0
    for start, length in shards:
        assert start == shard_cursor
        assert 0 < length <= 2 * GIB
        shard_cursor += length
    assert shard_cursor == summary["checkpoint_bytes"]


def test_llama3_70b_quantization_size_ordering_and_q4_k_blocks() -> None:
    sizes = {
        dtype: estimate_conversion_footprint(LLAMA3_70B_HEADER, dtype)["checkpoint_bytes"]
        for dtype in ("float32", "float16", "int8", "int6", "ternary", "binary")
    }
    assert sizes["float32"] > 260 * GIB  # ~262.8 GiB (282.2 GB)
    assert sizes["float16"] > 130 * GIB  # ~131.4 GiB (141.1 GB)
    assert sizes["float32"] > sizes["float16"] > sizes["int8"] > sizes["int6"] > sizes["ternary"] > sizes["binary"]

    # Q4_K superblocks on all linear layers with float16 base
    q4_form: dict[str, Any] = {
        "kinds": dict.fromkeys(("wq", "wk", "wv", "wo", "w1", "w2", "w3"), "Q4_K"),
    }
    q4_est = estimate_conversion_footprint(LLAMA3_70B_HEADER, "float16", q4_form)
    q4_summary = plan_layout_summary(LLAMA3_70B_HEADER, "float16", q4_form, shard_bytes=4 * GIB)
    assert q4_est["checkpoint_bytes"] == q4_summary["checkpoint_bytes"]
    assert sizes["ternary"] < q4_est["checkpoint_bytes"] < sizes["int6"]
    assert q4_est["checkpoint_bytes"] > 35 * GIB
    assert sum(length for _start, length in q4_summary["shard_ranges"]) == q4_est["checkpoint_bytes"]


def test_np_int32_header_never_overflows_on_70b_128k_context() -> None:
    np_header = tuple(np.int32(v) for v in LLAMA3_70B_128K_HEADER)

    est_py = estimate_conversion_footprint(LLAMA3_70B_128K_HEADER, "float16")
    est_np = estimate_conversion_footprint(np_header, "float16")  # type: ignore[arg-type]
    assert est_np == est_py

    # 2 (K,V) * 80 layers * 131072 seq * 8 kv_heads * 128 head_dim * 2 bytes (f16) = 42,949,672,960 bytes (40 GiB)
    expected_kv = 2 * 80 * 131072 * 8 * 128 * 2
    assert est_np["kv_cache_f16_bytes"] == expected_kv
    assert expected_kv > UINT32_MAX

    summary_py = plan_layout_summary(LLAMA3_70B_128K_HEADER, "int8")
    summary_np = plan_layout_summary(np_header, "int8")
    assert summary_np == summary_py

    plan, shapes = conversion_plan(np_header, None, "model.")
    assert len(plan) == len(shapes)
    assert all(type(d) is int and d > 0 for shape in shapes for d in shape)
    # w1 stacked across 80 layers: (80, 28672, 8192)
    assert (80, 28672, 8192) in shapes


def test_boundary_and_overflow_guards_reject_malformed_inputs() -> None:
    # Zero intermediate_size or vocab_size
    with pytest.raises(ValueError, match="Non-positive"):
        estimate_conversion_footprint((8192, 0, 80, 64, 8, -128256, 8192), "float16")
    with pytest.raises(ValueError, match="Non-positive"):
        estimate_conversion_footprint((8192, 28672, 80, 64, 8, 0, 8192), "float16")
    # Boolean values must not pass as positive ints
    with pytest.raises(ValueError, match="Expected integer"):
        estimate_conversion_footprint((True, 28672, 80, 64, 8, -128256, 8192), "float16")  # type: ignore[arg-type]
    # Invalid shard_bytes
    with pytest.raises(ValueError, match="shard_bytes"):
        plan_layout_summary(LLAMA3_70B_HEADER, "float16", shard_bytes=0)
    with pytest.raises(ValueError, match="shard_bytes"):
        plan_layout_summary(LLAMA3_70B_HEADER, "float16", shard_bytes=-1024)
    with pytest.raises(ValueError, match="Expected integer"):
        plan_layout_summary(LLAMA3_70B_HEADER, "float16", shard_bytes=True)  # type: ignore[arg-type]
