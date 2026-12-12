"""T1602: Resilience, boundary, and memory-invariant unit tests for engine.arch_setup."""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from engine.arch_setup import (
    can_rewind_rwkv7_position,
    chunked_attention_start,
    dequantize_ple_row,
    estimate_rwkv7_memory,
    ngram_bucket,
    nope_temperature_scale,
    plan_ergo_routing,
    plan_gated_residual,
    plan_mla_cache,
    ple_row_stride,
    should_use_sparse_attn_gpu,
)


def test_llama4_nope_and_chunked_attention_boundaries() -> None:
    assert nope_temperature_scale(0) == 1.0
    assert nope_temperature_scale(8191) > 1.0
    assert nope_temperature_scale(16384) > nope_temperature_scale(8191)

    assert chunked_attention_start(0, 128) == 0
    assert chunked_attention_start(255, 128) == 128
    assert chunked_attention_start(256, 128) == 256
    assert chunked_attention_start(50, 0) == 0
    assert chunked_attention_start(50, -8) == 0

    with pytest.raises(ValueError, match="pos"):
        nope_temperature_scale(-1)
    with pytest.raises(ValueError, match="pos"):
        nope_temperature_scale(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="floor_scale"):
        nope_temperature_scale(0, floor_scale=0.0)
    with pytest.raises(ValueError, match="floor_scale"):
        nope_temperature_scale(0, floor_scale=float("nan"))
    with pytest.raises(ValueError, match="attn_scale"):
        nope_temperature_scale(0, attn_scale=-0.1)
    with pytest.raises(ValueError, match="pos"):
        chunked_attention_start(-1, 64)


def test_rwkv7_memory_and_rewind_guards() -> None:
    zero_seq = estimate_rwkv7_memory(layers=2, heads=4, head_dim=32, dim=128, seq_len=0)
    assert zero_seq["transformer_kv_bytes"] == 0
    assert zero_seq["savings_bytes"] == 0
    assert zero_seq["total_state_bytes"] == 2 * zero_seq["state_bytes_per_layer"]

    long_seq = estimate_rwkv7_memory(layers=2, heads=4, head_dim=32, dim=128, seq_len=4096)
    assert long_seq["savings_bytes"] == long_seq["transformer_kv_bytes"] - long_seq["total_state_bytes"]
    assert long_seq["savings_bytes"] > 0

    for bad_kwargs in (
        {"layers": 0, "heads": 4, "head_dim": 32, "dim": 128, "seq_len": 16},
        {"layers": 2, "heads": 0, "head_dim": 32, "dim": 128, "seq_len": 16},
        {"layers": 2, "heads": 4, "head_dim": -1, "dim": 128, "seq_len": 16},
        {"layers": 2, "heads": 4, "head_dim": 32, "dim": 0, "seq_len": 16},
        {"layers": 2, "heads": 4, "head_dim": 32, "dim": 128, "seq_len": -1},
        {"layers": True, "heads": 4, "head_dim": 32, "dim": 128, "seq_len": 16},
    ):
        with pytest.raises(ValueError):
            estimate_rwkv7_memory(**bad_kwargs)

    assert can_rewind_rwkv7_position(0, 10, False) is True
    assert can_rewind_rwkv7_position(10, 10, False) is True
    assert can_rewind_rwkv7_position(5, 10, True) is True
    assert can_rewind_rwkv7_position(5, 10, False) is False
    assert can_rewind_rwkv7_position(12, 10, True) is False

    with pytest.raises(ValueError, match="target_pos"):
        can_rewind_rwkv7_position(-1, 10, True)
    with pytest.raises(ValueError, match="current_pos"):
        can_rewind_rwkv7_position(0, -1, True)


def test_plan_mla_cache_invariants_and_guards() -> None:
    empty = plan_mla_cache(layers=4, seq_len=0, kv_lora_rank=64, qk_rope_head_dim=0, elem_bytes=2)
    assert empty == {"row_dim": 64, "bytes_per_layer": 0, "total_bytes": 0}

    plan = plan_mla_cache(layers=4, seq_len=128, kv_lora_rank=64, qk_rope_head_dim=32, elem_bytes=2)
    assert plan["row_dim"] == 96
    assert plan["bytes_per_layer"] == 128 * 96 * 2
    assert plan["total_bytes"] == 4 * plan["bytes_per_layer"]

    for bad_kwargs in (
        {"layers": 0, "seq_len": 16, "kv_lora_rank": 64, "qk_rope_head_dim": 32},
        {"layers": 4, "seq_len": -1, "kv_lora_rank": 64, "qk_rope_head_dim": 32},
        {"layers": 4, "seq_len": 16, "kv_lora_rank": 0, "qk_rope_head_dim": 32},
        {"layers": 4, "seq_len": 16, "kv_lora_rank": 64, "qk_rope_head_dim": -1},
        {"layers": 4, "seq_len": 16, "kv_lora_rank": 64, "qk_rope_head_dim": 32, "elem_bytes": 0},
    ):
        with pytest.raises(ValueError):
            plan_mla_cache(**bad_kwargs)


def test_should_use_sparse_attn_gpu_all_branches_and_guards() -> None:
    assert should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=8, has_webgpu=False) == {
        "use_gpu": False,
        "reason": "no_webgpu",
    }
    assert should_use_sparse_attn_gpu(seq_len=1024, block_size=64, top_blocks=8, has_webgpu=True)["reason"] == "short_sequence"
    assert should_use_sparse_attn_gpu(seq_len=4096, block_size=0, top_blocks=8, has_webgpu=True)["reason"] == "short_sequence"
    assert should_use_sparse_attn_gpu(seq_len=2048, block_size=128, top_blocks=4, has_webgpu=True)["reason"] == "few_blocks"
    assert should_use_sparse_attn_gpu(seq_len=2048, block_size=64, top_blocks=17, has_webgpu=True)["reason"] == "dense_enough"

    ok = should_use_sparse_attn_gpu(seq_len=2048, block_size=64, top_blocks=16, has_webgpu=True)
    assert ok == {"use_gpu": True, "reason": "sparse_gpu_beneficial", "num_blocks": 32, "selected_ratio": 0.5}

    with pytest.raises(ValueError, match="seq_len"):
        should_use_sparse_attn_gpu(seq_len=-1, block_size=64, top_blocks=8, has_webgpu=True)
    with pytest.raises(ValueError, match="top_blocks"):
        should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=-1, has_webgpu=True)


def test_plan_ergo_routing_stability_and_guards() -> None:
    assert plan_ergo_routing([], 2) == {"indices": [], "weights": []}
    assert plan_ergo_routing([1.0, 2.0], 0) == {"indices": [], "weights": []}
    assert plan_ergo_routing([1.0, 2.0], -3) == {"indices": [], "weights": []}

    # Extreme logits remain numerically stable and weights sum to 1.0
    res = plan_ergo_routing([1000.0, 1000.0, -1000.0], 2)
    assert res["indices"] == [0, 1]
    assert math.isclose(sum(res["weights"]), 1.0, rel_tol=1e-6)
    assert math.isclose(res["weights"][0], 0.5, rel_tol=1e-6)

    # top_k larger than expert count clamps cleanly
    clamped = plan_ergo_routing([0.2, 0.8], 10)
    assert clamped["indices"] == [1, 0]
    assert math.isclose(sum(clamped["weights"]), 1.0, rel_tol=1e-6)

    with pytest.raises(ValueError, match="finite"):
        plan_ergo_routing([1.0, float("nan")], 2)
    with pytest.raises(ValueError, match="finite"):
        plan_ergo_routing([1.0, float("inf")], 2)
    with pytest.raises(ValueError, match="1D"):
        plan_ergo_routing([[1.0, 2.0]], 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        plan_ergo_routing([1.0, 2.0], True)  # type: ignore[arg-type]


def test_gated_residual_and_ngram_bucket_guards() -> None:
    plan = plan_gated_residual(num_streams=4, dim=128)
    assert plan["stream_elements"] == 512
    assert plan["stream_bytes_f32"] == 2048

    for bad_streams, bad_dim in ((0, 128), (4, 0), (-1, 128), (True, 128), (4, False)):
        with pytest.raises(ValueError):
            plan_gated_residual(num_streams=bad_streams, dim=bad_dim)

    assert ngram_bucket([1, 2, 3], n=0, buckets=16) == 0
    assert ngram_bucket([], n=3, buckets=16) == 0
    b = ngram_bucket([10, 20, 30], n=2, buckets=97)
    assert 0 <= b < 97
    assert b == ngram_bucket([999, 20, 30], n=2, buckets=97)

    with pytest.raises(ValueError, match="buckets"):
        ngram_bucket([1, 2], n=2, buckets=0)
    with pytest.raises(ValueError, match="n"):
        ngram_bucket([1, 2], n=-1, buckets=16)
    with pytest.raises(ValueError, match="prime"):
        ngram_bucket([1, 2], n=2, buckets=16, prime=0)


def test_ple_stride_and_dequantize_memory_boundaries() -> None:
    assert ple_row_stride(1, "int8") == 5
    assert ple_row_stride(1, "int4") == 5
    assert ple_row_stride(2, "int4") == 5
    assert ple_row_stride(3, "int4") == 6

    # int8 exact round-trip including signed extremes and trailing guard bytes
    scale = 0.5
    q_int8 = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
    raw_int8 = struct.pack("<f", scale) + q_int8.tobytes() + b"\xaa\xbb"
    out_int8 = dequantize_ple_row(memoryview(raw_int8), dim=5, quant="int8")
    assert out_int8.dtype == np.float32
    np.testing.assert_allclose(out_int8, q_int8.astype(np.float32) * scale)

    # int4 odd dimension (dim=3): signed nibbles lo=-8 (0x8), hi=7 (0x7), next lo=-1 (0xF)
    raw_int4 = struct.pack("<f", 2.0) + bytes([0x78, 0x0F])
    out_int4 = dequantize_ple_row(bytearray(raw_int4), dim=3, quant="int4")
    np.testing.assert_allclose(out_int4, np.array([-16.0, 14.0, -2.0], dtype=np.float32))

    # int4 dim=1 boundary
    raw_int4_1 = struct.pack("<f", 1.0) + bytes([0x05])
    np.testing.assert_allclose(dequantize_ple_row(raw_int4_1, dim=1, quant="int4"), np.array([5.0], dtype=np.float32))

    # Memory boundary errors: truncated buffers, non-finite scale, invalid dim/quant
    with pytest.raises(ValueError, match="too short"):
        dequantize_ple_row(b"", dim=1, quant="int8")
    with pytest.raises(ValueError, match="too short"):
        dequantize_ple_row(b"\x00\x00", dim=1, quant="int8")
    with pytest.raises(ValueError, match="too short"):
        dequantize_ple_row(struct.pack("<f", 1.0) + b"\x01\x02\x03", dim=4, quant="int8")
    with pytest.raises(ValueError, match="too short"):
        dequantize_ple_row(struct.pack("<f", 1.0) + b"\x01", dim=3, quant="int4")
    with pytest.raises(ValueError, match="finite"):
        dequantize_ple_row(struct.pack("<f", float("nan")) + b"\x01", dim=1, quant="int8")
    with pytest.raises(ValueError, match="finite"):
        dequantize_ple_row(struct.pack("<f", float("inf")) + b"\x01", dim=1, quant="int4")
    with pytest.raises(ValueError, match="Unsupported PLE quant"):
        ple_row_stride(4, "fp8")
    with pytest.raises(ValueError, match="dim"):
        ple_row_stride(0, "int8")
    with pytest.raises(ValueError, match="dim"):
        ple_row_stride(True, "int8")  # type: ignore[arg-type]
