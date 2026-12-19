"""T3160.1.1 unit tests: Python Q4_0 KV cache quantization, KVCache/snapshot wiring, VRAM reduction, and accuracy."""
from __future__ import annotations

import math

import numpy as np
import pytest
from engine.kv_cache import (
    Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_SIZE,
    Q4_0_BYTES_PER_ELEM,
    KVCache,
    check_pos0_invariants,
    dequantize_q4_0,
    deserialize_kv_snapshot,
    kv_cache_bytes_estimate,
    kv_q4_0_vram_comparison,
    pack_q4_0_bytes,
    quantize_q4_0,
    reset_pos0_state,
    serialize_kv_snapshot,
    unpack_q4_0_bytes,
)
from engine.kv_q4 import (
    kv_q4_0_attn_cpu,
    pack_q4_0_for_wgsl,
    unpack_q4_0_from_wgsl,
)
from engine.kv_q8 import (
    Q8_0_BLOCK_BYTES,
    Q8_0_BYTES_PER_ELEM,
    dequantize_q8_0,
    hybrid_kv_cache_bytes_estimate,
    quantize_q8_0,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64).reshape(-1)
    b_f = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    return float(np.dot(a_f, b_f) / denom) if denom > 0.0 else 1.0


def _error_metrics(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float, float]:
    diff = np.abs(np.asarray(ref, dtype=np.float64) - np.asarray(approx, dtype=np.float64))
    cos = _cosine_similarity(ref, approx)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(diff))
    return cos, rmse, max_abs


def _fp32_decode_attn_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    head_size: int,
    pos: int,
) -> np.ndarray:
    seq_len = pos + 1
    q_arr = np.asarray(q, dtype=np.float32).reshape(n_heads, head_size)
    k_arr = np.asarray(k, dtype=np.float32).reshape(seq_len, n_kv_heads, head_size)
    v_arr = np.asarray(v, dtype=np.float32).reshape(seq_len, n_kv_heads, head_size)
    kv_mul = n_heads // n_kv_heads
    inv_sqrt = np.float32(1.0 / math.sqrt(head_size))
    out = np.zeros((n_heads, head_size), dtype=np.float32)
    for h in range(n_heads):
        kvh = h // kv_mul
        scores = np.matmul(k_arr[:, kvh, :], q_arr[h]) * inv_sqrt
        max_s = float(np.max(scores))
        w = np.exp(scores - max_s)
        w = w / float(np.sum(w))
        out[h] = np.matmul(w.astype(np.float32), v_arr[:, kvh, :])
    return out.reshape(-1)


def test_q4_vram_reduction_vs_q8_and_fp16() -> None:
    assert Q4_0_BLOCK_SIZE == 32
    assert Q4_0_BLOCK_BYTES == 18
    assert Q4_0_BYTES_PER_ELEM == pytest.approx(18 / 32)
    assert Q8_0_BLOCK_BYTES == 34
    assert Q8_0_BYTES_PER_ELEM == pytest.approx(34 / 32)

    # 32 layers, 8 KV heads, 128 head_size, 4096 seq_len
    comp = kv_q4_0_vram_comparison(32, 8, 128, 4096)
    assert comp["q4_0_bytes"] == kv_cache_bytes_estimate(32, 8, 128, 4096, "q4_0")
    assert comp["q8_0_bytes"] == kv_cache_bytes_estimate(32, 8, 128, 4096, "q8_0")
    assert comp["fp16_bytes"] == kv_cache_bytes_estimate(32, 8, 128, 4096, "fp16")
    assert comp["fp32_bytes"] == kv_cache_bytes_estimate(32, 8, 128, 4096, "fp32")

    # 18 / 34 = 0.52941 => 47.06% VRAM reduction vs Q8_0 (~50% reduction)
    assert comp["reduction_vs_q8_0"] == pytest.approx(1.0 - 18.0 / 34.0, rel=1e-6)
    assert comp["reduction_vs_fp16"] == pytest.approx(1.0 - 18.0 / 64.0, rel=1e-6)
    assert comp["compression_vs_q8_0"] == pytest.approx(34.0 / 18.0, rel=1e-6)
    assert comp["compression_vs_fp16"] == pytest.approx(64.0 / 18.0, rel=1e-6)

    # Hybrid attention + SSM estimate also supports q4_0
    kinds = ["attention", "ssm", "attention", "conv"]
    hyb_q4 = hybrid_kv_cache_bytes_estimate(kinds, 8, 128, 1024, mode="q4_0", recurrent_state_bytes=4096)
    hyb_q8 = hybrid_kv_cache_bytes_estimate(kinds, 8, 128, 1024, mode="q8_0", recurrent_state_bytes=4096)
    assert hyb_q4["attending_layers"] == 2
    assert hyb_q4["kv_bytes"] == kv_cache_bytes_estimate(2, 8, 128, 1024, "q4_0")
    assert 1.0 - (hyb_q4["kv_bytes"] / hyb_q8["kv_bytes"]) == pytest.approx(1.0 - 18.0 / 34.0, rel=1e-6)


def test_q4_quantize_dequantize_pack_and_wgsl_parity() -> None:
    rng = np.random.default_rng(3160)
    x = rng.normal(0.0, 0.5, size=(4, 128)).astype(np.float32)

    packed_q, scales = quantize_q4_0(x)
    assert packed_q.dtype == np.uint8
    assert scales.dtype == np.float16
    assert packed_q.shape == (4, 4, 16)
    assert scales.shape == (4, 4)

    restored = dequantize_q4_0(packed_q, scales, out_dim=128)
    cos, rmse, max_abs = _error_metrics(x, restored)
    assert cos > 0.99
    assert rmse < 0.08
    assert max_abs < 0.35

    # Packed GGML bytes roundtrip matches dequantize_q4_0 bit-for-bit
    raw = pack_q4_0_bytes(x)
    assert len(raw) == 4 * 4 * Q4_0_BLOCK_BYTES
    unpacked = unpack_q4_0_bytes(raw, x.shape)
    np.testing.assert_array_equal(restored, unpacked)

    # WGSL u32 packing roundtrip matches dequantize_q4_0 bit-for-bit
    flat = x.reshape(-1)
    q_u32, s_u32 = pack_q4_0_for_wgsl(flat)
    assert q_u32.dtype == np.uint32
    assert s_u32.dtype == np.uint32
    assert q_u32.size == flat.size // 8
    assert s_u32.size == (flat.size // 32 + 1) // 2
    wgsl_deq = unpack_q4_0_from_wgsl(q_u32, s_u32, flat.size)
    np.testing.assert_array_equal(restored.reshape(-1), wgsl_deq)

    # Zero vector stays exact 0
    zeros = np.zeros(64, dtype=np.float32)
    z_q, z_s = quantize_q4_0(zeros)
    np.testing.assert_array_equal(dequantize_q4_0(z_q, z_s, out_dim=64), zeros)

    # Non-multiple-of-32 head size pads & slices cleanly
    odd_x = rng.normal(0.0, 0.4, size=(2, 40)).astype(np.float32)
    odd_raw = pack_q4_0_bytes(odd_x)
    odd_deq = unpack_q4_0_bytes(odd_raw, odd_x.shape)
    assert odd_deq.shape == odd_x.shape
    assert _cosine_similarity(odd_x, odd_deq) > 0.99

    # Non-finite input rejected
    bad = np.zeros(32, dtype=np.float32)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize_q4_0(bad)


def test_kv_cache_and_snapshot_q4_mode() -> None:
    rng = np.random.default_rng(77)
    cache_q4 = KVCache(n_layers=2, n_kv_heads=4, head_size=64, seq_len=32, mode="q4_0", kv_start=8)
    cache_q8 = KVCache(n_layers=2, n_kv_heads=4, head_size=64, seq_len=32, mode="q8_0", kv_start=8)

    # Live allocated bytes match projected 18/34 ratio vs Q8_0
    assert 1.0 - (cache_q4.memory_bytes() / cache_q8.memory_bytes()) == pytest.approx(1.0 - 18.0 / 34.0, rel=1e-6)
    assert cache_q4.memory_savings_vs_q8() == pytest.approx(1.0 - 18.0 / 34.0, rel=1e-6)
    assert cache_q4.memory_savings_vs_fp16() == pytest.approx(1.0 - 18.0 / 64.0, rel=1e-6)

    # Write across initial capacity to exercise _grow
    written_k: list[np.ndarray] = []
    written_v: list[np.ndarray] = []
    for pos in range(12):
        k = rng.normal(0.0, 0.5, size=(4, 64)).astype(np.float32)
        v = rng.normal(0.0, 0.5, size=(4, 64)).astype(np.float32)
        written_k.append(k)
        written_v.append(v)
        cache_q4.write(0, pos, k, v)
        cache_q4.write(1, pos, k, v)
    assert cache_q4.capacity == 16

    k_out, v_out = cache_q4.read(0, 0, 12)
    assert k_out.shape == (4, 12, 64)
    ref_k = np.stack(written_k, axis=1)
    ref_v = np.stack(written_v, axis=1)
    assert _cosine_similarity(ref_k, k_out) > 0.99
    assert _cosine_similarity(ref_v, v_out) > 0.99

    # Snapshot round-trip in q4_0 mode
    snap = serialize_kv_snapshot(
        [k_out, k_out],
        [v_out, v_out],
        list(range(12)),
        model_version="test-v1",
        tokenizer_hash="tok-abc",
        mode="q4_0",
    )
    header, ks, vs = deserialize_kv_snapshot(snap, expected_model_version="test-v1", expected_tokenizer_hash="tok-abc")
    assert header["mode"] == "q4_0"
    assert len(ks) == 2 and ks[0] is not None and vs[0] is not None
    assert _cosine_similarity(ref_k, ks[0]) > 0.985

    # Truncate and pos-0 invariant check
    reset_pos0_state(cache_q4)
    report = check_pos0_invariants(cache_q4, expect_post_pos0=False)
    assert report.ok and report.kv_clean


def test_q4_gqa_attention_accuracy_vs_fp32_and_q8() -> None:
    rng = np.random.default_rng(2026)
    n_heads = 8
    n_kv_heads = 2
    head_size = 128
    pos = 15
    seq_len = pos + 1

    q = rng.normal(0.0, 0.5, size=(n_heads, head_size)).astype(np.float32)
    k = rng.normal(0.0, 0.5, size=(seq_len, n_kv_heads, head_size)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(seq_len, n_kv_heads, head_size)).astype(np.float32)

    fp32_out = _fp32_decode_attn_reference(q, k, v, n_heads, n_kv_heads, head_size, pos)

    k_q4, k_s4 = quantize_q4_0(k)
    v_q4, v_s4 = quantize_q4_0(v)
    q4_out = kv_q4_0_attn_cpu(q, k_q4, k_s4, v_q4, v_s4, n_heads, n_kv_heads, head_size, pos)

    k_q8, k_s8 = quantize_q8_0(k)
    v_q8, v_s8 = quantize_q8_0(v)
    k_deq8 = dequantize_q8_0(k_q8, k_s8, out_dim=head_size)
    v_deq8 = dequantize_q8_0(v_q8, v_s8, out_dim=head_size)
    q8_out = _fp32_decode_attn_reference(q, k_deq8, v_deq8, n_heads, n_kv_heads, head_size, pos)

    cos_q4_fp32, rmse_q4_fp32, max_q4_fp32 = _error_metrics(fp32_out, q4_out)
    cos_q4_q8, rmse_q4_q8, _ = _error_metrics(q8_out, q4_out)
    cos_q8_fp32, _, _ = _error_metrics(fp32_out, q8_out)

    assert cos_q8_fp32 > 0.999
    assert cos_q4_fp32 > 0.985
    assert rmse_q4_fp32 < 0.06
    assert max_q4_fp32 < 0.25
    assert cos_q4_q8 > 0.985
    assert rmse_q4_q8 < 0.06
