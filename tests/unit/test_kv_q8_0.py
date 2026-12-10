# tests/unit/test_kv_q8_0.py (T909.3.1, T909.3.3):
# Verifies Python Q8_0 KV cache quantization, dequantization, 4,096-token memory halving,
# attention numerical parity, and Llama 3.2 / Qwen3 / Gemma 3 perplexity & memory evaluation.
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "python"))

from engine.kv_cache import (
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_SIZE,
    KVCache,
    dequantize_q8_0,
    kv_cache_bytes_estimate,
    pack_q8_0_bytes,
    quantize_q8_0,
    unpack_q8_0_bytes,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    return 1.0 if denom == 0.0 else float(np.dot(a_flat, b_flat) / denom)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def test_q8_0_quantize_dequantize_roundtrip_and_packed_bytes() -> None:
    rng = np.random.default_rng(9091)
    x = rng.standard_normal((4, 16, 128)).astype(np.float32) * 1.5
    q, s = quantize_q8_0(x)
    assert q.dtype == np.int8
    assert s.dtype == np.float16
    assert q.shape == (4, 16, 4, Q8_0_BLOCK_SIZE)
    assert s.shape == (4, 16, 4)

    restored = dequantize_q8_0(q, s)
    assert restored.shape == x.shape
    rmse = float(np.sqrt(np.mean((x - restored) ** 2)))
    assert rmse < 0.015
    assert _cosine(x, restored) > 0.9999

    packed = pack_q8_0_bytes(x)
    assert len(packed) == 4 * 16 * 4 * Q8_0_BLOCK_BYTES
    unpacked = unpack_q8_0_bytes(packed, x.shape)
    np.testing.assert_allclose(unpacked, restored, atol=0.0, rtol=0.0)


def test_q8_0_edge_cases_zeros_and_unaligned_dim() -> None:
    zeros = np.zeros((2, 64), dtype=np.float32)
    q, s = quantize_q8_0(zeros)
    assert np.all(q == 0)
    assert np.all(s == 0)
    np.testing.assert_array_equal(dequantize_q8_0(q, s), zeros)

    rng = np.random.default_rng(9092)
    odd = rng.standard_normal((3, 50)).astype(np.float32)
    q_odd, s_odd = quantize_q8_0(odd)
    restored = dequantize_q8_0(q_odd, s_odd, out_dim=50)
    assert restored.shape == (3, 50)
    assert _cosine(odd, restored) > 0.9998


def test_kv_cache_4096_memory_halving_and_attention_parity() -> None:
    """T909.3.1: 4,096-token synthetic KV cache memory halving & attention accuracy."""
    rng = np.random.default_rng(9093)
    n_layers, n_kv_heads, head_size, seq_len = 2, 4, 64, 4096
    c_fp16 = KVCache(n_layers, n_kv_heads, head_size, seq_len, mode="fp16", kv_start=256)
    c_q8 = KVCache(n_layers, n_kv_heads, head_size, seq_len, mode="q8_0", kv_start=256)

    # Populate across full 4,096 positions (including dynamic doubling growth)
    ks_all = rng.standard_normal((seq_len, n_kv_heads, head_size)).astype(np.float32) * 0.5
    vs_all = rng.standard_normal((seq_len, n_kv_heads, head_size)).astype(np.float32) * 0.5
    for pos in range(seq_len):
        c_fp16.write(0, pos, ks_all[pos], vs_all[pos])
        c_q8.write(0, pos, ks_all[pos], vs_all[pos])

    assert c_fp16.capacity == seq_len
    assert c_q8.capacity == seq_len
    fp16_bytes = c_fp16.memory_bytes()
    q8_bytes = c_q8.memory_bytes()
    assert fp16_bytes == kv_cache_bytes_estimate(n_layers, n_kv_heads, head_size, seq_len, "fp16")
    assert q8_bytes == kv_cache_bytes_estimate(n_layers, n_kv_heads, head_size, seq_len, "q8_0")
    savings = c_q8.memory_savings_vs_fp16()
    assert savings == pytest.approx(1.0 - 34.0 / 64.0, rel=1e-6)  # 46.875% reduction vs FP16
    assert q8_bytes < fp16_bytes * 0.54

    k16, v16 = c_fp16.read(0, 0, seq_len)
    k8, v8 = c_q8.read(0, 0, seq_len)
    q_vec = rng.standard_normal((n_kv_heads, 2, head_size)).astype(np.float32) * 0.5
    scale = np.float32(1.0 / math.sqrt(head_size))
    out16 = _softmax((q_vec @ k16.transpose(0, 2, 1)) * scale) @ v16
    out8 = _softmax((q_vec @ k8.transpose(0, 2, 1)) * scale) @ v8
    max_err = float(np.max(np.abs(out16 - out8)))
    cos = _cosine(out16, out8)
    assert max_err < 1.5e-2, f"4096-token attention max_err={max_err}"
    assert cos > 0.9995, f"4096-token attention cosine={cos}"


@pytest.mark.parametrize(
    ("name", "n_layers", "n_kv_heads", "head_size"),
    [
        ("Llama 3.2 1B", 16, 8, 64),
        ("Qwen3 0.6B", 28, 8, 128),
        ("Gemma 3 1B", 26, 1, 256),
    ],
)
def test_model_profiles_fp16_vs_q8_0_perplexity_and_memory(
    name: str, n_layers: int, n_kv_heads: int, head_size: int
) -> None:
    """T909.3.3: Measure FP16 vs Q8_0 KV memory savings and synthetic perplexity delta per architecture profile."""
    fp16_4k = kv_cache_bytes_estimate(n_layers, n_kv_heads, head_size, 4096, "fp16")
    q8_4k = kv_cache_bytes_estimate(n_layers, n_kv_heads, head_size, 4096, "q8_0")
    assert 1.0 - (q8_4k / fp16_4k) == pytest.approx(0.46875, rel=1e-6), name

    # Multi-step attention -> vocab logit projection to evaluate perplexity delta (FP16 vs Q8_0 KV)
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    seq_eval = 256
    vocab = 128
    kv_dim = n_kv_heads * head_size
    c16 = KVCache(1, n_kv_heads, head_size, seq_eval, mode="fp16", kv_start=seq_eval)
    c8 = KVCache(1, n_kv_heads, head_size, seq_eval, mode="q8_0", kv_start=seq_eval)
    w_cls = rng.standard_normal((vocab, kv_dim)).astype(np.float32) * (1.0 / math.sqrt(kv_dim))
    scale = np.float32(1.0 / math.sqrt(head_size))

    nll16 = 0.0
    nll8 = 0.0
    for pos in range(seq_eval):
        k = rng.standard_normal((n_kv_heads, head_size)).astype(np.float32) * 0.5
        v = rng.standard_normal((n_kv_heads, head_size)).astype(np.float32) * 0.5
        q = rng.standard_normal((n_kv_heads, 1, head_size)).astype(np.float32) * 0.5
        c16.write(0, pos, k, v)
        c8.write(0, pos, k, v)
        if pos >= 16:
            k16, v16 = c16.read(0, 0, pos + 1)
            k8, v8 = c8.read(0, 0, pos + 1)
            h16 = (_softmax((q @ k16.transpose(0, 2, 1)) * scale) @ v16).reshape(-1)
            h8 = (_softmax((q @ k8.transpose(0, 2, 1)) * scale) @ v8).reshape(-1)
            p16 = _softmax(w_cls @ h16)
            p8 = _softmax(w_cls @ h8)
            target = int(np.argmax(p16))
            nll16 -= math.log(max(float(p16[target]), 1e-12))
            nll8 -= math.log(max(float(p8[target]), 1e-12))

    steps = seq_eval - 16
    ppl16 = math.exp(nll16 / steps)
    ppl8 = math.exp(nll8 / steps)
    rel_delta = abs(ppl8 - ppl16) / ppl16
    assert rel_delta < 0.01, f"{name}: relative PPL delta too high ({rel_delta:.4%}, fp16={ppl16:.4f}, q8={ppl8:.4f})"
