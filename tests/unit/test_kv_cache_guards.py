"""tests/unit/test_kv_cache_guards.py (T1636):
Unit test coverage, boundary guards, dynamic growth, rewind, and memory accounting tests
for `src/python/engine/kv_cache.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.kv_cache import KVCache, kv_cache_bytes_estimate


def test_kv_cache_init_validation_guards():
    with pytest.raises(ValueError, match="unsupported KV cache mode"):
        KVCache(2, 2, 32, 64, mode="int4")  # type: ignore[arg-type]

    for bad_kwargs in (
        {"n_layers": 0},
        {"n_kv_heads": -1},
        {"head_size": 0},
        {"seq_len": 0},
        {"block_size": 0},
        {"seq_len": True},
    ):
        kw = {"n_layers": 2, "n_kv_heads": 2, "head_size": 32, "seq_len": 64, "block_size": 32}
        kw.update(bad_kwargs)
        with pytest.raises(ValueError, match="positive integer"):
            KVCache(**kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ("fp32", "fp16", "q8_0"))
def test_kv_cache_dynamic_growth_write_read_truncate_and_memory_accounting(mode):
    rng = np.random.default_rng(1636)
    cache = KVCache(n_layers=2, n_kv_heads=2, head_size=40, seq_len=16, mode=mode, kv_start=4)
    assert cache.capacity == 4
    initial_bytes = cache.memory_bytes()
    assert initial_bytes > 0

    # Write across dynamic growth boundary (pos 0..9 -> capacity grows 4 -> 8 -> 16)
    written_k = []
    written_v = []
    for pos in range(10):
        k = rng.uniform(-1.0, 1.0, size=(2, 40)).astype(np.float32)
        v = rng.uniform(-1.0, 1.0, size=(2, 40)).astype(np.float32)
        cache.write(0, pos, k, v)
        written_k.append(k)
        written_v.append(v)

    assert cache.capacity == 16
    assert cache.memory_bytes() == cache.projected_memory_bytes(16)
    assert cache.memory_bytes() > initial_bytes

    got_k, got_v = cache.read(0, 0, 10)
    assert got_k.shape == (2, 10, 40) and got_k.dtype == np.float32
    ref_k = np.stack(written_k, axis=1)
    ref_v = np.stack(written_v, axis=1)
    tol = 1e-6 if mode == "fp32" else (2e-3 if mode == "fp16" else 2e-2)
    np.testing.assert_allclose(got_k, ref_k, atol=tol)
    np.testing.assert_allclose(got_v, ref_v, atol=tol)

    # Truncate to pos=5 zeroes [5, capacity) while preserving [0, 5)
    cache.truncate(5)
    kept_k, _ = cache.read(0, 0, 5)
    zeroed_k, zeroed_v = cache.read(0, 5, 10)
    np.testing.assert_allclose(kept_k, ref_k[:, :5, :], atol=tol)
    assert np.all(zeroed_k == 0.0) and np.all(zeroed_v == 0.0)

    # Truncate beyond capacity (<= seq_len) is a safe no-op
    cache.truncate(16)


def test_kv_cache_write_read_truncate_bounds_and_savings():
    cache = KVCache(n_layers=2, n_kv_heads=2, head_size=64, seq_len=8, mode="q8_0", kv_start=4)
    zeros = np.zeros((2, 64), dtype=np.float32)

    # Out-of-bounds layer & negative/overflow pos on write
    with pytest.raises(IndexError, match="layer"):
        cache.write(-1, 0, zeros, zeros)
    with pytest.raises(IndexError, match="layer"):
        cache.write(2, 0, zeros, zeros)
    with pytest.raises(IndexError, match="non-negative"):
        cache.write(0, -1, zeros, zeros)
    with pytest.raises(IndexError, match="exceeds seq_len"):
        cache.write(0, 8, zeros, zeros)

    # Out-of-bounds read ranges
    with pytest.raises(IndexError, match="layer"):
        cache.read(2, 0, 1)
    with pytest.raises(IndexError, match="read range"):
        cache.read(0, -1, 2)
    with pytest.raises(IndexError, match="read range"):
        cache.read(0, 3, 2)
    with pytest.raises(IndexError, match="read range"):
        cache.read(0, 0, 5)  # capacity is still 4

    # Out-of-bounds truncate
    with pytest.raises(ValueError, match="truncate position"):
        cache.truncate(-1)
    with pytest.raises(ValueError, match="truncate position"):
        cache.truncate(9)

    # Q8_0 saves ~46.875% memory vs FP16 (34 bytes vs 64 bytes per 32-elem block)
    savings = cache.memory_savings_vs_fp16()
    assert 0.45 < savings < 0.48
    assert kv_cache_bytes_estimate(2, 2, 64, 8, "fp16") > kv_cache_bytes_estimate(2, 2, 64, 8, "q8_0")
