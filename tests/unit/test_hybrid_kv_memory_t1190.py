"""T1190: Verify accurate KV cache and O(1) recurrent state accounting for hybrid models."""
from __future__ import annotations

import pytest
from engine.kv_q8 import hybrid_kv_cache_bytes_estimate, kv_cache_bytes_estimate


def test_pure_attention_matches_standard_kv_estimate() -> None:
    kinds = ["attention"] * 16
    res = hybrid_kv_cache_bytes_estimate(kinds, n_kv_heads=4, head_size=64, seq_len=1024, mode="fp16")
    expected = kv_cache_bytes_estimate(16, 4, 64, 1024, "fp16")
    assert res["total_layers"] == 16
    assert res["attending_layers"] == 16
    assert res["constant_memory_layers"] == 0
    assert res["kv_bytes"] == expected
    assert res["kv_bytes_per_token"] == expected // 1024
    assert res["recurrent_state_bytes"] == 0
    assert res["total_bytes"] == expected


def test_lfm2_hybrid_excludes_conv_layers_from_kv_growth() -> None:
    # LFM2-style: 6 attention layers + 10 conv layers = 16 total
    kinds = ["conv", "conv", "attention", "conv", "conv", "attention"] * 2 + ["conv", "attention", "conv", "attention"]
    assert len(kinds) == 16
    res = hybrid_kv_cache_bytes_estimate(
        kinds,
        n_kv_heads=8,
        head_size=64,
        seq_len=2048,
        mode="fp16",
        recurrent_state_bytes=2 * 1024 * 1024,
    )
    expected_kv = kv_cache_bytes_estimate(6, 8, 64, 2048, "fp16")
    naive_kv = kv_cache_bytes_estimate(16, 8, 64, 2048, "fp16")
    assert res["attending_layers"] == 6
    assert res["constant_memory_layers"] == 10
    assert res["kv_bytes"] == expected_kv
    assert res["kv_bytes"] < naive_kv
    assert res["total_bytes"] == expected_kv + 2 * 1024 * 1024


def test_pure_recurrent_rwkv_has_zero_kv_bytes() -> None:
    kinds = ["rwkv"] * 24
    state_bytes = 12 * 1024 * 1024
    res = hybrid_kv_cache_bytes_estimate(
        kinds,
        n_kv_heads=0,
        head_size=64,
        seq_len=16384,
        mode="fp16",
        recurrent_state_bytes=state_bytes,
    )
    assert res["attending_layers"] == 0
    assert res["constant_memory_layers"] == 24
    assert res["kv_bytes"] == 0
    assert res["kv_bytes_per_token"] == 0
    assert res["total_bytes"] == state_bytes


def test_sliding_window_caps_local_attention_kv_bytes() -> None:
    # 2 local attention layers (window=512) + 1 global attention layer + 1 linear layer
    kinds = ["attention", "attention", "attention", "linear"]
    windows = [512, 512, 0, 0]
    res = hybrid_kv_cache_bytes_estimate(
        kinds,
        n_kv_heads=4,
        head_size=64,
        seq_len=2048,
        mode="q8_0",
        layer_windows=windows,
        recurrent_state_bytes=512 * 1024,
    )
    local_kv = kv_cache_bytes_estimate(2, 4, 64, 512, "q8_0")
    global_kv = kv_cache_bytes_estimate(1, 4, 64, 2048, "q8_0")
    assert res["kv_bytes"] == local_kv + global_kv
    # Only the 1 unbounded global attention layer grows per additional token past window
    assert res["kv_bytes_per_token"] == kv_cache_bytes_estimate(1, 4, 64, 1, "q8_0")


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        hybrid_kv_cache_bytes_estimate(["attention"], 4, 64, -1, "fp16")
    with pytest.raises(ValueError):
        hybrid_kv_cache_bytes_estimate(["attention", "conv"], 4, 64, 128, "fp16", layer_windows=[0])
    with pytest.raises(ValueError):
        hybrid_kv_cache_bytes_estimate(["attention"], 4, 64, 128, "fp16", layer_windows=[-4])
    with pytest.raises(ValueError):
        hybrid_kv_cache_bytes_estimate(["attention"], 4, 64, 128, "int4")  # type: ignore[arg-type]
