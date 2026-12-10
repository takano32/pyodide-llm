"""Unit tests for engine.context_window (T936.3.1 & T936.3.2)."""

from __future__ import annotations

import numpy as np
import pytest
from engine.context_window import (
    apply_rope_phase_shift,
    compress_middle_turns,
    compute_sink_window,
    slide_kv_cache,
)


def test_compute_sink_window_boundaries() -> None:
    no_need = compute_sink_window(10, 16, sink_tokens=4)
    assert no_need.needs_compression is False
    assert no_need.dropped_tokens == 0
    assert no_need.new_len == 10

    plan = compute_sink_window(20, 16, sink_tokens=4, reserve_tokens=2)
    assert plan.needs_compression is True
    assert plan.sink_tokens == 4
    assert plan.new_len == 14
    assert plan.dropped_tokens == 6

    with pytest.raises(ValueError):
        compute_sink_window(10, 0)


def test_rope_phase_shift_is_exact_and_invertible() -> None:
    rng = np.random.default_rng(7)
    k = rng.standard_normal((2, 6, 8)).astype(np.float32)
    shifted = apply_rope_phase_shift(k, -5, head_dim=4, rope_theta=10000.0)
    restored = apply_rope_phase_shift(shifted, +5, head_dim=4, rope_theta=10000.0)
    np.testing.assert_allclose(restored, k, atol=1e-5, rtol=1e-5)

    # Shifting by 0 is identity
    same = apply_rope_phase_shift(k, 0, head_dim=4)
    np.testing.assert_array_equal(same, k)


def test_slide_kv_cache_preserves_attention_sink_and_rotates_tail() -> None:
    rng = np.random.default_rng(42)
    n_layers, total_len, kv_dim = 2, 12, 8
    k_cache = rng.standard_normal((n_layers, total_len, kv_dim)).astype(np.float32)
    v_cache = rng.standard_normal((n_layers, total_len, kv_dim)).astype(np.float32)

    new_k, new_v, plan = slide_kv_cache(
        k_cache,
        v_cache,
        max_seq_len=8,
        sink_tokens=4,
        head_dim=4,
    )
    assert plan.needs_compression is True
    assert plan.dropped_tokens == 4
    assert new_k.shape == (n_layers, 8, kv_dim)
    assert new_v.shape == (n_layers, 8, kv_dim)

    # Attention Sink [0:4] is preserved verbatim for both K and V
    np.testing.assert_array_equal(new_k[:, :4, :], k_cache[:, :4, :])
    np.testing.assert_array_equal(new_v[:, :4, :], v_cache[:, :4, :])
    # Value tail [8:12] is copied verbatim to [4:8]
    np.testing.assert_array_equal(new_v[:, 4:, :], v_cache[:, 8:, :])
    # Rotating K tail back by +dropped_tokens recovers original K tail
    recovered = apply_rope_phase_shift(new_k[:, 4:, :], +plan.dropped_tokens, head_dim=4)
    np.testing.assert_allclose(recovered, k_cache[:, 8:, :], atol=1e-5, rtol=1e-5)


def test_compress_middle_turns_preserves_system_prompt_and_recent_turns() -> None:
    messages = [
        {"role": "system", "content": "You are a strict coding assistant."},
        {"role": "user", "content": "Turn 1: explain WebGPU buffers in detail " * 5},
        {"role": "assistant", "content": "Answer 1: WebGPU buffers store GPU memory " * 5},
        {"role": "user", "content": "Turn 2: explain WASM SIMD lanes " * 5},
        {"role": "assistant", "content": "Answer 2: WASM SIMD uses 128-bit lanes " * 5},
        {"role": "user", "content": "Final question"},
        {"role": "assistant", "content": "Final answer"},
    ]
    compacted, stats = compress_middle_turns(messages, max_tokens=40, keep_recent=2)
    assert stats["compressed"] is True
    assert stats["dropped_turns"] == 4
    assert stats["dropped_tokens"] > 0
    # System prompt at index 0 is strictly immutable
    assert compacted[0] == messages[0]
    # Summary note inserted after system prompt
    assert compacted[1]["role"] == "system"
    assert "[Earlier turns compacted]" in compacted[1]["content"]
    # Recent 2 turns preserved verbatim
    assert compacted[-2:] == messages[-2:]

    # Under budget -> no compression
    same, stats_ok = compress_middle_turns(messages, max_tokens=5000, keep_recent=2)
    assert stats_ok["compressed"] is False
    assert same == messages
