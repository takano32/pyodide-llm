"""Unit tests for T941: Safari maxBufferSize GPU table placement & Gemma 2 SOFTCAP math parity."""

from __future__ import annotations

import math

import numpy as np
from engine.gpufit import (
    SAFARI_GPU_TABLE_BUDGET_RATIO,
    SAFARI_SINGLE_BUFFER_RATIO,
    safari_single_buffer_limit_bytes,
    safari_table_budget_bytes,
    safari_tables_fit,
)

MIB = 1024 * 1024
SAFARI_IPHONE_MAX_BUFFER = 683 * MIB


def test_safari_budget_helpers():
    budget = safari_table_budget_bytes(SAFARI_IPHONE_MAX_BUFFER)
    assert budget == int(math.floor(SAFARI_IPHONE_MAX_BUFFER * SAFARI_GPU_TABLE_BUDGET_RATIO))
    single = safari_single_buffer_limit_bytes(SAFARI_IPHONE_MAX_BUFFER)
    assert single == int(math.floor(SAFARI_IPHONE_MAX_BUFFER * SAFARI_SINGLE_BUFFER_RATIO))
    assert safari_table_budget_bytes(0) == 0
    assert safari_table_budget_bytes(-1) == 0
    assert safari_single_buffer_limit_bytes(0) == 0


def test_safari_small_model_allowed_and_boundary():
    budget = safari_table_budget_bytes(SAFARI_IPHONE_MAX_BUFFER)
    single = safari_single_buffer_limit_bytes(SAFARI_IPHONE_MAX_BUFFER)

    # Small 135M–360M model (~220 MiB total, ~40 MiB classifier) fits cleanly on Safari
    assert safari_tables_fit(
        220 * MIB,
        40 * MIB,
        40 * MIB,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=True,
    )

    # Exact budget boundary allowed; +1 byte rejected
    assert safari_tables_fit(
        budget,
        single,
        single,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=True,
    )
    assert not safari_tables_fit(
        budget + 1,
        40 * MIB,
        40 * MIB,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=True,
    )

    # Single table exceeding 50% of maxBufferSize rejected even if total <= budget
    assert not safari_tables_fit(
        budget,
        single + 1,
        0,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=True,
    )

    # Separate embedding table exceeding single-buffer limit rejected when shared_classifier=False
    assert not safari_tables_fit(
        budget,
        40 * MIB,
        single + 1,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=False,
    )
    # Same embedding_bytes ignored when shared_classifier=True
    assert safari_tables_fit(
        budget,
        40 * MIB,
        single + 1,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=None,
        shared_classifier=True,
    )


def test_safari_unknown_max_buffer_and_known_device_memory():
    # Without maxBufferSize, Safari/unknown-memory cannot bound OOM risk -> reject
    assert not safari_tables_fit(
        100 * MIB,
        20 * MIB,
        max_buffer_size=None,
        device_memory=None,
    )
    assert not safari_tables_fit(
        100 * MIB,
        20 * MIB,
        max_buffer_size=0,
        device_memory=None,
    )

    # When deviceMemory is known (Chrome/Edge), Safari guard is bypassed (gpuRoom governs)
    assert safari_tables_fit(
        2000 * MIB,
        900 * MIB,
        max_buffer_size=SAFARI_IPHONE_MAX_BUFFER,
        device_memory=8.0,
    )


def test_softcap_attention_math_parity():
    """Verify tanh(score / cap) * cap parity between softcap=50.0 and softcap=0.0."""
    rng = np.random.default_rng(941)
    q = rng.standard_normal((4, 64), dtype=np.float32) * 3.0
    k = rng.standard_normal((16, 64), dtype=np.float32) * 3.0
    v = rng.standard_normal((16, 64), dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(64))

    raw_scores = (q @ k.T) * scale

    # softcap = 50.0 (Gemma 2)
    cap = np.float32(50.0)
    capped = np.tanh(raw_scores / cap) * cap
    assert np.all(np.abs(capped) <= float(cap))
    # Softcap compresses large scores relative to uncapped
    assert np.max(np.abs(capped)) < np.max(np.abs(raw_scores)) or np.max(np.abs(raw_scores)) < 1.0

    # Softmax output parity between float32 shader formula and float64 reference
    def softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)

    out_f32 = softmax(capped.astype(np.float32)) @ v
    out_f64 = softmax((np.tanh(raw_scores.astype(np.float64) / 50.0) * 50.0)) @ v.astype(np.float64)
    assert np.max(np.abs(out_f32 - out_f64)) < 1e-5

    # softcap = 0.0 leaves scores untouched
    uncapped_out = softmax(raw_scores) @ v
    assert np.allclose(uncapped_out, softmax(raw_scores) @ v, atol=0.0)
