"""Resilience, boundary, and malformed-input tests for src/python/engine/gpufit.py (T1630)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from src.python.engine import gpufit
from src.python.engine.gpufit import (
    MAX_GPU_BUFFER_BYTES,
    SAFARI_GPU_TABLE_BUDGET_RATIO,
    SAFARI_SINGLE_BUFFER_RATIO,
    safari_single_buffer_limit_bytes,
    safari_table_budget_bytes,
    safari_tables_fit,
)

MIB = 1024 * 1024
IPHONE_MAX_BUFFER = 683 * MIB


def test_public_api_exports() -> None:
    expected = {
        "MAX_GPU_BUFFER_BYTES",
        "SAFARI_GPU_TABLE_BUDGET_RATIO",
        "SAFARI_SINGLE_BUFFER_RATIO",
        "safari_single_buffer_limit_bytes",
        "safari_table_budget_bytes",
        "safari_tables_fit",
    }
    assert set(gpufit.__all__) == expected
    assert len(gpufit.__all__) == len(expected)
    for name in gpufit.__all__:
        assert hasattr(gpufit, name)
    assert 0.0 < SAFARI_GPU_TABLE_BUDGET_RATIO <= 1.0
    assert 0.0 < SAFARI_SINGLE_BUFFER_RATIO <= 1.0
    assert MAX_GPU_BUFFER_BYTES == (1 << 50)


def test_budget_helpers_normal_and_upper_boundary() -> None:
    assert safari_table_budget_bytes(IPHONE_MAX_BUFFER) == int(
        math.floor(IPHONE_MAX_BUFFER * SAFARI_GPU_TABLE_BUDGET_RATIO)
    )
    assert safari_single_buffer_limit_bytes(IPHONE_MAX_BUFFER) == int(
        math.floor(IPHONE_MAX_BUFFER * SAFARI_SINGLE_BUFFER_RATIO)
    )
    assert safari_table_budget_bytes(IPHONE_MAX_BUFFER, safety_ratio=1.0) == IPHONE_MAX_BUFFER
    assert safari_table_budget_bytes(IPHONE_MAX_BUFFER, safety_ratio=1) == IPHONE_MAX_BUFFER
    assert safari_single_buffer_limit_bytes(IPHONE_MAX_BUFFER, single_buffer_ratio=1.0) == IPHONE_MAX_BUFFER
    assert safari_table_budget_bytes(MAX_GPU_BUFFER_BYTES, safety_ratio=1.0) == MAX_GPU_BUFFER_BYTES
    assert safari_single_buffer_limit_bytes(MAX_GPU_BUFFER_BYTES, single_buffer_ratio=1.0) == MAX_GPU_BUFFER_BYTES
    assert safari_table_budget_bytes(1, safety_ratio=0.5) == 0
    assert safari_table_budget_bytes(1, safety_ratio=1.0) == 1


@pytest.mark.parametrize(
    "bad_max_buffer",
    [
        0,
        -1,
        -IPHONE_MAX_BUFFER,
        MAX_GPU_BUFFER_BYTES + 1,
        1 << 80,
        True,
        False,
        None,
        float(IPHONE_MAX_BUFFER),
        float("nan"),
        float("inf"),
        "683",
    ],
)
def test_budget_helpers_reject_invalid_max_buffer_size(bad_max_buffer: Any) -> None:
    assert safari_table_budget_bytes(bad_max_buffer) == 0
    assert safari_single_buffer_limit_bytes(bad_max_buffer) == 0


@pytest.mark.parametrize(
    "bad_ratio",
    [
        0.0,
        -0.0,
        -0.5,
        1.000001,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "0.65",
    ],
)
def test_budget_helpers_reject_invalid_ratios(bad_ratio: Any) -> None:
    assert safari_table_budget_bytes(IPHONE_MAX_BUFFER, safety_ratio=bad_ratio) == 0
    assert safari_single_buffer_limit_bytes(IPHONE_MAX_BUFFER, single_buffer_ratio=bad_ratio) == 0


def test_safari_tables_fit_exact_boundaries() -> None:
    budget = safari_table_budget_bytes(IPHONE_MAX_BUFFER)
    single = safari_single_buffer_limit_bytes(IPHONE_MAX_BUFFER)

    # Zero-byte tables fit cleanly.
    assert safari_tables_fit(0, 0, 0, max_buffer_size=IPHONE_MAX_BUFFER, device_memory=None) is True

    # Exact budget and single-buffer boundaries fit.
    assert (
        safari_tables_fit(
            budget,
            single,
            single,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            shared_classifier=False,
        )
        is True
    )

    # 1 byte over total budget fails.
    assert (
        safari_tables_fit(
            budget + 1,
            single,
            0,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
        )
        is False
    )

    # 1 byte over single-buffer limit fails for table_bytes.
    assert (
        safari_tables_fit(
            budget,
            single + 1,
            0,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
        )
        is False
    )

    # Separate embedding table 1 byte over single-buffer limit fails only when untied.
    assert (
        safari_tables_fit(
            budget,
            single,
            single + 1,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            shared_classifier=False,
        )
        is False
    )
    assert (
        safari_tables_fit(
            budget,
            single,
            single + 1,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            shared_classifier=True,
        )
        is True
    )


def test_safari_tables_fit_with_known_device_memory() -> None:
    # Known positive finite device_memory defers to standard gpuRoom budgeting.
    assert (
        safari_tables_fit(
            2000 * MIB,
            900 * MIB,
            900 * MIB,
            max_buffer_size=None,
            device_memory=8.0,
            shared_classifier=False,
        )
        is True
    )
    assert (
        safari_tables_fit(
            MAX_GPU_BUFFER_BYTES,
            MAX_GPU_BUFFER_BYTES,
            MAX_GPU_BUFFER_BYTES,
            max_buffer_size=None,
            device_memory=4,
            shared_classifier=False,
        )
        is True
    )


@pytest.mark.parametrize(
    "bad_bytes",
    [
        -1,
        -1024,
        MAX_GPU_BUFFER_BYTES + 1,
        True,
        False,
        None,
        10.5,
        float("nan"),
        float("inf"),
        "1024",
    ],
)
@pytest.mark.parametrize("device_memory", [None, 8.0])
def test_safari_tables_fit_rejects_corrupted_byte_counts(
    bad_bytes: Any,
    device_memory: float | None,
) -> None:
    assert (
        safari_tables_fit(
            bad_bytes,
            0,
            0,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=device_memory,
        )
        is False
    )
    assert (
        safari_tables_fit(
            0,
            bad_bytes,
            0,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=device_memory,
        )
        is False
    )
    assert (
        safari_tables_fit(
            0,
            0,
            bad_bytes,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=device_memory,
        )
        is False
    )


@pytest.mark.parametrize(
    "bad_device_memory",
    [
        None,
        0,
        0.0,
        -4.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "8",
    ],
)
def test_safari_tables_fit_malformed_device_memory_does_not_bypass_guard(
    bad_device_memory: Any,
) -> None:
    # Oversized model must still be rejected when device_memory is invalid/unknown.
    assert (
        safari_tables_fit(
            2000 * MIB,
            900 * MIB,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=bad_device_memory,
        )
        is False
    )
    assert (
        safari_tables_fit(
            100 * MIB,
            50 * MIB,
            max_buffer_size=None,
            device_memory=bad_device_memory,
        )
        is False
    )
    # Small model that fits within max_buffer_size still succeeds.
    assert (
        safari_tables_fit(
            100 * MIB,
            50 * MIB,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=bad_device_memory,
        )
        is True
    )


@pytest.mark.parametrize(
    "bad_max_buffer",
    [
        None,
        0,
        -1,
        MAX_GPU_BUFFER_BYTES + 1,
        True,
        False,
        float(IPHONE_MAX_BUFFER),
        "683",
    ],
)
def test_safari_tables_fit_rejects_invalid_max_buffer_size(bad_max_buffer: Any) -> None:
    assert (
        safari_tables_fit(
            10 * MIB,
            5 * MIB,
            max_buffer_size=bad_max_buffer,
            device_memory=None,
        )
        is False
    )


@pytest.mark.parametrize(
    "bad_ratio",
    [
        0.0,
        -0.25,
        1.25,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "0.5",
    ],
)
def test_safari_tables_fit_rejects_invalid_ratios(bad_ratio: Any) -> None:
    assert (
        safari_tables_fit(
            10 * MIB,
            5 * MIB,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            safety_ratio=bad_ratio,
        )
        is False
    )
    assert (
        safari_tables_fit(
            10 * MIB,
            5 * MIB,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            single_buffer_ratio=bad_ratio,
        )
        is False
    )


def test_safari_tables_fit_custom_ratios() -> None:
    # With ratios=1.0, full max_buffer_size is allowed.
    assert (
        safari_tables_fit(
            IPHONE_MAX_BUFFER,
            IPHONE_MAX_BUFFER,
            IPHONE_MAX_BUFFER,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            shared_classifier=False,
            safety_ratio=1.0,
            single_buffer_ratio=1.0,
        )
        is True
    )
    assert (
        safari_tables_fit(
            IPHONE_MAX_BUFFER + 1,
            IPHONE_MAX_BUFFER,
            max_buffer_size=IPHONE_MAX_BUFFER,
            device_memory=None,
            safety_ratio=1.0,
            single_buffer_ratio=1.0,
        )
        is False
    )
