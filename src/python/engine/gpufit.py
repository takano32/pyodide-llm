"""WebGPU small-model table placement policy for browsers without navigator.deviceMemory (T941.2, T1630).

Safari (including iOS Safari) hides ``navigator.deviceMemory`` (``None`` / ``undefined``)
while exposing ``adapter.limits.maxBufferSize`` (e.g. 683 MiB on iPhone). This module
defines the canonical safety-margin budget that allows small-model embeddings and
classifiers to reside on the GPU while rejecting oversized models to avoid Jetsam OOM.
"""

from __future__ import annotations

import math
from typing import Final, TypeGuard

__all__ = [
    "MAX_GPU_BUFFER_BYTES",
    "SAFARI_GPU_TABLE_BUDGET_RATIO",
    "SAFARI_SINGLE_BUFFER_RATIO",
    "safari_single_buffer_limit_bytes",
    "safari_table_budget_bytes",
    "safari_tables_fit",
]

SAFARI_GPU_TABLE_BUDGET_RATIO: Final[float] = 0.65
SAFARI_SINGLE_BUFFER_RATIO: Final[float] = 0.50
# Upper bound (1 PiB) preventing float64 precision loss or absurd memory claims.
MAX_GPU_BUFFER_BYTES: Final[int] = 1 << 50


def _is_valid_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_ratio(value: object) -> TypeGuard[float | int]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 < float(value) <= 1.0
    )


def _is_known_device_memory(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def safari_table_budget_bytes(
    max_buffer_size: int,
    *,
    safety_ratio: float = SAFARI_GPU_TABLE_BUDGET_RATIO,
) -> int:
    """Return the safe total GPU byte budget derived from ``adapter.limits.maxBufferSize``."""
    if not _is_valid_int(max_buffer_size) or max_buffer_size <= 0 or max_buffer_size > MAX_GPU_BUFFER_BYTES:
        return 0
    if not _is_valid_ratio(safety_ratio):
        return 0
    return min(max_buffer_size, int(math.floor(max_buffer_size * float(safety_ratio))))


def safari_single_buffer_limit_bytes(
    max_buffer_size: int,
    *,
    single_buffer_ratio: float = SAFARI_SINGLE_BUFFER_RATIO,
) -> int:
    """Return the safe per-table buffer byte limit derived from ``adapter.limits.maxBufferSize``."""
    if not _is_valid_int(max_buffer_size) or max_buffer_size <= 0 or max_buffer_size > MAX_GPU_BUFFER_BYTES:
        return 0
    if not _is_valid_ratio(single_buffer_ratio):
        return 0
    return min(max_buffer_size, int(math.floor(max_buffer_size * float(single_buffer_ratio))))


def safari_tables_fit(
    total_gpu_bytes: int,
    table_bytes: int,
    embedding_bytes: int = 0,
    *,
    max_buffer_size: int | None,
    device_memory: float | None = None,
    shared_classifier: bool = True,
    safety_ratio: float = SAFARI_GPU_TABLE_BUDGET_RATIO,
    single_buffer_ratio: float = SAFARI_SINGLE_BUFFER_RATIO,
) -> bool:
    """Decide whether embeddings and classifier tables may be placed on GPU.

    When ``device_memory`` is a known finite positive number, standard ``gpuRoom`` budgeting
    governs and this check returns ``True`` (provided byte inputs are non-negative integers).
    When ``device_memory`` is ``None`` or invalid (Safari / Firefox / malformed telemetry),
    placement is permitted only when ``max_buffer_size`` is within bounds and both total GPU
    bytes and each individual table stay within the configured safety ratios of ``max_buffer_size``.
    """
    if (
        not _is_valid_int(total_gpu_bytes)
        or not _is_valid_int(table_bytes)
        or not _is_valid_int(embedding_bytes)
        or total_gpu_bytes < 0
        or table_bytes < 0
        or embedding_bytes < 0
        or total_gpu_bytes > MAX_GPU_BUFFER_BYTES
        or table_bytes > MAX_GPU_BUFFER_BYTES
        or embedding_bytes > MAX_GPU_BUFFER_BYTES
    ):
        return False
    if _is_known_device_memory(device_memory):
        return True
    if not _is_valid_int(max_buffer_size) or max_buffer_size <= 0 or max_buffer_size > MAX_GPU_BUFFER_BYTES:
        return False
    if not _is_valid_ratio(safety_ratio) or not _is_valid_ratio(single_buffer_ratio):
        return False
    budget = safari_table_budget_bytes(max_buffer_size, safety_ratio=safety_ratio)
    single_limit = safari_single_buffer_limit_bytes(max_buffer_size, single_buffer_ratio=single_buffer_ratio)
    if total_gpu_bytes > budget:
        return False
    if table_bytes > single_limit:
        return False
    return bool(shared_classifier) or embedding_bytes <= single_limit
