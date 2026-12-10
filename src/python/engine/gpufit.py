"""WebGPU small-model table placement policy for browsers without navigator.deviceMemory (T941.2).

Safari (including iOS Safari) hides ``navigator.deviceMemory`` (``None`` / ``undefined``)
while exposing ``adapter.limits.maxBufferSize`` (e.g. 683 MiB on iPhone). This module
defines the canonical safety-margin budget that allows small-model embeddings and
classifiers to reside on the GPU while rejecting oversized models to avoid Jetsam OOM.
"""

from __future__ import annotations

import math

SAFARI_GPU_TABLE_BUDGET_RATIO: float = 0.65
SAFARI_SINGLE_BUFFER_RATIO: float = 0.50


def safari_table_budget_bytes(
    max_buffer_size: int,
    *,
    safety_ratio: float = SAFARI_GPU_TABLE_BUDGET_RATIO,
) -> int:
    """Return the safe total GPU byte budget derived from ``adapter.limits.maxBufferSize``."""
    if max_buffer_size <= 0 or safety_ratio <= 0.0:
        return 0
    return int(math.floor(max_buffer_size * safety_ratio))


def safari_single_buffer_limit_bytes(
    max_buffer_size: int,
    *,
    single_buffer_ratio: float = SAFARI_SINGLE_BUFFER_RATIO,
) -> int:
    """Return the safe per-table buffer byte limit derived from ``adapter.limits.maxBufferSize``."""
    if max_buffer_size <= 0 or single_buffer_ratio <= 0.0:
        return 0
    return int(math.floor(max_buffer_size * single_buffer_ratio))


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

    When ``device_memory`` is known (non-``None``), standard ``gpuRoom`` budgeting
    governs and this check returns ``True``. When ``device_memory`` is ``None``
    (Safari / Firefox), placement is permitted only when ``max_buffer_size`` is
    positive and both total GPU bytes and each individual table stay within the
    configured safety ratios of ``max_buffer_size``.
    """
    if device_memory is not None:
        return True
    if max_buffer_size is None or max_buffer_size <= 0:
        return False
    if total_gpu_bytes < 0 or table_bytes < 0 or embedding_bytes < 0:
        return False
    budget = safari_table_budget_bytes(max_buffer_size, safety_ratio=safety_ratio)
    single_limit = safari_single_buffer_limit_bytes(max_buffer_size, single_buffer_ratio=single_buffer_ratio)
    if total_gpu_bytes > budget:
        return False
    if table_bytes > single_limit:
        return False
    return shared_classifier or embedding_bytes <= single_limit
