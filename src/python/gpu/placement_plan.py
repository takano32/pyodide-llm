"""Load-time memory and WebGPU placement JSON planner for gpu.zip (T3136.3.2).

Keeps exact parity with ``engine.gpufit`` Safari/deviceMemory safety ratios and
``src/runtime/forward/{memory,gpufit}.ts`` budget rules while residing in ``gpu.zip``
so ``engine.zip`` stays well under its 600,000 B budget.
"""

from __future__ import annotations

import math
from typing import Any, Final

from engine.gpufit import (
    MAX_GPU_BUFFER_BYTES,
    SAFARI_GPU_TABLE_BUDGET_RATIO,
    SAFARI_SINGLE_BUFFER_RATIO,
    safari_single_buffer_limit_bytes,
    safari_table_budget_bytes,
    safari_tables_fit,
)

__all__ = [
    "DEFAULT_BATCH",
    "WASM_PAGE_BYTES",
    "WASM_PAGES_32",
    "WASM_PAGES_64",
    "plan_gpu_placement",
    "plan_layer_split",
    "ring_positions",
    "wasm_pages_for_bytes",
]

WASM_PAGE_BYTES: Final[int] = 65_536
WASM_PAGES_32: Final[int] = 65_536   # 4 GiB
WASM_PAGES_64: Final[int] = 262_144  # 16 GiB (Chrome Memory64 cap)
DEFAULT_BATCH: Final[int] = 16


def ring_positions(window: int, seq_len: int, *, batch: int = DEFAULT_BATCH) -> int:
    """Parity with src/runtime/forward/memory.ts::ringPositions."""
    if window > 0 and 2 * (window + batch) < seq_len:
        return 2 * (window + batch)
    return 0


def wasm_pages_for_bytes(num_bytes: int, *, memory64: bool = False) -> dict[str, Any]:
    """Compute required 64 KiB WebAssembly pages and 32/64-bit address-space fit."""
    if isinstance(num_bytes, bool) or num_bytes < 0:
        raise ValueError("num_bytes must be a non-negative integer")
    pages = int(math.ceil(num_bytes / WASM_PAGE_BYTES)) if num_bytes > 0 else 0
    max_pages = WASM_PAGES_64 if memory64 else WASM_PAGES_32
    return {
        "bytes": num_bytes,
        "pages": pages,
        "max_pages": max_pages,
        "memory64": bool(memory64),
        "fits": pages <= max_pages,
    }


def plan_layer_split(
    *,
    n_layers: int,
    bytes_per_layer: int,
    available_gpu_bytes: int,
    overhead_bytes: int = 0,
) -> dict[str, Any]:
    """Compute how many transformer layers fit on GPU given a byte budget."""
    if n_layers < 0 or bytes_per_layer < 0 or available_gpu_bytes < 0 or overhead_bytes < 0:
        raise ValueError("layer split inputs must be non-negative")
    remaining = max(0, available_gpu_bytes - overhead_bytes)
    if n_layers == 0 or bytes_per_layer == 0:
        gpu_layers = n_layers
    else:
        gpu_layers = min(n_layers, remaining // bytes_per_layer)
    return {
        "n_layers": n_layers,
        "gpu_layers": gpu_layers,
        "cpu_layers": n_layers - gpu_layers,
        "gpu_layer_bytes": gpu_layers * bytes_per_layer,
        "all_on_gpu": gpu_layers == n_layers,
    }


def plan_gpu_placement(
    *,
    layers_bytes: int,
    table_bytes: int,
    embedding_bytes: int = 0,
    kv_cache_bytes: int = 0,
    state_bytes: int = 0,
    extra_bytes: int = 0,
    gpu_room: int | None = None,
    max_buffer_size: int | None = None,
    device_memory: float | None = None,
    shared_classifier: bool = True,
    direct: bool = False,
    shared_memory: bool = True,
    cross_origin_isolated: bool = True,
    one_thread: bool = False,
    head_size: int = 64,
    weights_gpu_compatible: bool = True,
    tables_gpu_compatible: bool = True,
) -> dict[str, Any]:
    """Produce a load-time GPU/CPU placement JSON plan with gpufit parity."""
    layers_total = max(0, int(layers_bytes)) + max(0, int(kv_cache_bytes)) + 2 * max(0, int(state_bytes))
    full_total = (
        layers_total
        + max(0, int(table_bytes))
        + (0 if shared_classifier else max(0, int(embedding_bytes)))
        + max(0, int(extra_bytes))
        + max(0, int(state_bytes))
    )

    layers_unfit: str | None = None
    if not shared_memory:
        layers_unfit = (
            "notIsolated"
            if not cross_origin_isolated
            else ("oneThread" if one_thread else "notShared")
        )
    elif head_size <= 0 or head_size % 4 != 0:
        layers_unfit = "heads"
    elif not weights_gpu_compatible:
        layers_unfit = "floats"
    elif gpu_room is not None and layers_total > gpu_room and not direct:
        layers_unfit = "layersRoom"

    safari_budget = (
        safari_table_budget_bytes(max_buffer_size, safety_ratio=SAFARI_GPU_TABLE_BUDGET_RATIO)
        if isinstance(max_buffer_size, int) and not isinstance(max_buffer_size, bool)
        else 0
    )
    safari_single = (
        safari_single_buffer_limit_bytes(max_buffer_size, single_buffer_ratio=SAFARI_SINGLE_BUFFER_RATIO)
        if isinstance(max_buffer_size, int) and not isinstance(max_buffer_size, bool)
        else 0
    )

    tokens_unfit: str | None = None
    if layers_unfit is not None:
        tokens_unfit = layers_unfit
    elif not tables_gpu_compatible:
        tokens_unfit = "packedClassifier"
    elif (gpu_room is not None and full_total > gpu_room) or (
        device_memory is None
        and not safari_tables_fit(
            full_total,
            max(0, int(table_bytes)),
            max(0, int(embedding_bytes)),
            max_buffer_size=max_buffer_size,
            device_memory=device_memory,
            shared_classifier=shared_classifier,
        )
    ):
        tokens_unfit = "classifierRoom"

    layers_on_gpu = layers_unfit is None
    tables_on_gpu = layers_on_gpu and tokens_unfit is None
    if tables_on_gpu:
        mode = "gpu_alone" if direct else "gpu_dual"
    elif layers_on_gpu:
        mode = "gpu_layers_only"
    else:
        mode = "cpu_only"

    return {
        "schema_version": 1,
        "mode": mode,
        "layers_on_gpu": layers_on_gpu,
        "tables_on_gpu": tables_on_gpu,
        "layers_bytes_total": layers_total,
        "full_gpu_bytes_total": full_total,
        "safari_budget_bytes": safari_budget,
        "safari_single_limit_bytes": safari_single,
        "max_gpu_buffer_cap_bytes": MAX_GPU_BUFFER_BYTES,
        "layers_unfit_reason": layers_unfit,
        "tokens_unfit_reason": tokens_unfit,
    }
