"""T3175.1: Hybrid CPU/RAM FFN offload planner (--cpu-ffn equivalent for WebGPU + Wasm64).

Computes how many trailing transformer layers should keep their FFN weights
(`w1`, `w2`, `w3`, `w1_double`, `w2_double`, `w3_double`) in CPU/Wasm64 RAM while
leaving Attention, KV cache, norms, and embeddings on WebGPU so 30B Q4 models can
run inside 8 GiB / 12 GiB VRAM budgets without dropping to 2-bit quantization.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

FFN_MATRICES: tuple[str, ...] = ("w1", "w2", "w3", "w1_double", "w2_double", "w3_double")
WASM32_SAFE_RAM_BYTES: int = int(3.5 * (2**30))
GIB: int = 2**30


class CpuFfnPlan(TypedDict):
    total_layers: int
    cpu_ffn_count: int
    cpu_ffn_layers: list[int]
    total_gpu_bytes: int
    ffn_total_bytes: int
    offloaded_ffn_bytes: int
    gpu_vram_bytes: int
    cpu_ram_bytes: int
    vram_saved_bytes: int
    vram_reduction_percent: float
    fits_vram: bool
    needs_wasm64: bool
    recommended_ram_gb: int


def _recommend_ram_gb(cpu_ram_bytes: int) -> int:
    if cpu_ram_bytes > 10 * GIB:
        return 32
    if cpu_ram_bytes > 4 * GIB:
        return 16
    return 8


def plan_cpu_ffn_offload(
    *,
    total_layers: int,
    total_gpu_bytes: int,
    ffn_bytes_per_layer: Sequence[int] | int,
    vram_budget_bytes: int,
    cpu_ffn_layers: int | str = "auto",
    staging_bytes: int = 64 * (2**20),
) -> CpuFfnPlan:
    """Plan how many trailing layers offload FFN weights to CPU/Wasm64 RAM.

    Args:
        total_layers: Number of transformer layers in the model (>= 0).
        total_gpu_bytes: Full GPU-resident VRAM requirement in bytes.
        ffn_bytes_per_layer: Either a uniform per-layer FFN byte count or a
            sequence of length `total_layers` giving exact FFN bytes per layer.
        vram_budget_bytes: Available WebGPU VRAM budget in bytes.
        cpu_ffn_layers: `"auto"` to offload the minimum number of trailing layers
            needed to fit `vram_budget_bytes`, or an explicit integer `0..total_layers`.
        staging_bytes: Extra RAM overhead for hidden-state staging and runtime buffers.
    """
    if total_layers < 0:
        raise ValueError(f"total_layers must be >= 0, got {total_layers}")
    if total_gpu_bytes < 0:
        raise ValueError(f"total_gpu_bytes must be >= 0, got {total_gpu_bytes}")
    if vram_budget_bytes < 0:
        raise ValueError(f"vram_budget_bytes must be >= 0, got {vram_budget_bytes}")
    if staging_bytes < 0:
        raise ValueError(f"staging_bytes must be >= 0, got {staging_bytes}")

    if isinstance(ffn_bytes_per_layer, int):
        if ffn_bytes_per_layer < 0:
            raise ValueError(f"ffn_bytes_per_layer must be >= 0, got {ffn_bytes_per_layer}")
        per_layer = [ffn_bytes_per_layer] * total_layers
    else:
        per_layer = [int(v) for v in ffn_bytes_per_layer]
        if len(per_layer) != total_layers:
            raise ValueError(
                f"ffn_bytes_per_layer length ({len(per_layer)}) must match total_layers ({total_layers})"
            )
        if any(v < 0 for v in per_layer):
            raise ValueError("ffn_bytes_per_layer entries must be >= 0")

    ffn_total = sum(per_layer)

    if isinstance(cpu_ffn_layers, str):
        if cpu_ffn_layers != "auto":
            raise ValueError(f"cpu_ffn_layers must be 'auto' or an integer, got {cpu_ffn_layers!r}")
        offloaded = 0
        count = 0
        # Offload trailing layers first (keeps early layers on GPU, matching Strata --cpu-ffn N)
        while count < total_layers and (total_gpu_bytes - offloaded) > vram_budget_bytes:
            layer_idx = total_layers - 1 - count
            offloaded += per_layer[layer_idx]
            count += 1
    else:
        if isinstance(cpu_ffn_layers, bool):
            raise ValueError("cpu_ffn_layers must be 'auto' or an integer, not bool")
        count = max(0, min(total_layers, int(cpu_ffn_layers)))
        offloaded = sum(per_layer[total_layers - count :]) if count > 0 else 0

    indices = list(range(total_layers - count, total_layers)) if count > 0 else []
    vram_saved = min(total_gpu_bytes, offloaded)
    gpu_vram = max(0, total_gpu_bytes - vram_saved)
    cpu_ram = (offloaded + staging_bytes) if count > 0 else 0
    reduction_pct = round((vram_saved / total_gpu_bytes) * 1000.0) / 10.0 if total_gpu_bytes > 0 else 0.0

    return {
        "total_layers": total_layers,
        "cpu_ffn_count": count,
        "cpu_ffn_layers": indices,
        "total_gpu_bytes": total_gpu_bytes,
        "ffn_total_bytes": ffn_total,
        "offloaded_ffn_bytes": offloaded,
        "gpu_vram_bytes": gpu_vram,
        "cpu_ram_bytes": cpu_ram,
        "vram_saved_bytes": vram_saved,
        "vram_reduction_percent": reduction_pct,
        "fits_vram": gpu_vram <= vram_budget_bytes,
        "needs_wasm64": cpu_ram > WASM32_SAFE_RAM_BYTES,
        "recommended_ram_gb": _recommend_ram_gb(cpu_ram),
    }


def ffn_bytes_per_layer_from_plan(plan: Mapping[str, Any]) -> list[int]:
    """Extract exact per-layer FFN weight byte counts from an engine `plan` dict."""
    layers_info = plan.get("layers")
    n_layers = len(layers_info) if isinstance(layers_info, Sequence) else int(plan.get("n_layers", 0))
    if n_layers <= 0:
        return []
    per_layer = [0] * n_layers
    tensors = plan.get("tensors")
    if not isinstance(tensors, Mapping):
        return per_layer

    for name in FFN_MATRICES:
        t = tensors.get(name)
        if not isinstance(t, Mapping):
            continue
        t_layers = t.get("layers")
        if isinstance(t_layers, Sequence) and len(t_layers) > 0:
            # Per-layer heterogeneous packing: estimate from consecutive offsets
            for idx, part in enumerate(t_layers):
                if idx >= n_layers or not isinstance(part, Mapping):
                    continue
                part_bytes = int(part.get("bytes", 0))
                if part_bytes > 0:
                    per_layer[idx] += part_bytes
            continue
        total_bytes = int(t.get("bytes", 0))
        if total_bytes <= 0:
            shape = t.get("shape")
            if isinstance(shape, Sequence) and len(shape) >= 2:
                # Fallback: uniform split across layers in the stack
                stack_layers = int(shape[0]) if len(shape) == 3 else n_layers
                if stack_layers > 0:
                    elems_per_layer = 1
                    for d in shape[-2:]:
                        elems_per_layer *= int(d)
                    # Conservative 1 byte/weight fallback if exact byte count absent
                    for idx in range(min(stack_layers, n_layers)):
                        per_layer[idx] += elems_per_layer
            continue
        stack_layers = int(t["shape"][0]) if isinstance(t.get("shape"), Sequence) and len(t["shape"]) == 3 else n_layers
        if stack_layers > 0:
            each = total_bytes // stack_layers
            for idx in range(min(stack_layers, n_layers)):
                per_layer[idx] += each
    return per_layer
