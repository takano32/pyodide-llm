"""Python source-of-truth load-time memory and WebGPU placement planner (T3136.3.2)."""
from __future__ import annotations

from typing import Any

MOBILE_ALONE_THRESHOLD_BYTES = int(6.5 * 1024**3)


def plan_model_placement(
    *,
    weight_bytes: int,
    kv_bytes: int,
    device_memory_gib: float,
    has_webgpu: bool,
    max_buffer_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Produce a JSON-serializable load-time placement plan (gpu / gpu_alone / cpu)."""
    if weight_bytes < 0 or kv_bytes < 0:
        raise ValueError("weight_bytes and kv_bytes must be non-negative")
    total_bytes = weight_bytes + kv_bytes
    if not has_webgpu:
        return {
            "backend": "cpu",
            "gpu_alone": False,
            "reason": "no_webgpu",
            "estimated_bytes": total_bytes,
        }
    if weight_bytes > max_buffer_bytes:
        return {
            "backend": "cpu",
            "gpu_alone": False,
            "reason": "exceeds_max_buffer",
            "estimated_bytes": total_bytes,
        }
    ram_bytes = int(max(0.0, device_memory_gib) * 1024**3)
    gpu_alone = ram_bytes > 0 and (ram_bytes <= MOBILE_ALONE_THRESHOLD_BYTES or total_bytes * 2 > ram_bytes)
    return {
        "backend": "webgpu",
        "gpu_alone": gpu_alone,
        "reason": "ok",
        "estimated_bytes": total_bytes,
    }
