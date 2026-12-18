"""Python source-of-truth UI byte formatting and OPFS LRU eviction planner (T3136.2.2, T3136.3.1)."""
from __future__ import annotations

from typing import Any


def format_bytes_human(num_bytes: int) -> str:
    """Format byte counts deterministically for UI storage/diagnostic panels."""
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    val = float(num_bytes)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def plan_opfs_eviction(
    entries: list[dict[str, Any]],
    *,
    quota_bytes: int,
    required_bytes: int,
) -> dict[str, Any]:
    """Compute an LRU eviction plan for OPFS model cache entries."""
    if quota_bytes <= 0 or required_bytes < 0:
        raise ValueError("quota_bytes must be > 0 and required_bytes >= 0")
    used = sum(max(0, int(e.get("bytes", 0))) for e in entries)
    target_free = max(0, (used + required_bytes) - quota_bytes)
    if target_free == 0:
        return {"fits": True, "evict_ids": [], "freed_bytes": 0, "remaining_used": used}

    candidates = sorted(
        (e for e in entries if not bool(e.get("pinned", False))),
        key=lambda e: int(e.get("last_used_ms", 0)),
    )
    evict_ids: list[str] = []
    freed = 0
    for item in candidates:
        if freed >= target_free:
            break
        evict_ids.append(str(item["id"]))
        freed += max(0, int(item.get("bytes", 0)))

    return {
        "fits": freed >= target_free,
        "evict_ids": evict_ids,
        "freed_bytes": freed,
        "remaining_used": max(0, used - freed),
    }
