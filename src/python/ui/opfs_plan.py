"""Worker RPC retry and OPFS storage planning JSON generator for ui.zip (T3136.3.1)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

__all__ = [
    "DEFAULT_MAX_CONCURRENCY",
    "DEFAULT_RESERVE_RATIO",
    "NON_RETRYABLE_FAILURES",
    "build_opfs_storage_plan",
    "plan_opfs_eviction",
    "plan_shard_fetch_order",
    "plan_worker_rpc_retry",
]

DEFAULT_RESERVE_RATIO: Final[float] = 0.10
DEFAULT_MAX_CONCURRENCY: Final[int] = 4
NON_RETRYABLE_FAILURES: Final[frozenset[str]] = frozenset({"refused", "memory", "updated"})


def plan_opfs_eviction(
    entries: Sequence[Mapping[str, Any]],
    *,
    required_bytes: int,
    quota_bytes: int,
    reserve_ratio: float = DEFAULT_RESERVE_RATIO,
    pinned_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Plan deterministic LRU evictions so ``required_bytes`` fits within OPFS quota."""
    if required_bytes < 0 or quota_bytes < 0:
        raise ValueError("required_bytes and quota_bytes must be non-negative")
    if not math.isfinite(reserve_ratio) or not (0.0 <= reserve_ratio < 1.0):
        raise ValueError("reserve_ratio must be in [0.0, 1.0)")

    usable_quota = int(math.floor(quota_bytes * (1.0 - reserve_ratio)))
    pinned = frozenset(str(pid) for pid in pinned_ids)

    normalized: list[tuple[int, str, int]] = []
    used_bytes = 0
    for entry in entries:
        eid = str(entry.get("id", ""))
        size = max(0, int(entry.get("bytes", 0)))
        last_used = int(entry.get("last_used_ms", 0))
        used_bytes += size
        if eid and eid not in pinned:
            normalized.append((last_used, eid, size))

    if used_bytes + required_bytes <= usable_quota:
        return {
            "fits": True,
            "usable_quota_bytes": usable_quota,
            "used_bytes": used_bytes,
            "required_bytes": required_bytes,
            "evict_ids": [],
            "freed_bytes": 0,
            "remaining_bytes": usable_quota - (used_bytes + required_bytes),
            "reason": None,
        }

    # Evict oldest-accessed unpinned entries first (tie-break deterministically by id).
    normalized.sort(key=lambda row: (row[0], row[1]))
    evict_ids: list[str] = []
    freed = 0
    for _ts, eid, size in normalized:
        evict_ids.append(eid)
        freed += size
        if (used_bytes - freed) + required_bytes <= usable_quota:
            break

    fits = (used_bytes - freed) + required_bytes <= usable_quota
    remaining = usable_quota - ((used_bytes - freed) + required_bytes)
    return {
        "fits": fits,
        "usable_quota_bytes": usable_quota,
        "used_bytes": used_bytes,
        "required_bytes": required_bytes,
        "evict_ids": evict_ids if fits else [],
        "freed_bytes": freed if fits else 0,
        "remaining_bytes": max(0, remaining) if fits else 0,
        "reason": None if fits else "quota_exceeded_even_after_eviction",
    }


def plan_shard_fetch_order(
    shards: Sequence[Mapping[str, Any]],
    *,
    cached_names: Iterable[str] = (),
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> dict[str, Any]:
    """Order uncached model shards into deterministic parallel fetch batches."""
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be > 0")
    cached = frozenset(str(name) for name in cached_names)
    pending: list[dict[str, Any]] = []
    total_bytes = 0
    cached_count = 0
    for idx, shard in enumerate(shards):
        name = str(shard.get("name", f"shard-{idx}"))
        size = max(0, int(shard.get("bytes", 0)))
        priority = int(shard.get("priority", 0))
        total_bytes += size
        if name in cached:
            cached_count += 1
            continue
        pending.append({"name": name, "bytes": size, "priority": priority, "index": idx})

    # Higher priority first, then smaller shards first for faster metadata/header availability.
    pending.sort(key=lambda s: (-s["priority"], s["bytes"], s["index"]))
    batches: list[list[str]] = [
        [item["name"] for item in pending[i : i + max_concurrency]]
        for i in range(0, len(pending), max_concurrency)
    ]

    return {
        "total_shards": len(shards),
        "cached_count": cached_count,
        "pending_count": len(pending),
        "pending_bytes": sum(item["bytes"] for item in pending),
        "total_bytes": total_bytes,
        "batches": batches,
    }


def plan_worker_rpc_retry(
    attempt: int,
    *,
    error_kind: str,
    max_attempts: int = 3,
    base_delay_ms: int = 250,
    max_delay_ms: int = 4_000,
) -> dict[str, Any]:
    """Decide whether a failed Worker RPC should retry with exponential backoff."""
    kind = error_kind.strip().lower()
    if kind in NON_RETRYABLE_FAILURES:
        return {"retry": False, "delay_ms": 0, "reason": f"non_retryable:{kind}"}
    if attempt < 0 or max_attempts <= 0:
        raise ValueError("attempt must be >= 0 and max_attempts > 0")
    if attempt >= max_attempts:
        return {"retry": False, "delay_ms": 0, "reason": "max_attempts_exhausted"}
    delay = min(max_delay_ms, base_delay_ms * (2**attempt))
    return {"retry": True, "delay_ms": int(delay), "reason": f"retryable:{kind or 'runtime'}"}


def build_opfs_storage_plan(
    *,
    entries: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
    quota_bytes: int,
    cached_names: Iterable[str] = (),
    pinned_ids: Iterable[str] = (),
    reserve_ratio: float = DEFAULT_RESERVE_RATIO,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> dict[str, Any]:
    """Build a unified Worker/OPFS fetch + eviction JSON plan."""
    fetch_plan = plan_shard_fetch_order(shards, cached_names=cached_names, max_concurrency=max_concurrency)
    eviction_plan = plan_opfs_eviction(
        entries,
        required_bytes=int(fetch_plan["pending_bytes"]),
        quota_bytes=quota_bytes,
        reserve_ratio=reserve_ratio,
        pinned_ids=pinned_ids,
    )
    return {
        "schema_version": 1,
        "can_proceed": bool(eviction_plan["fits"]),
        "fetch": fetch_plan,
        "eviction": eviction_plan,
    }
