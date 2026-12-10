"""T971.1: Canonical Python storage placement, expiry, source & failure planning.

Unifies the pure planning / classification rules of src/runtime/kept.ts,
src/runtime/kept/{opfs,cache,place}.ts, src/runtime/worker/sources.ts,
src/runtime/worker/outdated.ts, src/runtime/failure.ts, and src/runtime/updated.ts.
OPFS/Cache/Fetch I/O stays in thin TS glue.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

UPDATED_MESSAGE = "The site was updated while this page was open. Reload the page to go on."
SLOWER_MESSAGE = "the site was updated: reload for full speed"
FAILURE_KINDS = ("refused", "memory", "runtime", "updated", "late", "cut-short")
DEFAULT_PARTIAL_TTL_MS = 7 * 24 * 60 * 60 * 1000  # 7 days


@dataclass(frozen=True)
class KeptPlacement:
    backend: str  # "opfs" | "cache" | "none"
    reason: str
    evict_keys: tuple[str, ...] = ()


def is_of_this_build(address: str, origin: str) -> bool:
    """Return True if `address` is a hashed _astro/ build asset on `origin`."""
    try:
        parsed = urlparse(address)
        base = urlparse(origin)
    except ValueError:
        return False
    if not parsed.scheme or not base.scheme:
        return False
    return (
        parsed.scheme == base.scheme
        and parsed.netloc == base.netloc
        and "/_astro/" in parsed.path
    )


def classify_failure(
    *,
    kind: str | None = None,
    status: int | None = None,
    message: str = "",
    aborted: bool = False,
) -> dict[str, Any]:
    """Classify worker/network/OOM errors into canonical Failure kinds."""
    if kind in FAILURE_KINDS:
        return {"kind": kind, "message": message, "retryable": kind in ("cut-short", "late")}
    if aborted:
        return {"kind": "cut-short", "message": message or "aborted", "retryable": False}
    if status == 404:
        return {"kind": "refused", "message": message or "not found", "retryable": False}
    if status is not None and (status >= 500 or status == 408 or status == 429):
        return {"kind": "cut-short", "message": message or f"HTTP {status}", "retryable": True}
    lower = message.lower()
    if "out of memory" in lower or "oom" in lower or "allocation failed" in lower:
        return {"kind": "memory", "message": message, "retryable": False}
    return {"kind": "runtime", "message": message, "retryable": False}


def plan_kept_placement(
    *,
    model_bytes: int,
    opfs_available: bool,
    cache_available: bool,
    quota_remaining: int,
    existing_entries: Sequence[Mapping[str, Any]] = (),
) -> KeptPlacement:
    """Plan whether a converted model should be stored in OPFS or Cache API, and which LRU entries to evict."""
    if model_bytes <= 0:
        return KeptPlacement("none", "invalid_size")
    target = "opfs" if opfs_available else ("cache" if cache_available else "none")
    if target == "none":
        return KeptPlacement("none", "no_storage_backend")
    if model_bytes <= quota_remaining:
        return KeptPlacement(target, "fits_quota")
    # LRU eviction plan (oldest last_used_ms first)
    ordered = sorted(existing_entries, key=lambda e: int(e.get("last_used_ms", 0)))
    freed = 0
    evict: list[str] = []
    for entry in ordered:
        if entry.get("pinned"):
            continue
        evict.append(str(entry["key"]))
        freed += int(entry.get("bytes", 0))
        if quota_remaining + freed >= model_bytes:
            return KeptPlacement(target, "fits_after_lru_eviction", tuple(evict))
    return KeptPlacement("none", "exceeds_quota_even_after_eviction")


def find_expired_partials(
    partials: Sequence[Mapping[str, Any]],
    now_ms: int,
    ttl_ms: int = DEFAULT_PARTIAL_TTL_MS,
) -> list[str]:
    """Return keys of incomplete OPFS conversion partials older than ttl_ms."""
    expired: list[str] = []
    for p in partials:
        updated_ms = int(p.get("updated_ms", 0))
        if now_ms - updated_ms > ttl_ms:
            expired.append(str(p["key"]))
    return expired


def classify_model_source_kind(model: Mapping[str, Any]) -> str:
    """Classify a catalog/user model record into its canonical loader source kind."""
    if model.get("translation"):
        return "translation"
    if model.get("hf"):
        hf = model["hf"]
        if isinstance(hf, Mapping) and hf.get("files") and not hf.get("repo"):
            return "local-folder"
        return "huggingface"
    if model.get("files"):
        return "two-files"
    if model.get("urls"):
        return "two-urls"
    return "site-checkpoint"
