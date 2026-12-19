"""T971.1, T1672, T1795: Canonical Python storage placement, expiry, source, failure & KV-cap planning.

Unifies the pure planning / classification rules of src/runtime/kept.ts,
src/runtime/kept/{opfs,cache,place}.ts, src/runtime/worker/sources.ts,
src/runtime/worker/outdated.ts, src/runtime/failure.ts, and src/runtime/updated.ts.
OPFS/Cache/Fetch I/O stays in thin TS glue.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, TypeGuard, cast
from urllib.parse import urlparse

__all__ = [
    "DEFAULT_PARTIAL_TTL_MS",
    "FAILURE_KINDS",
    "MAX_LRU_ENTRIES",
    "SLOWER_MESSAGE",
    "UPDATED_MESSAGE",
    "KeptPlacement",
    "cap_kv_max_seq_len",
    "classify_failure",
    "classify_model_source_kind",
    "find_expired_partials",
    "is_of_this_build",
    "kv_bytes_per_token",
    "plan_kept_placement",
]

UPDATED_MESSAGE: str = "The site was updated while this page was open. Reload the page to go on."
SLOWER_MESSAGE: str = "the site was updated: reload for full speed"
FAILURE_KINDS: tuple[str, ...] = ("refused", "memory", "runtime", "updated", "late", "cut-short")
DEFAULT_PARTIAL_TTL_MS: int = 7 * 24 * 60 * 60 * 1000  # 7 days
MAX_LRU_ENTRIES: int = 100_000

BackendKind = Literal["opfs", "cache", "none"]
_VALID_BACKENDS: tuple[str, ...] = ("opfs", "cache", "none")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_finite_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    return None


def _parse_non_negative_int(value: object, default: int = 0) -> int:
    parsed = _parse_finite_int(value)
    return parsed if parsed is not None and parsed >= 0 else default


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive int, not bool")
    if isinstance(value, numbers.Integral):
        iv = int(value)
    elif isinstance(value, numbers.Real):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be a finite positive integer, got {value!r}")
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    else:
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}")
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _require_reserve_ratio(value: object) -> Fraction:
    if isinstance(value, bool):
        raise TypeError("reserve_ratio must be a float in [0.0, 1.0), not bool")
    if isinstance(value, numbers.Real):
        fv = float(value)
    else:
        raise TypeError(f"reserve_ratio must be a real number, got {type(value).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"reserve_ratio must be finite, got {value!r}")
    if fv < 0.0 or fv >= 1.0:
        raise ValueError(f"reserve_ratio must be in [0.0, 1.0), got {fv}")
    return Fraction(str(fv))


def kv_bytes_per_token(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_element: int = 2,
) -> int:
    """Return exact KV cache byte footprint per sequence token (K + V across all layers)."""
    layers = _require_positive_int(n_layers, "n_layers")
    kv_heads = _require_positive_int(n_kv_heads, "n_kv_heads")
    hdim = _require_positive_int(head_dim, "head_dim")
    bpe = _require_positive_int(bytes_per_element, "bytes_per_element")
    return 2 * layers * kv_heads * hdim * bpe


def cap_kv_max_seq_len(
    requested_max_seq_len: int,
    available_bytes: int,
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_element: int = 2,
    reserve_ratio: float = 0.25,
    min_seq_len: int = 1,
) -> int:
    """T1795: Auto-cap KV cache max_seq_len to fit within available_bytes after reserving headroom.

    Computes the exact per-token KV cache footprint ``2 * n_layers * n_kv_heads * head_dim * bytes_per_element``,
    reserves ``reserve_ratio`` of ``available_bytes`` as headroom, and caps ``requested_max_seq_len``
    without exceeding it. Extreme low-memory positive budgets clamp safely to ``min_seq_len``;
    zero or negative budgets raise ``ValueError``.
    """
    requested = _require_positive_int(requested_max_seq_len, "requested_max_seq_len")
    budget = _require_positive_int(available_bytes, "available_bytes")
    floor_seq = _require_positive_int(min_seq_len, "min_seq_len")
    if floor_seq > requested:
        raise ValueError(
            f"min_seq_len ({floor_seq}) must be <= requested_max_seq_len ({requested})"
        )
    reserve = _require_reserve_ratio(reserve_ratio)
    per_token = kv_bytes_per_token(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        bytes_per_element=bytes_per_element,
    )
    usable_ratio = Fraction(1) - reserve
    usable_bytes = (budget * usable_ratio.numerator) // usable_ratio.denominator
    affordable = usable_bytes // per_token
    return min(requested, max(floor_seq, affordable))


@dataclass(frozen=True)
class KeptPlacement:
    backend: str  # "opfs" | "cache" | "none"
    reason: str
    evict_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        raw_backend = cast(object, self.backend)
        if not isinstance(raw_backend, str) or raw_backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {self.backend!r}")
        if not isinstance(cast(object, self.reason), str):
            raise TypeError(f"reason must be a str, got {type(self.reason).__name__}")
        raw_evict = cast(object, self.evict_keys)
        if not isinstance(raw_evict, tuple) or not all(isinstance(cast(object, k), str) for k in self.evict_keys):
            raise TypeError("evict_keys must be a tuple of strings")


def is_of_this_build(address: str, origin: str) -> bool:
    """Return True if `address` is a hashed _astro/ build asset on `origin`."""
    if not isinstance(cast(object, address), str) or not isinstance(cast(object, origin), str) or not address or not origin:
        return False
    try:
        parsed = urlparse(address)
        base = urlparse(origin)
    except ValueError:
        return False
    if not parsed.scheme or not base.scheme or not parsed.netloc or not base.netloc:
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
    raw_msg = cast(object, message)
    msg = raw_msg if isinstance(raw_msg, str) else ("" if raw_msg is None else str(raw_msg))
    if isinstance(kind, str) and kind in FAILURE_KINDS:
        return {"kind": kind, "message": msg, "retryable": kind in ("cut-short", "late")}
    if aborted:
        return {"kind": "cut-short", "message": msg or "aborted", "retryable": False}
    status_code = status if _is_int(status) else None
    if status_code == 404:
        return {"kind": "refused", "message": msg or "not found", "retryable": False}
    if status_code is not None and (status_code >= 500 or status_code == 408 or status_code == 429):
        return {"kind": "cut-short", "message": msg or f"HTTP {status_code}", "retryable": True}
    lower = msg.lower()
    if "out of memory" in lower or "oom" in lower or "allocation failed" in lower:
        return {"kind": "memory", "message": msg, "retryable": False}
    return {"kind": "runtime", "message": msg, "retryable": False}


def plan_kept_placement(
    *,
    model_bytes: int,
    opfs_available: bool,
    cache_available: bool,
    quota_remaining: int,
    existing_entries: Sequence[Mapping[str, Any]] = (),
) -> KeptPlacement:
    """Plan whether a converted model should be stored in OPFS or Cache API, and which LRU entries to evict."""
    parsed_model_bytes = _parse_finite_int(model_bytes)
    if parsed_model_bytes is None or parsed_model_bytes <= 0:
        return KeptPlacement("none", "invalid_size")
    parsed_quota = _parse_finite_int(quota_remaining)
    if parsed_quota is None:
        raise ValueError(f"quota_remaining must be a finite integer, got {quota_remaining!r}")
    raw_existing = cast(object, existing_entries)
    if isinstance(raw_existing, (str, bytes, bytearray)) or not isinstance(raw_existing, Sequence):
        raise TypeError(f"existing_entries must be a sequence of mappings, got {type(existing_entries).__name__}")
    if len(existing_entries) > MAX_LRU_ENTRIES:
        raise ValueError(f"existing_entries length ({len(existing_entries)}) exceeds limit ({MAX_LRU_ENTRIES})")

    target = "opfs" if opfs_available else ("cache" if cache_available else "none")
    if target == "none":
        return KeptPlacement("none", "no_storage_backend")
    if parsed_model_bytes <= parsed_quota:
        return KeptPlacement(target, "fits_quota")

    # LRU eviction plan (oldest last_used_ms first), ignoring malformed entries
    valid_entries = [e for e in existing_entries if isinstance(cast(object, e), Mapping) and "key" in e and e["key"] is not None]
    ordered = sorted(valid_entries, key=lambda e: _parse_non_negative_int(e.get("last_used_ms", 0)))
    freed = 0
    evict: list[str] = []
    for entry in ordered:
        if entry.get("pinned"):
            continue
        evict.append(str(entry["key"]))
        freed += _parse_non_negative_int(entry.get("bytes", 0))
        if parsed_quota + freed >= parsed_model_bytes:
            return KeptPlacement(target, "fits_after_lru_eviction", tuple(evict))
    return KeptPlacement("none", "exceeds_quota_even_after_eviction")


def find_expired_partials(
    partials: Sequence[Mapping[str, Any]],
    now_ms: int,
    ttl_ms: int = DEFAULT_PARTIAL_TTL_MS,
) -> list[str]:
    """Return keys of incomplete OPFS conversion partials older than ttl_ms."""
    raw_partials = cast(object, partials)
    if isinstance(raw_partials, (str, bytes, bytearray)) or not isinstance(raw_partials, Sequence):
        raise TypeError(f"partials must be a sequence of mappings, got {type(partials).__name__}")
    if len(partials) > MAX_LRU_ENTRIES:
        raise ValueError(f"partials length ({len(partials)}) exceeds limit ({MAX_LRU_ENTRIES})")
    parsed_now = _parse_finite_int(now_ms)
    if parsed_now is None or parsed_now < 0:
        raise ValueError(f"now_ms must be a non-negative finite integer, got {now_ms!r}")
    parsed_ttl = _parse_finite_int(ttl_ms)
    if parsed_ttl is None or parsed_ttl < 0:
        raise ValueError(f"ttl_ms must be a non-negative finite integer, got {ttl_ms!r}")

    expired: list[str] = []
    for p in partials:
        if not isinstance(cast(object, p), Mapping) or "key" not in p or p["key"] is None:
            continue
        updated_ms = _parse_non_negative_int(p.get("updated_ms", 0))
        if parsed_now - updated_ms > parsed_ttl:
            expired.append(str(p["key"]))
    return expired


def classify_model_source_kind(model: Mapping[str, Any]) -> str:
    """Classify a catalog/user model record into its canonical loader source kind."""
    if not isinstance(cast(object, model), Mapping):
        raise TypeError(f"model must be a mapping, got {type(model).__name__}")
    if model.get("translation"):
        return "translation"
    if model.get("hf"):
        hf = model["hf"]
        if isinstance(hf, Mapping):
            hf_map = cast(Mapping[str, Any], hf)
            if hf_map.get("files") and not hf_map.get("repo"):
                return "local-folder"
            return "huggingface"
        if False:
            return "local-folder"
        return "huggingface"
    if model.get("files"):
        return "two-files"
    if model.get("urls"):
        return "two-urls"
    return "site-checkpoint"
