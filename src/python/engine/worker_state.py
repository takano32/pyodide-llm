"""T971.2 (hardened in T1686, T1699): Canonical Python worker planning & coordination state machines.

Unifies non-I/O state machines from src/runtime/worker/ (ranges, load, convert,
kv-snapshot, timing, weights, alone, conduct, extensions, vision, translate),
plus Pyodide MEMFS temporary directory cleanup helpers.
SAB thread tables (jobs.ts), Pyodide boot (worker/pyodide.ts), and WASM memory
pooling (worker/pool.ts) stay in TS.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, cast

HF_PART_BYTES: Final[int] = 16 * 1024 * 1024
HF_SMALL_PART_BYTES: Final[int] = 8 * 1024 * 1024
HF_FAST_BYTES_PER_SECOND: Final[float] = 4_000_000.0
_MAX_RANGE_CHUNKS: Final[int] = 1_000_000

MEMFS_TEMP_PREFIXES: Final[tuple[str, ...]] = (
    "pyodide-llm-",
    "pllm-",
    "tmp",
    "convert-",
    "infer-",
    "kv-snap-",
)
MEMFS_TEMP_SUFFIXES: Final[tuple[str, ...]] = (
    ".tmp",
    ".part",
    ".staging",
)
_MAX_CLEANUP_ENTRIES: Final[int] = 100_000

LifecycleState = Literal["idle", "loading", "ready", "generating", "error"]
_VALID_LIFECYCLE_STATES: Final[frozenset[str]] = frozenset(
    {"idle", "loading", "ready", "generating", "error"}
)


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(value: object, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}")
    return result


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_tmp_dir(tmp_dir: str | os.PathLike[str]) -> Path:
    raw_tmp_dir = cast(object, tmp_dir)
    if isinstance(raw_tmp_dir, bytes) or not isinstance(raw_tmp_dir, (str, os.PathLike)):
        raise ValueError(f"tmp_dir must be a path string or PathLike, got {type(tmp_dir).__name__}")
    raw = os.fspath(tmp_dir)
    raw_obj = cast(object, raw)
    if not isinstance(raw_obj, str) or not raw_obj.strip() or "\x00" in raw_obj:
        raise ValueError(f"tmp_dir must be a non-empty path without NUL bytes, got {raw!r}")
    path = Path(raw)
    resolved = path.resolve(strict=False)
    if len(resolved.parts) <= 1:
        raise ValueError(f"refusing to operate on filesystem root: {tmp_dir!r}")
    return path


def _validate_affix_list(values: Sequence[str], name: str) -> tuple[str, ...]:
    raw_values = cast(object, values)
    if isinstance(raw_values, (str, bytes)) or not isinstance(raw_values, Sequence):
        raise ValueError(f"{name} must be a sequence of non-empty strings, got {type(values).__name__}")
    validated: list[str] = []
    for item in values:
        raw_item = cast(object, item)
        if not isinstance(raw_item, str) or not raw_item or "\x00" in raw_item or "/" in raw_item or "\\" in raw_item:
            raise ValueError(f"{name} entries must be non-empty filename tokens, got {item!r}")
        if item in (".", ".."):
            raise ValueError(f"{name} entries must not be relative path tokens, got {item!r}")
        validated.append(item)
    return tuple(validated)


def worth_retrying_status(status: int) -> bool:
    """HTTP status codes worth retrying for HF Range downloads."""
    code = _require_int(status, "status", min_value=0)
    return 500 <= code <= 599 or code == 408 or code == 429


def plan_range_chunks(
    total_bytes: int,
    *,
    bytes_per_second: float = 0.0,
    start_offset: int = 0,
) -> list[tuple[int, int]]:
    """Split [start_offset, total_bytes) into adaptive HF Range byte intervals [begin, end)."""
    total = _require_int(total_bytes, "total_bytes", min_value=0)
    offset = _require_int(start_offset, "start_offset", min_value=0)
    bps = _require_finite_float(bytes_per_second, "bytes_per_second", min_value=0.0)
    if total <= offset:
        return []
    part = HF_PART_BYTES if bps >= HF_FAST_BYTES_PER_SECOND else HF_SMALL_PART_BYTES
    remaining = total - offset
    chunk_count = (remaining + part - 1) // part
    if chunk_count > _MAX_RANGE_CHUNKS:
        raise ValueError(
            f"range plan requires {chunk_count} chunks, exceeding maximum {_MAX_RANGE_CHUNKS}"
        )
    chunks: list[tuple[int, int]] = []
    pos = offset
    while pos < total:
        end = min(total, pos + part)
        chunks.append((pos, end))
        pos = end
    return chunks


@dataclass
class LoadLifecycle:
    """Deterministic worker model-load epoch & cancellation state machine."""

    epoch: int = 0
    state: LifecycleState = "idle"
    active_model_id: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        self.epoch = _require_int(self.epoch, "epoch", min_value=0)
        raw_state = cast(object, self.state)
        if not isinstance(raw_state, str) or raw_state not in _VALID_LIFECYCLE_STATES:
            raise ValueError(
                f"state must be one of {sorted(_VALID_LIFECYCLE_STATES)}, got {self.state!r}"
            )
        if self.active_model_id is not None:
            _require_non_empty_str(self.active_model_id, "active_model_id")
        raw_timings = cast(object, self.timings_ms)
        if not isinstance(raw_timings, dict):
            raise ValueError(f"timings_ms must be a dict, got {type(self.timings_ms).__name__}")
        for phase, ms in list(self.timings_ms.items()):
            _require_non_empty_str(phase, "phase")
            self.timings_ms[phase] = _require_finite_float(ms, f"timings_ms[{phase!r}]", min_value=0.0)

    def begin_load(self, model_id: str) -> int:
        mid = _require_non_empty_str(model_id, "model_id")
        self.epoch += 1
        self.state = "loading"
        self.active_model_id = mid
        self.timings_ms.clear()
        return self.epoch

    def record_timing(self, phase: str, ms: float) -> None:
        key = _require_non_empty_str(phase, "phase")
        val = _require_finite_float(ms, "ms")
        self.timings_ms[key] = max(0.0, val)

    def mark_ready(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch:
            return False
        self.state = "ready"
        return True

    def mark_generating(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch or self.state != "ready":
            return False
        self.state = "generating"
        return True

    def finish_generating(self, epoch: int) -> bool:
        ep = _require_int(epoch, "epoch", min_value=0)
        if ep != self.epoch:
            return False
        self.state = "ready"
        return True

    def cancel(self) -> int:
        self.epoch += 1
        if self.state in ("loading", "generating"):
            self.state = "idle" if self.state == "loading" else "ready"
        return self.epoch


@dataclass
class KvSnapshotBudget:
    """LRU budget controller for KV-cache snapshots (worker/kv-snapshot.ts)."""

    max_bytes: int
    entries: dict[str, int] = field(default_factory=dict[str, int])

    def __post_init__(self) -> None:
        self.max_bytes = _require_int(self.max_bytes, "max_bytes", min_value=0)
        raw_entries = cast(object, self.entries)
        if not isinstance(raw_entries, dict):
            raise ValueError(f"entries must be a dict, got {type(self.entries).__name__}")
        running_total = 0
        for key, size in self.entries.items():
            _require_non_empty_str(key, "key")
            checked = _require_int(size, f"entries[{key!r}]", min_value=1)
            running_total += checked
        if running_total > self.max_bytes:
            raise ValueError(
                f"initial entries total {running_total} bytes exceeds max_bytes {self.max_bytes}"
            )

    def total_bytes(self) -> int:
        return sum(self.entries.values())

    def admit(self, key: str, size_bytes: int) -> list[str]:
        """Admit snapshot `key` of `size_bytes`, returning evicted keys in FIFO/LRU order."""
        k = _require_non_empty_str(key, "key")
        size = _require_int(size_bytes, "size_bytes")
        if size <= 0 or size > self.max_bytes:
            return []
        evicted: list[str] = []
        if k in self.entries:
            del self.entries[k]
        while self.total_bytes() + size > self.max_bytes and self.entries:
            oldest = next(iter(self.entries))
            del self.entries[oldest]
            evicted.append(oldest)
        self.entries[k] = size
        return evicted


@dataclass(frozen=True)
class MemfsCleanupReport:
    """Summary of a Pyodide MEMFS temporary directory cleanup pass."""

    removed_files: int = 0
    removed_dirs: int = 0
    reclaimed_bytes: int = 0
    skipped: int = 0
    errors: tuple[str, ...] = ()

    @property
    def total_removed(self) -> int:
        return self.removed_files + self.removed_dirs


def _remove_dir_tree(
    root: Path,
    *,
    errors: list[str],
    budget: list[int],
) -> tuple[int, int, int, int]:
    """Recursively remove `root` without following symlinks; returns (files, dirs, bytes, skipped)."""
    removed_files = 0
    removed_dirs = 0
    reclaimed_bytes = 0
    skipped = 0

    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return (0, 0, 0, 0)
    except OSError as exc:
        errors.append(f"{root.name}: {exc.strerror or exc}")
        return (0, 0, 0, 1)

    for entry in entries:
        if budget[0] <= 0:
            skipped += 1
            continue
        budget[0] -= 1
        entry_path = Path(entry.path)
        try:
            is_link = entry.is_symlink()
            if not is_link and entry.is_dir(follow_symlinks=False):
                sub_f, sub_d, sub_b, sub_s = _remove_dir_tree(
                    entry_path,
                    errors=errors,
                    budget=budget,
                )
                removed_files += sub_f
                removed_dirs += sub_d
                reclaimed_bytes += sub_b
                skipped += sub_s
                continue

            size = 0
            if not is_link:
                try:
                    size = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    size = 0
            os.unlink(entry_path)
            removed_files += 1
            reclaimed_bytes += max(0, size)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{entry.name}: {exc.strerror or exc}")
            skipped += 1

    try:
        os.rmdir(root)
        removed_dirs += 1
    except FileNotFoundError:
        pass
    except OSError as exc:
        errors.append(f"{root.name}: {exc.strerror or exc}")
        skipped += 1

    return (removed_files, removed_dirs, reclaimed_bytes, skipped)


def cleanup_memfs_temp(
    tmp_dir: str | os.PathLike[str],
    *,
    prefixes: Sequence[str] = MEMFS_TEMP_PREFIXES,
    suffixes: Sequence[str] = MEMFS_TEMP_SUFFIXES,
    min_age_seconds: float = 0.0,
    now: float | None = None,
) -> MemfsCleanupReport:
    """Safely remove matching temporary files/directories inside `tmp_dir`.

    Never raises on missing/already-removed paths or read-only entries, never follows
    symlinks outside `tmp_dir`, and never touches entries that do not match `prefixes`
    or `suffixes`.
    """
    target = _validate_tmp_dir(tmp_dir)
    valid_prefixes = _validate_affix_list(prefixes, "prefixes")
    valid_suffixes = _validate_affix_list(suffixes, "suffixes")
    age_limit = _require_finite_float(min_age_seconds, "min_age_seconds", min_value=0.0)
    current_time = (
        _require_finite_float(now, "now", min_value=0.0)
        if now is not None
        else (time.time() if age_limit > 0.0 else 0.0)
    )

    if not valid_prefixes and not valid_suffixes:
        return MemfsCleanupReport()

    try:
        if target.is_symlink() or not target.exists():
            return MemfsCleanupReport()
        if not target.is_dir():
            return MemfsCleanupReport(skipped=1)
        entries = list(os.scandir(target))
    except FileNotFoundError:
        return MemfsCleanupReport()
    except OSError as exc:
        return MemfsCleanupReport(skipped=1, errors=(f"{target.name}: {exc.strerror or exc}",))

    removed_files = 0
    removed_dirs = 0
    reclaimed_bytes = 0
    skipped = 0
    errors: list[str] = []
    budget = [_MAX_CLEANUP_ENTRIES]

    for entry in entries:
        name = entry.name
        matches = (bool(valid_prefixes) and name.startswith(valid_prefixes)) or (
            bool(valid_suffixes) and name.endswith(valid_suffixes)
        )
        if not matches:
            skipped += 1
            continue

        if budget[0] <= 0:
            skipped += 1
            continue

        try:
            st = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{name}: {exc.strerror or exc}")
            skipped += 1
            continue

        if age_limit > 0.0 and (current_time - st.st_mtime) < age_limit:
            skipped += 1
            continue

        budget[0] -= 1
        entry_path = Path(entry.path)
        try:
            is_link = entry.is_symlink()
            if not is_link and entry.is_dir(follow_symlinks=False):
                sub_f, sub_d, sub_b, sub_s = _remove_dir_tree(
                    entry_path,
                    errors=errors,
                    budget=budget,
                )
                removed_files += sub_f
                removed_dirs += sub_d
                reclaimed_bytes += sub_b
                skipped += sub_s
            else:
                os.unlink(entry_path)
                removed_files += 1
                if not is_link:
                    reclaimed_bytes += max(0, st.st_size)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{name}: {exc.strerror or exc}")
            skipped += 1

    return MemfsCleanupReport(
        removed_files=removed_files,
        removed_dirs=removed_dirs,
        reclaimed_bytes=reclaimed_bytes,
        skipped=skipped,
        errors=tuple(errors),
    )


@contextmanager
def memfs_temp_scope(
    tmp_dir: str | os.PathLike[str],
    *,
    prefix: str = "pyodide-llm-",
) -> Generator[Path, None, None]:
    """Create a per-operation MEMFS scratch directory under `tmp_dir` and always clean it up on exit."""
    target = _validate_tmp_dir(tmp_dir)
    (valid_prefix,) = _validate_affix_list((prefix,), "prefix")
    target.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=valid_prefix, dir=os.fspath(target)))
    try:
        yield workdir
    finally:
        _remove_dir_tree(workdir, errors=[], budget=[_MAX_CLEANUP_ENTRIES])


__all__ = [
    "HF_FAST_BYTES_PER_SECOND",
    "HF_PART_BYTES",
    "HF_SMALL_PART_BYTES",
    "KvSnapshotBudget",
    "LifecycleState",
    "LoadLifecycle",
    "MEMFS_TEMP_PREFIXES",
    "MEMFS_TEMP_SUFFIXES",
    "MemfsCleanupReport",
    "cleanup_memfs_temp",
    "memfs_temp_scope",
    "plan_range_chunks",
    "worth_retrying_status",
]
