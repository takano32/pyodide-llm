"""engine/cache_health.py (T931.1.1, T1608): Checkpoint manifest integrity validation & OPFS GC planner.

Validates cached checkpoint manifests (chunk count, total bytes, schema version) and
computes safe garbage-collection plans for incomplete, corrupt, or orphaned OPFS chunks.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard, cast

__all__ = [
    "CURRENT_MANIFEST_VERSION",
    "MAX_MANIFEST_BYTES",
    "MAX_MANIFEST_CHUNKS",
    "ManifestCheckResult",
    "plan_opfs_gc",
    "repair_checkpoint_store",
    "scan_checkpoint_store",
    "validate_checkpoint_manifest",
]

CURRENT_MANIFEST_VERSION: int = 1
MAX_MANIFEST_CHUNKS: int = 100_000
MAX_MANIFEST_BYTES: int = 1024 * 1024  # 1 MiB cap to avoid OOM on corrupted manifest.json
_ORPHAN_SUFFIXES: tuple[str, ...] = (".tmp", ".part", ".incomplete", ".lock")


def _empty_str_list() -> list[str]:
    return []


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_non_negative_int(value: object) -> int | None:
    """Parse an integer or whole finite float >= 0; reject bool, NaN, Inf, negative, or non-numeric."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0 and value.is_integer():
            return int(value)
        return None
    return None


def _safe_byte_size(value: object) -> int:
    parsed = _parse_non_negative_int(value)
    return parsed if parsed is not None else 0


def _is_safe_relative_name(name: str) -> bool:
    if not name or name in (".", ".."):
        return False
    return "/" not in name and "\\" not in name and "\x00" not in name


@dataclass(frozen=True)
class ManifestCheckResult:
    """Integrity assessment of a single cached model directory."""

    model_id: str
    status: str  # "healthy" | "incomplete" | "corrupt" | "version_mismatch"
    expected_chunks: int
    actual_chunks: int
    expected_bytes: int
    actual_bytes: int
    missing_chunks: list[str] = field(default_factory=_empty_str_list)
    orphan_files: list[str] = field(default_factory=_empty_str_list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "status": self.status,
            "expected_chunks": self.expected_chunks,
            "actual_chunks": self.actual_chunks,
            "expected_bytes": self.expected_bytes,
            "actual_bytes": self.actual_bytes,
            "missing_chunks": list(self.missing_chunks),
            "orphan_files": list(self.orphan_files),
            "reason": self.reason,
        }


def _normalize_files_by_name(files_by_name: Mapping[str, int]) -> tuple[dict[str, int], list[str], int]:
    normalized_files: dict[str, int] = {}
    invalid_file_sizes: list[str] = []
    for raw_name, raw_sz in files_by_name.items():
        if not isinstance(cast(object, raw_name), str):
            continue
        parsed_sz = _parse_non_negative_int(raw_sz)
        if parsed_sz is None:
            invalid_file_sizes.append(raw_name)
            normalized_files[raw_name] = -1
        else:
            normalized_files[raw_name] = parsed_sz
    actual_bytes = sum(sz for sz in normalized_files.values() if sz > 0)
    return normalized_files, invalid_file_sizes, actual_bytes


def _fail_manifest(
    model_id: str,
    status: str,
    expected_chunks: int,
    actual_chunks: int,
    expected_bytes: int,
    actual_bytes: int,
    orphan_files: list[str],
    reason: str,
    *,
    missing_chunks: list[str] | None = None,
) -> ManifestCheckResult:
    return ManifestCheckResult(
        model_id=model_id,
        status=status,
        expected_chunks=expected_chunks,
        actual_chunks=actual_chunks,
        expected_bytes=expected_bytes,
        actual_bytes=actual_bytes,
        missing_chunks=missing_chunks if missing_chunks is not None else [],
        orphan_files=orphan_files,
        reason=reason,
    )


def _parse_manifest_header(
    model_id: str,
    manifest: Mapping[str, Any] | None,
    normalized_files: dict[str, int],
    actual_bytes: int,
    expected_version: int,
) -> tuple[int, int] | ManifestCheckResult:
    all_files = sorted(normalized_files.keys())
    file_count = len(normalized_files)
    if not manifest or not isinstance(cast(object, manifest), Mapping):
        return _fail_manifest(
            model_id, "incomplete", 0, file_count, 0, actual_bytes, all_files, "Missing or unreadable manifest"
        )

    version = manifest.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != expected_version:
        return _fail_manifest(
            model_id,
            "version_mismatch",
            _safe_byte_size(manifest.get("chunks", 0)),
            file_count,
            _safe_byte_size(manifest.get("total_bytes", 0)),
            actual_bytes,
            all_files,
            f"Manifest version {version!r} != expected {expected_version}",
        )

    raw_chunks = manifest.get("chunks", 0)
    expected_chunks: int | None = 0 if raw_chunks is None else _parse_non_negative_int(raw_chunks)
    if expected_chunks is None:
        return _fail_manifest(
            model_id, "corrupt", 0, file_count, 0, actual_bytes, all_files, f"Invalid manifest chunks value: {raw_chunks!r}"
        )

    raw_total_bytes = manifest.get("total_bytes", 0)
    expected_bytes: int | None = 0 if raw_total_bytes is None else _parse_non_negative_int(raw_total_bytes)
    if expected_bytes is None:
        return _fail_manifest(
            model_id,
            "corrupt",
            expected_chunks,
            file_count,
            0,
            actual_bytes,
            all_files,
            f"Invalid manifest total_bytes value: {raw_total_bytes!r}",
        )
    return expected_chunks, expected_bytes


def _resolve_expected_chunk_names(
    model_id: str,
    manifest: Mapping[str, Any],
    expected_chunks: int,
    expected_bytes: int,
    normalized_files: dict[str, int],
    actual_bytes: int,
    max_chunks: int,
) -> list[str] | ManifestCheckResult:
    all_files = sorted(normalized_files.keys())
    file_count = len(normalized_files)
    manifest_files_raw = manifest.get("files")
    manifest_files: list[Any] | tuple[Any, ...] | None = None
    if manifest_files_raw is not None:
        if not isinstance(manifest_files_raw, (list, tuple)):
            return _fail_manifest(
                model_id, "corrupt", expected_chunks, file_count, expected_bytes, actual_bytes, all_files,
                "Manifest files field must be a list",
            )
        manifest_files = cast(list[Any] | tuple[Any, ...], manifest_files_raw)
        if len(manifest_files) > max_chunks:
            return _fail_manifest(
                model_id, "corrupt", len(manifest_files), file_count, expected_bytes, actual_bytes, all_files,
                f"Manifest declares {len(manifest_files)} files, exceeding limit {max_chunks}",
            )

    if manifest_files:
        expected_names = [str(name) for name in manifest_files]
        if any(not _is_safe_relative_name(name) for name in expected_names):
            return _fail_manifest(
                model_id, "corrupt", len(expected_names), file_count, expected_bytes, actual_bytes, all_files,
                "Manifest contains unsafe or empty file name",
            )
        return expected_names
    if expected_chunks > max_chunks:
        return _fail_manifest(
            model_id, "corrupt", expected_chunks, file_count, expected_bytes, actual_bytes, all_files,
            f"Manifest declares {expected_chunks} chunks, exceeding limit {max_chunks}",
        )
    if expected_chunks > 0:
        raw_prefix = manifest.get("prefix", "chunk")
        prefix = str(raw_prefix) if raw_prefix is not None else "chunk"
        if not _is_safe_relative_name(prefix):
            return _fail_manifest(
                model_id, "corrupt", expected_chunks, file_count, expected_bytes, actual_bytes, all_files,
                f"Manifest contains unsafe prefix: {raw_prefix!r}",
            )
        return [f"{prefix}.{i:03d}" for i in range(expected_chunks)]
    return _fail_manifest(
        model_id, "corrupt", expected_chunks, file_count, expected_bytes, actual_bytes, all_files,
        "Manifest declares zero chunks",
    )


def _validate_declared_file_sizes(
    model_id: str,
    manifest: Mapping[str, Any],
    expected_names: list[str],
    normalized_files: dict[str, int],
    expected_bytes: int,
    present_expected_bytes: int,
    actual_expected_count: int,
    orphans: list[str],
) -> ManifestCheckResult | None:
    file_sizes = manifest.get("file_sizes")
    if file_sizes is None:
        return None
    if not isinstance(file_sizes, Mapping):
        return _fail_manifest(
            model_id, "corrupt", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, "Manifest file_sizes field must be a mapping",
        )
    file_sizes_map = cast(Mapping[str, Any], file_sizes)
    mismatched: list[str] = []
    for name in expected_names:
        if name in file_sizes_map:
            declared = _parse_non_negative_int(file_sizes_map[name])
            if declared is None or normalized_files[name] != declared:
                mismatched.append(name)
    if mismatched:
        return _fail_manifest(
            model_id, "corrupt", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, f"Chunk size mismatch for: {', '.join(mismatched)}",
        )
    return None


def validate_checkpoint_manifest(
    model_id: str,
    manifest: Mapping[str, Any] | None,
    files_by_name: Mapping[str, int],
    *,
    expected_version: int = CURRENT_MANIFEST_VERSION,
    max_chunks: int = MAX_MANIFEST_CHUNKS,
) -> ManifestCheckResult:
    """Validate an OPFS checkpoint directory against its manifest metadata."""
    if not isinstance(cast(object, model_id), str) or not model_id:
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(cast(object, files_by_name), Mapping):
        raise TypeError(f"files_by_name must be a mapping, got {type(files_by_name).__name__}")
    if not _is_positive_int(expected_version):
        raise ValueError(f"expected_version must be a positive integer, got {expected_version!r}")
    if not _is_positive_int(max_chunks):
        raise ValueError(f"max_chunks must be a positive integer, got {max_chunks!r}")

    normalized_files, invalid_file_sizes, actual_bytes = _normalize_files_by_name(files_by_name)
    header = _parse_manifest_header(model_id, manifest, normalized_files, actual_bytes, expected_version)
    if isinstance(header, ManifestCheckResult):
        return header
    expected_chunks, expected_bytes = header

    manifest_map = cast(Mapping[str, Any], manifest)
    names_or_err = _resolve_expected_chunk_names(
        model_id, manifest_map, expected_chunks, expected_bytes, normalized_files, actual_bytes, max_chunks
    )
    if isinstance(names_or_err, ManifestCheckResult):
        return names_or_err
    expected_names = names_or_err

    expected_set = set(expected_names)
    missing = [name for name in expected_names if name not in normalized_files]
    orphans = sorted(name for name in normalized_files if name not in expected_set and name != "manifest.json")
    present_expected_bytes = sum(max(0, normalized_files[name]) for name in expected_names if name in normalized_files)
    actual_expected_count = len(expected_names) - len(missing)

    if missing:
        return _fail_manifest(
            model_id, "incomplete", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, f"Missing {len(missing)} of {len(expected_names)} chunks", missing_chunks=missing,
        )

    bad_size_chunks = [name for name in expected_names if name in invalid_file_sizes]
    if bad_size_chunks:
        return _fail_manifest(
            model_id, "corrupt", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, f"Invalid chunk size value(s) detected: {', '.join(bad_size_chunks)}",
        )

    zero_chunks = [name for name in expected_names if normalized_files[name] <= 0]
    if zero_chunks:
        return _fail_manifest(
            model_id, "corrupt", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, f"Zero-byte chunk(s) detected: {', '.join(zero_chunks)}",
        )

    size_err = _validate_declared_file_sizes(
        model_id, manifest_map, expected_names, normalized_files, expected_bytes,
        present_expected_bytes, actual_expected_count, orphans,
    )
    if size_err is not None:
        return size_err

    if expected_bytes > 0 and present_expected_bytes != expected_bytes:
        return _fail_manifest(
            model_id, "corrupt", len(expected_names), actual_expected_count, expected_bytes, present_expected_bytes,
            orphans, f"Total bytes {present_expected_bytes} != expected {expected_bytes}",
        )

    return ManifestCheckResult(
        model_id=model_id,
        status="healthy",
        expected_chunks=len(expected_names),
        actual_chunks=actual_expected_count,
        expected_bytes=expected_bytes,
        actual_bytes=present_expected_bytes,
        orphan_files=orphans,
        reason="ok",
    )


def plan_opfs_gc(
    model_dirs: Mapping[str, Mapping[str, Any]],
    *,
    root_files: Mapping[str, int] | None = None,
    expected_version: int = CURRENT_MANIFEST_VERSION,
    max_chunks: int = MAX_MANIFEST_CHUNKS,
) -> dict[str, Any]:
    """Scan OPFS model entries & root files and return a safe GC plan.

    Each value in `model_dirs` is `{"manifest": dict | None, "files": {name: size_bytes}}`.
    Healthy models are preserved (only stray orphan files inside them are marked for GC);
    incomplete/corrupt/version_mismatch models are marked for full cleanup & refetch.
    """
    if not isinstance(cast(object, model_dirs), Mapping):
        raise TypeError(f"model_dirs must be a mapping, got {type(model_dirs).__name__}")
    if root_files is not None and not isinstance(cast(object, root_files), Mapping):
        raise TypeError(f"root_files must be a mapping or None, got {type(root_files).__name__}")
    if not _is_positive_int(expected_version):
        raise ValueError(f"expected_version must be a positive integer, got {expected_version!r}")
    if not _is_positive_int(max_chunks):
        raise ValueError(f"max_chunks must be a positive integer, got {max_chunks!r}")

    healthy: list[str] = []
    broken: list[dict[str, Any]] = []
    delete_paths: list[str] = []
    reclaimable_bytes = 0

    for model_id in sorted(model_dirs.keys()):
        entry = model_dirs[model_id]
        if isinstance(cast(object, entry), Mapping):
            manifest = entry.get("manifest")
            raw_files = entry.get("files")
            files: Mapping[str, Any] = cast(Mapping[str, Any], raw_files) if isinstance(raw_files, Mapping) else {}
        else:
            manifest = None
            files = {}
        check = validate_checkpoint_manifest(
            model_id,
            manifest,
            files,
            expected_version=expected_version,
            max_chunks=max_chunks,
        )
        if check.status == "healthy":
            healthy.append(model_id)
            for orphan in check.orphan_files:
                delete_paths.append(f"{model_id}/{orphan}")
                reclaimable_bytes += _safe_byte_size(files.get(orphan, 0))
        else:
            broken.append(check.to_dict())
            for fname, fsize in sorted(files.items()):
                delete_paths.append(f"{model_id}/{fname}")
                reclaimable_bytes += _safe_byte_size(fsize)

    for fname, fsize in sorted((root_files or {}).items()):
        if isinstance(cast(object, fname), str) and fname.endswith(_ORPHAN_SUFFIXES):
            delete_paths.append(fname)
            reclaimable_bytes += _safe_byte_size(fsize)

    return {
        "healthy_models": healthy,
        "broken_models": broken,
        "delete_paths": delete_paths,
        "reclaimable_bytes": reclaimable_bytes,
    }


def scan_checkpoint_store(
    root_dir: str | Path,
    *,
    max_manifest_bytes: int = MAX_MANIFEST_BYTES,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Scan a local checkpoint cache directory mirroring OPFS layout (T1293).

    Returns `(model_dirs, root_files)` ready for `plan_opfs_gc`.
    Corrupted, oversized, or unreadable `manifest.json` files are normalized to `manifest=None`.
    """
    if not isinstance(cast(object, root_dir), (str, Path)):
        raise TypeError(f"root_dir must be a str or Path, got {type(root_dir).__name__}")
    if not _is_positive_int(max_manifest_bytes):
        raise ValueError(f"max_manifest_bytes must be a positive integer, got {max_manifest_bytes!r}")

    root = Path(root_dir)
    model_dirs: dict[str, dict[str, Any]] = {}
    root_files: dict[str, int] = {}
    if not root.exists():
        return model_dirs, root_files
    if not root.is_dir():
        raise ValueError(f"Checkpoint store root must be a directory: {root}")

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_file():
            try:
                root_files[entry.name] = entry.stat().st_size
            except OSError:
                continue
        elif entry.is_dir():
            files: dict[str, int] = {}
            for child in sorted(entry.iterdir(), key=lambda p: p.name):
                if child.is_file():
                    try:
                        files[child.name] = child.stat().st_size
                    except OSError:
                        continue
            manifest: dict[str, Any] | None = None
            manifest_path = entry / "manifest.json"
            if manifest_path.is_file():
                try:
                    if manifest_path.stat().st_size <= max_manifest_bytes:
                        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            manifest = cast(dict[str, Any], loaded)
                except (OSError, ValueError):
                    manifest = None
            model_dirs[entry.name] = {"manifest": manifest, "files": files}
    return model_dirs, root_files


def repair_checkpoint_store(
    root_dir: str | Path,
    *,
    expected_version: int = CURRENT_MANIFEST_VERSION,
    max_chunks: int = MAX_MANIFEST_CHUNKS,
    max_manifest_bytes: int = MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    """Detect broken checkpoints & orphan temp files under `root_dir` and remove them safely (T1293)."""
    if not isinstance(cast(object, root_dir), (str, Path)):
        raise TypeError(f"root_dir must be a str or Path, got {type(root_dir).__name__}")
    if not _is_positive_int(expected_version):
        raise ValueError(f"expected_version must be a positive integer, got {expected_version!r}")
    if not _is_positive_int(max_chunks):
        raise ValueError(f"max_chunks must be a positive integer, got {max_chunks!r}")
    if not _is_positive_int(max_manifest_bytes):
        raise ValueError(f"max_manifest_bytes must be a positive integer, got {max_manifest_bytes!r}")

    root = Path(root_dir)
    root_resolved = root.resolve()
    model_dirs, root_files = scan_checkpoint_store(root, max_manifest_bytes=max_manifest_bytes)
    plan = plan_opfs_gc(
        model_dirs,
        root_files=root_files,
        expected_version=expected_version,
        max_chunks=max_chunks,
    )
    deleted: list[str] = []
    failed: list[dict[str, str]] = []
    reclaimed = 0

    for rel_path in plan["delete_paths"]:
        target = root / rel_path
        try:
            target_resolved = target.resolve()
            if not target_resolved.is_relative_to(root_resolved):
                failed.append({"path": rel_path, "error": "Refused path outside checkpoint store root"})
                continue
            size = target.stat().st_size if target.is_file() else 0
            if target.is_file():
                target.unlink()
                deleted.append(rel_path)
                reclaimed += size
        except OSError as exc:
            failed.append({"path": rel_path, "error": str(exc)})

    # Remove now-empty broken model directories
    for broken in plan["broken_models"]:
        model_dir = root / broken["model_id"]
        if model_dir.is_dir():
            try:
                if model_dir.resolve().is_relative_to(root_resolved) and not any(model_dir.iterdir()):
                    model_dir.rmdir()
            except OSError:
                pass

    return {
        "healthy_models": plan["healthy_models"],
        "broken_models": plan["broken_models"],
        "deleted_paths": deleted,
        "failed_deletes": failed,
        "reclaimed_bytes": reclaimed,
    }
