"""engine/cache_health.py (T931.1.1): Checkpoint manifest integrity validation & OPFS GC planner.

Validates cached checkpoint manifests (chunk count, total bytes, schema version) and
computes safe garbage-collection plans for incomplete, corrupt, or orphaned OPFS chunks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CURRENT_MANIFEST_VERSION = 1
_ORPHAN_SUFFIXES = (".tmp", ".part", ".incomplete", ".lock")


@dataclass(frozen=True)
class ManifestCheckResult:
    """Integrity assessment of a single cached model directory."""

    model_id: str
    status: str  # "healthy" | "incomplete" | "corrupt" | "version_mismatch"
    expected_chunks: int
    actual_chunks: int
    expected_bytes: int
    actual_bytes: int
    missing_chunks: list[str] = field(default_factory=list)
    orphan_files: list[str] = field(default_factory=list)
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


def validate_checkpoint_manifest(
    model_id: str,
    manifest: Mapping[str, Any] | None,
    files_by_name: Mapping[str, int],
    *,
    expected_version: int = CURRENT_MANIFEST_VERSION,
) -> ManifestCheckResult:
    """Validate an OPFS checkpoint directory against its manifest metadata."""
    actual_bytes = sum(max(0, int(sz)) for sz in files_by_name.values())

    if not manifest or not isinstance(manifest, Mapping):
        return ManifestCheckResult(
            model_id=model_id,
            status="incomplete",
            expected_chunks=0,
            actual_chunks=len(files_by_name),
            expected_bytes=0,
            actual_bytes=actual_bytes,
            orphan_files=sorted(files_by_name.keys()),
            reason="Missing or unreadable manifest",
        )

    version = manifest.get("version")
    if version != expected_version:
        return ManifestCheckResult(
            model_id=model_id,
            status="version_mismatch",
            expected_chunks=int(manifest.get("chunks", 0) or 0),
            actual_chunks=len(files_by_name),
            expected_bytes=int(manifest.get("total_bytes", 0) or 0),
            actual_bytes=actual_bytes,
            orphan_files=sorted(files_by_name.keys()),
            reason=f"Manifest version {version!r} != expected {expected_version}",
        )

    expected_chunks = int(manifest.get("chunks", 0) or 0)
    expected_bytes = int(manifest.get("total_bytes", 0) or 0)
    manifest_files = manifest.get("files")

    if isinstance(manifest_files, list) and manifest_files:
        expected_names = [str(name) for name in manifest_files]
    elif expected_chunks > 0:
        prefix = str(manifest.get("prefix", "chunk"))
        expected_names = [f"{prefix}.{i:03d}" for i in range(expected_chunks)]
    else:
        return ManifestCheckResult(
            model_id=model_id,
            status="corrupt",
            expected_chunks=expected_chunks,
            actual_chunks=len(files_by_name),
            expected_bytes=expected_bytes,
            actual_bytes=actual_bytes,
            orphan_files=sorted(files_by_name.keys()),
            reason="Manifest declares zero chunks",
        )

    expected_set = set(expected_names)
    missing = [name for name in expected_names if name not in files_by_name]
    orphans = sorted(
        name
        for name in files_by_name
        if name not in expected_set and name != "manifest.json"
    )
    present_expected_bytes = sum(
        max(0, int(files_by_name[name])) for name in expected_names if name in files_by_name
    )
    actual_expected_count = len(expected_names) - len(missing)

    if missing:
        return ManifestCheckResult(
            model_id=model_id,
            status="incomplete",
            expected_chunks=len(expected_names),
            actual_chunks=actual_expected_count,
            expected_bytes=expected_bytes,
            actual_bytes=present_expected_bytes,
            missing_chunks=missing,
            orphan_files=orphans,
            reason=f"Missing {len(missing)} of {len(expected_names)} chunks",
        )

    zero_chunks = [name for name in expected_names if int(files_by_name[name]) <= 0]
    if zero_chunks:
        return ManifestCheckResult(
            model_id=model_id,
            status="corrupt",
            expected_chunks=len(expected_names),
            actual_chunks=actual_expected_count,
            expected_bytes=expected_bytes,
            actual_bytes=present_expected_bytes,
            orphan_files=orphans,
            reason=f"Zero-byte chunk(s) detected: {', '.join(zero_chunks)}",
        )

    file_sizes = manifest.get("file_sizes")
    if isinstance(file_sizes, Mapping):
        mismatched = [
            name
            for name in expected_names
            if name in file_sizes and int(files_by_name[name]) != int(file_sizes[name])
        ]
        if mismatched:
            return ManifestCheckResult(
                model_id=model_id,
                status="corrupt",
                expected_chunks=len(expected_names),
                actual_chunks=actual_expected_count,
                expected_bytes=expected_bytes,
                actual_bytes=present_expected_bytes,
                orphan_files=orphans,
                reason=f"Chunk size mismatch for: {', '.join(mismatched)}",
            )

    if expected_bytes > 0 and present_expected_bytes != expected_bytes:
        return ManifestCheckResult(
            model_id=model_id,
            status="corrupt",
            expected_chunks=len(expected_names),
            actual_chunks=actual_expected_count,
            expected_bytes=expected_bytes,
            actual_bytes=present_expected_bytes,
            orphan_files=orphans,
            reason=f"Total bytes {present_expected_bytes} != expected {expected_bytes}",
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
) -> dict[str, Any]:
    """Scan OPFS model entries & root files and return a safe GC plan.

    Each value in `model_dirs` is `{"manifest": dict | None, "files": {name: size_bytes}}`.
    Healthy models are preserved (only stray orphan files inside them are marked for GC);
    incomplete/corrupt/version_mismatch models are marked for full cleanup & refetch.
    """
    healthy: list[str] = []
    broken: list[dict[str, Any]] = []
    delete_paths: list[str] = []
    reclaimable_bytes = 0

    for model_id in sorted(model_dirs.keys()):
        entry = model_dirs[model_id]
        manifest = entry.get("manifest")
        files = entry.get("files") or {}
        check = validate_checkpoint_manifest(
            model_id,
            manifest,
            files,
            expected_version=expected_version,
        )
        if check.status == "healthy":
            healthy.append(model_id)
            for orphan in check.orphan_files:
                delete_paths.append(f"{model_id}/{orphan}")
                reclaimable_bytes += max(0, int(files.get(orphan, 0)))
        else:
            broken.append(check.to_dict())
            for fname, fsize in sorted(files.items()):
                delete_paths.append(f"{model_id}/{fname}")
                reclaimable_bytes += max(0, int(fsize))

    for fname, fsize in sorted((root_files or {}).items()):
        if fname.endswith(_ORPHAN_SUFFIXES):
            delete_paths.append(fname)
            reclaimable_bytes += max(0, int(fsize))

    return {
        "healthy_models": healthy,
        "broken_models": broken,
        "delete_paths": delete_paths,
        "reclaimable_bytes": reclaimable_bytes,
    }


def scan_checkpoint_store(root_dir: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Scan a local checkpoint cache directory mirroring OPFS layout (T1293).

    Returns `(model_dirs, root_files)` ready for `plan_opfs_gc`.
    Corrupted/unreadable `manifest.json` files are normalized to `manifest=None`.
    """
    root = Path(root_dir)
    model_dirs: dict[str, dict[str, Any]] = {}
    root_files: dict[str, int] = {}
    if not root.exists():
        return model_dirs, root_files

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_file():
            root_files[entry.name] = entry.stat().st_size
        elif entry.is_dir():
            files: dict[str, int] = {}
            for child in sorted(entry.iterdir(), key=lambda p: p.name):
                if child.is_file():
                    files[child.name] = child.stat().st_size
            manifest: dict[str, Any] | None = None
            manifest_path = entry / "manifest.json"
            if manifest_path.is_file():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, ValueError):
                    manifest = None
            model_dirs[entry.name] = {"manifest": manifest, "files": files}
    return model_dirs, root_files


def repair_checkpoint_store(
    root_dir: str | Path,
    *,
    expected_version: int = CURRENT_MANIFEST_VERSION,
) -> dict[str, Any]:
    """Detect broken checkpoints & orphan temp files under `root_dir` and remove them safely (T1293)."""
    root = Path(root_dir)
    model_dirs, root_files = scan_checkpoint_store(root)
    plan = plan_opfs_gc(model_dirs, root_files=root_files, expected_version=expected_version)
    deleted: list[str] = []
    failed: list[dict[str, str]] = []
    reclaimed = 0

    for rel_path in plan["delete_paths"]:
        target = root / rel_path
        size = target.stat().st_size if target.is_file() else 0
        try:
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
                if not any(model_dir.iterdir()):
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
