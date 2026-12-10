"""engine/cache_health.py (T931.1.1): Checkpoint manifest integrity validation & OPFS GC planner.

Validates cached checkpoint manifests (chunk count, total bytes, schema version) and
computes safe garbage-collection plans for incomplete, corrupt, or orphaned OPFS chunks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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
