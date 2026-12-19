"""src/python/convert/manifest.py (T1153): Streaming SHA-256 manifest generation and
per-8-MiB-chunk corruption detection for converted checkpoint files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB split parts


def hash_file_chunks(path: Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    """Stream a file in `chunk_size` slices and return its total size, full SHA-256, and per-chunk digests."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    file_path = Path(path)
    full_hash = hashlib.sha256()
    chunks: list[dict[str, Any]] = []
    offset = 0
    with file_path.open("rb") as fh:
        idx = 0
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            full_hash.update(block)
            chunks.append(
                {
                    "index": idx,
                    "offset": offset,
                    "length": len(block),
                    "sha256": hashlib.sha256(block).hexdigest(),
                }
            )
            offset += len(block)
            idx += 1
    return {
        "size": offset,
        "sha256": full_hash.hexdigest(),
        "chunks": chunks,
    }


def build_manifest(file_paths: list[Path | str], *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    """Build a SHA-256 manifest dictionary for one or more converted checkpoint artifacts."""
    files: dict[str, Any] = {}
    for raw_path in file_paths:
        p = Path(raw_path)
        files[p.name] = hash_file_chunks(p, chunk_size=chunk_size)
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "chunk_size": int(chunk_size),
        "files": files,
    }


def write_manifest(
    file_paths: list[Path | str],
    manifest_path: Path | str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Generate and write a SHA-256 manifest JSON file."""
    manifest = build_manifest(file_paths, chunk_size=chunk_size)
    out = Path(manifest_path)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest_path: Path | str, *, base_dir: Path | str | None = None) -> dict[str, Any]:
    """Verify every file and 8 MiB chunk recorded in a manifest JSON file.

    Returns a structured verification report identifying any missing files, size mismatches,
    or corrupted chunk indices/offsets so callers can immediately re-fetch only damaged parts.
    """
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    root = Path(base_dir) if base_dir is not None else mpath.parent
    files_spec = manifest.get("files")
    if not isinstance(files_spec, dict) or not files_spec:
        raise ValueError("Invalid manifest: missing non-empty 'files' mapping")
    files_map = cast(dict[str, dict[str, Any]], files_spec)

    checked_files = 0
    checked_chunks = 0
    corrupted_chunks: list[dict[str, Any]] = []
    errors: list[str] = []

    for name, entry in files_map.items():
        target = root / name
        if not target.exists():
            errors.append(f"missing file: {name}")
            continue
        checked_files += 1
        actual_size = target.stat().st_size
        expected_size = int(entry["size"])
        if actual_size != expected_size:
            errors.append(f"size mismatch for {name}: expected {expected_size}, got {actual_size}")

        full_hash = hashlib.sha256()
        with target.open("rb") as fh:
            for chunk in entry.get("chunks", []):
                offset = int(chunk["offset"])
                length = int(chunk["length"])
                expected_digest = str(chunk["sha256"])
                fh.seek(offset)
                data = fh.read(length)
                actual_digest = hashlib.sha256(data).hexdigest()
                full_hash.update(data)
                checked_chunks += 1
                if len(data) != length or actual_digest != expected_digest:
                    corrupted_chunks.append(
                        {
                            "file": name,
                            "index": int(chunk["index"]),
                            "offset": offset,
                            "length": length,
                            "expected": expected_digest,
                            "actual": actual_digest,
                        }
                    )

        if actual_size == expected_size and full_hash.hexdigest() != str(entry["sha256"]):
            errors.append(f"sha256 mismatch for {name}")

    ok = not errors and not corrupted_chunks
    return {
        "ok": ok,
        "checked_files": checked_files,
        "checked_chunks": checked_chunks,
        "corrupted_chunks": corrupted_chunks,
        "errors": errors,
    }
