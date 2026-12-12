#!/usr/bin/env python3
"""Clean stale temporary directories left under tests/.tmp/ (T2670).

Usage:
    python3 scripts/clean_test_tmp.py [--dry-run] [--tmp-dir PATH]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TMP_DIR = REPO_ROOT / "tests" / ".tmp"


def clean_test_tmp(tmp_dir: Path = DEFAULT_TMP_DIR, *, dry_run: bool = False) -> list[Path]:
    """Remove all entries under ``tmp_dir`` (leaving ``tmp_dir`` itself absent if empty).

    Returns the list of removed (or would-be-removed in ``dry_run``) child paths.
    """
    if not tmp_dir.exists():
        return []
    if not tmp_dir.is_dir():
        raise NotADirectoryError(f"Expected directory for test tmp root: {tmp_dir}")

    entries = sorted(tmp_dir.iterdir(), key=lambda p: p.name)
    for entry in entries:
        if dry_run:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()

    if not dry_run:
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean stale test temporary directories under tests/.tmp/.")
    parser.add_argument("--dry-run", action="store_true", help="List entries without deleting them.")
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR, help="Target tmp directory (default: tests/.tmp).")
    args = parser.parse_args(argv)

    removed = clean_test_tmp(args.tmp_dir, dry_run=args.dry_run)
    verb = "would remove" if args.dry_run else "removed"
    if not removed:
        print(f"clean_test_tmp: nothing to clean ({args.tmp_dir})")
        return 0
    for entry in removed:
        print(f"clean_test_tmp: {verb} {entry}")
    print(f"clean_test_tmp: {verb} {len(removed)} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
