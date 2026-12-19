#!/usr/bin/env python3
"""Synchronize line counts and layer summary totals in docs/notes/python-ts-boundary.md (T3154.1.2).

Usage:
  python3 scripts/sync_python_ts_boundary.py --check
  python3 scripts/sync_python_ts_boundary.py --write
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOC = REPO_ROOT / "docs" / "notes" / "python-ts-boundary.md"

DETAIL_ROW_RE = re.compile(
    r"^(\|\s*`([^`]+\.tsx?)`\s*\|\s*)(\d+)(\s*\|\s*([^|]+?)\s*\|.*)$"
)
SUMMARY_ROW_RE = re.compile(
    r"^(\|\s*([^|*]+?)\s*\|\s*)(\d+)(\s*\|\s*)([\d,]+)(\s*\|\s*)$"
)
TOTAL_ROW_RE = re.compile(
    r"^(\|\s*\*\*(合計|総計)\*\*\s*\|\s*\*\*)(\d+)(\*\*\s*\|\s*\*\*)([\d,]+)(\*\*\s*\|.*)$"
)


@dataclass(frozen=True)
class RowDiff:
    rel_path: str
    old_lines: int
    new_lines: int


@dataclass(frozen=True)
class SummaryDiff:
    label: str
    old_files: int
    old_lines: int
    new_files: int
    new_lines: int


@dataclass(frozen=True)
class SyncResult:
    updated_text: str
    row_diffs: tuple[RowDiff, ...]
    summary_diffs: tuple[SummaryDiff, ...]
    missing_files: tuple[str, ...]
    in_sync: bool


def count_file_lines(path: Path) -> int:
    """Count lines in a UTF-8 text file matching python-ts-boundary.md conventions."""
    return len(path.read_text(encoding="utf-8").splitlines())


def sync_boundary_text(text: str, *, root: Path = REPO_ROOT) -> SyncResult:
    """Recompute all TS/TSX detail row line counts and summary table totals."""
    lines = text.splitlines(keepends=True)
    by_layer: dict[str, tuple[int, int]] = {}
    row_diffs: list[RowDiff] = []
    missing_files: list[str] = []
    total_files = 0
    total_lines = 0

    pass1_lines: list[str] = []
    for raw_line in lines:
        line_ending = "\n" if raw_line.endswith("\n") else ""
        stripped = raw_line.rstrip("\r\n")
        m = DETAIL_ROW_RE.match(stripped)
        if m is None:
            pass1_lines.append(raw_line)
            continue

        prefix, rel_path, old_lines_s, suffix, layer = m.groups()
        old_lines = int(old_lines_s)
        disk_path = root / rel_path
        if disk_path.is_file():
            actual_lines = count_file_lines(disk_path)
        else:
            missing_files.append(rel_path)
            actual_lines = old_lines

        if actual_lines != old_lines:
            row_diffs.append(RowDiff(rel_path=rel_path, old_lines=old_lines, new_lines=actual_lines))

        fc, lc = by_layer.get(layer, (0, 0))
        by_layer[layer] = (fc + 1, lc + actual_lines)
        total_files += 1
        total_lines += actual_lines

        pass1_lines.append(f"{prefix}{actual_lines}{suffix}{line_ending}")

    summary_diffs: list[SummaryDiff] = []
    final_lines: list[str] = []
    for raw_line in pass1_lines:
        line_ending = "\n" if raw_line.endswith("\n") else ""
        stripped = raw_line.rstrip("\r\n")

        tot_m = TOTAL_ROW_RE.match(stripped)
        if tot_m is not None:
            prefix, label, old_fc_s, mid, old_lc_s, suffix = tot_m.groups()
            old_fc = int(old_fc_s)
            old_lc = int(old_lc_s.replace(",", ""))
            if old_fc != total_files or old_lc != total_lines:
                summary_diffs.append(
                    SummaryDiff(
                        label=label,
                        old_files=old_fc,
                        old_lines=old_lc,
                        new_files=total_files,
                        new_lines=total_lines,
                    )
                )
            final_lines.append(f"{prefix}{total_files}{mid}{total_lines:,}{suffix}{line_ending}")
            continue

        sum_m = SUMMARY_ROW_RE.match(stripped)
        if sum_m is not None:
            prefix, layer_name, old_fc_s, mid, old_lc_s, suffix = sum_m.groups()
            if layer_name in by_layer:
                old_fc = int(old_fc_s)
                old_lc = int(old_lc_s.replace(",", ""))
                new_fc, new_lc = by_layer[layer_name]
                if old_fc != new_fc or old_lc != new_lc:
                    summary_diffs.append(
                        SummaryDiff(
                            label=layer_name,
                            old_files=old_fc,
                            old_lines=old_lc,
                            new_files=new_fc,
                            new_lines=new_lc,
                        )
                    )
                final_lines.append(f"{prefix}{new_fc}{mid}{new_lc:,}{suffix}{line_ending}")
                continue

        final_lines.append(raw_line)

    updated_text = "".join(final_lines)
    in_sync = updated_text == text and not missing_files
    return SyncResult(
        updated_text=updated_text,
        row_diffs=tuple(row_diffs),
        summary_diffs=tuple(summary_diffs),
        missing_files=tuple(missing_files),
        in_sync=in_sync,
    )


def format_diff_summary(result: SyncResult, *, doc_path: Path) -> str:
    """Format a concise human-readable diff summary for out-of-sync boundary docs."""
    if result.in_sync:
        return f"sync_python_ts_boundary: OK ({doc_path} is in sync)"

    out: list[str] = [f"sync_python_ts_boundary: OUT OF SYNC ({doc_path})"]
    if result.missing_files:
        out.append(f"Missing files ({len(result.missing_files)}):")
        out.extend(f"  - {rel}" for rel in result.missing_files)
    if result.row_diffs:
        out.append(f"Line count changes ({len(result.row_diffs)}):")
        out.extend(
            f"  - {diff.rel_path}: {diff.old_lines} -> {diff.new_lines}"
            f" ({'+' if diff.new_lines > diff.old_lines else ''}{diff.new_lines - diff.old_lines})"
            for diff in result.row_diffs
        )
    if result.summary_diffs:
        out.append(f"Summary table changes ({len(result.summary_diffs)}):")
        out.extend(
            f"  - {sdiff.label}: {sdiff.old_files} files / {sdiff.old_lines:,} lines"
            f" -> {sdiff.new_files} files / {sdiff.new_lines:,} lines"
            for sdiff in result.summary_diffs
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check or synchronize line counts and summary totals in docs/notes/python-ts-boundary.md."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Exit non-zero with a diff summary if out of sync")
    mode.add_argument("--write", action="store_true", help="Update the boundary doc in place")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC, help="Path to python-ts-boundary.md")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory")
    args = parser.parse_args(argv)

    doc_path: Path = args.doc
    root: Path = args.root
    if not doc_path.is_file():
        print(f"sync_python_ts_boundary: file not found: {doc_path}", file=sys.stderr)
        return 2

    original_text = doc_path.read_text(encoding="utf-8")
    result = sync_boundary_text(original_text, root=root)

    if args.write:
        if result.missing_files:
            print(format_diff_summary(result, doc_path=doc_path), file=sys.stderr)
            return 1
        if not result.in_sync:
            doc_path.write_text(result.updated_text, encoding="utf-8")
            print(
                f"sync_python_ts_boundary: UPDATED {doc_path} "
                f"({len(result.row_diffs)} row(s), {len(result.summary_diffs)} summary row(s))"
            )
        else:
            print(f"sync_python_ts_boundary: already in sync ({doc_path})")
        return 0

    print(format_diff_summary(result, doc_path=doc_path))
    if not result.in_sync:
        print("Run `python3 scripts/sync_python_ts_boundary.py --write` to synchronize.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
