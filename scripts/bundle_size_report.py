#!/usr/bin/env python3
"""Record dist/ per-chunk raw/gzip sizes as JSON and render PR/CI Markdown diffs (T1030)."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from pathlib import Path
from typing import Any

HASHED_NAME_RE = re.compile(r"^(.+?)\.[A-Za-z0-9_-]{6,}(\.[A-Za-z0-9]+)$")


def logical_chunk_name(rel_path: str) -> str:
    """Normalize Vite content-hashed asset names (e.g. main.Ab12Cd34.js -> main.js)."""
    p = Path(rel_path)
    m = HASHED_NAME_RE.match(p.name)
    normalized = f"{m.group(1)}{m.group(2)}" if m else p.name
    parent = p.parent.as_posix()
    return normalized if parent in ("", ".") else f"{parent}/{normalized}"


def collect_dist_sizes(dist_dir: Path) -> dict[str, Any]:
    """Scan dist/ and return per-chunk raw and gzip-9 byte sizes plus category totals."""
    if not dist_dir.is_dir():
        raise FileNotFoundError(f"dist directory not found: {dist_dir}")

    chunks: dict[str, dict[str, Any]] = {}
    totals = {
        "files": 0,
        "raw": 0,
        "gzip": 0,
        "js_raw": 0,
        "js_gzip": 0,
        "css_raw": 0,
        "css_gzip": 0,
    }

    for file_path in sorted(dist_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(dist_dir).as_posix()
        data = file_path.read_bytes()
        raw_bytes = len(data)
        gz_bytes = len(gzip.compress(data, compresslevel=9, mtime=0))
        key = logical_chunk_name(rel)
        # Keep deterministic entry if multiple files ever normalize to the same key
        if key in chunks:
            key = rel
        chunks[key] = {
            "file": rel,
            "raw": raw_bytes,
            "gzip": gz_bytes,
        }
        totals["files"] += 1
        totals["raw"] += raw_bytes
        totals["gzip"] += gz_bytes
        if file_path.suffix == ".js":
            totals["js_raw"] += raw_bytes
            totals["js_gzip"] += gz_bytes
        elif file_path.suffix == ".css":
            totals["css_raw"] += raw_bytes
            totals["css_gzip"] += gz_bytes

    return {
        "schemaVersion": 1,
        "totals": totals,
        "chunks": chunks,
    }


def diff_snapshots(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compute per-chunk and total raw/gzip byte deltas between two snapshots."""
    base_chunks: dict[str, dict[str, Any]] = baseline.get("chunks", {})
    curr_chunks: dict[str, dict[str, Any]] = current.get("chunks", {})
    all_keys = sorted(set(base_chunks) | set(curr_chunks))

    entries: list[dict[str, Any]] = []
    for key in all_keys:
        b = base_chunks.get(key)
        c = curr_chunks.get(key)
        b_raw = int(b["raw"]) if b else 0
        b_gz = int(b["gzip"]) if b else 0
        c_raw = int(c["raw"]) if c else 0
        c_gz = int(c["gzip"]) if c else 0
        d_raw = c_raw - b_raw
        d_gz = c_gz - b_gz
        if b is None:
            status = "added"
        elif c is None:
            status = "removed"
        elif d_raw != 0 or d_gz != 0:
            status = "changed"
        else:
            status = "unchanged"
        entries.append(
            {
                "chunk": key,
                "status": status,
                "raw": c_raw,
                "gzip": c_gz,
                "delta_raw": d_raw,
                "delta_gzip": d_gz,
            }
        )

    b_tot = baseline.get("totals", {})
    c_tot = current.get("totals", {})
    total_delta = {
        k: int(c_tot.get(k, 0)) - int(b_tot.get(k, 0))
        for k in ("files", "raw", "gzip", "js_raw", "js_gzip", "css_raw", "css_gzip")
    }
    return {
        "totals_delta": total_delta,
        "entries": entries,
    }


def _fmt_kb(num_bytes: int) -> str:
    return f"{num_bytes / 1024:.2f} kB"


def _fmt_delta_kb(delta_bytes: int) -> str:
    sign = "+" if delta_bytes > 0 else ""
    return f"{sign}{delta_bytes / 1024:.2f} kB"


def render_markdown_summary(
    current: dict[str, Any],
    diff: dict[str, Any] | None = None,
    limit: int = 20,
) -> str:
    """Render a compact Markdown summary suitable for GitHub Actions step summary or PR comment."""
    totals = current["totals"]
    lines = ["## Bundle Size Report (`dist/`)", ""]
    if diff is not None:
        td = diff["totals_delta"]
        lines.extend(
            [
                "| Metric | Current | Delta |",
                "| --- | ---: | ---: |",
                f"| Total raw | {_fmt_kb(totals['raw'])} | {_fmt_delta_kb(td['raw'])} |",
                f"| Total gzip | {_fmt_kb(totals['gzip'])} | {_fmt_delta_kb(td['gzip'])} |",
                f"| JS raw / gzip | {_fmt_kb(totals['js_raw'])} / {_fmt_kb(totals['js_gzip'])} | {_fmt_delta_kb(td['js_raw'])} / {_fmt_delta_kb(td['js_gzip'])} |",
                f"| CSS raw / gzip | {_fmt_kb(totals['css_raw'])} / {_fmt_kb(totals['css_gzip'])} | {_fmt_delta_kb(td['css_raw'])} / {_fmt_delta_kb(td['css_gzip'])} |",
                "",
            ]
        )
        changed = [e for e in diff["entries"] if e["status"] != "unchanged"]
        changed.sort(key=lambda e: abs(e["delta_gzip"]), reverse=True)
        if changed:
            lines.extend(
                [
                    "### Changed Chunks",
                    "",
                    "| Chunk | Status | Raw | Gzip | Δ Gzip |",
                    "| --- | --- | ---: | ---: | ---: |",
                ]
            )
            lines.extend(
                f"| `{item['chunk']}` | {item['status']} | {_fmt_kb(item['raw'])} | {_fmt_kb(item['gzip'])} | {_fmt_delta_kb(item['delta_gzip'])} |"
                for item in changed[:limit]
            )
        else:
            lines.append("No chunk size changes detected.")
    else:
        lines.extend(
            [
                f"- **Files**: {totals['files']}",
                f"- **Total**: {_fmt_kb(totals['raw'])} raw / {_fmt_kb(totals['gzip'])} gzip",
                f"- **JS**: {_fmt_kb(totals['js_raw'])} raw / {_fmt_kb(totals['js_gzip'])} gzip",
                f"- **CSS**: {_fmt_kb(totals['css_raw'])} raw / {_fmt_kb(totals['css_gzip'])} gzip",
                "",
                "### Largest Chunks (by gzip)",
                "",
                "| Chunk | Raw | Gzip |",
                "| --- | ---: | ---: |",
            ]
        )
        largest = sorted(current["chunks"].items(), key=lambda kv: kv[1]["gzip"], reverse=True)
        lines.extend(
            f"| `{chunk}` | {_fmt_kb(info['raw'])} | {_fmt_kb(info['gzip'])} |"
            for chunk, info in largest[:limit]
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record dist/ chunk sizes and render PR/CI diffs.")
    parser.add_argument("--dist", type=Path, default=Path("dist"), help="Path to Vite dist directory")
    parser.add_argument("--out", type=Path, help="Write JSON snapshot to this path")
    parser.add_argument("--baseline", type=Path, help="Compare against a baseline JSON snapshot")
    parser.add_argument("--markdown", type=Path, help="Write Markdown summary to this path")
    parser.add_argument("--github-summary", action="store_true", help="Append Markdown to $GITHUB_STEP_SUMMARY")
    parser.add_argument("--limit", type=int, default=20, help="Max chunks listed in Markdown table")
    args = parser.parse_args(argv)

    snapshot = collect_dist_sizes(args.dist)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    diff = None
    if args.baseline and args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        diff = diff_snapshots(baseline, snapshot)

    md = render_markdown_summary(snapshot, diff=diff, limit=args.limit)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")
    if args.github_summary:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write(md)
    if not args.markdown:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
