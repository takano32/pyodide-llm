#!/usr/bin/env python3
"""T973.2 / T1438 / T2601 / T3157.2.1: Build-time Python generator for static benchmark table definitions and cross-platform comparisons."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PYTHON = REPO_ROOT / "src/python"
for _path in (str(REPO_ROOT), str(SRC_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from benchmark.tables_spec import serialize_tables_spec

from scripts.summarize_benchmarks import (
    DEFAULT_BENCH_DIR,
    load_benchmarks,
    render_platform_comparison,
)

TABLES_DIR = REPO_ROOT / "src/benchmark/tables"
DEFAULT_SPEC_OUTPUT = REPO_ROOT / "src/benchmark/generated/tables_spec.json"


def _require_directory(directory: Path, label: str) -> Path:
    if not directory.exists():
        raise FileNotFoundError(f"{label} directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"{label} path is not a directory: {directory}")
    return directory


def collect_table_manifest(tables_dir: Path = TABLES_DIR) -> dict[str, object]:
    _require_directory(tables_dir, "Tables")
    modules = sorted(p.stem for p in tables_dir.glob("*.ts") if p.is_file())
    return {
        "count": len(modules),
        "modules": modules,
        "modes": ["quick", "everything", "gpu"],
    }


def render_static_tables_spec_json() -> str:
    """Render deterministic UTF-8 static JSON from src/python/benchmark/tables_spec.py."""
    return f"{serialize_tables_spec(indent=2)}\n"


def write_or_check_static_spec(output_path: Path = DEFAULT_SPEC_OUTPUT, *, check: bool = False) -> tuple[bool, int]:
    """Write or verify the generated static benchmark tables JSON file."""
    if output_path.exists() and output_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {output_path}")
    expected = render_static_tables_spec_json()
    expected_bytes = expected.encode("utf-8")
    if check:
        if not output_path.exists():
            raise FileNotFoundError(f"Generated benchmark tables spec is missing: {output_path}")
        actual_bytes = output_path.read_bytes()
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Generated benchmark tables spec is out of sync ({output_path}): "
                "run `python3 scripts/build_benchmark_tables.py --spec`"
            )
        return True, len(expected_bytes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(expected_bytes)
    return True, len(expected_bytes)


def build_platform_comparison_table(
    bench_dir: Path = DEFAULT_BENCH_DIR,
) -> dict[str, object]:
    """Build structured multi-platform comparison payload (Android Xiaomi 13T Pro / Windows / macOS / iOS)."""
    _require_directory(bench_dir, "Benchmark")
    summaries = load_benchmarks(bench_dir)
    platforms: dict[str, list[dict[str, object]]] = {}
    for s in summaries:
        platforms.setdefault(s.platform, []).append(
            {
                "fileName": s.file_name,
                "date": s.date,
                "deviceKey": s.device_key,
                "deviceLabel": s.device_label,
                "mode": s.mode,
                "adapter": s.adapter_name,
                "threads": s.threads,
                "memoryGb": s.memory_gb,
                "cpuDecodeTokPerSec": s.cpu_decode_tok_s,
                "cpuDecodeGbPerSec": s.cpu_decode_gb_s,
                "gpuDecodeMs": s.gpu_decode_ms,
                "gpuDecodeGbPerSec": s.gpu_decode_gb_s,
                "nextgen": {
                    "mxfp4": s.nextgen_mxfp4_ratio,
                    "moe": s.nextgen_moe_ratio,
                    "sparse": s.nextgen_sparse_ratio,
                    "vit": s.nextgen_vit_ratio,
                },
            }
        )
    ordered_platforms = dict(sorted(platforms.items()))
    return {
        "archiveCount": len(summaries),
        "platforms": ordered_platforms,
        "comparisonMarkdown": render_platform_comparison(summaries),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build static benchmark table manifest, static JSON spec, or cross-platform comparison table"
    )
    parser.add_argument(
        "--spec",
        action="store_true",
        help="Generate deterministic static benchmark tables JSON from src/python/benchmark/tables_spec.py",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated static benchmark tables JSON matches src/python/benchmark/tables_spec.py (0 drift)",
    )
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Output cross-platform benchmark comparison JSON instead of static table manifest",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=DEFAULT_BENCH_DIR,
        help="Directory containing benchmark *.json archives (used with --comparison)",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory containing static benchmark table *.ts modules",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional UTF-8 output file path (defaults to stdout, or src/benchmark/generated/tables_spec.json with --spec/--check)",
    )
    args = parser.parse_args(argv)

    try:
        if args.spec or args.check:
            target = args.output if args.output is not None else DEFAULT_SPEC_OUTPUT
            _, size = write_or_check_static_spec(target, check=bool(args.check))
            mode_label = "verified 0 drift" if args.check else "generated"
            print(f"build_benchmark_tables: ok ({target.name}, {size} B, {mode_label})")
            return 0
        if args.comparison:
            payload = build_platform_comparison_table(args.bench_dir)
        else:
            payload = collect_table_manifest(args.tables_dir)
        rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
        if args.output is not None:
            if args.output.exists() and args.output.is_dir():
                raise IsADirectoryError(f"Output path is a directory: {args.output}")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(f"{rendered}\n", encoding="utf-8")
        else:
            print(rendered)
    except (
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
