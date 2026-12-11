#!/usr/bin/env python3
"""T973.2 / T1438: Build-time Python generator for static benchmark table definitions and cross-platform comparisons."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_benchmarks import (
    DEFAULT_BENCH_DIR,
    load_benchmarks,
    render_platform_comparison,
)

TABLES_DIR = REPO_ROOT / "src/benchmark/tables"


def collect_table_manifest(tables_dir: Path = TABLES_DIR) -> dict[str, object]:
    modules = sorted(p.stem for p in tables_dir.glob("*.ts"))
    return {
        "count": len(modules),
        "modules": modules,
        "modes": ["quick", "everything", "gpu"],
    }


def build_platform_comparison_table(
    bench_dir: Path = DEFAULT_BENCH_DIR,
) -> dict[str, object]:
    """Build structured multi-platform comparison payload (Android Xiaomi 13T Pro / Windows / macOS / iOS)."""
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
    return {
        "archiveCount": len(summaries),
        "platforms": platforms,
        "comparisonMarkdown": render_platform_comparison(summaries),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build static benchmark table manifest or cross-platform comparison table"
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
    args = parser.parse_args(argv)
    if args.comparison:
        print(json.dumps(build_platform_comparison_table(args.bench_dir), indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(collect_table_manifest(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
