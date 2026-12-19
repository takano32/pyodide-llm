"""T973.2 / T1606: Canonical Python benchmark aggregation & Markdown report formatter.

Designed to live in ``benchmark.zip`` (on-demand Worker Pyodide) so ``?run=quick``
keeps initial RAM overhead minimal while still sharing one SSOT formatter.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

QUICK_MAX_RAM_MB: Final[int] = 512
MAX_SAMPLES: Final[int] = 1_000_000
MAX_BENCHMARK_ROWS: Final[int] = 100_000

__all__ = [
    "MAX_BENCHMARK_ROWS",
    "MAX_SAMPLES",
    "QUICK_MAX_RAM_MB",
    "aggregate_benchmark_runs",
    "format_benchmark_markdown",
    "quick_mode_budget_ok",
    "summarize_samples",
]


def _validate_non_negative_metric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if num < 0.0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return num


def _sanitize_cell(value: Any, default: str = "-") -> str:
    if value is None:
        return default
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    return text or default


def summarize_samples(values: Sequence[float | int | None]) -> dict[str, float]:
    """Compute median, min, max, and spread ratio for benchmark timings."""
    raw_values = cast(object, values)
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes, bytearray)):
        raise TypeError(f"values must be a sequence of numbers, got {type(values).__name__}")
    if len(values) > MAX_SAMPLES:
        raise ValueError(f"sample count ({len(values)}) exceeds maximum ({MAX_SAMPLES})")

    clean: list[float] = []
    for idx, value in enumerate(values):
        if value is None:
            continue
        clean.append(_validate_non_negative_metric(value, f"values[{idx}]"))

    if not clean:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
    med = float(statistics.median(clean))
    lo = min(clean)
    hi = max(clean)
    spread = (hi - lo) / med if med > 0.0 else 0.0
    return {"median": med, "min": lo, "max": hi, "spread": spread}


def aggregate_benchmark_runs(mode: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate benchmark rows into a normalized summary record."""
    if not isinstance(cast(object, mode), str):
        raise TypeError(f"mode must be str, got {type(mode).__name__}")
    normalized_mode = mode.strip()
    if not normalized_mode:
        raise ValueError("mode must not be empty")
    raw_rows = cast(object, rows)
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes, bytearray)):
        raise TypeError(f"rows must be a sequence of mappings, got {type(rows).__name__}")
    if len(rows) > MAX_BENCHMARK_ROWS:
        raise ValueError(f"row count ({len(rows)}) exceeds maximum ({MAX_BENCHMARK_ROWS})")

    by_section: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        if not isinstance(cast(object, row), Mapping):
            raise TypeError(f"rows[{idx}] must be a mapping, got {type(row).__name__}")
        copied = dict(row)
        for metric in ("tok_s", "ms"):
            if metric in copied and copied[metric] is not None:
                copied[metric] = _validate_non_negative_metric(copied[metric], f"rows[{idx}].{metric}")
        raw_sec = copied.get("section", "general")
        sec = _sanitize_cell(raw_sec, default="general")
        by_section.setdefault(sec, []).append(copied)
    return {
        "mode": normalized_mode,
        "section_count": len(by_section),
        "row_count": len(rows),
        "sections": by_section,
    }


def format_benchmark_markdown(summary: Mapping[str, Any]) -> str:
    """Format aggregated benchmark results as a clean Markdown report."""
    if not isinstance(cast(object, summary), Mapping):
        raise TypeError(f"summary must be a mapping, got {type(summary).__name__}")

    mode_label = _sanitize_cell(summary.get("mode", "unknown"), default="unknown")
    lines = [f"# Benchmark Report ({mode_label})", ""]

    sections = summary.get("sections", {})
    if sections is None:
        sections = {}
    if not isinstance(sections, Mapping):
        raise TypeError(f"summary['sections'] must be a mapping, got {type(sections).__name__}")
    sections_map = cast(Mapping[Any, Any], sections)

    total_rows = 0
    for sec_name, sec_rows in sections_map.items():
        if not isinstance(sec_rows, Sequence) or isinstance(sec_rows, (str, bytes, bytearray)):
            raise TypeError(f"section {sec_name!r} rows must be a sequence, got {type(sec_rows).__name__}")
        sec_rows_seq = cast(Sequence[Any], sec_rows)
        total_rows += len(sec_rows_seq)
        if total_rows > MAX_BENCHMARK_ROWS:
            raise ValueError(f"total row count ({total_rows}) exceeds maximum ({MAX_BENCHMARK_ROWS})")

        lines.append(f"## {_sanitize_cell(sec_name, default='general')}")
        lines.append("| Case | Tok/s | Latency (ms) | Status |")
        lines.append("| --- | ---: | ---: | --- |")
        for idx, row in enumerate(sec_rows_seq):
            if not isinstance(row, Mapping):
                raise TypeError(f"section {sec_name!r} row[{idx}] must be a mapping, got {type(row).__name__}")
            row_map = cast(Mapping[str, Any], row)
            case = _sanitize_cell(row_map.get("name", "-"), default="-")
            raw_tps = row_map.get("tok_s")
            raw_ms = row_map.get("ms")
            tps = f"{_validate_non_negative_metric(raw_tps, 'tok_s'):.2f}" if raw_tps is not None else "-"
            ms = f"{_validate_non_negative_metric(raw_ms, 'ms'):.2f}" if raw_ms is not None else "-"
            status = "pass" if row_map.get("ok", True) else "fail"
            lines.append(f"| {case} | {tps} | {ms} | {status} |")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def quick_mode_budget_ok(estimated_ram_mb: float, max_ram_mb: float = QUICK_MAX_RAM_MB) -> bool:
    """Ensure ``?run=quick`` stays within the low-RAM budget."""
    est = _validate_non_negative_metric(estimated_ram_mb, "estimated_ram_mb")
    budget = _validate_non_negative_metric(max_ram_mb, "max_ram_mb")
    if budget <= 0.0:
        raise ValueError(f"max_ram_mb must be positive, got {max_ram_mb!r}")
    return est <= budget
