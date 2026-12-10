"""T973.2: Canonical Python benchmark aggregation & Markdown report formatter.

Designed to live in `benchmark.zip` (on-demand Worker Pyodide) so `?run=quick`
keeps initial RAM overhead minimal while still sharing one SSOT formatter.
"""
from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

QUICK_MAX_RAM_MB = 512


def summarize_samples(values: Sequence[float]) -> dict[str, float]:
    """Compute median, min, max, and spread ratio for benchmark timings."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
    med = statistics.median(clean)
    lo = min(clean)
    hi = max(clean)
    spread = (hi - lo) / med if med > 0 else 0.0
    return {"median": med, "min": lo, "max": hi, "spread": spread}


def aggregate_benchmark_runs(mode: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate benchmark rows into a normalized summary record."""
    by_section: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sec = str(row.get("section", "general"))
        by_section.setdefault(sec, []).append(dict(row))
    return {
        "mode": mode,
        "section_count": len(by_section),
        "row_count": len(rows),
        "sections": by_section,
    }


def format_benchmark_markdown(summary: Mapping[str, Any]) -> str:
    """Format aggregated benchmark results as a clean Markdown report."""
    lines = [f"# Benchmark Report ({summary.get('mode', 'unknown')})", ""]
    sections = summary.get("sections", {})
    for sec_name, sec_rows in sections.items():
        lines.append(f"## {sec_name}")
        lines.append("| Case | Tok/s | Latency (ms) | Status |")
        lines.append("| --- | ---: | ---: | --- |")
        for r in sec_rows:
            case = str(r.get("name", "-"))
            tps = f"{float(r['tok_s']):.2f}" if "tok_s" in r else "-"
            ms = f"{float(r['ms']):.2f}" if "ms" in r else "-"
            status = "pass" if r.get("ok", True) else "fail"
            lines.append(f"| {case} | {tps} | {ms} | {status} |")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def quick_mode_budget_ok(estimated_ram_mb: float, max_ram_mb: float = QUICK_MAX_RAM_MB) -> bool:
    """Ensure `?run=quick` stays within the low-RAM budget."""
    return estimated_ram_mb <= max_ram_mb
