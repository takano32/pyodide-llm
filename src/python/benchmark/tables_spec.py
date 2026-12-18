"""Static benchmark table/spec generator and float64 parity checks for benchmark.zip (T3136.2.1)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

__all__ = [
    "SECTIONS",
    "SECTION_STATES",
    "SECTION_TITLES",
    "TABLE_SPECS",
    "build_static_tables_spec",
    "collect_warnings",
    "format_summary_rows",
    "serialize_tables_spec",
    "validate_float64_parity",
]

SECTIONS: Final[tuple[str, ...]] = (
    "device",
    "cpu",
    "model",
    "gpu",
    "nextgen",
    "storage",
    "line",
    "memory",
)

SECTION_TITLES: Final[dict[str, str]] = {
    "device": "This browser",
    "cpu": "CPU",
    "model": "Model",
    "gpu": "GPU",
    "nextgen": "Next-gen kernels",
    "storage": "Storage",
    "line": "Line",
    "memory": "Page memory",
}

SECTION_STATES: Final[dict[str, dict[str, str]]] = {
    "ok": {"shown": "done"},
    "none": {"shown": "not in this browser", "said": "found nothing to run on here"},
    "wrong": {"shown": "WRONG", "said": "computed something wrong"},
    "error": {"shown": "failed", "said": "failed"},
}

TABLE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "summary": {
        "section": "summary",
        "columns": ("section", "status", "headline"),
    },
    "cpu": {
        "section": "cpu",
        "columns": ("kernel", "threads", "gflops", "ms"),
    },
    "gpu": {
        "section": "gpu",
        "columns": ("kernel", "packing", "gb_per_s", "ms", "max_abs_err"),
    },
    "layersteps": {
        "section": "gpu",
        "columns": ("step", "ms", "share_pct"),
    },
    "nextgen": {
        "section": "nextgen",
        "columns": ("case", "backend", "ms", "max_abs_err"),
    },
    "storage": {
        "section": "storage",
        "columns": ("backend", "write_mb_s", "read_mb_s", "quota_mb"),
    },
    "memory": {
        "section": "memory",
        "columns": ("metric", "bytes", "limit_bytes"),
    },
    "nan": {
        "section": "gpu",
        "columns": ("check", "nan_count", "inf_count", "status"),
    },
}


def build_static_tables_spec() -> dict[str, Any]:
    """Return the canonical JSON-serializable static spec for /benchmark/ tables."""
    return {
        "schema_version": 1,
        "sections": list(SECTIONS),
        "titles": dict(SECTION_TITLES),
        "states": {k: dict(v) for k, v in SECTION_STATES.items()},
        "tables": {
            name: {"section": spec["section"], "columns": list(spec["columns"])}
            for name, spec in TABLE_SPECS.items()
        },
    }


def serialize_tables_spec(*, indent: int | None = None) -> str:
    """Serialize the static benchmark tables spec to deterministic JSON."""
    return json.dumps(build_static_tables_spec(), ensure_ascii=False, sort_keys=True, indent=indent)


def format_summary_rows(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Build ordered summary table rows matching src/benchmark/tables/sections.ts."""
    rows: list[dict[str, str]] = []
    for section in SECTIONS:
        entry = results.get(section)
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status", "error"))
        state = SECTION_STATES.get(status, SECTION_STATES["error"])
        headline = str(entry.get("headline") or state["shown"])
        rows.append(
            {
                "section": section,
                "title": SECTION_TITLES[section],
                "status": status,
                "shown": state["shown"],
                "headline": headline,
            }
        )
    return rows


def collect_warnings(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Collect section warning lines for wrong/error/none benchmark sections."""
    warnings: list[str] = []
    for section in SECTIONS:
        entry = results.get(section)
        if not isinstance(entry, Mapping):
            continue
        status = str(entry.get("status", ""))
        said = entry.get("said")
        if isinstance(said, Sequence) and not isinstance(said, (str, bytes)):
            lines = [str(x).strip() for x in said if str(x).strip()]
            if lines:
                warnings.extend(f"{SECTION_TITLES[section]}: {line}" for line in lines)
                continue
        if status in ("wrong", "error"):
            fallback = SECTION_STATES[status]["said"]
            warnings.append(f"{SECTION_TITLES[section]}: {fallback}")
    return warnings


def validate_float64_parity(
    actual: Sequence[float],
    expected: Sequence[float],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """Compare benchmark output vectors in float64 and detect NaN/Inf anomalies."""
    if len(actual) != len(expected):
        raise ValueError(f"Length mismatch: actual={len(actual)} expected={len(expected)}")
    nan_count = 0
    inf_count = 0
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    for a_raw, e_raw in zip(actual, expected, strict=True):
        a = float(a_raw)
        e = float(e_raw)
        if math.isnan(a) or math.isnan(e):
            nan_count += 1
            mismatches += 1
            continue
        if math.isinf(a) or math.isinf(e):
            inf_count += 1
            if a != e:
                mismatches += 1
            continue
        diff = abs(a - e)
        if diff > max_abs:
            max_abs = diff
        denom = max(abs(e), 1e-12)
        rel = diff / denom
        if rel > max_rel:
            max_rel = rel
        if diff > atol + rtol * abs(e):
            mismatches += 1
    ok = nan_count == 0 and inf_count == 0 and mismatches == 0
    return {
        "ok": ok,
        "count": len(actual),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "mismatches": mismatches,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
    }
