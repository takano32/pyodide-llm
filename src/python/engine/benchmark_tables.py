"""Python source-of-truth benchmark table specs and summary aggregation (T3136.2.1)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkSectionSpec:
    id: str
    title: str
    columns: tuple[str, ...]
    unit: str


DEFAULT_BENCHMARK_SECTIONS: tuple[BenchmarkSectionSpec, ...] = (
    BenchmarkSectionSpec("cpu", "CPU / WASM SIMD", ("op", "ms", "gflops", "max_err"), "ms"),
    BenchmarkSectionSpec("gpu", "WebGPU Kernels", ("shader", "ms", "bandwidth_gbps", "max_err"), "ms"),
    BenchmarkSectionSpec("storage", "OPFS Storage", ("op", "mb_s", "bytes"), "MB/s"),
    BenchmarkSectionSpec("model", "End-to-End Model", ("phase", "tok_s", "ttft_ms", "rss_mb"), "tok/s"),
)


def export_benchmark_table_specs() -> list[dict[str, Any]]:
    """Return JSON-serializable static benchmark table specifications."""
    return [asdict(sec) for sec in DEFAULT_BENCHMARK_SECTIONS]


def summarize_benchmark_runs(samples: list[dict[str, float]]) -> dict[str, float]:
    """Compute deterministic median/min/max/count summary for numeric benchmark samples."""
    if not samples:
        return {"count": 0.0, "min_ms": 0.0, "median_ms": 0.0, "max_ms": 0.0}
    vals = sorted(float(s["ms"]) for s in samples if "ms" in s)
    if not vals:
        return {"count": 0.0, "min_ms": 0.0, "median_ms": 0.0, "max_ms": 0.0}
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 == 1 else (vals[mid - 1] + vals[mid]) / 2.0
    return {
        "count": float(len(vals)),
        "min_ms": vals[0],
        "median_ms": median,
        "max_ms": vals[-1],
    }
