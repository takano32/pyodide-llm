"""T3160.1.3: Contract & wiring audit for WebGPU timestamp-query native timing and fallback."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIMING_TS = ROOT / "src/runtime/gpu/timing.ts"
BENCH_CONTRACT_TS = ROOT / "src/runtime/contracts/benchmark.ts"
BENCH_GPU_DEVICE_TS = ROOT / "src/runtime/benchmark/gpu/device.ts"
BENCH_GPU_LAYER_TS = ROOT / "src/runtime/benchmark/gpu/layer.ts"
BENCH_GPUSECTION_TS = ROOT / "src/benchmark/tables/gpusection.ts"
BENCH_LAYERSTEPS_TS = ROOT / "src/benchmark/tables/layersteps.ts"


def _strip_comments(source: str) -> str:
    without_block = re.sub(r"/\*[\s\S]*?\*/", "", source)
    return re.sub(r"//.*$", "", without_block, flags=re.MULTILINE)


def test_timing_module_supports_native_timestamp_query_and_fallback() -> None:
    text = TIMING_TS.read_text(encoding="utf-8")
    code = _strip_comments(text)

    # Pure leaf module: does not pull in gpu/device.ts into benchmark bundles
    assert 'from "./device.ts"' not in code
    assert "registerStoppingReader" in code

    # Native timestamp-query API, overflow/disjoint guard, and finally cleanup
    assert 'type TimingSource = "timestamp-query" | "wall-clock"' in code
    assert "convertTimestampDeltaNsToMs" in code
    assert "MAX_TIMESTAMP_DELTA_NS" in code
    assert "resolveTimingSource" in code
    assert "supportsTimestampQuery" in code
    assert "createTimestampQueryCollector" in code
    assert "withTimestampQueryCollector" in code
    assert "resolveQuerySet" in code
    assert "copyBufferToBuffer" in code
    assert "readbackBuffer.unmap()" in code
    assert "collector.destroy()" in code

    # Strict TypeScript hygiene: 0 any, 0 casts
    assert not re.search(r"\bany\b", code)
    assert not re.search(r"\bas\s+(?!const\b)[A-Za-z_]", code)


def test_benchmark_wires_timing_source_and_collector_cleanly() -> None:
    contract = _strip_comments(BENCH_CONTRACT_TS.read_text(encoding="utf-8"))
    assert 'export type GpuTimingSource = "timestamp-query" | "wall-clock"' in contract
    assert "timingSource?: GpuTimingSource" in contract

    device = _strip_comments(BENCH_GPU_DEVICE_TS.read_text(encoding="utf-8"))
    assert "resolveTimingSource" in device
    assert "timingSource: resolveTimingSource(shared.device)" in device

    layer = _strip_comments(BENCH_GPU_LAYER_TS.read_text(encoding="utf-8"))
    assert "createTimestampQueryCollector" in layer
    assert '!shared.device.features.has("timestamp-query")' in layer
    assert 'timingSource: "wall-clock"' in layer
    assert "set.destroy()" in layer
    assert "report.disjoint" in layer

    gpusection = _strip_comments(BENCH_GPUSECTION_TS.read_text(encoding="utf-8"))
    assert "r.timingSource" in gpusection

    layersteps = _strip_comments(BENCH_LAYERSTEPS_TS.read_text(encoding="utf-8"))
    assert "t.timingSource" in layersteps
    assert "t.disjoint" in layersteps
