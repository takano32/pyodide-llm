"""Regression guard for T3162.2.3 runtime module splits.

Verifies:
- `src/runtime/jobs.ts` and `src/runtime/benchmark/gpu/device.ts` (and their
  responsibility-scoped submodules) stay cleanly under the 350-line ceiling.
- 100% of public value and type exports are preserved on both facade modules.
- Submodules remain strictly acyclic (no back-imports into the facade).
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LINE_CEILING = 350

JOBS_FACADE = ROOT / "src/runtime/jobs.ts"
JOBS_SUBMODULES = (
    ROOT / "src/runtime/jobs-work.ts",
    ROOT / "src/runtime/jobs-packed.ts",
)

DEVICE_FACADE = ROOT / "src/runtime/benchmark/gpu/device.ts"
DEVICE_SUBMODULES = (
    ROOT / "src/runtime/benchmark/gpu/device-pipelines.ts",
    ROOT / "src/runtime/benchmark/gpu/device-timing.ts",
)

EXPECTED_JOBS_VALUE_EXPORTS = frozenset(
    {
        "CONTROL_BYTES",
        "GEN",
        "QUIT",
        "COUNTER",
        "FINISHED",
        "ACTIVE",
        "TOTAL",
        "WAKE",
        "JOBS",
        "JOB",
        "JOB_TABLE",
        "BATCH",
        "SCRATCH",
        "GPU_DONE",
        "GPU_FAILED",
        "GPU_BEAT",
        "GPU_WANTED",
        "ROWS",
        "COUNT",
        "SIZE",
        "FIRST",
        "ADDRESSES",
        "RELAXED_ADDRESSES",
        "KERNEL_REGISTRY_EXHAUSTIVE",
        "addressed",
        "BLOCK_TYPES",
        "BLOCK",
        "BLOCK_TABLES",
        "spreadBytes",
        "SPREAD_THREADS",
        "WORK",
        "KIND",
        "TILE_ROWS",
        "JOB_REGISTRY",
        "validateJobRegistry",
        "assertValidKind",
        "PACKED",
        "packingOf",
        "weightBytes",
        "runner",
        "warmUp",
    }
)

EXPECTED_JOBS_TYPE_EXPORTS = frozenset(
    {
        "Kernel",
        "KernelName",
        "KernelRegistryParityCheck",
        "Kernels",
        "Job",
        "Work",
        "Kind",
        "JobRegistration",
        "Ready",
        "Packing",
        "Packed",
    }
)

EXPECTED_DEVICE_VALUE_EXPORTS = frozenset(
    {
        "shared",
        "load",
        "MODELS",
        "layerMatrices",
        "SMALL_PER_LAYER",
        "PROMPT_MODEL",
        "matrixBytes",
        "TERNARY_GROUP",
        "ternaryBytes",
        "gpu",
        "info",
        "STORAGE",
        "COPY_DST",
        "COPY_SRC",
        "UNIFORM",
        "MAP_READ",
        "buffer",
        "noise",
        "fill",
        "floats",
        "pipelinesFor",
        "promptShaders",
        "matVecShaders",
        "kindOf",
        "quantizer",
        "matrix",
        "placed",
        "bound",
        "vectors",
        "destroyVectors",
        "run",
        "argmaxOf",
        "readBack",
        "median",
        "validated",
        "PAIRS",
        "DISPATCH_MS",
        "SUBMISSION_MS",
        "CEILING_GROUPS",
        "FIRST_LOOPS",
        "MOST_LOOPS",
        "MOST_DISPATCHES",
        "GLOBAL_BYTES",
        "middle",
        "paired",
        "interleaved",
        "scoped",
    }
)

EXPECTED_DEVICE_TYPE_EXPORTS = frozenset(
    {
        "ModelShape",
        "Shape",
        "Weights",
        "Dispatch",
        "Vectors",
        "Own",
        "Kind",
        "PromptShader",
        "MatVecShader",
        "Placed",
        "Bound",
        "Owned",
        "Thrown",
        "Submission",
        "Paired",
        "Short",
        "Timed",
    }
)


def _line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def _extract_exports(src: str) -> tuple[set[str], set[str]]:
    """Extract top-level exported value names and type names from TypeScript source."""
    values: set[str] = set()
    types: set[str] = set()

    # export const a = ..., b = ...;  (single-line comma-separated declarations)
    for m in re.finditer(r"^export\s+const\s+\{([^}]+)\}\s*=", src, re.MULTILINE):
        for name in re.findall(r"\b([A-Za-z_]\w*)\b", m.group(1)):
            values.add(name)

    for m in re.finditer(r"^export\s+(?:const|let|var)\s+([A-Za-z_]\w*(?:[^;=\n]*=\s*[^;\n]+)*)", src, re.MULTILINE):
        line = m.group(1)
        if line.startswith("{"):
            continue
        # Capture all top-level comma-separated binding names before '='
        for name in re.findall(r"(?:^|,)\s*([A-Za-z_]\w*)\s*(?::[^=]+)?=", line):
            values.add(name)

    for m in re.finditer(r"^export\s+(?:async\s+)?function\s+([A-Za-z_]\w*)\b", src, re.MULTILINE):
        values.add(m.group(1))

    for m in re.finditer(r"^export\s+(?:type|interface)\s+([A-Za-z_]\w*)\b", src, re.MULTILINE):
        types.add(m.group(1))

    for m in re.finditer(r"^export\s+type\s*\{([^}]+)\}", src, re.MULTILINE):
        for part in m.group(1).split(","):
            part = part.strip()
            if not part:
                continue
            alias = part.split(" as ")[-1].strip()
            if alias:
                types.add(alias)

    for m in re.finditer(r"^export\s*\{([^}]+)\}", src, re.MULTILINE):
        for part in m.group(1).split(","):
            part = part.strip()
            if not part:
                continue
            alias = part.split(" as ")[-1].strip()
            if alias:
                values.add(alias)

    return values, types


def test_jobs_and_benchmark_device_line_ceilings() -> None:
    """Facade and submodule files must all stay cleanly under 350 lines."""
    for path in (JOBS_FACADE, *JOBS_SUBMODULES, DEVICE_FACADE, *DEVICE_SUBMODULES):
        assert path.is_file(), f"Missing split module: {path.relative_to(ROOT)}"
        lines = _line_count(path)
        assert lines < LINE_CEILING, (
            f"{path.relative_to(ROOT)} has {lines} lines, exceeding ceiling of {LINE_CEILING}"
        )


def test_jobs_public_exports_preserved() -> None:
    """All pre-split public value and type exports remain exported from src/runtime/jobs.ts."""
    values, types = _extract_exports(JOBS_FACADE.read_text(encoding="utf-8"))
    missing_values = sorted(EXPECTED_JOBS_VALUE_EXPORTS - values)
    missing_types = sorted(EXPECTED_JOBS_TYPE_EXPORTS - types)
    assert missing_values == [], f"Missing value exports in jobs.ts: {missing_values}"
    assert missing_types == [], f"Missing type exports in jobs.ts: {missing_types}"


def test_benchmark_device_public_exports_preserved() -> None:
    """All pre-split public value and type exports remain exported from src/runtime/benchmark/gpu/device.ts."""
    values, types = _extract_exports(DEVICE_FACADE.read_text(encoding="utf-8"))
    missing_values = sorted(EXPECTED_DEVICE_VALUE_EXPORTS - values)
    missing_types = sorted(EXPECTED_DEVICE_TYPE_EXPORTS - types)
    assert missing_values == [], f"Missing value exports in benchmark/gpu/device.ts: {missing_values}"
    assert missing_types == [], f"Missing type exports in benchmark/gpu/device.ts: {missing_types}"


def test_submodules_have_no_back_imports_to_facades() -> None:
    """Extracted submodules must not import back from jobs.ts or device.ts."""
    for sub in JOBS_SUBMODULES:
        text = sub.read_text(encoding="utf-8")
        assert not re.search(r"""from\s+['"]\./jobs\.ts['"]""", text), (
            f"{sub.relative_to(ROOT)} must not import back from ./jobs.ts"
        )
    for sub in DEVICE_SUBMODULES:
        text = sub.read_text(encoding="utf-8")
        assert not re.search(r"""from\s+['"]\./device\.ts['"]""", text), (
            f"{sub.relative_to(ROOT)} must not import back from ./device.ts"
        )
