# Build the kernels as Emscripten side modules that Pyodide's ctypes.CDLL can load, without Emscripten:
# compile with AssemblyScript, optionally optimize with wasm-opt (Binaryen), then prepend the custom
# section "dylink.0" that Emscripten's loader looks for (WASM_DYLINK_MEM_INFO with memory size,
# memory alignment, table size and table alignment all zero).
#
#   python3 kernels/build.py <output directory>                  # build + wasm-opt + budget check
#   python3 kernels/build.py <output directory> --check-budget   # verify sizes/sections on built output
#   python3 kernels/build.py <output directory> --no-wasm-opt    # build without wasm-opt (for A/B bench)
#
# The relaxed module is NOT named *.so on purpose: Pyodide's package installer pre-loads every .so of a wheel,
# and a browser without relaxed SIMD fails to compile it.
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

ASC = ["npx", "asc", "-O3", "--noAssert", "--runtime", "stub", "--importMemory", "--noExportMemory", "--initialMemory", "1"]

SECTION_NAMES: dict[int, str] = {
    0: "custom",
    1: "type",
    2: "import",
    3: "function",
    4: "table",
    5: "memory",
    6: "global",
    7: "export",
    8: "start",
    9: "element",
    10: "code",
    11: "data",
    12: "data_count",
}


@dataclasses.dataclass(frozen=True)
class KernelBudget:
    """T1086: Per-binary raw, gzip, and WASM code-section size budgets."""

    family: str
    raw_bytes: int
    gzip_bytes: int
    code_bytes: int


# T947.1.1 & T1086: tightened per-binary budget table (~15% headroom over optimized binaries)
# covering raw size, gzipped transfer size, and WASM code section size across all 21 binaries.
KERNEL_BUDGETS: dict[str, KernelBudget] = {
    "simdkernel.so": KernelBudget("simdkernel", 51_000, 15_000, 49_000),
    "simdkernel_plain.wasm": KernelBudget("simdkernel", 51_000, 15_000, 49_000),
    "simdkernel_shared.wasm": KernelBudget("simdkernel", 51_000, 15_000, 49_000),
    "simdkernel_plain64.wasm": KernelBudget("simdkernel", 52_000, 15_000, 50_000),
    "simdkernel_shared64.wasm": KernelBudget("simdkernel", 52_000, 15_000, 50_000),
    "simdkernel_relaxed_plain.wasm": KernelBudget("simdkernel_relaxed", 19_000, 4_500, 18_000),
    "simdkernel_relaxed_shared.wasm": KernelBudget("simdkernel_relaxed", 19_000, 4_500, 18_000),
    "simdkernel_relaxed_plain64.wasm": KernelBudget("simdkernel_relaxed", 19_500, 4_600, 18_500),
    "simdkernel_relaxed_shared64.wasm": KernelBudget("simdkernel_relaxed", 19_500, 4_600, 18_500),
    "blockkernel_plain.wasm": KernelBudget("blockkernel", 47_000, 10_000, 46_000),
    "blockkernel_shared.wasm": KernelBudget("blockkernel", 47_000, 10_000, 46_000),
    "blockkernel_plain64.wasm": KernelBudget("blockkernel", 48_000, 10_000, 47_000),
    "blockkernel_shared64.wasm": KernelBudget("blockkernel", 48_000, 10_000, 47_000),
    "blockkernel_relaxed_plain.wasm": KernelBudget("blockkernel_relaxed", 125_000, 24_000, 123_000),
    "blockkernel_relaxed_shared.wasm": KernelBudget("blockkernel_relaxed", 125_000, 24_000, 123_000),
    "blockkernel_relaxed_plain64.wasm": KernelBudget("blockkernel_relaxed", 128_000, 24_000, 126_000),
    "blockkernel_relaxed_shared64.wasm": KernelBudget("blockkernel_relaxed", 128_000, 24_000, 126_000),
    "ceilings_plain.wasm": KernelBudget("ceilings", 1_536, 768, 1_280),
    "ceilings_shared.wasm": KernelBudget("ceilings", 1_536, 768, 1_280),
    "ceilings_relaxed_plain.wasm": KernelBudget("ceilings", 1_536, 768, 1_280),
    "ceilings_relaxed_shared.wasm": KernelBudget("ceilings", 1_536, 768, 1_280),
}

# Backward-compatible flat raw-byte budget mapping
SIZE_BUDGETS: dict[str, int] = {name: spec.raw_bytes for name, spec in KERNEL_BUDGETS.items()}

TOTAL_RAW_BUDGET = 1_020_000
TOTAL_GZIP_BUDGET = 230_000


def _read_u32_leb(data: bytes, pos: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            return val, pos


def parse_sections(wasm: bytes) -> list[tuple[int, str, int]]:
    """Parse a WASM binary into a list of (section_id, section_name, payload_bytes)."""
    if len(wasm) < 8 or wasm[:4] != b"\x00asm":
        raise ValueError("Not a valid WebAssembly binary (missing \\0asm magic)")
    pos = 8
    sections: list[tuple[int, str, int]] = []
    while pos < len(wasm):
        sec_id = wasm[pos]
        pos += 1
        size, pos = _read_u32_leb(wasm, pos)
        name = SECTION_NAMES.get(sec_id, f"sec_{sec_id}")
        if sec_id == 0:
            name_len, name_start = _read_u32_leb(wasm, pos)
            custom_name = wasm[name_start : name_start + name_len].decode("utf-8", errors="replace")
            name = f"custom:{custom_name}"
        sections.append((sec_id, name, size))
        pos += size
    return sections


def find_wasm_opt() -> str | None:
    """Locate Binaryen's wasm-opt in local node_modules or PATH."""
    local = Path(__file__).resolve().parent.parent / "node_modules" / ".bin" / "wasm-opt"
    if local.exists():
        return str(local)
    return shutil.which("wasm-opt")


VALID_OPT_LEVELS: tuple[str, ...] = ("-O0", "-O1", "-O2", "-O3", "-O4", "-Os", "-Oz")


def optimize_wasm(
    path: Path,
    features: str,
    *,
    shared: bool = False,
    wasm64: bool = False,
    opt_level: str = "-O3",
) -> bool:
    """Run Binaryen wasm-opt in-place with matching WASM feature flags (T947.1.3, T1101)."""
    if opt_level not in VALID_OPT_LEVELS:
        raise ValueError(f"Unsupported wasm-opt level {opt_level!r}; expected one of {VALID_OPT_LEVELS}")
    tool = find_wasm_opt()
    if tool is None:
        return False
    feature_set = {f.strip() for f in features.split(",") if f.strip()}
    cmd = [
        tool,
        opt_level,
        "--enable-simd",
        "--enable-bulk-memory",
        "--enable-sign-ext",
        "--enable-nontrapping-float-to-int",
        "--enable-mutable-globals",
    ]
    if "relaxed-simd" in feature_set:
        cmd.append("--enable-relaxed-simd")
    if shared:
        cmd.append("--enable-threads")
    if wasm64:
        cmd.append("--enable-memory64")
    tmp = path.with_suffix(".opt.wasm")
    cmd += [str(path), "-o", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(path)
    return True


def side_module(
    source: Path,
    out: Path,
    features: str,
    *,
    use_wasm_opt: bool = True,
    opt_level: str = "-O3",
    quiet: bool = False,
) -> None:
    temporary = Path(out).with_suffix(".tmp.wasm")
    subprocess.run(ASC + [str(source), "-o", str(temporary), "--enable", features], check=True)
    # T947.1.3: apply wasm-opt BEFORE prepending dylink.0 so dylink.0 is never stripped or altered.
    if use_wasm_opt:
        optimize_wasm(temporary, features, shared=False, wasm64=False, opt_level=opt_level)
    wasm = temporary.read_bytes()
    temporary.unlink()
    # No data section (id 11) may exist: nothing would relocate it, and it would overwrite Pyodide's own memory
    sections = parse_sections(wasm)
    section_ids = [sec_id for sec_id, _, _ in sections]
    assert 11 not in section_ids, f"{source} has a data segment: avoid std math, strings and asserts"
    name = b"dylink.0"
    payload = bytes([len(name)]) + name + bytes([1, 4, 0, 0, 0, 0])
    Path(out).write_bytes(wasm[:8] + bytes([0, len(payload)]) + payload + wasm[8:])
    if not quiet:
        print(out, Path(out).stat().st_size, "bytes")


def plain_module(
    source: Path,
    out: Path,
    features: str,
    *,
    shared: bool = False,
    wasm64: bool = False,
    use_wasm_opt: bool = True,
    opt_level: str = "-O3",
    quiet: bool = False,
) -> None:
    """T93: the same kernels as plain WebAssembly, instantiated by src/runtime/forward.js on the memory that holds the
    weights (not Pyodide's). No dylink.0. shared: on a shared memory, for threads that share the weights (stage 2,
    and tests/runtime/threads-check.ts). wasm64 (T101): on a 64-bit memory (kernels/wasm64.ts), for models past 4 GiB."""
    flags = ["--sharedMemory", "--maximumMemory", "65536"] if shared else []
    if wasm64:
        flags += ["--transform", str(Path(__file__).parent / "wasm64.ts")]
    subprocess.run(
        [
            "npx",
            "asc",
            "-O3",
            "--noAssert",
            "--runtime",
            "stub",
            "--importMemory",
            "--noExportMemory",
            "--initialMemory",
            "1",
            *flags,
            str(source),
            "-o",
            str(out),
            "--enable",
            features + (",threads" if shared else "") + (",memory64" if wasm64 else ""),
        ],
        check=True,
    )
    if use_wasm_opt:
        optimize_wasm(out, features, shared=shared, wasm64=wasm64, opt_level=opt_level)
    if not quiet:
        print(out, Path(out).stat().st_size, "bytes")


def check_budgets(
    out_dir: Path,
    *,
    json_path: Path | None = None,
    baseline_path: Path | None = None,
    max_delta_pct: float = 10.0,
) -> dict[str, object]:
    """Inspect all built kernel modules, print size/section summaries, and enforce KERNEL_BUDGETS (T947.1.1, T1086)."""
    report_modules: dict[str, dict[str, object]] = {}
    family_totals: dict[str, dict[str, int]] = {}
    failures: list[str] = []
    total_bytes = 0
    total_gzip = 0
    total_budget = 0
    total_gzip_budget = 0

    baseline_mods: dict[str, dict[str, object]] = {}
    if baseline_path is not None:
        base_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        raw_mods = base_data.get("modules", {})
        if isinstance(raw_mods, dict):
            baseline_mods = cast(dict[str, dict[str, object]], raw_mods)

    # Reject unexpected unbudgeted .wasm / .so artifacts in out_dir
    if out_dir.exists():
        found = {p.name for p in out_dir.iterdir() if p.is_file() and p.suffix in {".wasm", ".so"}}
        extras = sorted(found - set(KERNEL_BUDGETS.keys()))
        failures.extend(f"unbudgeted kernel binary in {out_dir}: {extra}" for extra in extras)

    for name, spec in KERNEL_BUDGETS.items():
        path = out_dir / name
        if not path.exists():
            failures.append(f"missing binary: {path}")
            continue
        raw = path.read_bytes()
        size = len(raw)
        gz_size = len(gzip.compress(raw, compresslevel=9))
        total_bytes += size
        total_gzip += gz_size
        total_budget += spec.raw_bytes
        total_gzip_budget += spec.gzip_bytes

        sections = parse_sections(raw)
        sec_map = {sec_name: sec_size for _, sec_name, sec_size in sections}
        sec_ids = [sec_id for sec_id, _, _ in sections]
        code_b = sec_map.get("code", 0)

        if size > spec.raw_bytes:
            failures.append(f"{name}: {size} B exceeds raw budget {spec.raw_bytes} B (+{size - spec.raw_bytes} B)")
        if gz_size > spec.gzip_bytes:
            failures.append(f"{name}: {gz_size} B gzip exceeds gzip budget {spec.gzip_bytes} B (+{gz_size - spec.gzip_bytes} B)")
        if code_b > spec.code_bytes:
            failures.append(f"{name}: code section {code_b} B exceeds code budget {spec.code_bytes} B (+{code_b - spec.code_bytes} B)")
        if name.endswith(".so"):
            if not sections or sections[0][1] != "custom:dylink.0":
                failures.append(f"{name}: first section must be custom:dylink.0")
            if 11 in sec_ids:
                failures.append(f"{name}: forbidden data section (id 11) present")

        delta_bytes: int | None = None
        raw_prev = baseline_mods[name].get("bytes") if name in baseline_mods else None
        if isinstance(raw_prev, int):
            prev_bytes = raw_prev
            delta_bytes = size - prev_bytes
            if prev_bytes > 0:
                delta_pct = (delta_bytes / prev_bytes) * 100.0
                if delta_pct > max_delta_pct:
                    failures.append(
                        f"{name}: regression +{delta_bytes} B (+{delta_pct:.1f}% > max {max_delta_pct:.1f}%)"
                    )

        fam = family_totals.setdefault(
            spec.family,
            {"count": 0, "bytes": 0, "budget": 0, "gzip_bytes": 0, "gzip_budget": 0},
        )
        fam["count"] += 1
        fam["bytes"] += size
        fam["budget"] += spec.raw_bytes
        fam["gzip_bytes"] += gz_size
        fam["gzip_budget"] += spec.gzip_bytes

        report_modules[name] = {
            "family": spec.family,
            "bytes": size,
            "budget": spec.raw_bytes,
            "headroom_bytes": spec.raw_bytes - size,
            "gzip_bytes": gz_size,
            "gzip_budget": spec.gzip_bytes,
            "code_bytes": code_b,
            "code_budget": spec.code_bytes,
            "delta_bytes": delta_bytes,
            "sections": sec_map,
        }
        print(
            f"  {name:34s} {size:7d} / {spec.raw_bytes:7d} B  "
            f"(gz={gz_size:6d}/{spec.gzip_bytes:6d} B, code={code_b:6d}/{spec.code_bytes:6d} B)"
        )

    if total_bytes > TOTAL_RAW_BUDGET:
        failures.append(f"total raw {total_bytes} B exceeds TOTAL_RAW_BUDGET {TOTAL_RAW_BUDGET} B")
    if total_gzip > TOTAL_GZIP_BUDGET:
        failures.append(f"total gzip {total_gzip} B exceeds TOTAL_GZIP_BUDGET {TOTAL_GZIP_BUDGET} B")

    summary: dict[str, object] = {
        "total_bytes": total_bytes,
        "total_budget": total_budget,
        "total_raw_cap": TOTAL_RAW_BUDGET,
        "total_gzip_bytes": total_gzip,
        "total_gzip_budget": total_gzip_budget,
        "total_gzip_cap": TOTAL_GZIP_BUDGET,
        "families": family_totals,
        "modules": report_modules,
    }
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if failures:
        for msg in failures:
            print(f"ERROR: {msg}", file=sys.stderr)
        raise SystemExit(1)

    print(
        f"kernel-budget: ok ({len(report_modules)} binaries, "
        f"raw={total_bytes:,}/{TOTAL_RAW_BUDGET:,} B, gz={total_gzip:,}/{TOTAL_GZIP_BUDGET:,} B)"
    )
    return summary


@dataclasses.dataclass(frozen=True)
class BuildTarget:
    """T1996: Specification for one compiled WASM or Emscripten side-module kernel target."""

    source: str
    out_name: str
    features: str
    kind: str = "plain"
    shared: bool = False
    wasm64: bool = False


def build_targets() -> tuple[BuildTarget, ...]:
    """Return all 21 kernel build targets in canonical deterministic order (T1996)."""
    targets: list[BuildTarget] = [
        BuildTarget("kernel.ts", "simdkernel.so", "simd", kind="side"),
        BuildTarget("kernel.ts", "simdkernel_plain.wasm", "simd"),
        BuildTarget("kernel_relaxed.ts", "simdkernel_relaxed_plain.wasm", "simd,relaxed-simd"),
        BuildTarget("kernel.ts", "simdkernel_shared.wasm", "simd,relaxed-simd", shared=True),
        BuildTarget("kernel_relaxed.ts", "simdkernel_relaxed_shared.wasm", "simd,relaxed-simd", shared=True),
    ]
    # T101: the same on a 64-bit memory
    for shared in (False, True):
        kind = "shared" if shared else "plain"
        targets.append(BuildTarget("kernel.ts", f"simdkernel_{kind}64.wasm", "simd,relaxed-simd", shared=shared, wasm64=True))
        targets.append(
            BuildTarget("kernel_relaxed.ts", f"simdkernel_relaxed_{kind}64.wasm", "simd,relaxed-simd", shared=shared, wasm64=True)
        )
    # T363.4: the kernels of llama.cpp's blocks (blocks.ts), in modules of their own: only a model with such rows
    # fetches them
    for shared in (False, True):
        for wasm64 in (False, True):
            kind = ("shared" if shared else "plain") + ("64" if wasm64 else "")
            targets.append(BuildTarget("blocks.ts", f"blockkernel_{kind}.wasm", "simd", shared=shared, wasm64=wasm64))
            targets.append(
                BuildTarget("blocks_relaxed.ts", f"blockkernel_relaxed_{kind}.wasm", "simd,relaxed-simd", shared=shared, wasm64=wasm64)
            )
    # T163: the CPU section's ceilings of /benchmark/ (loops, not kernels), on the memory of its made-up model: plain,
    # and shared where the page is cross-origin isolated (the reading threads)
    for shared in (False, True):
        kind = "shared" if shared else "plain"
        targets.append(BuildTarget("ceilings.ts", f"ceilings_{kind}.wasm", "simd", shared=shared))
        targets.append(BuildTarget("ceilings_relaxed.ts", f"ceilings_relaxed_{kind}.wasm", "simd,relaxed-simd", shared=shared))
    return tuple(targets)


def resolve_jobs(jobs: int | None, *, max_targets: int | None = None) -> int:
    """Resolve worker count for parallel builds: None -> 1, 0 -> auto CPU count, >=1 -> bounded int (T1996)."""
    limit = max_targets if max_targets is not None else len(build_targets())
    if jobs is None:
        return 1
    if isinstance(jobs, bool) or not isinstance(cast(object, jobs), int) or jobs < 0:
        raise ValueError(f"--jobs must be a non-negative integer (0 for auto), got {jobs!r}")
    if jobs == 0:
        detected = os.cpu_count() or 1
        return max(1, min(detected, limit))
    return max(1, min(jobs, limit))


def _compile_target(
    here: Path,
    out: Path,
    target: BuildTarget,
    *,
    use_wasm_opt: bool,
    opt_level: str,
    quiet: bool,
) -> Path:
    out_path = out / target.out_name
    if target.kind == "side":
        side_module(here / target.source, out_path, target.features, use_wasm_opt=use_wasm_opt, opt_level=opt_level, quiet=quiet)
    else:
        plain_module(
            here / target.source,
            out_path,
            target.features,
            shared=target.shared,
            wasm64=target.wasm64,
            use_wasm_opt=use_wasm_opt,
            opt_level=opt_level,
            quiet=quiet,
        )
    return out_path


def build_all(out: Path, *, use_wasm_opt: bool = True, opt_level: str = "-O3", jobs: int = 1) -> list[Path]:
    here = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)  # (src/runtime/built/ is no folder of a fresh checkout: nothing built is committed)
    targets = build_targets()
    workers = resolve_jobs(jobs, max_targets=len(targets))
    if workers == 1:
        return [
            _compile_target(here, out, target, use_wasm_opt=use_wasm_opt, opt_level=opt_level, quiet=False)
            for target in targets
        ]

    built: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures: list[tuple[BuildTarget, concurrent.futures.Future[Path]]] = [
            (
                target,
                executor.submit(
                    _compile_target,
                    here,
                    out,
                    target,
                    use_wasm_opt=use_wasm_opt,
                    opt_level=opt_level,
                    quiet=True,
                ),
            )
            for target in targets
        ]
        try:
            for _, future in futures:
                built.append(future.result())
        except BaseException:
            for _, future in futures:
                future.cancel()
            raise
    for out_path in built:
        print(out_path, out_path.stat().st_size, "bytes")
    return built



def _bench_simdkernel_node(wasm_path: Path, iterations: int = 200) -> dict[str, float]:
    """Run a deterministic Node.js micro-benchmark (quantize_x + mul_mat_vec_q8) on a simdkernel binary (T1101)."""
    script = """
const fs = require("node:fs");
const { performance } = require("node:perf_hooks");
(async () => {
  const bytes = fs.readFileSync(process.argv[1]);
  const iters = Number(process.argv[2]);
  const memory = new WebAssembly.Memory({ initial: 4 });
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
  const exp = instance.exports;
  const rows = 64, n = 512, ng = n / 32;
  const xOff = 1024, xqOff = 4096, xsOff = 8192, wqOff = 16384, wsOff = 65536, outOff = 98304;
  const buf = memory.buffer;
  const xf = new Float32Array(buf, xOff, n);
  for (let i = 0; i < n; i++) xf[i] = Math.sin(i * 0.37) * 2.5;
  const wq = new Int8Array(buf, wqOff, rows * n);
  for (let i = 0; i < wq.length; i++) wq[i] = ((i * 19 + 7) % 251) - 125;
  const ws = new Float32Array(buf, wsOff, rows * ng);
  for (let i = 0; i < ws.length; i++) ws[i] = 0.01 + (i % 7) * 0.002;
  for (let w = 0; w < 10; w++) {
    exp.quantize_x(xqOff, xsOff, xOff, n, 0);
    exp.mul_mat_vec_q8(outOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows);
  }
  const t0 = performance.now();
  for (let it = 0; it < iters; it++) {
    exp.quantize_x(xqOff, xsOff, xOff, n, 0);
    exp.mul_mat_vec_q8(outOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows);
  }
  const elapsedMs = Math.max(performance.now() - t0, 1e-3);
  const checksum = new Float32Array(buf, outOff, rows).reduce((a, b) => a + b, 0);
  process.stdout.write(JSON.stringify({ elapsed_ms: elapsedMs, ops_per_sec: (iters * 1000) / elapsedMs, checksum }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", script, str(wasm_path), str(iterations)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def benchmark_opt_levels(
    out_dir: Path,
    *,
    levels: tuple[str, ...] = ("-O3", "-Oz"),
    iterations: int = 200,
    json_path: Path | None = None,
) -> dict[str, object]:
    """Measure binary size and execution speed trade-offs across wasm-opt flags (T1101)."""
    for level in levels:
        if level not in VALID_OPT_LEVELS:
            raise ValueError(f"Unsupported wasm-opt level {level!r}; expected one of {VALID_OPT_LEVELS}")
    tool = find_wasm_opt()
    if tool is None:
        raise RuntimeError("wasm-opt not found in node_modules/.bin or PATH")

    base_bin = out_dir / "simdkernel_plain.wasm"
    with tempfile.TemporaryDirectory(prefix="wasm-opt-tradeoff-") as tmp_str:
        tmp_dir = Path(tmp_str)
        if not base_bin.exists():
            plain_module(Path(__file__).parent / "kernel.ts", tmp_dir / "base.wasm", "simd", use_wasm_opt=False)
            source_bin = tmp_dir / "base.wasm"
        else:
            source_bin = base_bin

        results: dict[str, dict[str, object]] = {}
        ref_raw: int | None = None
        ref_ms: float | None = None
        for level in levels:
            target = tmp_dir / f"simdkernel_plain_{level.lstrip('-')}.wasm"
            shutil.copy2(source_bin, target)
            optimize_wasm(target, "simd", shared=False, wasm64=False, opt_level=level)
            raw = target.read_bytes()
            gz_size = len(gzip.compress(raw, compresslevel=9))
            sec_map = {sec_name: sec_size for _, sec_name, sec_size in parse_sections(raw)}
            perf = _bench_simdkernel_node(target, iterations=iterations)
            raw_size = len(raw)
            elapsed_ms = float(perf["elapsed_ms"])
            if ref_raw is None:
                ref_raw = raw_size
                ref_ms = elapsed_ms
            size_delta_pct = ((raw_size - ref_raw) / ref_raw) * 100.0 if ref_raw else 0.0
            speed_ratio = (ref_ms / elapsed_ms) if (ref_ms and elapsed_ms > 0) else 1.0
            results[level] = {
                "raw_bytes": raw_size,
                "gzip_bytes": gz_size,
                "code_bytes": sec_map.get("code", 0),
                "size_delta_pct": round(size_delta_pct, 2),
                "elapsed_ms": round(elapsed_ms, 3),
                "ops_per_sec": round(float(perf["ops_per_sec"]), 1),
                "speed_ratio_vs_first": round(speed_ratio, 3),
                "checksum": float(perf["checksum"]),
            }
            print(
                f"  wasm-opt {level:4s}  raw={raw_size:6d} B ({size_delta_pct:+6.2f}%)  "
                f"gz={gz_size:6d} B  time={elapsed_ms:7.2f} ms ({speed_ratio:.2f}x)"
            )

    report: dict[str, object] = {
        "binary": "simdkernel_plain.wasm",
        "iterations": iterations,
        "levels": results,
    }
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build and inspect pyodide-llm WASM SIMD kernels.")
    parser.add_argument("out_dir", type=Path, help="Output directory for compiled .wasm / .so binaries")
    parser.add_argument("--check-budget", action="store_true", help="Only inspect existing binaries and check KERNEL_BUDGETS")
    parser.add_argument("--no-wasm-opt", action="store_true", help="Skip Binaryen wasm-opt post-processing")
    parser.add_argument("--opt-level", default="-O3", choices=VALID_OPT_LEVELS, help="Binaryen wasm-opt optimization level (default: -O3)")
    parser.add_argument("--benchmark-opt-levels", action="store_true", help="Measure size vs speed trade-off across wasm-opt -O3 and -Oz (T1101)")
    parser.add_argument("--bench-iterations", type=int, default=200, help="Iterations for --benchmark-opt-levels micro-benchmark")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON size/section/benchmark report")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSON report for regression delta checks")
    parser.add_argument("--max-delta-pct", type=float, default=10.0, help="Max allowed per-binary growth percent vs --baseline")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Parallel worker count for compiling WASM kernels (default: 1; 0 = auto CPU count)",
    )
    args = parser.parse_args(argv)
    if args.jobs < 0:
        parser.error(f"--jobs must be >= 0, got {args.jobs}")

    if args.benchmark_opt_levels:
        benchmark_opt_levels(args.out_dir, iterations=args.bench_iterations, json_path=args.json)
        return

    if not args.check_budget:
        build_all(args.out_dir, use_wasm_opt=not args.no_wasm_opt, opt_level=args.opt_level, jobs=args.jobs)
    check_budgets(
        args.out_dir,
        json_path=args.json,
        baseline_path=args.baseline,
        max_delta_pct=args.max_delta_pct,
    )


if __name__ == "__main__":
    main()
