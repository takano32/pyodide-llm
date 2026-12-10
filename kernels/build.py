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
import json
import shutil
import subprocess
import sys
from pathlib import Path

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

# T947.1.1: per-binary byte budgets (~20% headroom over current optimized sizes) to catch accidental bloat.
SIZE_BUDGETS: dict[str, int] = {
    "simdkernel.so": 56_000,
    "simdkernel_plain.wasm": 56_000,
    "simdkernel_shared.wasm": 56_000,
    "simdkernel_plain64.wasm": 58_000,
    "simdkernel_shared64.wasm": 58_000,
    "simdkernel_relaxed_plain.wasm": 24_000,
    "simdkernel_relaxed_shared.wasm": 24_000,
    "simdkernel_relaxed_plain64.wasm": 24_000,
    "simdkernel_relaxed_shared64.wasm": 24_000,
    "blockkernel_plain.wasm": 52_000,
    "blockkernel_shared.wasm": 52_000,
    "blockkernel_plain64.wasm": 54_000,
    "blockkernel_shared64.wasm": 54_000,
    "blockkernel_relaxed_plain.wasm": 135_000,
    "blockkernel_relaxed_shared.wasm": 135_000,
    "blockkernel_relaxed_plain64.wasm": 138_000,
    "blockkernel_relaxed_shared64.wasm": 138_000,
    "ceilings_plain.wasm": 2_048,
    "ceilings_shared.wasm": 2_048,
    "ceilings_relaxed_plain.wasm": 2_048,
    "ceilings_relaxed_shared.wasm": 2_048,
}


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


def optimize_wasm(path: Path, features: str, *, shared: bool = False, wasm64: bool = False) -> bool:
    """Run Binaryen wasm-opt -O3 in-place with matching WASM feature flags (T947.1.3)."""
    tool = find_wasm_opt()
    if tool is None:
        return False
    feature_set = {f.strip() for f in features.split(",") if f.strip()}
    cmd = [
        tool,
        "-O3",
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


def side_module(source: Path, out: Path, features: str, *, use_wasm_opt: bool = True) -> None:
    temporary = Path(out).with_suffix(".tmp.wasm")
    subprocess.run(ASC + [str(source), "-o", str(temporary), "--enable", features], check=True)
    # T947.1.3: apply wasm-opt BEFORE prepending dylink.0 so dylink.0 is never stripped or altered.
    if use_wasm_opt:
        optimize_wasm(temporary, features, shared=False, wasm64=False)
    wasm = temporary.read_bytes()
    temporary.unlink()
    # No data section (id 11) may exist: nothing would relocate it, and it would overwrite Pyodide's own memory
    sections = parse_sections(wasm)
    section_ids = [sec_id for sec_id, _, _ in sections]
    assert 11 not in section_ids, f"{source} has a data segment: avoid std math, strings and asserts"
    name = b"dylink.0"
    payload = bytes([len(name)]) + name + bytes([1, 4, 0, 0, 0, 0])
    Path(out).write_bytes(wasm[:8] + bytes([0, len(payload)]) + payload + wasm[8:])
    print(out, Path(out).stat().st_size, "bytes")


def plain_module(
    source: Path,
    out: Path,
    features: str,
    *,
    shared: bool = False,
    wasm64: bool = False,
    use_wasm_opt: bool = True,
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
        optimize_wasm(out, features, shared=shared, wasm64=wasm64)
    print(out, Path(out).stat().st_size, "bytes")


def check_budgets(out_dir: Path, *, json_path: Path | None = None) -> dict[str, object]:
    """Inspect all built kernel modules, print size/section summaries, and enforce SIZE_BUDGETS (T947.1.1)."""
    report_modules: dict[str, dict[str, object]] = {}
    failures: list[str] = []
    total_bytes = 0
    total_budget = 0

    for name, budget in SIZE_BUDGETS.items():
        path = out_dir / name
        if not path.exists():
            failures.append(f"missing binary: {path}")
            continue
        raw = path.read_bytes()
        size = len(raw)
        total_bytes += size
        total_budget += budget
        sections = parse_sections(raw)
        sec_map = {sec_name: sec_size for _, sec_name, sec_size in sections}
        sec_ids = [sec_id for sec_id, _, _ in sections]

        if size > budget:
            failures.append(f"{name}: {size} B exceeds budget {budget} B (+{size - budget} B)")
        if name.endswith(".so"):
            if not sections or sections[0][1] != "custom:dylink.0":
                failures.append(f"{name}: first section must be custom:dylink.0")
            if 11 in sec_ids:
                failures.append(f"{name}: forbidden data section (id 11) present")

        report_modules[name] = {
            "bytes": size,
            "budget": budget,
            "headroom_bytes": budget - size,
            "sections": sec_map,
        }
        code_b = sec_map.get("code", 0)
        print(f"  {name:34s} {size:7d} / {budget:7d} B  (code={code_b:6d} B, sections={len(sections)})")

    summary: dict[str, object] = {
        "total_bytes": total_bytes,
        "total_budget": total_budget,
        "modules": report_modules,
    }
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if failures:
        for msg in failures:
            print(f"ERROR: {msg}", file=sys.stderr)
        raise SystemExit(1)

    print(f"kernel-budget: ok ({len(report_modules)} binaries, {total_bytes:,} / {total_budget:,} B)")
    return summary


def build_all(out: Path, *, use_wasm_opt: bool = True) -> None:
    here = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)  # (src/runtime/built/ is no folder of a fresh checkout: nothing built is committed)
    side_module(here / "kernel.ts", out / "simdkernel.so", "simd", use_wasm_opt=use_wasm_opt)
    plain_module(here / "kernel.ts", out / "simdkernel_plain.wasm", "simd", use_wasm_opt=use_wasm_opt)
    plain_module(here / "kernel_relaxed.ts", out / "simdkernel_relaxed_plain.wasm", "simd,relaxed-simd", use_wasm_opt=use_wasm_opt)
    plain_module(here / "kernel.ts", out / "simdkernel_shared.wasm", "simd,relaxed-simd", shared=True, use_wasm_opt=use_wasm_opt)
    plain_module(here / "kernel_relaxed.ts", out / "simdkernel_relaxed_shared.wasm", "simd,relaxed-simd", shared=True, use_wasm_opt=use_wasm_opt)
    # T101: the same on a 64-bit memory
    for shared in (False, True):
        kind = "shared" if shared else "plain"
        plain_module(here / "kernel.ts", out / f"simdkernel_{kind}64.wasm", "simd,relaxed-simd", shared=shared, wasm64=True, use_wasm_opt=use_wasm_opt)
        plain_module(here / "kernel_relaxed.ts", out / f"simdkernel_relaxed_{kind}64.wasm", "simd,relaxed-simd", shared=shared, wasm64=True, use_wasm_opt=use_wasm_opt)
    # T363.4: the kernels of llama.cpp's blocks (blocks.ts), in modules of their own: only a model with such rows
    # fetches them
    for shared in (False, True):
        for wasm64 in (False, True):
            kind = ("shared" if shared else "plain") + ("64" if wasm64 else "")
            plain_module(here / "blocks.ts", out / f"blockkernel_{kind}.wasm", "simd", shared=shared, wasm64=wasm64, use_wasm_opt=use_wasm_opt)
            plain_module(here / "blocks_relaxed.ts", out / f"blockkernel_relaxed_{kind}.wasm", "simd,relaxed-simd", shared=shared, wasm64=wasm64, use_wasm_opt=use_wasm_opt)
    # T163: the CPU section's ceilings of /benchmark/ (loops, not kernels), on the memory of its made-up model: plain,
    # and shared where the page is cross-origin isolated (the reading threads)
    for shared in (False, True):
        kind = "shared" if shared else "plain"
        plain_module(here / "ceilings.ts", out / f"ceilings_{kind}.wasm", "simd", shared=shared, use_wasm_opt=use_wasm_opt)
        plain_module(here / "ceilings_relaxed.ts", out / f"ceilings_relaxed_{kind}.wasm", "simd,relaxed-simd", shared=shared, use_wasm_opt=use_wasm_opt)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build and inspect pyodide-llm WASM SIMD kernels.")
    parser.add_argument("out_dir", type=Path, help="Output directory for compiled .wasm / .so binaries")
    parser.add_argument("--check-budget", action="store_true", help="Only inspect existing binaries and check SIZE_BUDGETS")
    parser.add_argument("--no-wasm-opt", action="store_true", help="Skip Binaryen wasm-opt post-processing")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON size/section report")
    args = parser.parse_args(argv)

    if not args.check_budget:
        build_all(args.out_dir, use_wasm_opt=not args.no_wasm_opt)
    check_budgets(args.out_dir, json_path=args.json)


if __name__ == "__main__":
    main()
