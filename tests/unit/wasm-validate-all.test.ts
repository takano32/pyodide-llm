// tests/unit/wasm-validate-all.test.ts (T2000):
// Comprehensive WebAssembly binary specification validation across all prebuilt
// .wasm files (and simdkernel.so) under src/runtime/built/.
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const BUILT_DIR = "src/runtime/built";

const EXPECTED_WASM_FILES = [
  "blockkernel_plain.wasm",
  "blockkernel_plain64.wasm",
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
  "blockkernel_shared.wasm",
  "blockkernel_shared64.wasm",
  "ceilings_plain.wasm",
  "ceilings_relaxed_plain.wasm",
  "ceilings_relaxed_shared.wasm",
  "ceilings_shared.wasm",
  "simdkernel_plain.wasm",
  "simdkernel_plain64.wasm",
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
  "simdkernel_shared.wasm",
  "simdkernel_shared64.wasm",
] as const;

const WASM_V1_HEADER = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;

type SectionSummary = {
  sectionIds: number[];
  customNames: string[];
  hasExportSection: boolean;
  hasImportSection: boolean;
  totalBytes: number;
};

function readU32Leb(buf: Uint8Array, pos: number): [number, number] {
  let val = 0;
  let shift = 0;
  let p = pos;
  while (p < buf.length) {
    const b = buf[p];
    p += 1;
    val |= (b & 0x7f) << shift;
    shift += 7;
    if ((b & 0x80) === 0) return [val, p];
  }
  throw new Error("Truncated u32 LEB128 in WebAssembly section header");
}

function walkWasmSections(buf: Uint8Array): SectionSummary {
  if (buf.length < 8) throw new Error(`Binary too short (${buf.length} bytes)`);
  for (let i = 0; i < 8; i++) {
    if (buf[i] !== WASM_V1_HEADER[i]) {
      throw new Error(`Invalid WASM v1 header at byte ${i}: got 0x${buf[i].toString(16)}`);
    }
  }

  let pos = 8;
  const sectionIds: number[] = [];
  const customNames: string[] = [];
  let hasExportSection = false;
  let hasImportSection = false;

  while (pos < buf.length) {
    const secId = buf[pos];
    pos += 1;
    if (secId > 12) {
      throw new Error(`Unknown WebAssembly section ID ${secId} at offset ${pos - 1}`);
    }
    const [secSize, secStart] = readU32Leb(buf, pos);
    const secEnd = secStart + secSize;
    if (secEnd > buf.length) {
      throw new Error(`Section ${secId} overruns binary (${secEnd} > ${buf.length})`);
    }

    sectionIds.push(secId);
    if (secId === 0) {
      const [nameLen, nameStart] = readU32Leb(buf, secStart);
      if (nameStart + nameLen > secEnd) {
        throw new Error(`Custom section name overruns section bounds`);
      }
      const name = Buffer.from(buf.subarray(nameStart, nameStart + nameLen)).toString("utf-8");
      customNames.push(name);
    } else if (secId === 2) {
      hasImportSection = true;
    } else if (secId === 7) {
      hasExportSection = true;
    }

    pos = secEnd;
  }

  if (pos !== buf.length) {
    throw new Error(`Trailing bytes after final section (${pos} !== ${buf.length})`);
  }

  return { sectionIds, customNames, hasExportSection, hasImportSection, totalBytes: buf.length };
}

function listBuiltWasmFiles(): string[] {
  return readdirSync(BUILT_DIR)
    .filter((name) => name.endsWith(".wasm"))
    .sort();
}

function hasWasmValidateCli(): boolean {
  const probe = spawnSync("wasm-validate", ["--version"], { encoding: "utf-8" });
  return probe.error === undefined && probe.status === 0;
}

describe("src/runtime/built/*.wasm specification validation (T2000)", () => {
  it("contains the exact expected 20 .wasm binaries plus simdkernel.so (21 kernel binaries)", () => {
    const wasmFiles = listBuiltWasmFiles();
    expect(wasmFiles).toEqual([...EXPECTED_WASM_FILES]);
    expect(wasmFiles).toHaveLength(20);

    const soPath = path.join(BUILT_DIR, "simdkernel.so");
    expect(existsSync(soPath)).toBe(true);
    expect(statSync(soPath).size).toBeGreaterThan(8_192);

    const kernelBinaries = [...wasmFiles, "simdkernel.so"];
    expect(kernelBinaries).toHaveLength(21);
  });

  it("verifies WASM v1 magic/version header and clean section framing for all 20 .wasm files and simdkernel.so", () => {
    const wasmFiles = listBuiltWasmFiles();
    for (const file of wasmFiles) {
      const bytes = new Uint8Array(readFileSync(path.join(BUILT_DIR, file)));
      expect(Array.from(bytes.subarray(0, 8)), `${file} magic+version`).toEqual([...WASM_V1_HEADER]);

      const summary = walkWasmSections(bytes);
      expect(summary.hasImportSection, `${file} missing import section`).toBe(true);
      expect(summary.hasExportSection, `${file} missing export section`).toBe(true);
      // Production binaries should not ship unstripped debug "name" custom sections
      expect(summary.customNames, `${file} should not include debug name section`).not.toContain("name");
    }

    // Pyodide side module simdkernel.so is also a valid WASM v1 binary with a dylink.0 custom section
    const soBytes = new Uint8Array(readFileSync(path.join(BUILT_DIR, "simdkernel.so")));
    const soSummary = walkWasmSections(soBytes);
    expect(soSummary.hasExportSection).toBe(true);
    expect(soSummary.customNames).toContain("dylink.0");
  });

  it("validates every .wasm file and simdkernel.so via WebAssembly.validate", () => {
    const allTargets = [...listBuiltWasmFiles(), "simdkernel.so"];
    for (const file of allTargets) {
      const bytes = new Uint8Array(readFileSync(path.join(BUILT_DIR, file)));
      expect(WebAssembly.validate(bytes), `WebAssembly.validate failed for ${file}`).toBe(true);
    }
  });

  it("compiles all non-shared (and shared) .wasm modules with non-empty function exports and expected memory imports", () => {
    const wasmFiles = listBuiltWasmFiles();
    const nonSharedFiles = wasmFiles.filter((name) => !name.includes("shared"));
    expect(nonSharedFiles).toHaveLength(10);

    for (const file of wasmFiles) {
      const bytes = new Uint8Array(readFileSync(path.join(BUILT_DIR, file)));
      const mod = new WebAssembly.Module(bytes);
      const exports = WebAssembly.Module.exports(mod);
      const imports = WebAssembly.Module.imports(mod);

      expect(exports.length, `${file} must have non-empty exports`).toBeGreaterThan(0);
      expect(
        exports.some((e) => e.kind === "function"),
        `${file} must export at least one function`,
      ).toBe(true);
      expect(
        imports.some((imp) => imp.kind === "memory" && imp.module === "env" && imp.name === "memory"),
        `${file} must import env.memory`,
      ).toBe(true);
    }

    // Verify simdkernel.so compiles cleanly and retains its dylink.0 metadata + exports
    const soMod = new WebAssembly.Module(new Uint8Array(readFileSync(path.join(BUILT_DIR, "simdkernel.so"))));
    expect(WebAssembly.Module.exports(soMod).length).toBeGreaterThan(0);
    expect(WebAssembly.Module.customSections(soMod, "dylink.0")).toHaveLength(1);
  });

  it("runs optional wasm-validate CLI across all 20 .wasm files when installed in PATH", () => {
    if (!hasWasmValidateCli()) {
      // Optional external WABT tool is not installed; WebAssembly.validate test above covers V8 spec validation.
      expect(hasWasmValidateCli()).toBe(false);
      return;
    }

    for (const file of listBuiltWasmFiles()) {
      const args = ["--enable-simd", "--enable-relaxed-simd", "--enable-threads", "--enable-memory64"];
      const res = spawnSync("wasm-validate", [...args, path.join(BUILT_DIR, file)], { encoding: "utf-8" });
      expect(res.status, `wasm-validate failed for ${file}: ${res.stderr}`).toBe(0);
    }
  });
});
