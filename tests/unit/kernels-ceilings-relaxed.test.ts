// T1912: Audit & contract unit tests for kernels/ceilings_relaxed.ts — AssemblyScript
// Relaxed SIMD / WASM64 usize pointer safety, alignment/bounds invariants, parity with
// kernels/ceilings.ts, built .wasm sanity, and runtime checksum verification of dot()
// and dotRegisters().

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "kernels/ceilings_relaxed.ts");
const CEILINGS_PATH = path.resolve(ROOT, "kernels/ceilings.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");
const CEILINGS_SOURCE = fs.readFileSync(CEILINGS_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function isDotFn(value: unknown): value is (p: number, passes: number) => number {
  return typeof value === "function";
}

function isDotRegistersFn(
  value: unknown,
): value is (passes: number, first: number, times: number, step: number) => number {
  return typeof value === "function";
}

/** Reference JS i32 checksum matching kernels/ceilings_relaxed.ts dot(). */
function dotReference(weights: Int8Array, activations: Uint8Array, passes: number): number {
  const lanes = [0, 0, 0, 0];
  for (let r = 0; r < passes; r++) {
    for (let base = 0; base < 4096; base += 16) {
      for (let lane = 0; lane < 4; lane++) {
        let sum = 0;
        const off = base + lane * 4;
        for (let k = 0; k < 4; k++) {
          sum = (sum + weights[off + k] * activations[off + k]) | 0;
        }
        lanes[lane] = (lanes[lane] + sum) | 0;
      }
    }
  }
  return (lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]) | 0;
}

/** Reference JS i32 checksum matching kernels/ceilings_relaxed.ts dotRegisters(). */
function dotRegistersReference(passes: number, first: number, times: number, step: number): number {
  const lanes = [0, 0, 0, 0];
  for (let k = 0; k < 8; k++) {
    for (let j = 0; j < 4; j++) {
      lanes[j] = (lanes[j] + k * 1000 + j) | 0;
    }
  }
  const b = (times << 24) >> 24;
  let a = (first << 24) >> 24;
  const s = (step << 24) >> 24;
  for (let i = 0; i < passes; i++) {
    const prod = (4 * a * b) | 0;
    for (let k = 0; k < 8; k++) {
      for (let j = 0; j < 4; j++) {
        lanes[j] = (lanes[j] + prod) | 0;
      }
    }
    a = ((a + s) << 24) >> 24;
  }
  return (lanes[0] + lanes[1] + lanes[2] + lanes[3]) | 0;
}

describe("kernels/ceilings_relaxed.ts AssemblyScript source & parity invariants (T1912)", () => {
  it("exports dot(usize, i32) and dotRegisters(i32, i32, i32, i32) with WASM64-safe pointer arithmetic", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toMatch(/export\s+function\s+dot\s*\(\s*p:\s*usize,\s*passes:\s*i32\s*\):\s*i32/);
    expect(clean).toMatch(
      /export\s+function\s+dotRegisters\s*\(\s*passes:\s*i32,\s*first:\s*i32,\s*times:\s*i32,\s*step:\s*i32\s*\):\s*i32/,
    );
    // WASM64 safety: pointer and byte offset loop variable must stay usize (never narrowed to i32)
    expect(clean).toContain("const x = p + 4096;");
    expect(clean).toContain("for (let o: usize = 0; o < 4096; o += 128)");
    expect(clean).not.toMatch(/export\s+function\s+dot\s*\(\s*p:\s*i32/);
    expect(clean).not.toMatch(/for\s*\(\s*let\s+o:\s*i32/);
  });

  it("uses relaxed_dot_i8x16_i7x16_add_s with 8 accumulators and 16-byte-aligned 128-byte unrolled stride", () => {
    const clean = stripComments(SOURCE);
    const dotCalls = clean.match(/i32x4\.relaxed_dot_i8x16_i7x16_add_s\(/g) ?? [];
    // 8 in dot() + 8 in dotRegisters()
    expect(dotCalls.length).toBe(16);

    // 16-byte-aligned loads across 128-byte unrolled stride (0..112)
    expect(clean).toContain("v128.load(p + o), v128.load(x + o), a0");
    for (let idx = 1; idx < 8; idx++) {
      const off = idx * 16;
      expect(clean).toContain(`v128.load(p + o + ${off}), v128.load(x + o + ${off}), a${idx}`);
    }

    // Prevents LICM hoisting in dotRegisters()
    expect(clean).toContain("a = i8x16.add(a, one);");
  });

  it("maintains architectural parity with kernels/ceilings.ts (isolated relaxed module, 8-acc tree reduction)", () => {
    const relaxedClean = stripComments(SOURCE);
    const baseClean = stripComments(CEILINGS_SOURCE);

    // Relaxed SIMD stays strictly isolated from ceilings.ts
    expect(baseClean).not.toContain("relaxed_");
    expect(relaxedClean).toContain("relaxed_dot_i8x16_i7x16_add_s");

    // Balanced 8-accumulator binary tree reduction matches ceilings.ts fma()
    const treeReduction =
      "const s = i32x4.add(i32x4.add(i32x4.add(a0, a1), i32x4.add(a2, a3)), i32x4.add(i32x4.add(a4, a5), i32x4.add(a6, a7)));";
    expect(relaxedClean.split(treeReduction).length - 1).toBe(2);
    expect(baseClean).toContain("f32x4.add(f32x4.add(f32x4.add(a0, a1), f32x4.add(a2, a3))");
  });
});

describe("built ceilings_relaxed_*.wasm artifact sanity and runtime parity (T1912)", () => {
  const expectedBuilt = ["ceilings_relaxed_plain.wasm", "ceilings_relaxed_shared.wasm"] as const;

  it("verifies prebuilt ceilings_relaxed_*.wasm binaries exist with valid WASM headers and compact size", () => {
    for (const file of expectedBuilt) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath), `${file} must exist`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${file} min size`).toBeGreaterThan(100);
      expect(bytes.byteLength, `${file} compact size ceiling`).toBeLessThan(4096);
      // WebAssembly binary magic (\0asm) + version 1
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
  });

  it("instantiates ceilings_relaxed_plain.wasm and ceilings_relaxed_shared.wasm and verifies dot() and dotRegisters()", async () => {
    for (const [file, shared] of [
      ["ceilings_relaxed_plain.wasm", false],
      ["ceilings_relaxed_shared.wasm", true],
    ] as const) {
      const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, file));
      const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared });
      const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });

      const dotExport: unknown = instance.exports.dot;
      const dotRegsExport: unknown = instance.exports.dotRegisters;
      expect(isDotFn(dotExport), `${file} exports dot()`).toBe(true);
      expect(isDotRegistersFn(dotRegsExport), `${file} exports dotRegisters()`).toBe(true);
      if (!isDotFn(dotExport) || !isDotRegistersFn(dotRegsExport)) continue;

      // Bounds guards: 0 or negative passes return 0 without touching memory
      expect(dotExport(0, 0)).toBe(0);
      expect(dotExport(0, -5)).toBe(0);

      // Populate 4 KB weights (signed int8) at base and 4 KB activations (0..127) at base + 4096
      const base = 128;
      const weights = new Int8Array(memory.buffer, base, 4096);
      const activations = new Uint8Array(memory.buffer, base + 4096, 4096);
      for (let i = 0; i < 4096; i++) {
        weights[i] = ((i * 17) % 255) - 127;
        activations[i] = (i * 13) & 0x7f;
      }
      expect(dotExport(base, 1)).toBe(dotReference(weights, activations, 1));
      expect(dotExport(base, 4)).toBe(dotReference(weights, activations, 4));

      // dotRegisters(): 0 and negative passes return initial accumulator sum 112048
      expect(dotRegsExport(0, 5, 7, 1)).toBe(112048);
      expect(dotRegsExport(-3, 5, 7, 1)).toBe(112048);

      // dotRegisters(): bit-exact parity including int8 wrap-around in `a = i8x16.add(a, one)`
      expect(dotRegsExport(12, 3, 19, 5)).toBe(dotRegistersReference(12, 3, 19, 5));
      expect(dotRegsExport(300, -100, 127, 7)).toBe(dotRegistersReference(300, -100, 127, 7));
    }
  });
});
