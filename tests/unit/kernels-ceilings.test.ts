// T1911: Audit & contract unit tests for kernels/ceilings.ts — AssemblyScript SIMD /
// WASM64 usize pointer safety, alignment/bounds invariants, built .wasm sanity, and
// runtime checksum verification of read() and fma().

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "kernels/ceilings.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function isReadFn(value: unknown): value is (p: number, bytes: number, passes: number) => number {
  return typeof value === "function";
}

function isFmaFn(value: unknown): value is (passes: number, w: number, x0: number, step: number) => number {
  return typeof value === "function";
}

/** Reference JS float32 checksum matching kernels/ceilings.ts fma(). */
function fmaReference(passes: number, w: number, x0: number, step: number): number {
  const f = Math.fround;
  const w0 = f(w);
  const w1 = f(w0 + 0.0009765625);
  const w2 = f(w0 + 0.001953125);
  const w3 = f(w0 + 0.0029296875);
  let x = f(x0);
  let y = f(x + 0.25);
  const d = f(step);
  let a0 = 0;
  let a1 = 1;
  let a2 = 2;
  let a3 = 3;
  let a4 = 4;
  let a5 = 5;
  let a6 = 6;
  let a7 = 7;
  for (let i = 0; i < passes; i++) {
    a0 = f(a0 + f(w0 * x));
    a1 = f(a1 + f(w1 * x));
    a2 = f(a2 + f(w2 * x));
    a3 = f(a3 + f(w3 * x));
    a4 = f(a4 + f(w0 * y));
    a5 = f(a5 + f(w1 * y));
    a6 = f(a6 + f(w2 * y));
    a7 = f(a7 + f(w3 * y));
    x = f(x - d);
    y = f(y - d);
  }
  const laneSum = f(f(f(a0 + a1) + f(a2 + a3)) + f(f(a4 + a5) + f(a6 + a7)));
  return f(f(f(laneSum + laneSum) + laneSum) + laneSum);
}

describe("kernels/ceilings.ts AssemblyScript source invariants (T1911)", () => {
  it("exports read(usize, usize, i32) and fma(i32, f32, f32, f32) with WASM64-safe pointer types", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toMatch(/export\s+function\s+read\s*\(\s*p:\s*usize,\s*bytes:\s*usize,\s*passes:\s*i32\s*\):\s*i32/);
    expect(clean).toMatch(
      /export\s+function\s+fma\s*\(\s*passes:\s*i32,\s*w:\s*f32,\s*x0:\s*f32,\s*step:\s*f32\s*\):\s*f32/,
    );
    // Must not narrow pointers/lengths to i32 or rely on relaxed SIMD (which lives in ceilings_relaxed.ts)
    expect(clean).not.toMatch(/export\s+function\s+read\s*\(\s*p:\s*i32/);
    expect(clean).not.toContain("relaxed_");
  });

  it("enforces 64-byte unrolled 16-byte-aligned v128.load stride and 8-accumulator FMA structure", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toContain("const end = p + bytes;");
    expect(clean).toContain("for (let q = p; q < end; q += 64)");
    expect(clean).toContain("v128.load(q)");
    expect(clean).toContain("v128.load(q, 16)");
    expect(clean).toContain("v128.load(q, 32)");
    expect(clean).toContain("v128.load(q, 48)");

    // 8 independent f32x4 accumulators (a0..a7) using w0..w3 and stepped x, y
    for (let i = 0; i < 8; i++) {
      expect(clean).toContain(`a${i} = f32x4.add(a${i}, f32x4.mul(`);
    }
    expect(clean).toContain("x = f32x4.sub(x, d);");
    expect(clean).toContain("y = f32x4.sub(y, d);");
  });
});

describe("built ceilings_*.wasm artifact existence, magic header, and size bounds (T1911)", () => {
  const expectedBuilt = [
    "ceilings_plain.wasm",
    "ceilings_shared.wasm",
    "ceilings_relaxed_plain.wasm",
    "ceilings_relaxed_shared.wasm",
  ] as const;

  it("verifies all four prebuilt ceilings_*.wasm binaries exist with valid WASM headers and compact size", () => {
    for (const file of expectedBuilt) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath), `${file} must exist`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${file} min size`).toBeGreaterThan(100);
      expect(bytes.byteLength, `${file} compact ceiling size`).toBeLessThan(4096);
      // WebAssembly binary magic (\0asm) + version 1
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
  });

  it("instantiates ceilings_plain.wasm and ceilings_shared.wasm and verifies read() and fma() parity", async () => {
    for (const [file, shared] of [
      ["ceilings_plain.wasm", false],
      ["ceilings_shared.wasm", true],
    ] as const) {
      const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, file));
      const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared });
      const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });

      const readExport: unknown = instance.exports.read;
      const fmaExport: unknown = instance.exports.fma;
      expect(isReadFn(readExport), `${file} exports read()`).toBe(true);
      expect(isFmaFn(fmaExport), `${file} exports fma()`).toBe(true);
      if (!isReadFn(readExport) || !isFmaFn(fmaExport)) continue;

      // Boundary: 0 bytes or <= 0 passes returns 0 without OOB access
      expect(readExport(0, 0, 5)).toBe(0);
      expect(readExport(0, 128, 0)).toBe(0);
      expect(readExport(0, 128, -2)).toBe(0);

      // Populate 128 bytes (32 int32s = two 64-byte strides) at offset 64
      const base = 64;
      const view = new Int32Array(memory.buffer, base, 32);
      const laneSums = [0, 0, 0, 0];
      for (let i = 0; i < 32; i++) {
        view[i] = (i + 1) * 7;
        laneSums[i & 3] = (laneSums[i & 3] + view[i]) | 0;
      }
      const passes = 3;
      const expectedXor =
        ((laneSums[0] * passes) | 0) ^
        ((laneSums[1] * passes) | 0) ^
        ((laneSums[2] * passes) | 0) ^
        ((laneSums[3] * passes) | 0);
      expect(readExport(base, 128, passes)).toBe(expectedXor);

      // fma(): 0 and negative passes return initial accumulator sum (0+..+7)*4 = 112
      expect(fmaExport(0, 1.0, 2.0, 0.01)).toBe(112);
      expect(fmaExport(-4, 1.0, 2.0, 0.01)).toBe(112);

      // fma(): bit-exact parity with JS float32 reference
      const got = fmaExport(16, 0.75, 1.25, 0.03125);
      const want = fmaReference(16, 0.75, 1.25, 0.03125);
      expect(got).toBe(want);
    }
  });
});
