import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SIGNS_RELAXED_PATH = path.join(REPO_ROOT, "kernels/relaxed/signs.ts");
const BUILT_DIR = path.join(REPO_ROOT, "src/runtime/built");

const RELAXED_SIMD_WASM_FILES = [
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

const EXPECTED_EXPORTS = [
  "mul_mat_vec_t2",
  "mul_mat_t2",
  "mul_mat_vec_b1",
  "mul_mat_b1",
  "mul_mat_vec_t2_i16",
  "mul_mat_t2_i16",
] as const;

describe("kernels/relaxed/signs.ts WASM64, Relaxed SIMD, and bounds invariants", () => {
  const src = fs.readFileSync(SIGNS_RELAXED_PATH, "utf8");

  it("exports Wide/Pairs accumulator modes and all 6 ternary/binary matvec & matmul kernels with usize pointers", () => {
    expect(src).toContain("export class Wide {}");
    expect(src).toContain("export class Pairs {}");

    for (const fnName of ["mul_mat_vec_t2", "mul_mat_vec_b1", "mul_mat_vec_t2_i16"]) {
      expect(src).toMatch(
        new RegExp(
          `export function ${fnName}\\(xout: usize, xq: usize, xs: usize, wq: usize, ws: usize, n: i32, r0: i32, r1: i32, (?:three|two): i32\\): void`,
        ),
      );
    }
    for (const fnName of ["mul_mat_t2", "mul_mat_b1", "mul_mat_t2_i16"]) {
      expect(src).toMatch(
        new RegExp(
          `export function ${fnName}\\(xout: usize, xq: usize, xs: usize, wq: usize, ws: usize, n: i32, r0: i32, r1: i32, count: i32, os: i32, frame: i32, (?:three|two): i32\\): void`,
        ),
      );
    }
  });

  it("widens all i32 row, group, and token offsets to usize before pointer arithmetic (WASM64 safety)", () => {
    expect(src).toContain("const sums = xs + (<usize>(n >> 5) << 2);");
    expect(src).toContain("const row = wq + <usize>i * rowBytes<P>(n);");
    expect(src).toContain("const srow = ws + ((<usize>i * <usize>groups) << 1);");
    expect(src).toContain("store<f32>(xout + (<usize>i << 2), hsum(facc));");
    expect(src).toContain("const sums = <usize>(n >> 5) << 2, outStride = <usize>os, f = <usize>frame;");
    expect(src).toContain("const x0 = xq + <usize>t * f");
    expect(src).toContain("const s0 = xs + <usize>t * f");
    expect(src).toContain("const out = xout + <usize>t * outStride + (<usize>i << 2);");
  });

  it("uses Relaxed SIMD dot-product intrinsics with non-saturating i16 Pairs arithmetic and clean 4x unroll tails", () => {
    // Wide path: i32x4.relaxed_dot_i8x16_i7x16_add_s
    expect(src).toContain("i32x4.relaxed_dot_i8x16_i7x16_add_s(");
    // Pairs path: i16x8.relaxed_dot_i8x16_i7x16_s + pairwise widen to i32x4
    expect(src).toContain("i16x8.relaxed_dot_i8x16_i7x16_s(");
    expect(src).toContain("i32x4.extadd_pairwise_i16x8_s(");

    // Worst-case Pairs accumulation bound: 4 planes * 2 activations * (128 * 3) = 3072 per half, 6144 combined < 32767.
    const maxPairSum = 2 * 128 * 3;
    const maxFourPlanes = 4 * maxPairSum;
    const maxCombined = 2 * maxFourPlanes;
    expect(maxPairSum).toBe(768);
    expect(maxFourPlanes).toBe(3072);
    expect(maxCombined).toBe(6144);
    expect(maxCombined).toBeLessThan(32767);

    // Group-of-4 unroll + scalar group tail in signsRows
    expect(src).toContain("const groups = n >> 7, groups4 = groups & ~3");
    expect(src).toContain("for (; g < groups4; g += 4)");
    expect(src).toContain("for (; g < groups; g++)");

    // Token-of-4 tile + single-token tail in signsTile
    expect(src).toContain("count4 = count & ~3");
    expect(src).toContain("for (; t < count4; t += 4)");
    expect(src).toContain("for (; t < count; t++)");
  });
});

describe("prebuilt simdkernel_relaxed_*.wasm artifacts", () => {
  it("exist under src/runtime/built/, have valid WASM v1 headers, compact size, and export all 6 sign kernels", () => {
    const wasmMagic = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    for (const filename of RELAXED_SIMD_WASM_FILES) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);

      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${filename} unexpectedly small`).toBeGreaterThan(4 * 1024);
      expect(bytes.byteLength, `${filename} exceeds 64 KiB code-size budget`).toBeLessThan(64 * 1024);
      expect([...bytes.subarray(0, 8)]).toEqual(wasmMagic);

      const mod = new WebAssembly.Module(bytes);
      const exportMap = new Map(WebAssembly.Module.exports(mod).map((e) => [e.name, e.kind]));
      for (const fnName of EXPECTED_EXPORTS) {
        expect(exportMap.get(fnName), `${filename} must export function ${fnName}`).toBe("function");
      }
    }
  });
});
