import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function readSource(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

const SIGNS_SRC = readSource("kernels/signs.ts");
const MATMUL_SRC = readSource("kernels/kernel/matmul.ts");
const RELAXED_SIGNS_SRC = readSource("kernels/relaxed/signs.ts");

const BASELINE_SIMDKERNEL_WASM = [
  "simdkernel_plain.wasm",
  "simdkernel_plain64.wasm",
  "simdkernel_shared.wasm",
  "simdkernel_shared64.wasm",
] as const;

const RELAXED_SIMDKERNEL_WASM = [
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

describe("AssemblyScript kernel audit: kernels/signs.ts (T1928)", () => {
  it("exports Ternary/Binary marker types and 4 @inline WASM64-safe helpers with exact signatures", () => {
    expect(SIGNS_SRC).toContain('import { codes } from "./ternary";');
    expect(SIGNS_SRC).toContain('import { bitCodes } from "./binary";');
    expect(SIGNS_SRC).toContain("export class Ternary {}");
    expect(SIGNS_SRC).toContain("export class Binary {}");

    expect(SIGNS_SRC).toContain("@inline export function groupBytes<P>(): usize");
    expect(SIGNS_SRC).toContain("return idof<P>() == idof<Ternary>() ? 32 : 16;");

    expect(SIGNS_SRC).toContain("@inline export function rowBytes<P>(n: i32): usize");
    expect(SIGNS_SRC).toContain("return <usize>(idof<P>() == idof<Ternary>() ? n >> 2 : n >> 3);");

    expect(SIGNS_SRC).toContain("@inline export function blockBytes<P>(w: usize, v: v128, h: i32): v128");
    expect(SIGNS_SRC).toContain("return idof<P>() == idof<Ternary>() && h == 1 ? v128.load(w, 16) : v;");

    expect(SIGNS_SRC).toContain("@inline export function codesOf<P>(v: v128, h: i32, k: i32, mask: v128): v128");
    expect(SIGNS_SRC).toContain("return idof<P>() == idof<Ternary>() ? codes(v, k, mask) : bitCodes(v, 4 * h + k, mask);");
  });

  it("enforces monomorphized zero-branch dispatch and 16-byte SIMD load alignment invariants", () => {
    // All 4 helpers specialize on idof<P>() == idof<Ternary>() so AssemblyScript eliminates the opposite branch.
    const idofMatches = SIGNS_SRC.match(/idof<P>\(\)\s*==\s*idof<Ternary>\(\)/g);
    expect(idofMatches).toHaveLength(4);

    // Only one memory load in signs.ts: aligned 16-byte offset load for ternary second half (h == 1).
    const loadMatches = SIGNS_SRC.match(/v128\.load\(/g);
    expect(loadMatches).toHaveLength(1);
    expect(SIGNS_SRC).not.toMatch(/\bload</);
    expect(SIGNS_SRC).not.toMatch(/\bstore</);
  });

  it("preserves WASM64 usize pointer arithmetic and stride/tail bounds guards in baseline & relaxed callers", () => {
    // Both callers import the full signs.ts abstraction.
    expect(MATMUL_SRC).toContain(
      'import { Ternary, Binary, groupBytes, rowBytes, blockBytes, codesOf } from "../signs";',
    );
    expect(RELAXED_SIGNS_SRC).toContain(
      'import { Ternary, Binary, groupBytes, rowBytes, blockBytes, codesOf } from "../signs";',
    );

    // Baseline kernel/matmul.ts: usize row/scale/group offsets + 4-group unroll & tail loop.
    expect(MATMUL_SRC).toContain("const groups = n >> 7, groups4 = groups & ~3");
    expect(MATMUL_SRC).toContain("const row = wq + <usize>i * rowBytes<P>(n);");
    expect(MATMUL_SRC).toContain("const srow = ws + ((<usize>i * <usize>groups) << 1);");
    expect(MATMUL_SRC).toContain("for (; g < groups4; g += 4)");
    expect(MATMUL_SRC).toContain("for (; g < groups; g++)");
    expect(MATMUL_SRC).toContain("store<f32>(xout + (<usize>i << 2), hsum(facc));");

    // Relaxed relaxed/signs.ts: usize row/token/output strides + 4-group & 4-token unrolls with tail loops.
    expect(RELAXED_SIGNS_SRC).toContain("const groups = n >> 7, groups4 = groups & ~3");
    expect(RELAXED_SIGNS_SRC).toContain("const groups = n >> 7, mask = i8x16.splat(<i8>code), count4 = count & ~3");
    expect(RELAXED_SIGNS_SRC).toContain("const row = wq + <usize>i * rowBytes<P>(n);");
    expect(RELAXED_SIGNS_SRC).toContain("const out = xout + <usize>t * outStride + (<usize>i << 2);");
    expect(RELAXED_SIGNS_SRC).toContain("for (; t < count4; t += 4)");
    expect(RELAXED_SIGNS_SRC).toContain("for (; t < count; t++)");
  });

  it("verifies all built simdkernel_*.wasm binaries exist, have valid headers, size bounds, and sign-kernel exports", () => {
    const sizes: Record<string, number> = {};

    for (const filename of BASELINE_SIMDKERNEL_WASM) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      sizes[filename] = bytes.byteLength;

      expect(bytes.byteLength).toBeGreaterThan(16 * 1024);
      expect(bytes.byteLength).toBeLessThan(128 * 1024);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

      const mod = new WebAssembly.Module(bytes);
      const exportNames = WebAssembly.Module.exports(mod)
        .filter((entry) => entry.kind === "function")
        .map((entry) => entry.name);
      expect(exportNames).toContain("mul_mat_vec_t2");
      expect(exportNames).toContain("mul_mat_vec_b1");
    }

    for (const filename of RELAXED_SIMDKERNEL_WASM) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      sizes[filename] = bytes.byteLength;

      expect(bytes.byteLength).toBeGreaterThan(8 * 1024);
      expect(bytes.byteLength).toBeLessThan(64 * 1024);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

      const mod = new WebAssembly.Module(bytes);
      const exportNames = WebAssembly.Module.exports(mod)
        .filter((entry) => entry.kind === "function")
        .map((entry) => entry.name);
      for (const fn of [
        "mul_mat_vec_t2",
        "mul_mat_t2",
        "mul_mat_vec_b1",
        "mul_mat_b1",
        "mul_mat_vec_t2_i16",
        "mul_mat_t2_i16",
      ]) {
        expect(exportNames, `${filename} missing export ${fn}`).toContain(fn);
      }
    }

    // Memory64 builds should be at least as large as their 32-bit counterparts.
    expect(sizes["simdkernel_plain64.wasm"]).toBeGreaterThanOrEqual(sizes["simdkernel_plain.wasm"]);
    expect(sizes["simdkernel_shared64.wasm"]).toBeGreaterThanOrEqual(sizes["simdkernel_shared.wasm"]);
    expect(sizes["simdkernel_relaxed_plain64.wasm"]).toBeGreaterThanOrEqual(
      sizes["simdkernel_relaxed_plain.wasm"],
    );
    expect(sizes["simdkernel_relaxed_shared64.wasm"]).toBeGreaterThanOrEqual(
      sizes["simdkernel_relaxed_shared.wasm"],
    );
  });
});
