// tests/unit/kernels-relaxed-six.test.ts (T1927): Contract & audit tests for kernels/relaxed/six.ts and built simdkernel_relaxed_*.wasm
import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const RELAXED_SIX_SRC = readFileSync(resolve(ROOT, "kernels/relaxed/six.ts"), "utf8");
const SIX_UNPACK_SRC = readFileSync(resolve(ROOT, "kernels/six.ts"), "utf8");
const BUILT_DIR = resolve(ROOT, "src/runtime/built");

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;
const RELAXED_SIMD_WASM_FILES = [
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

describe("kernels/relaxed/six.ts WASM64 pointer-width and signature invariants", () => {
  it("declares mul_mat_vec_q6 with usize for all 6 buffer pointers and i32 bounds", () => {
    expect(RELAXED_SIX_SRC).toContain(
      "export function mul_mat_vec_q6(xout: usize, xq: usize, xs: usize, wq: usize, ws: usize, wc: usize, n: i32, r0: i32, r1: i32): void",
    );
    expect(RELAXED_SIX_SRC).toContain("@inline function dot6(p: usize, x: usize): v128");
  });

  it("widens row and group indices to usize before multiplying or shifting for memory64 safety", () => {
    expect(RELAXED_SIX_SRC).toContain("const row = wq + <usize>i * <usize>ng * 24;");
    expect(RELAXED_SIX_SRC).toContain("const srow = ws + ((<usize>i * <usize>ng) << 2);");
    expect(RELAXED_SIX_SRC).toContain("const crow = wc + ((<usize>i * <usize>ng) << 2);");
    expect(RELAXED_SIX_SRC).toContain("const p = row + <usize>g * 24, o = xq + <usize>(g * GS);");
    expect(RELAXED_SIX_SRC).toContain("store<f32>(xout + (<usize>i << 2), sum);");
  });
});

describe("kernels/relaxed/six.ts Relaxed-SIMD int6 unpacking, dot operand order, and tail guards", () => {
  it("uses sixTops/sixFirst/sixSecond 24-byte unpacking with relaxed_dot_i8x16_i7x16_add_s", () => {
    expect(RELAXED_SIX_SRC).toContain('import { sixFirst, sixSecond, sixTops } from "../six";');
    expect(RELAXED_SIX_SRC).toContain("const low = v128.load(p), t = sixTops(p);");
    // Weights (signed i8 widened from int6) must be operand 0; shifted 7-bit activations xq must be operand 1 (i7x16)
    expect(RELAXED_SIX_SRC).toContain(
      "const d = i32x4.relaxed_dot_i8x16_i7x16_add_s(sixFirst(low, t), v128.load(x), i32x4.splat(0));",
    );
    expect(RELAXED_SIX_SRC).toContain(
      "return i32x4.relaxed_dot_i8x16_i7x16_add_s(sixSecond(low, t), v128.load(x, 16), d);",
    );
    // Underlying 24-byte group layout: 16 low bytes + 8 top bytes at p + 16
    expect(SIX_UNPACK_SRC).toContain("v128.load64_splat(p + 16)");
  });

  it("unrolls 4 groups with exact 24B/32B strides and guards non-multiple-of-4 tails cleanly", () => {
    expect(RELAXED_SIX_SRC).toContain("const ng = n / GS;");
    expect(RELAXED_SIX_SRC).toContain("const ng4 = ng & ~3;");
    expect(RELAXED_SIX_SRC).toContain("for (let i = r0; i < r1; i++)");
    expect(RELAXED_SIX_SRC).toContain("for (; g < ng4; g += 4)");
    expect(RELAXED_SIX_SRC).toContain(
      "const d0 = dot6(p, o), d1 = dot6(p + 24, o + 32), d2 = dot6(p + 48, o + 64), d3 = dot6(p + 72, o + 96);",
    );
    // Scalar tail loop for remaining 0..3 groups prevents OOB v128 scale/correction loads
    expect(RELAXED_SIX_SRC).toContain("for (; g < ng; g++)");
    expect(RELAXED_SIX_SRC).toContain(
      "const whole = laneSum(dot6(row + <usize>g * 24, xq + <usize>(g * GS))) + load<i32>(crow + (<usize>g << 2));",
    );
  });
});

describe("src/runtime/built/simdkernel_relaxed_*.wasm artifact existence, magic header, size, and exports", () => {
  it("verifies all 4 relaxed SIMD wasm32/wasm64 x plain/shared artifacts exist with valid headers and compact sizes", () => {
    for (const file of RELAXED_SIMD_WASM_FILES) {
      const fullPath = resolve(BUILT_DIR, file);
      const stat = statSync(fullPath);
      expect(stat.size).toBeGreaterThan(8_000);
      expect(stat.size).toBeLessThan(32_000);
      const bytes = readFileSync(fullPath);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([...WASM_MAGIC]);
    }
  });

  it("compiles simdkernel_relaxed_plain.wasm and exports mul_mat_vec_q6", () => {
    const bytes = readFileSync(resolve(BUILT_DIR, "simdkernel_relaxed_plain.wasm"));
    const mod = new WebAssembly.Module(bytes);
    const fnExports = WebAssembly.Module.exports(mod)
      .filter((e) => e.kind === "function")
      .map((e) => e.name);

    expect(fnExports).toContain("mul_mat_vec_q6");
  });
});
