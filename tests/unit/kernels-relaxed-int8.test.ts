import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const INT8_SRC_PATH = resolve(REPO_ROOT, "kernels/relaxed/int8.ts");
const BUILT_DIR = resolve(REPO_ROOT, "src/runtime/built");

const INT8_SRC = readFileSync(INT8_SRC_PATH, "utf8");

const BUILT_RELAXED_SIMD_VARIANTS = [
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

describe("kernels/relaxed/int8.ts audit & contract tests (T1925)", () => {
  describe("WASM64 usize pointer-width invariants", () => {
    it("types all memory base pointers in exported entry points as usize", () => {
      expect(INT8_SRC).toMatch(
        /export function mul_mat_vec_q8\(\s*xout: usize,\s*xq: usize,\s*xs: usize,\s*wq: usize,\s*ws: usize,\s*wc: usize,\s*n: i32,\s*r0: i32,\s*r1: i32,?\s*\): void/,
      );
      expect(INT8_SRC).toMatch(
        /export function mul_mat_q8\(\s*xout: usize,\s*xq: usize,\s*xs: usize,\s*wq: usize,\s*ws: usize,\s*wc: usize,\s*n: i32,\s*r0: i32,\s*r1: i32,\s*count: i32,\s*os: i32,\s*frame: i32,?\s*\): void/,
      );
    });

    it("widens row, group, and output offsets to usize before multiplication and shifts in mul_mat_vec_q8", () => {
      expect(INT8_SRC).toContain("const row = wq + <usize>i * <usize>n;");
      expect(INT8_SRC).toContain("const srow = ws + ((<usize>i * <usize>ng) << 2);");
      expect(INT8_SRC).toContain("const crow = wc + ((<usize>i * <usize>ng) << 2);");
      expect(INT8_SRC).toContain("store<f32>(xout + (<usize>i << 2), sum);");
    });

    it("widens tile strides, row pointers, and token frame offsets to usize in q8rTile and mul_mat_q8", () => {
      expect(INT8_SRC).toContain("const w0 = wq + <usize>i * <usize>n, w1 = w0 + <usize>n, w2 = w1 + <usize>n, w3 = w2 + <usize>n;");
      expect(INT8_SRC).toContain("const sb = <usize>ng << 2;");
      expect(INT8_SRC).toContain("const s0 = ws + <usize>i * sb, s1 = s0 + sb, s2 = s1 + sb, s3 = s2 + sb;");
      expect(INT8_SRC).toContain("const c0 = wc + <usize>i * sb, c1 = c0 + sb, c2 = c1 + sb, c3 = c2 + sb;");
      expect(INT8_SRC).toContain("const outStride = <usize>os, frameStride = <usize>frame, quad = <usize>n << 2;");
      expect(INT8_SRC).toContain("for (let p: usize = 0; p < quad; p += 64)");
      expect(INT8_SRC).toContain("xout + <usize>t * outStride");
      expect(INT8_SRC).toContain("xq + <usize>t * frameStride");
      expect(INT8_SRC).toContain("xs + <usize>t * frameStride");
    });
  });

  describe("Relaxed SIMD int8 intrinsics and transpose invariants", () => {
    it("uses i32x4.relaxed_dot_i8x16_i7x16_add_s across both matvec and 4x4 tile paths", () => {
      const relaxedDotCalls = INT8_SRC.match(/i32x4\.relaxed_dot_i8x16_i7x16_add_s\(/g) ?? [];
      // 8 in mul_mat_vec_q8 4-group loop + 2 in mul_mat_vec_q8 tail + 8 in sumsOf = 18
      expect(relaxedDotCalls.length).toBe(18);
    });

    it("folds integer bias correction wc before f32 scaling in both matvec and tile", () => {
      expect(INT8_SRC).toContain("const sums = i32x4.add(groupSums(d0, d1, d2, d3), v128.load(crow + (<usize>g << 2)));");
      expect(INT8_SRC).toContain("const whole = laneSum(acc) + load<i32>(crow + (<usize>g << 2));");
      expect(INT8_SRC).toContain("const lo = v128.load(w), hi = v128.load(w, 16), start = v128.load32_zero(c);");
      expect(INT8_SRC).toContain("return f32x4.convert_i32x4_s(groupSums(d0, d1, d2, d3));");
    });

    it("gathers 4 token scales with load32_splat/load32_lane and transposes 4x4 outputs cleanly", () => {
      expect(INT8_SRC).toContain("let v = v128.load32_splat(at);");
      expect(INT8_SRC).toContain("v = v128.load32_lane(at + frame, v, 1);");
      expect(INT8_SRC).toContain("v = v128.load32_lane(at + 2 * frame, v, 2);");
      expect(INT8_SRC).toContain("return v128.load32_lane(at + 3 * frame, v, 3);");

      expect(INT8_SRC).toContain("v128.store(at, v128.shuffle<f32>(p01, p23, 0, 1, 4, 5));");
      expect(INT8_SRC).toContain("v128.store(at + os, v128.shuffle<f32>(p01, p23, 2, 3, 6, 7));");
      expect(INT8_SRC).toContain("v128.store(at + 2 * os, v128.shuffle<f32>(q01, q23, 0, 1, 4, 5));");
      expect(INT8_SRC).toContain("v128.store(at + 3 * os, v128.shuffle<f32>(q01, q23, 2, 3, 6, 7));");
    });
  });

  describe("stride, alignment, and tail bounds guards", () => {
    it("aligns group, row, and token loops to multiples of 4 with explicit remainder tails", () => {
      expect(INT8_SRC).toContain("const ng4 = ng & ~3;");
      expect(INT8_SRC).toContain("for (; g < ng4; g += 4)");
      expect(INT8_SRC).toContain("for (; g < ng; g++)");
      expect(INT8_SRC).toContain("for (let g = ng4; g < ng; g++)");

      expect(INT8_SRC).toContain("const rows4 = r0 + ((r1 - r0) & ~3), count4 = count & ~3;");
      expect(INT8_SRC).toContain("for (let i = r0; i < rows4; i += 4)");
      expect(INT8_SRC).toContain("for (; t < count4; t += 4)");
      expect(INT8_SRC).toContain("for (; t < count; t++) mul_mat_vec_q8(");
      expect(INT8_SRC).toContain("if (rows4 < r1)");
    });

    it("guards the 10 KiB prefetch pass so temporary xout store is only written when a tile overwrites it", () => {
      expect(INT8_SRC).toContain("if (count4 > 0 && quad <= 10240)");
    });

    it("has balanced braces and parentheses", () => {
      let braces = 0;
      let parens = 0;
      for (const ch of INT8_SRC) {
        if (ch === "{") braces++;
        else if (ch === "}") braces--;
        else if (ch === "(") parens++;
        else if (ch === ")") parens--;
        expect(braces).toBeGreaterThanOrEqual(0);
        expect(parens).toBeGreaterThanOrEqual(0);
      }
      expect(braces).toBe(0);
      expect(parens).toBe(0);
    });
  });

  describe("prebuilt simdkernel_relaxed_*.wasm existence, header, exports, and code-size invariants", () => {
    it("ships all 4 plain/shared × wasm32/wasm64 relaxed SIMD binaries with valid wasm headers and tight sizes", () => {
      for (const file of BUILT_RELAXED_SIMD_VARIANTS) {
        const fullPath = resolve(BUILT_DIR, file);
        const stat = statSync(fullPath);
        expect(stat.isFile()).toBe(true);
        expect(stat.size).toBeGreaterThan(8 * 1024);
        expect(stat.size).toBeLessThan(32 * 1024);

        const bytes = readFileSync(fullPath);
        expect(bytes[0]).toBe(0x00);
        expect(bytes[1]).toBe(0x61);
        expect(bytes[2]).toBe(0x73);
        expect(bytes[3]).toBe(0x6d);
        expect(bytes[4]).toBe(0x01);
        expect(bytes[5]).toBe(0x00);
        expect(bytes[6]).toBe(0x00);
        expect(bytes[7]).toBe(0x00);
      }
    });

    it("compiles simdkernel_relaxed_plain.wasm and exports mul_mat_vec_q8 and mul_mat_q8", () => {
      const wasmBytes = readFileSync(resolve(BUILT_DIR, "simdkernel_relaxed_plain.wasm"));
      const mod = new WebAssembly.Module(wasmBytes);
      const exportNames = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
      expect(exportNames.has("mul_mat_vec_q8")).toBe(true);
      expect(exportNames.has("mul_mat_q8")).toBe(true);
    });
  });
});
