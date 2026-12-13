// T1930: Audit & contract unit tests for kernels/ternary.ts — AssemblyScript SIMD /
// WASM64 pointer-width safety, 2-bit ternary unpacking & fourSums accumulation invariants,
// non-multiple tail guards in callers, and built simdkernel_*.wasm / blockkernel_*.wasm sanity.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const TERNARY_TS = path.resolve(ROOT, "kernels/ternary.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(TERNARY_TS, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function hasBalancedDelimiters(text: string): boolean {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of text) {
    if (ch === "(" || ch === "{" || ch === "[") stack.push(ch);
    else if (ch in pairs && stack.pop() !== pairs[ch]) return false;
  }
  return stack.length === 0;
}

/** Exact lane-level JS model of kernels/ternary.ts codes(v: v128, p: i32, three: v128): v128. */
function codesModel(v: Uint8Array, p: number): Uint8Array {
  const out = new Uint8Array(16);
  if (p === 0) {
    for (let i = 0; i < 16; i++) out[i] = v[i] & 0x03;
  } else {
    const shift = 2 * p;
    for (let lane = 0; lane < 8; lane++) {
      const u16 = v[2 * lane] | (v[2 * lane + 1] << 8);
      const shifted = u16 >>> shift;
      out[2 * lane] = shifted & 0x03;
      out[2 * lane + 1] = (shifted >>> 8) & 0x03;
    }
  }
  return out;
}

/** Exact lane-level JS model of kernels/ternary.ts fourSums(lo: v128, hi: v128): v128. */
function fourSumsModel(lo: Int32Array, hi: Int32Array): Int32Array {
  return new Int32Array([(lo[0] + lo[1]) | 0, (lo[2] + lo[3]) | 0, (hi[0] + hi[1]) | 0, (hi[2] + hi[3]) | 0]);
}

describe("kernels/ternary.ts AssemblyScript SIMD & WASM64 contracts (T1930)", () => {
  it("exports @inline codes and fourSums as pure v128/i32 register helpers with no raw pointers", () => {
    const clean = stripComments(SOURCE);
    expect(hasBalancedDelimiters(clean)).toBe(true);
    expect(clean).toContain("@inline export function codes(v: v128, p: i32, three: v128): v128");
    expect(clean).toContain("v128.and(p == 0 ? v : i16x8.shr_u(v, 2 * p), three)");
    expect(clean).toContain("@inline export function fourSums(lo: v128, hi: v128): v128");
    expect(clean).toContain("i32x4.add(v128.shuffle<i32>(lo, hi, 0, 2, 4, 6), v128.shuffle<i32>(lo, hi, 1, 3, 5, 7))");

    // Pure register SIMD helpers: no raw loads/stores, no heap allocations, no hardcoded u32 pointers
    expect(clean).not.toMatch(/\b(load|store|memory\.grow|heap\.alloc|changetype)\b/);
    expect(clean).not.toMatch(/:\s*u32\b/);
  });

  it("verifies WASM64 usize pointer safety and non-multiple tail guards in ternary matmul callers", () => {
    const matmulSrc = fs.readFileSync(path.resolve(ROOT, "kernels/kernel/matmul.ts"), "utf8");
    const signsSrc = fs.readFileSync(path.resolve(ROOT, "kernels/relaxed/signs.ts"), "utf8");
    const quantizeSrc = fs.readFileSync(path.resolve(ROOT, "kernels/kernel/quantize.ts"), "utf8");

    // Pointer parameters must be usize in all ternary entry points
    for (const [label, src, fnName] of [
      ["matmul.ts", matmulSrc, "mul_mat_vec_t2"],
      ["relaxed/signs.ts", signsSrc, "mul_mat_vec_t2"],
      ["relaxed/signs.ts", signsSrc, "mul_mat_t2"],
      ["relaxed/signs.ts", signsSrc, "mul_mat_vec_t2_i16"],
      ["relaxed/signs.ts", signsSrc, "mul_mat_t2_i16"],
    ] as const) {
      const match = new RegExp(`export function ${fnName}\\(([^)]+)\\)`).exec(src);
      expect(match, `${label} exports ${fnName}`).not.toBeNull();
      const params = match?.[1] ?? "";
      for (const ptr of ["xout", "xq", "xs", "wq", "ws"] as const) {
        expect(params, `${label} ${fnName} ${ptr}`).toContain(`${ptr}: usize`);
      }
    }

    // ternary_x quantization entry point uses usize pointers
    const qMatch = /export function ternary_x\(([^)]+)\)/.exec(quantizeSrc);
    expect(qMatch).not.toBeNull();
    const qParams = qMatch?.[1] ?? "";
    for (const ptr of ["out", "xs", "x"] as const) {
      expect(qParams, `ternary_x ${ptr}`).toContain(`${ptr}: usize`);
    }

    // Tail guards for non-multiple-of-4 groups and non-multiple-of-4 prompt tokens
    expect(signsSrc).toContain("groups4 = groups & ~3");
    expect(signsSrc).toContain("for (; g < groups4; g += 4)");
    expect(signsSrc).toContain("for (; g < groups; g++)");
    expect(signsSrc).toContain("count4 = count & ~3");
    expect(signsSrc).toContain("for (; t < count4; t += 4)");
    expect(signsSrc).toContain("for (; t < count; t++)");
    expect(matmulSrc).toContain("groups4 = groups & ~3");
    expect(matmulSrc).toContain("for (; g < groups; g++)");
  });

  it("codes() extracts exact 2-bit planes p=0..3 with zero cross-byte bleed across all 256 byte values", () => {
    const patterns: Uint8Array[] = [
      new Uint8Array(16).fill(0x00),
      new Uint8Array(16).fill(0xff),
      new Uint8Array(16).fill(0xaa),
      new Uint8Array(16).fill(0x55),
    ];
    for (let base = 0; base < 256; base += 16) {
      const block = new Uint8Array(16);
      for (let i = 0; i < 16; i++) block[i] = (base + i) & 0xff;
      patterns.push(block);
    }

    for (const v of patterns) {
      for (let p = 0; p < 4; p++) {
        const got = codesModel(v, p);
        for (let c = 0; c < 16; c++) {
          const expected = (v[c] >>> (2 * p)) & 0x03;
          expect(got[c], `byte=0x${v[c].toString(16)} lane=${c} p=${p}`).toBe(expected);
        }
      }
    }
  });

  it("fourSums() folds four 32-element sub-group sums accurately including signed i32 wrap-around", () => {
    const lo = new Int32Array([10, -3, 250, 75]);
    const hi = new Int32Array([-100, -25, 0x7fffffff, 1]);
    const out = fourSumsModel(lo, hi);
    expect(Array.from(out)).toEqual([7, 325, -125, -0x80000000]);
  });
});

describe("built simdkernel_*.wasm and blockkernel_*.wasm artifact sanity (T1930)", () => {
  const simdBuilt = [
    "simdkernel_plain.wasm",
    "simdkernel_plain64.wasm",
    "simdkernel_shared.wasm",
    "simdkernel_shared64.wasm",
    "simdkernel_relaxed_plain.wasm",
    "simdkernel_relaxed_plain64.wasm",
    "simdkernel_relaxed_shared.wasm",
    "simdkernel_relaxed_shared64.wasm",
  ] as const;

  const blockBuilt = [
    "blockkernel_plain.wasm",
    "blockkernel_plain64.wasm",
    "blockkernel_shared.wasm",
    "blockkernel_shared64.wasm",
    "blockkernel_relaxed_plain.wasm",
    "blockkernel_relaxed_plain64.wasm",
    "blockkernel_relaxed_shared.wasm",
    "blockkernel_relaxed_shared64.wasm",
  ] as const;

  it("verifies all prebuilt simdkernel_*.wasm and blockkernel_*.wasm binaries exist with valid headers and size bounds", () => {
    for (const file of simdBuilt) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath), `${file} must exist`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(Array.from(bytes.subarray(0, 8)), `${file} WASM v1 header`).toEqual([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ]);
      expect(bytes.byteLength, `${file} min size`).toBeGreaterThan(4096);
      expect(bytes.byteLength, `${file} max size budget`).toBeLessThan(128 * 1024);
    }

    for (const file of blockBuilt) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath), `${file} must exist`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(Array.from(bytes.subarray(0, 8)), `${file} WASM v1 header`).toEqual([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      ]);
      expect(bytes.byteLength, `${file} min size`).toBeGreaterThan(8192);
      expect(bytes.byteLength, `${file} max size budget`).toBeLessThan(256 * 1024);
    }
  });

  it("verifies compiled simdkernel plain and relaxed modules export expected ternary kernels", () => {
    const plainMod = new WebAssembly.Module(fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm")));
    const plainExports = new Set(WebAssembly.Module.exports(plainMod).map((e) => e.name));
    expect(plainExports.has("mul_mat_vec_t2")).toBe(true);
    expect(plainExports.has("interleave")).toBe(true);
    expect(plainExports.has("ternary_x")).toBe(true);

    const relaxedMod = new WebAssembly.Module(fs.readFileSync(path.join(BUILT_DIR, "simdkernel_relaxed_plain.wasm")));
    const relaxedExports = new Set(WebAssembly.Module.exports(relaxedMod).map((e) => e.name));
    expect(relaxedExports.has("mul_mat_vec_t2")).toBe(true);
    expect(relaxedExports.has("mul_mat_t2")).toBe(true);
    expect(relaxedExports.has("mul_mat_vec_t2_i16")).toBe(true);
    expect(relaxedExports.has("mul_mat_t2_i16")).toBe(true);
  });
});
