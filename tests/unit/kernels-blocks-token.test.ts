import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { BLOCK_PACKINGS } from "../../src/runtime/shaders/common.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const TOKEN_SRC_PATH = resolve(REPO_ROOT, "kernels/blocks/token.ts");
const TOKEN_RELAXED_PATH = resolve(REPO_ROOT, "kernels/blocks/token_relaxed.ts");
const BUILT_DIR = resolve(REPO_ROOT, "src/runtime/built");

const TOKEN_SRC = readFileSync(TOKEN_SRC_PATH, "utf8");
const TOKEN_RELAXED_SRC = readFileSync(TOKEN_RELAXED_PATH, "utf8");

const BUILT_PLAIN_VARIANTS = [
  "blockkernel_plain.wasm",
  "blockkernel_plain64.wasm",
  "blockkernel_shared.wasm",
  "blockkernel_shared64.wasm",
] as const;

const BUILT_RELAXED_VARIANTS = [
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

const ALL_BUILT_VARIANTS = [...BUILT_PLAIN_VARIANTS, ...BUILT_RELAXED_VARIANTS] as const;

describe("kernels/blocks/token.ts audit & contract tests (T1905)", () => {
  describe("WASM64 usize pointer-width invariants", () => {
    it("types all pointer parameters in exported entry points as usize", () => {
      expect(TOKEN_SRC).toMatch(
        /export function mul_mat_vec_sb\(\s*xout: usize,\s*xq: usize,\s*xs: usize,\s*w: usize,\s*tab: usize,\s*n: i32,\s*r0: i32,\s*r1: i32,\s*type: i32,?\s*\): void/,
      );
      expect(TOKEN_SRC).toMatch(/export function sums_x\(\s*xs: usize,\s*xq: usize,\s*n: i32,?\s*\): void/);
      expect(TOKEN_RELAXED_SRC).toMatch(
        /export function mul_mat_vec_sb\(\s*xout: usize,\s*xq: usize,\s*xs: usize,\s*w: usize,\s*tab: usize,\s*n: i32,\s*r0: i32,\s*r1: i32,\s*type: i32,?\s*\): void/,
      );
    });

    it("widens row and block indices to usize before multiplication and bit shifts", () => {
      // Row stride must widen i and blocks to usize before multiplying by block byte size
      expect(TOKEN_SRC).toContain("const row = w + <usize>i * <usize>blocks * size;");
      // Per-block pointer strides: weights (size), xq (256B), xs (32B), sums16 (32B), sums8 (64B)
      expect(TOKEN_SRC).toContain(
        "const p = row + <usize>b * size, x = xq + (<usize>b << 8), s = xs + (<usize>b << 5), s16 = sums16 + (<usize>b << 5), s8 = sums8 + (<usize>b << 6);",
      );
      // Output f32 write widens row index to usize before << 2
      expect(TOKEN_SRC).toContain("store<f32>(xout + (<usize>i << 2), hsum(facc));");
    });

    it("widens activation-sum offsets identically in rowsOfKind and sums_x", () => {
      const layoutExpr = "const sums16 = xs + (<usize>(n >> 5) << 2), sums8 = sums16 + (<usize>(n >> 4) << 1);";
      const occurrences = TOKEN_SRC.split(layoutExpr).length - 1;
      expect(occurrences).toBe(2);

      // sums_x widens group index g to usize before shifting for xq (32B), sums8 (8B), sums16 (4B)
      expect(TOKEN_SRC).toContain("const p = xq + (<usize>g << 5);");
      expect(TOKEN_SRC).toContain("store<i64>(sums8 + (<usize>g << 3),");
      expect(TOKEN_SRC).toContain("store<i32>(sums16 + (<usize>g << 2),");
    });

    it("widens sub-block index h to usize in scales4, dot16, sums4, sevensM, and minimums4", () => {
      expect(TOKEN_SRC).toContain("const at = <usize>h");
      expect(TOKEN_SRC).toContain("v128.load(x + (<usize>h << 4))");
      expect(TOKEN_SRC).toContain("v128.load(sums16 + (<usize>h << 1))");
      expect(TOKEN_SRC).toContain("v128.load(sums8 + (<usize>h << 2))");
      expect(TOKEN_SRC).toContain("v128.load32_zero(p + 32 + <usize>h)");
      expect(TOKEN_SRC).toContain("v128.load64_zero(p + 34 + <usize>h)");
      expect(TOKEN_SRC).toContain("v128.load64_zero(p + <usize>h)");
    });
  });

  describe("alignment, bounds-guard, and SIMD dispatch invariants", () => {
    it("dispatches all 13 BLOCK_PACKINGS superblock kinds in rowsOf<R> with no-op fallback", () => {
      for (const packing of BLOCK_PACKINGS) {
        const pattern = new RegExp(`if\\s*\\(kind == ${packing}\\)\\s*rowsOfKind<`);
        expect(TOKEN_SRC).toMatch(pattern);
      }
      // Single-source-of-truth split: Plain in token.ts, Relaxed in token_relaxed.ts
      expect(TOKEN_SRC).toContain("rowsOf<Plain>(xout, xq, xs, w, tab, n, r0, r1, type);");
      expect(TOKEN_RELAXED_SRC).toContain("rowsOf<Relaxed>(xout, xq, xs, w, tab, n, r0, r1, type);");
    });

    it("enforces bounded half-open row, block, and activation-group loops", () => {
      expect(TOKEN_SRC).toContain("const blocks = n >> 8, size = sizeOf<K>();");
      expect(TOKEN_SRC).toContain("for (let i = r0; i < r1; i++)");
      expect(TOKEN_SRC).toContain("for (let b = 0; b < blocks; b++)");
      expect(TOKEN_SRC).toContain("for (let g = 0; g < n >> 5; g++)");
    });

    it("maintains 16-byte SIMD vector load pairing for scaled() and sums_x()", () => {
      expect(TOKEN_SRC).toContain("v128.load(xs)");
      expect(TOKEN_SRC).toContain("v128.load(xs, 16)");
      expect(TOKEN_SRC).toContain("v128.load(p)");
      expect(TOKEN_SRC).toContain("v128.load(p, 16)");
    });

    it("handles both minimum-bearing and non-minimum block kinds in blockOf", () => {
      expect(TOKEN_SRC).toContain("if (!hasMinimums<K>()) return part;");
      expect(TOKEN_SRC).toContain("blockScale<K>(p)");
      expect(TOKEN_SRC).toContain("blockMinimum<K>(p)");
    });

    it("has balanced braces and parentheses", () => {
      let braces = 0;
      let parens = 0;
      for (const ch of TOKEN_SRC) {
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

  describe("prebuilt blockkernel_*.wasm existence, binary header, and code-size invariants", () => {
    it("ships all 8 plain/shared × wasm32/wasm64 × standard/relaxed binaries", () => {
      for (const file of ALL_BUILT_VARIANTS) {
        const fullPath = resolve(BUILT_DIR, file);
        const stat = statSync(fullPath);
        expect(stat.isFile()).toBe(true);
        expect(stat.size).toBeGreaterThan(16 * 1024);

        const bytes = readFileSync(fullPath);
        // Standard WebAssembly binary header: \0asm v1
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

    it("keeps standard and relaxed blockkernel binaries within expected code-size bounds", () => {
      for (const file of BUILT_PLAIN_VARIANTS) {
        const size = statSync(resolve(BUILT_DIR, file)).size;
        expect(size).toBeGreaterThan(20 * 1024);
        expect(size).toBeLessThan(64 * 1024);
      }
      for (const file of BUILT_RELAXED_VARIANTS) {
        const size = statSync(resolve(BUILT_DIR, file)).size;
        expect(size).toBeGreaterThan(64 * 1024);
        expect(size).toBeLessThan(160 * 1024);
      }
    });

    it("compiles blockkernel_plain.wasm and exports mul_mat_vec_sb and sums_x", () => {
      const wasmBytes = readFileSync(resolve(BUILT_DIR, "blockkernel_plain.wasm"));
      const mod = new WebAssembly.Module(wasmBytes);
      const exportNames = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
      expect(exportNames.has("mul_mat_vec_sb")).toBe(true);
      expect(exportNames.has("sums_x")).toBe(true);
    });
  });
});
