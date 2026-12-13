import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const TOKEN_RELAXED_PATH = path.join(REPO_ROOT, "kernels/blocks/token_relaxed.ts");
const TOKEN_PATH = path.join(REPO_ROOT, "kernels/blocks/token.ts");
const TYPES_PATH = path.join(REPO_ROOT, "kernels/blocks/types.ts");
const BUILT_DIR = path.join(REPO_ROOT, "src/runtime/built");

const RELAXED_WASM_FILES = [
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

describe("kernels/blocks/token_relaxed.ts source & WASM64/Relaxed SIMD invariants", () => {
  const relaxedSrc = fs.readFileSync(TOKEN_RELAXED_PATH, "utf8");
  const tokenSrc = fs.readFileSync(TOKEN_PATH, "utf8");
  const typesSrc = fs.readFileSync(TYPES_PATH, "utf8");

  it("delegates single-source-of-truth mul_mat_vec_sb to rowsOf<Relaxed> with usize pointers", () => {
    expect(relaxedSrc).toContain('import { rowsOf, Relaxed } from "./token";');
    expect(relaxedSrc).toContain(
      "export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void",
    );
    expect(relaxedSrc).toContain("rowsOf<Relaxed>(xout, xq, xs, w, tab, n, r0, r1, type);");

    // Signature must match the non-relaxed counterpart in token.ts identically.
    expect(tokenSrc).toContain(
      "export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void",
    );
  });

  it("widens i32 indices to usize before pointer arithmetic for WASM64 safety", () => {
    expect(tokenSrc).toContain("const row = w + <usize>i * <usize>blocks * size;");
    expect(tokenSrc).toContain("const p = row + <usize>b * size");
    expect(tokenSrc).toContain("x = xq + (<usize>b << 8)");
    expect(tokenSrc).toContain("s = xs + (<usize>b << 5)");
    expect(tokenSrc).toContain("s16 = sums16 + (<usize>b << 5)");
    expect(tokenSrc).toContain("s8 = sums8 + (<usize>b << 6)");
    expect(tokenSrc).toContain("store<f32>(xout + (<usize>i << 2), hsum(facc));");
    expect(tokenSrc).toContain("const sums16 = xs + (<usize>(n >> 5) << 2), sums8 = sums16 + (<usize>(n >> 4) << 1);");
  });

  it("uses Relaxed SIMD intrinsics in types.ts and dispatches all 13 K/IQ block kinds with loop guards", () => {
    expect(typesSrc).toContain("if (idof<R>() == idof<Relaxed>()) return i32x4.relaxed_dot_i8x16_i7x16_add_s(a, magnitudes, acc);");
    expect(typesSrc).toContain("if (idof<R>() == idof<Relaxed>()) return i8x16.relaxed_swizzle(table, i);");

    const expectedKinds = [
      "IQ2_XXS",
      "IQ3_S",
      "IQ2_XS",
      "IQ2_S",
      "IQ3_XXS",
      "IQ1_M",
      "IQ1_S",
      "Q2_K",
      "IQ4_XS",
      "Q3_K",
      "Q4_K",
      "Q5_K",
      "Q6_K",
    ];
    for (const kind of expectedKinds) {
      expect(tokenSrc).toContain(`kind == ${kind}`);
    }

    // Loop bounds guard empty row ranges (r0 >= r1) and sub-superblock lengths (n < 256 -> blocks === 0).
    expect(tokenSrc).toContain("const blocks = n >> 8");
    expect(tokenSrc).toContain("for (let i = r0; i < r1; i++)");
    expect(tokenSrc).toContain("for (let b = 0; b < blocks; b++)");
  });
});

describe("prebuilt blockkernel_relaxed_*.wasm artifacts", () => {
  it("exist under src/runtime/built/, carry valid WASM v1 headers, stay within size budget, and export mul_mat_vec_sb", () => {
    const wasmMagic = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    for (const filename of RELAXED_WASM_FILES) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);

      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${filename} unexpectedly small`).toBeGreaterThan(16 * 1024);
      expect(bytes.byteLength, `${filename} exceeds 256 KiB code-size budget`).toBeLessThan(256 * 1024);
      expect([...bytes.subarray(0, 8)]).toEqual(wasmMagic);

      // Verify WebAssembly module compiles and exports mul_mat_vec_sb as a function.
      const mod = new WebAssembly.Module(bytes);
      const exports = WebAssembly.Module.exports(mod);
      const mulExport = exports.find((entry) => entry.name === "mul_mat_vec_sb");
      expect(mulExport, `${filename} must export mul_mat_vec_sb`).toEqual({
        name: "mul_mat_vec_sb",
        kind: "function",
      });
    }
  });
});
