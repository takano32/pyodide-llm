// tests/unit/kernels-blocks.test.ts (T1908): Contract & audit tests for kernels/blocks.ts and built blockkernel_*.wasm
import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const BLOCKS_ENTRY = readFileSync(resolve(ROOT, "kernels/blocks.ts"), "utf8");
const TYPES_SRC = readFileSync(resolve(ROOT, "kernels/blocks/types.ts"), "utf8");
const TOKEN_SRC = readFileSync(resolve(ROOT, "kernels/blocks/token.ts"), "utf8");
const ROW_SRC = readFileSync(resolve(ROOT, "kernels/blocks/row.ts"), "utf8");
const MXFP4_SRC = readFileSync(resolve(ROOT, "kernels/blocks/mxfp4.ts"), "utf8");

const BUILT_DIR = resolve(ROOT, "src/runtime/built");
const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;

const PLAIN_WASM_FILES = [
  "blockkernel_plain.wasm",
  "blockkernel_plain64.wasm",
  "blockkernel_shared.wasm",
  "blockkernel_shared64.wasm",
] as const;

const RELAXED_WASM_FILES = [
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

describe("kernels/blocks.ts entry-point exports", () => {
  it("re-exports the 5 canonical block-kernel entry points from blocks/{types,token,row,mxfp4}", () => {
    expect(BLOCKS_ENTRY).toContain('export { sb_tables } from "./blocks/types";');
    expect(BLOCKS_ENTRY).toContain('export { sums_x, mul_mat_vec_sb } from "./blocks/token";');
    expect(BLOCKS_ENTRY).toContain('export { sb_row } from "./blocks/row";');
    expect(BLOCKS_ENTRY).toContain('export { mul_mat_vec_mxfp4, mul_mat_vec_mxfp4_interleaved, mxfp4_row } from "./blocks/mxfp4";');
  });
});

describe("kernels/blocks/* WASM64 usize pointer-width and bounds invariants", () => {
  it("uses usize for all pointer parameters across every exported block-kernel entry point", () => {
    expect(TYPES_SRC).toContain("export function sb_tables(area: usize, codebooks: usize): i32");
    expect(TOKEN_SRC).toContain(
      "export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void",
    );
    expect(TOKEN_SRC).toContain("export function sums_x(xs: usize, xq: usize, n: i32): void");
    expect(ROW_SRC).toContain("export function sb_row(out: usize, w: usize, tab: usize, n: i32, type: i32): void");
    expect(MXFP4_SRC).toMatch(
      /export function mul_mat_vec_mxfp4\(\s*out: usize,\s*x: usize,\s*w: usize,\s*scales: usize,\s*n: i32,\s*row0: i32,\s*row1: i32,?\s*\): void/,
    );
  });

  it("widens indices to usize before shifting or multiplying for memory64 safety", () => {
    // blocks/token.ts sums_x
    expect(TOKEN_SRC).toContain("const sums16 = xs + (<usize>(n >> 5) << 2), sums8 = sums16 + (<usize>(n >> 4) << 1);");
    expect(TOKEN_SRC).toContain("const p = xq + (<usize>g << 5);");
    // blocks/row.ts rowOf
    expect(ROW_SRC).toContain("const p = row + <usize>b * size;");
    expect(ROW_SRC).toContain("const to = out + (((<usize>b << 8) + (<usize>h << 4)) << 2)");
    // blocks/mxfp4.ts mul_mat_vec_mxfp4
    expect(MXFP4_SRC).toContain("const blocksPerRow: usize = <usize>(n >> 5);");
    expect(MXFP4_SRC).toContain("let wAt: usize = w + (<usize>row) * wRowBytes;");
    expect(MXFP4_SRC).toContain("let sAt: usize = scales + (<usize>row) * blocksPerRow;");
    expect(MXFP4_SRC).toContain("store<f32>(out + (<usize>row << 2), <f32>acc);");
  });

  it("enforces block alignment, 13-type dispatch, E8M0 NaN/zero guard, and f64 accumulation", () => {
    // 256-weight superblocks in sb_row and 32-weight groups in sums_x
    expect(ROW_SRC).toContain("for (let b = 0; b < n >> 8; b++)");
    expect(TOKEN_SRC).toContain("for (let g = 0; g < n >> 5; g++)");
    // All 13 GGUF superblock types dispatched in both token.ts and row.ts
    const superblockTypes = [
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
    ] as const;
    for (const t of superblockTypes) {
      expect(TOKEN_SRC).toContain(`kind == ${t}`);
      expect(ROW_SRC).toContain(`type == ${t}`);
    }
    // MXFP4 E8M0 NaN/zero guard, subnormal e==0 handling, and f64 dot accumulator
    expect(MXFP4_SRC).toContain("if (e == 255) return 0.0;");
    expect(MXFP4_SRC).toContain("if (e == 0) return reinterpret<f32>(0x00400000) * 0.5;");
    expect(MXFP4_SRC).toContain("let acc: f64 = 0.0;");
  });
});

describe("src/runtime/built/blockkernel_*.wasm artifact existence, magic header, size, and exports", () => {
  it("verifies all 8 plain/relaxed x wasm32/wasm64 x plain/shared artifacts exist with valid headers and bounded sizes", () => {
    for (const file of PLAIN_WASM_FILES) {
      const fullPath = resolve(BUILT_DIR, file);
      const stat = statSync(fullPath);
      expect(stat.size).toBeGreaterThan(20_000);
      expect(stat.size).toBeLessThan(80_000);
      const bytes = readFileSync(fullPath);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([...WASM_MAGIC]);
    }

    for (const file of RELAXED_WASM_FILES) {
      const fullPath = resolve(BUILT_DIR, file);
      const stat = statSync(fullPath);
      expect(stat.size).toBeGreaterThan(50_000);
      expect(stat.size).toBeLessThan(180_000);
      const bytes = readFileSync(fullPath);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([...WASM_MAGIC]);
    }
  });

  it("compiles blockkernel_plain.wasm and exports all 5 kernels/blocks.ts functions", () => {
    const bytes = readFileSync(resolve(BUILT_DIR, "blockkernel_plain.wasm"));
    const mod = new WebAssembly.Module(bytes);
    const fnExports = WebAssembly.Module.exports(mod)
      .filter((e) => e.kind === "function")
      .map((e) => e.name);

    expect(fnExports).toContain("sb_tables");
    expect(fnExports).toContain("sums_x");
    expect(fnExports).toContain("mul_mat_vec_sb");
    expect(fnExports).toContain("sb_row");
    expect(fnExports).toContain("mul_mat_vec_mxfp4");
  });
});
