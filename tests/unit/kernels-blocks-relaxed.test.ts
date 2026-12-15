import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function readSource(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

function extractReExports(src: string): string[] {
  const names: string[] = [];
  for (const match of src.matchAll(/^export\s*\{([^}]+)\}\s*from\s*["'][^"']+["'];?/gm)) {
    const inner = match[1] ?? "";
    for (const part of inner.split(",")) {
      const cleaned = part.trim();
      if (cleaned.length > 0) names.push(cleaned);
    }
  }
  return names;
}

const BLOCKS_RELAXED_SRC = readSource("kernels/blocks_relaxed.ts");
const BLOCKS_BASE_SRC = readSource("kernels/blocks.ts");
const TOKEN_RELAXED_SRC = readSource("kernels/blocks/token_relaxed.ts");
const TILE_SRC = readSource("kernels/blocks/tile.ts");
const DOTS_SRC = readSource("kernels/relaxed/dots.ts");
const MXFP4_RELAXED_SRC = readSource("kernels/blocks/mxfp4_relaxed.ts");

const EXPECTED_RELAXED_EXPORTS = [
  "mul_mat_vec_sb",
  "mul_mat_sb",
  "mul_mat_sb_wide",
  "signed_dots",
  "mul_mat_vec_mxfp4",
  "mul_mat_vec_mxfp4_interleaved",
] as const;

const BUILT_WASM_VARIANTS = [
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

describe("AssemblyScript kernel audit: kernels/blocks_relaxed.ts (T1909)", () => {
  it("exports the exact 5 relaxed kernel entry points and preserves parity with kernels/blocks.ts", () => {
    const relaxedExports = extractReExports(BLOCKS_RELAXED_SRC);
    const baseExports = extractReExports(BLOCKS_BASE_SRC);

    expect(relaxedExports).toEqual([...EXPECTED_RELAXED_EXPORTS]);
    // Drop-in relaxed replacements must be present in both baseline blocks.ts and blocks_relaxed.ts.
    expect(baseExports).toContain("mul_mat_vec_sb");
    expect(baseExports).toContain("mul_mat_vec_mxfp4");
    expect(relaxedExports).toContain("mul_mat_vec_sb");
    expect(relaxedExports).toContain("mul_mat_vec_mxfp4");

    // Baseline-only helpers stay in blocks.ts, while relaxed tile/probe entry points stay in blocks_relaxed.ts.
    expect(baseExports).toContain("sb_tables");
    expect(baseExports).toContain("sums_x");
    expect(baseExports).toContain("sb_row");
    expect(relaxedExports).not.toContain("sb_tables");
    expect(relaxedExports).not.toContain("sums_x");
    expect(relaxedExports).not.toContain("sb_row");
  });

  it("uses WASM64-safe usize pointer types across all 5 exported function signatures", () => {
    expect(TOKEN_RELAXED_SRC).toContain(
      "export function mul_mat_vec_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, type: i32): void",
    );
    expect(TILE_SRC).toContain(
      "export function mul_mat_sb(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, count: i32, os: i32, frame: i32, type: i32): void",
    );
    expect(TILE_SRC).toContain(
      "export function mul_mat_sb_wide(xout: usize, xq: usize, xs: usize, w: usize, tab: usize, n: i32, r0: i32, r1: i32, count: i32, os: i32, frame: i32, type: i32, scratch: usize): void",
    );
    expect(DOTS_SRC).toContain("export function signed_dots(out: usize, a: usize, b: usize): void");
    expect(MXFP4_RELAXED_SRC).toMatch(
      /export function mul_mat_vec_mxfp4\(\s*out: usize,\s*x: usize,\s*w: usize,\s*scales: usize,\s*n: i32,\s*row0: i32,\s*row1: i32,?\s*\): void/,
    );
  });

  it("widens row, block, and token stride offsets to usize for WASM64 pointer arithmetic", () => {
    // tile.ts: row/token/block byte offsets cast indices to <usize> before multiplying/shifting.
    expect(TILE_SRC).toContain("const row = w + <usize>i * <usize>blocks * size;");
    expect(TILE_SRC).toContain("const xt = xq + <usize>t * f, st = xs + <usize>t * f;");
    expect(TILE_SRC).toContain("put4(xout + <usize>t * <usize>os + (<usize>i << 2), <usize>os, a0, a1, a2, a3);");
    expect(TILE_SRC).toContain("const rowBytes = <usize>(n >> 8) * bytesOf(type);");
    expect(TILE_SRC).toContain("const row = w + <usize>i * rowBytes, out = xout + (<usize>i << 2);");

    // mxfp4_relaxed.ts: block/row byte offsets and output store offset use <usize>.
    expect(MXFP4_RELAXED_SRC).toContain("const blocksPerRow: usize = <usize>(n >> 5);");
    expect(MXFP4_RELAXED_SRC).toContain("let wAt: usize = w + (<usize>row) * wRowBytes;");
    expect(MXFP4_RELAXED_SRC).toContain("let sAt: usize = scales + (<usize>row) * blocksPerRow;");
    expect(MXFP4_RELAXED_SRC).toContain("store<f32>(out + (<usize>row << 2), <f32>acc);");
  });

  it("enforces alignment, bounds-guard, and relaxed-SIMD determinism invariants", () => {
    // tile.ts: 4-token tiling aligns count4 = count & ~3 and handles remainder tokens safely.
    expect(TILE_SRC).toContain("const count4 = count & ~3;");
    expect(TILE_SRC).toContain("for (let t = count & ~3; t < count; t++) mul_mat_vec_sb(");
    expect(TILE_SRC).toContain("if (type == Q2_K || type == Q4_K || type == Q5_K || count4 == 0)");

    // dots.ts: relaxed dot product capability probe uses i32x4.relaxed_dot_i8x16_i7x16_add_s.
    expect(DOTS_SRC).toContain("i32x4.relaxed_dot_i8x16_i7x16_add_s(");

    // mxfp4_relaxed.ts: nibble indices masked to [0, 15] before relaxed_swizzle, E8M0 edge exponents handled, dual FMA.
    expect(MXFP4_RELAXED_SRC).toContain("const maskLo = i8x16.splat(0x0f);");
    expect(MXFP4_RELAXED_SRC).toContain("const loNib = v128.and(raw, maskLo);");
    expect(MXFP4_RELAXED_SRC).toContain("const hiNib = v128.and(i8x16.shr_u(raw, 4), maskLo);");
    expect(MXFP4_RELAXED_SRC).toContain("i8x16.relaxed_swizzle(lut2, loNib)");
    expect(MXFP4_RELAXED_SRC).toContain("i8x16.relaxed_swizzle(lut2, hiNib)");
    expect(MXFP4_RELAXED_SRC).toContain("f32x4.relaxed_madd(");
    expect(MXFP4_RELAXED_SRC).toContain("if (e == 255) return 0.0;");
    expect(MXFP4_RELAXED_SRC).toContain("if (e == 0) return reinterpret<f32>(0x00400000) * 0.5;");
    expect(MXFP4_RELAXED_SRC).toContain("for (let row = row0; row < row1; row++)");
    expect(MXFP4_RELAXED_SRC).toContain("for (let b: usize = 0; b < blocksPerRow; b++)");
  });

  it("verifies all 4 built blockkernel_relaxed_*.wasm binaries exist, have valid headers, size bounds, and exports", () => {
    const sizes: Record<string, number> = {};
    for (const filename of BUILT_WASM_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `${filename} must exist in src/runtime/built/`).toBe(true);

      const bytes = fs.readFileSync(fullPath);
      sizes[filename] = bytes.byteLength;

      // Code-size sanity: non-trivial compiled superblock relaxed module, well under 256 KiB budget.
      expect(bytes.byteLength).toBeGreaterThan(16 * 1024);
      expect(bytes.byteLength).toBeLessThan(256 * 1024);

      // Valid WebAssembly binary magic (\0asm) and version 1.
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

      // Verify compiled module exports all 5 expected functions.
      const mod = new WebAssembly.Module(bytes);
      const exportNames = WebAssembly.Module.exports(mod)
        .filter((entry) => entry.kind === "function")
        .map((entry) => entry.name);
      for (const expected of EXPECTED_RELAXED_EXPORTS) {
        expect(exportNames, `${filename} missing export ${expected}`).toContain(expected);
      }
    }

    // Memory64 builds should be slightly larger than their 32-bit counterparts due to 64-bit pointer ops.
    expect(sizes["blockkernel_relaxed_plain64.wasm"]).toBeGreaterThanOrEqual(
      sizes["blockkernel_relaxed_plain.wasm"],
    );
    expect(sizes["blockkernel_relaxed_shared64.wasm"]).toBeGreaterThanOrEqual(
      sizes["blockkernel_relaxed_shared.wasm"],
    );
  });
});
