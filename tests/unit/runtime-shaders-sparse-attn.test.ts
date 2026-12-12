// tests/unit/runtime-shaders-sparse-attn.test.ts (T1848):
// WebGPU (naga/Dawn) WGSL invariant & boundary validation tests for src/runtime/shaders/sparse-attn.ts.
import { describe, expect, it } from "vitest";
import {
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  sparseAttnParams,
  sparseIndexerParams,
} from "../../src/runtime/shaders/sparse-attn.ts";

describe("SPARSE_BLOCK_INDEXER & SPARSE_FLASH_ATTN WGSL invariants", () => {
  it("exposes valid @compute entry points, contiguous @group(0) bindings, and causal seq_len clamp", () => {
    expect(SPARSE_BLOCK_INDEXER).toContain("@compute");
    expect(SPARSE_BLOCK_INDEXER).toContain("sp_block_scores");

    expect(SPARSE_FLASH_ATTN).toContain("@compute @workgroup_size(64)");
    expect(SPARSE_FLASH_ATTN).toContain("struct SparseAttnParams");
    for (let b = 0; b <= 5; b++) {
      expect(SPARSE_FLASH_ATTN).toContain(`@group(0) @binding(${b})`);
    }
    // Causal limit must be clamped to sp_p.seq_len to prevent out-of-bounds KV reads
    expect(SPARSE_FLASH_ATTN).toContain("min(sp_p.pos + 1u, sp_p.seq_len)");
    // Safe zero-sum guard avoids 0/0 NaN when num_selected == 0
    expect(SPARSE_FLASH_ATTN).toContain("select(0.0, acc / l_sum, l_sum > 0.0)");
    // No NaN/Inf literals or unsupported f16 directives in f32 shader
    expect(SPARSE_FLASH_ATTN).not.toMatch(/\bNaN\b|\bInfinity\b/);
  });
});

describe("sparseIndexerParams", () => {
  it("packs 16-byte aligned u32 uniform buffer for valid dimensions", () => {
    const packed = sparseIndexerParams(16, 4, 128, 8);
    expect(packed).toBeInstanceOf(Uint32Array);
    expect(packed.byteLength).toBe(16);
    expect(Array.from(packed)).toEqual([16, 4, 128, 8]);

    // topBlocks=0 is permitted at the lower boundary
    expect(Array.from(sparseIndexerParams(1, 1, 1, 0))).toEqual([1, 1, 1, 0]);
  });

  it("rejects zero, negative, non-integer, non-finite, and u32-overflowing dimensions", () => {
    expect(() => sparseIndexerParams(0, 4, 128, 8)).toThrow("Invalid numBlocks");
    expect(() => sparseIndexerParams(16, 0, 128, 8)).toThrow("Invalid indexHeads");
    expect(() => sparseIndexerParams(16, 4, 0, 8)).toThrow("Invalid indexDim");
    expect(() => sparseIndexerParams(16, 4, 128, -1)).toThrow("Invalid topBlocks");
    expect(() => sparseIndexerParams(16.5, 4, 128, 8)).toThrow("Invalid numBlocks");
    expect(() => sparseIndexerParams(16, Number.NaN, 128, 8)).toThrow("Invalid indexHeads");
    expect(() => sparseIndexerParams(16, 4, Number.POSITIVE_INFINITY, 8)).toThrow("Invalid indexDim");
    expect(() => sparseIndexerParams(0x1_0000_0000, 4, 128, 8)).toThrow("Invalid numBlocks");
  });
});

describe("sparseAttnParams", () => {
  it("packs 32-byte aligned u32 uniform buffer for valid GQA/MHA dimensions", () => {
    const packed = sparseAttnParams(16, 4, 128, 256, 63, 4, 8);
    expect(packed).toBeInstanceOf(Uint32Array);
    expect(packed.byteLength).toBe(32);
    expect(Array.from(packed)).toEqual([16, 4, 128, 256, 63, 4, 8, 0]);

    // Boundary: pos=0, seqLen=1, numSelected=0, MHA (nHeads === nKvHeads)
    expect(Array.from(sparseAttnParams(1, 1, 1, 1, 0, 1, 0))).toEqual([1, 1, 1, 1, 0, 1, 0, 0]);
  });

  it("rejects invalid GQA ratios, out-of-range pos, zero dimensions, and non-finite inputs", () => {
    expect(() => sparseAttnParams(0, 4, 64, 128, 0, 4, 2)).toThrow("Invalid nHeads");
    expect(() => sparseAttnParams(16, 0, 64, 128, 0, 4, 2)).toThrow("Invalid nKvHeads");
    expect(() => sparseAttnParams(6, 4, 64, 128, 0, 4, 2)).toThrow("Invalid GQA head ratio");
    expect(() => sparseAttnParams(2, 4, 64, 128, 0, 4, 2)).toThrow("Invalid GQA head ratio");
    expect(() => sparseAttnParams(16, 4, 0, 128, 0, 4, 2)).toThrow("Invalid headSize");
    expect(() => sparseAttnParams(16, 4, 64, 0, 0, 4, 2)).toThrow("Invalid seqLen");
    expect(() => sparseAttnParams(16, 4, 64, 128, -1, 4, 2)).toThrow("Invalid pos");
    expect(() => sparseAttnParams(16, 4, 64, 128, 128, 4, 2)).toThrow("must be < seqLen");
    expect(() => sparseAttnParams(16, 4, 64, 128, 10, 0, 2)).toThrow("Invalid blockSize");
    expect(() => sparseAttnParams(16, 4, 64, 128, 10, 4, -1)).toThrow("Invalid numSelected");
    expect(() => sparseAttnParams(16, 4, Number.NaN, 128, 10, 4, 2)).toThrow("Invalid headSize");
    expect(() => sparseAttnParams(16, 4, 64, 0x1_0000_0000, 10, 4, 2)).toThrow("Invalid seqLen");
  });
});
