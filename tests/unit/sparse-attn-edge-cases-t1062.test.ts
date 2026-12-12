import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function runSparseIndexerSim(
  qIndex: Float32Array,
  kBlocks: Float32Array,
  numBlocks: number,
  indexHeads: number,
  indexDim: number,
): Float32Array {
  const wgSize = 64;
  const dispatchX = Math.ceil(Math.max(numBlocks, 1) / wgSize);
  const scores = new Float32Array(numBlocks);
  scores.fill(Number.NaN);

  for (let wg = 0; wg < dispatchX; wg += 1) {
    for (let lane = 0; lane < wgSize; lane += 1) {
      const b = wg * wgSize + lane;
      if (b >= numBlocks || b >= scores.length) continue;
      if (indexDim === 0 || indexHeads === 0) {
        scores[b] = 0;
        continue;
      }
      const kBase = b * indexDim;
      if (kBase + indexDim > kBlocks.length || indexHeads * indexDim > qIndex.length) {
        scores[b] = 0;
        continue;
      }
      const scale = Math.fround(1 / Math.sqrt(indexDim));
      let total = 0;
      for (let h = 0; h < indexHeads; h += 1) {
        const qBase = h * indexDim;
        let dot = 0;
        for (let d = 0; d < indexDim; d += 1) {
          dot = Math.fround(dot + Math.fround(qIndex[qBase + d]! * kBlocks[kBase + d]!));
        }
        total = Math.fround(total + Math.fround(dot * scale));
      }
      scores[b] = Math.fround(total / indexHeads);
    }
  }
  return scores;
}

function buildSparseBlockMask(scores: Float32Array, topBlocks: number): Uint8Array {
  const n = scores.length;
  const k = Math.max(0, Math.min(topBlocks, n));
  const mask = new Uint8Array(n);
  if (k === 0) return mask;
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => {
    const diff = scores[b]! - scores[a]!;
    return diff !== 0 ? diff : a - b;
  });
  for (let i = 0; i < k; i += 1) {
    mask[indices[i]!] = 1;
  }
  return mask;
}

describe("T1062 sparse_attn.wgsl workgroup boundary & sparse mask edge cases", () => {
  it("guards non-multiple workgroups, zero dims, and storage buffer lengths in WGSL", () => {
    const wgsl = WGSL_MODULES.sparse_attn;
    expect(wgsl).toContain("b >= sp_ip.num_blocks || b >= arrayLength(&sp_block_scores)");
    expect(wgsl).toContain("sp_ip.index_dim == 0u || sp_ip.index_heads == 0u");
    expect(wgsl).toContain("arrayLength(&sp_k_blocks)");
    expect(wgsl).toContain("arrayLength(&sp_q_index)");
  });

  it("handles non-multiple block counts, odd head counts, and odd index_dim cleanly", () => {
    for (const numBlocks of [1, 7, 63, 65, 130]) {
      for (const indexHeads of [1, 3, 5]) {
        for (const indexDim of [3, 17]) {
          const q = Float32Array.from({ length: indexHeads * indexDim }, (_, i) => ((i % 7) - 3) * 0.25);
          const k = Float32Array.from({ length: numBlocks * indexDim }, (_, i) => ((i % 11) - 5) * 0.2);
          const scores = runSparseIndexerSim(q, k, numBlocks, indexHeads, indexDim);
          expect(scores.length).toBe(numBlocks);
          for (let b = 0; b < numBlocks; b += 1) {
            expect(Number.isFinite(scores[b])).toBe(true);
          }
          const mask = buildSparseBlockMask(scores, Math.min(4, numBlocks));
          const selected = mask.reduce((acc, v) => acc + v, 0);
          expect(selected).toBe(Math.min(4, numBlocks));
        }
      }
    }
  });

  it("returns finite zeros on degenerate zero dims and clamps top_blocks > num_blocks", () => {
    const zeroDim = runSparseIndexerSim(new Float32Array(0), new Float32Array(0), 5, 3, 0);
    expect(Array.from(zeroDim)).toEqual([0, 0, 0, 0, 0]);

    const tied = new Float32Array([1.0, 1.0, 1.0, 0.5]);
    const mask = buildSparseBlockMask(tied, 2);
    expect(Array.from(mask)).toEqual([1, 1, 0, 0]);

    const overTop = buildSparseBlockMask(tied, 99);
    expect(Array.from(overTop)).toEqual([1, 1, 1, 1]);
  });
});
