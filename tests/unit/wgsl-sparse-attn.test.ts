// T1870: Audit & contract unit tests for src/runtime/shaders/wgsl/sparse_attn.wgsl
// covering naga/Dawn WGSL compatibility, bindings, bounds guards, and numerical stability.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { SPARSE_BLOCK_INDEXER, sparseIndexerParams } from "../../src/runtime/shaders/sparse-attn.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/sparse_attn.wgsl");
const WGSL_SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(source: string): void {
  const clean = stripComments(source);
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of clean) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch === ")" || ch === "}" || ch === "]") {
      const top = stack.pop();
      expect(top, `mismatched closing delimiter '${ch}'`).toBe(pairs[ch]);
    }
  }
  expect(stack, "unclosed delimiters remaining").toEqual([]);
}

/** CPU reference mirroring sparse_attn.wgsl main() including all bounds & zero-dim guards. */
function runSparseIndexerCpu(
  qIndex: Float32Array,
  kBlocks: Float32Array,
  scoresLen: number,
  numBlocks: number,
  indexHeads: number,
  indexDim: number,
): Float32Array {
  const scores = new Float32Array(scoresLen);
  const dispatchCount = Math.ceil(numBlocks / 64) * 64;
  for (let b = 0; b < dispatchCount; b++) {
    if (b >= numBlocks || b >= scores.length) continue;
    if (indexDim === 0 || indexHeads === 0) {
      scores[b] = 0;
      continue;
    }
    const kBase = b * indexDim;
    if (kBase + indexDim > kBlocks.length) {
      scores[b] = 0;
      continue;
    }
    if (indexHeads * indexDim > qIndex.length) {
      scores[b] = 0;
      continue;
    }
    const scale = Math.fround(1 / Math.sqrt(indexDim));
    let total = 0;
    for (let h = 0; h < indexHeads; h++) {
      const qBase = h * indexDim;
      let dotV = 0;
      for (let d = 0; d < indexDim; d++) {
        dotV = Math.fround(dotV + Math.fround(qIndex[qBase + d] * kBlocks[kBase + d]));
      }
      total = Math.fround(total + Math.fround(dotV * scale));
    }
    scores[b] = Math.fround(total / indexHeads);
  }
  return scores;
}

describe("sparse_attn.wgsl source & bundle parity (T1870)", () => {
  it("matches WGSL_MODULES.sparse_attn (SPARSE_BLOCK_INDEXER) and has balanced syntax", () => {
    expect(minifyWgsl(WGSL_SOURCE)).toBe(SPARSE_BLOCK_INDEXER.trim());
    expect(WGSL_SOURCE).toContain("// @module sparse_attn");
    assertBalancedDelimiters(WGSL_SOURCE);
  });

  it("declares a 16-byte SparseIndexerParams struct matching sparseIndexerParams()", () => {
    expect(WGSL_SOURCE).toMatch(
      /struct\s+SparseIndexerParams\s*\{\s*num_blocks:\s*u32,\s*index_heads:\s*u32,\s*index_dim:\s*u32,\s*top_blocks:\s*u32,\s*\}/,
    );
    const packed = sparseIndexerParams(65, 4, 8, 16);
    expect(packed.byteLength).toBe(16);
    expect(Array.from(packed)).toEqual([65, 4, 8, 16]);
  });
});

describe("sparse_attn.wgsl naga/Dawn bindings, entry point, and bounds guards (T1870)", () => {
  it("declares contiguous @group(0) @binding(0..3) within WebGPU baseline storage limits", () => {
    const expectedBindings = [
      "@group(0) @binding(0) var<storage, read> sp_q_index: array<f32>;",
      "@group(0) @binding(1) var<storage, read> sp_k_blocks: array<f32>;",
      "@group(0) @binding(2) var<storage, read_write> sp_block_scores: array<f32>;",
      "@group(0) @binding(3) var<uniform> sp_ip: SparseIndexerParams;",
    ];
    for (const decl of expectedBindings) {
      expect(WGSL_SOURCE).toContain(decl);
    }
    const storageMatches = WGSL_SOURCE.match(/var<storage,/g) ?? [];
    expect(storageMatches.length).toBe(3);
    expect(storageMatches.length).toBeLessThanOrEqual(8);
  });

  it("declares a portable @compute @workgroup_size(64) entry point without optional extensions", () => {
    expect(WGSL_SOURCE).toContain("@compute @workgroup_size(64)");
    expect(WGSL_SOURCE).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
    expect(WGSL_SOURCE).not.toContain("enable f16");
    expect(WGSL_SOURCE).not.toContain("enable subgroups");
    expect(WGSL_SOURCE).not.toContain("workgroupBarrier");
    expect(WGSL_SOURCE).not.toContain("storageBarrier");
  });

  it("enforces block index, output length, zero-dim, and storage length guards before compute", () => {
    const outGuardIdx = WGSL_SOURCE.indexOf("if (b >= sp_ip.num_blocks || b >= arrayLength(&sp_block_scores)) { return; }");
    const zeroGuardIdx = WGSL_SOURCE.indexOf("if (sp_ip.index_dim == 0u || sp_ip.index_heads == 0u)");
    const kGuardIdx = WGSL_SOURCE.indexOf("if (k_base + sp_ip.index_dim > arrayLength(&sp_k_blocks))");
    const qGuardIdx = WGSL_SOURCE.indexOf("if (sp_ip.index_heads * sp_ip.index_dim > arrayLength(&sp_q_index))");
    const scaleIdx = WGSL_SOURCE.indexOf("inverseSqrt(f32(sp_ip.index_dim))");
    const divIdx = WGSL_SOURCE.indexOf("total / f32(sp_ip.index_heads)");
    const dotIdx = WGSL_SOURCE.indexOf("sp_q_index[q_base + d] * sp_k_blocks[k_base + d]");

    expect(outGuardIdx).toBeGreaterThan(-1);
    expect(zeroGuardIdx).toBeGreaterThan(outGuardIdx);
    expect(kGuardIdx).toBeGreaterThan(zeroGuardIdx);
    expect(qGuardIdx).toBeGreaterThan(kGuardIdx);
    expect(scaleIdx).toBeGreaterThan(qGuardIdx);
    expect(dotIdx).toBeGreaterThan(scaleIdx);
    expect(divIdx).toBeGreaterThan(dotIdx);
  });
});

describe("sparse_attn.wgsl numerical stability and boundary simulation (T1870)", () => {
  it("computes finite scaled head-averaged block scores for non-multiple-of-64 blocks", () => {
    const numBlocks = 65;
    const indexHeads = 4;
    const indexDim = 4; // sqrt(4) = 2 -> scale = 0.5 exact
    const qIndex = new Float32Array(indexHeads * indexDim).fill(1.0);
    const kBlocks = new Float32Array(numBlocks * indexDim);
    for (let b = 0; b < numBlocks; b++) {
      kBlocks.fill(b + 1, b * indexDim, (b + 1) * indexDim);
    }

    const scores = runSparseIndexerCpu(qIndex, kBlocks, numBlocks, numBlocks, indexHeads, indexDim);
    expect(scores.length).toBe(numBlocks);
    for (let b = 0; b < numBlocks; b++) {
      // Each head dot = 4 * (b + 1), scaled by 0.5 -> 2 * (b + 1), averaged across 4 identical heads -> 2 * (b + 1)
      expect(scores[b]).toBeCloseTo(2 * (b + 1), 5);
      expect(Number.isFinite(scores[b])).toBe(true);
    }
  });

  it("outputs finite 0.0 (never NaN/Inf) when index_dim==0, index_heads==0, or buffers are undersized", () => {
    const q = new Float32Array(8).fill(1.0);
    const k = new Float32Array(8).fill(1.0);

    expect(Array.from(runSparseIndexerCpu(q, k, 4, 4, 2, 0))).toEqual([0, 0, 0, 0]);
    expect(Array.from(runSparseIndexerCpu(q, k, 4, 4, 0, 4))).toEqual([0, 0, 0, 0]);
    // Undersized kBlocks (only enough for 2 blocks of dim=4, requesting 4 blocks)
    const partialK = runSparseIndexerCpu(q, k, 4, 4, 2, 4);
    expect(partialK[0]).toBeGreaterThan(0);
    expect(partialK[1]).toBeGreaterThan(0);
    expect(partialK[2]).toBe(0);
    expect(partialK[3]).toBe(0);
    // Undersized qIndex (needs 4*4=16, only 8 provided)
    expect(Array.from(runSparseIndexerCpu(q, k, 2, 2, 4, 4))).toEqual([0, 0]);
  });
});
