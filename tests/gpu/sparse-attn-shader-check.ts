// tests/gpu/sparse-attn-shader-check.ts (T837.3.1, T837.3.2):
// Validates Qwen Sparse Attention WGSL shaders, parameter packers, and CPU indexer parity.
import assert from "node:assert/strict";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, sparseIndexerParams, sparseAttnParams } from "../../src/runtime/shaders/sparse-attn.ts";
import { aggregateKeyBlocksCpu, selectSparseBlocksCpu, sparseAttentionCpu } from "../../src/runtime/forward/sparse-attn.ts";

assert.ok(SPARSE_BLOCK_INDEXER.includes("@compute"), "SPARSE_BLOCK_INDEXER must have @compute entry point");
assert.ok(SPARSE_BLOCK_INDEXER.includes("sp_block_scores"), "SPARSE_BLOCK_INDEXER must write sp_block_scores");
assert.ok(SPARSE_FLASH_ATTN.includes("@compute"), "SPARSE_FLASH_ATTN must have @compute entry point");
assert.ok(SPARSE_FLASH_ATTN.includes("sp_selected"), "SPARSE_FLASH_ATTN must read sp_selected");

const ip = sparseIndexerParams(16, 4, 128, 8);
assert.deepEqual([...ip], [16, 4, 128, 8]);

const ap = sparseAttnParams(16, 4, 128, 256, 63, 4, 8);
assert.deepEqual([...ap], [16, 4, 128, 256, 63, 4, 8, 0]);

// Verify small end-to-end indexer + sparse attention invariants
const kIndex = new Float32Array(20 * 4).fill(0.25);
const kBlocks = aggregateKeyBlocksCpu(kIndex, 19, 4, 4);
assert.equal(kBlocks.length, 5 * 4);
const qIndex = new Float32Array(2 * 4).fill(0.5);
const sel = selectSparseBlocksCpu(qIndex, kBlocks, 5, 2, 4, 3);
assert.equal(sel.length, 3);
assert.equal(sel[sel.length - 1], 4, "latest block must always be selected");

const out = sparseAttentionCpu({
  q: new Float32Array(2 * 4).fill(0.1),
  keys: new Float32Array(2 * 20 * 4).fill(0.2),
  values: new Float32Array(2 * 20 * 4).fill(0.3),
  selectedBlocks: sel,
  pos: 19,
  seqLen: 20,
  nHeads: 2,
  nKvHeads: 2,
  headSize: 4,
  blockSize: 4,
});
assert.equal(out.length, 8);
for (const v of out) assert.ok(Math.abs(v - 0.3) < 1e-5, `expected ~0.3, got ${v}`);

console.log("sparse-attn-shader-check: ok");
