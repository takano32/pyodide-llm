// tests/runtime/sparse-attn-check.ts (T837.2.2, T837.3.2):
// Verifies CPU Qwen Sparse Attention against Python NumPy reference and validates WGSL shader generation.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { aggregateKeyBlocksCpu, selectSparseBlocksCpu, sparseAttentionCpu } from "../../src/runtime/forward/sparse-attn.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN, sparseAttnParams, sparseIndexerParams } from "../../src/runtime/shaders.ts";

const pyRef = `
import json, sys
import numpy as np
sys.path.insert(0, "src/python")
from engine.sparse_attn import aggregate_key_blocks, select_sparse_blocks, sparse_attention

rng = np.random.default_rng(2026)
n_heads, n_kv_heads, head_size, seq_len, pos = 8, 2, 32, 32, 29
index_heads, index_dim, block_size, top_blocks = 4, 16, 4, 3
q = rng.standard_normal((n_heads, head_size)).astype(np.float32)
keys = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
values = rng.standard_normal((n_kv_heads, seq_len, head_size)).astype(np.float32)
k_idx = rng.standard_normal((seq_len, index_dim)).astype(np.float32)
q_idx = rng.standard_normal((index_heads, index_dim)).astype(np.float32)

k_blocks = aggregate_key_blocks(k_idx, pos, block_size=block_size)
selected = select_sparse_blocks(q_idx, k_blocks, top_blocks=top_blocks)
out = sparse_attention(q, keys, values, selected, pos, block_size=block_size)
print(json.dumps({
    "q": q.ravel().tolist(), "keys": keys.ravel().tolist(), "values": values.ravel().tolist(),
    "k_idx": k_idx.ravel().tolist(), "q_idx": q_idx.ravel().tolist(),
    "selected": selected.tolist(), "out": out.tolist(),
}))
`;

const ref = JSON.parse(execFileSync("python3", ["-c", pyRef], { encoding: "utf8" })) as {
  q: number[]; keys: number[]; values: number[]; k_idx: number[]; q_idx: number[]; selected: number[]; out: number[];
};

const kBlocks = aggregateKeyBlocksCpu(new Float32Array(ref.k_idx), 29, 16, 4);
const selected = selectSparseBlocksCpu(new Float32Array(ref.q_idx), kBlocks, 8, 4, 16, 3);
assert.deepEqual(Array.from(selected), ref.selected, "selected sparse blocks must match NumPy exactly");

const got = sparseAttentionCpu({
  q: new Float32Array(ref.q),
  keys: new Float32Array(ref.keys),
  values: new Float32Array(ref.values),
  selectedBlocks: selected,
  pos: 29,
  seqLen: 32,
  nHeads: 8,
  nKvHeads: 2,
  headSize: 32,
  blockSize: 4,
});
let maxDiff = 0;
for (let i = 0; i < ref.out.length; i++) {
  const d = Math.abs(got[i] - ref.out[i]);
  if (d > maxDiff) maxDiff = d;
}
assert.ok(maxDiff < 1e-5, `sparseAttentionCpu vs NumPy maxDiff=${maxDiff}`);

assert.ok(SPARSE_BLOCK_INDEXER.includes("@compute @workgroup_size(64)"));
assert.ok(SPARSE_FLASH_ATTN.includes("@compute @workgroup_size(64)"));
assert.equal(sparseIndexerParams(8, 4, 16, 3).byteLength, 16);
assert.equal(sparseAttnParams(8, 2, 32, 32, 29, 4, 3).byteLength, 32);

console.log(`sparse-attn-check: ok (blocks=${Array.from(selected).join(",")}, maxDiff=${maxDiff.toExponential(2)}, WGSL verified)`);
