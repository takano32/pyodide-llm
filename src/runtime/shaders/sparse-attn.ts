// shaders/sparse-attn.ts (T837.3.1, T837.3.2): WGSL shaders for Qwen Sparse Attention
// (block Indexer scoring + selected-block causal Flash Attention).
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const SPARSE_BLOCK_INDEXER = WGSL_MODULES.sparse_attn;

/** WGSL shader: causal attention attending only over tokens in `selected_blocks`. */
export const SPARSE_FLASH_ATTN = /* wgsl */ `
struct SparseAttnParams {
  n_heads: u32,
  n_kv_heads: u32,
  head_size: u32,
  seq_len: u32,
  pos: u32,
  block_size: u32,
  num_selected: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> sp_q: array<f32>;
@group(0) @binding(1) var<storage, read> sp_k: array<f32>;
@group(0) @binding(2) var<storage, read> sp_v: array<f32>;
@group(0) @binding(3) var<storage, read> sp_selected: array<u32>;
@group(0) @binding(4) var<storage, read_write> sp_out: array<f32>;
@group(0) @binding(5) var<uniform> sp_p: SparseAttnParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let h = id.y;
  if (d >= sp_p.head_size || h >= sp_p.n_heads) { return; }
  let kv_mul = sp_p.n_heads / sp_p.n_kv_heads;
  let kvh = h / kv_mul;
  let q_base = h * sp_p.head_size;
  let kv_head_base = kvh * sp_p.seq_len * sp_p.head_size;
  let scale = inverseSqrt(f32(sp_p.head_size));
  let limit = sp_p.pos + 1u;

  var m_max = -3.402823466e38;
  var l_sum = 0.0;
  var acc = 0.0;

  for (var bi = 0u; bi < sp_p.num_selected; bi++) {
    let start = sp_selected[bi] * sp_p.block_size;
    let end = min(start + sp_p.block_size, limit);
    for (var t = start; t < end; t++) {
      let k_base = kv_head_base + t * sp_p.head_size;
      var score = 0.0;
      for (var i = 0u; i < sp_p.head_size; i++) {
        score += sp_q[q_base + i] * sp_k[k_base + i];
      }
      score *= scale;
      let next_max = max(m_max, score);
      let corr = exp(m_max - next_max);
      let w = exp(score - next_max);
      acc = acc * corr + w * sp_v[k_base + d];
      l_sum = l_sum * corr + w;
      m_max = next_max;
    }
  }
  sp_out[q_base + d] = select(0.0, acc / l_sum, l_sum > 0.0);
}
`;

export function sparseIndexerParams(numBlocks: number, indexHeads: number, indexDim: number, topBlocks: number) {
  return new Uint32Array([numBlocks, indexHeads, indexDim, topBlocks]);
}

export function sparseAttnParams(nHeads: number, nKvHeads: number, headSize: number, seqLen: number, pos: number, blockSize: number, numSelected: number) {
  return new Uint32Array([nHeads, nKvHeads, headSize, seqLen, pos, blockSize, numSelected, 0]);
}
