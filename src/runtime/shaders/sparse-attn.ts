// shaders/sparse-attn.ts (T837.3.1, T837.3.2, hardened in T1848): WGSL shaders for Qwen Sparse Attention
// (block Indexer scoring + selected-block causal Flash Attention).
import { WGSL_MODULES } from "./wgsl-bundle.ts";

const SPARSE_MAX_U32 = 0xffff_ffff;

function requireU32(value: number, name: string, min: number): number {
  if (!Number.isSafeInteger(value) || value < min || value > SPARSE_MAX_U32) {
    throw new Error(`Invalid ${name}: expected integer in [${min}, ${SPARSE_MAX_U32}], got ${value}`);
  }
  return value;
}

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
  let limit = min(sp_p.pos + 1u, sp_p.seq_len);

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

export function sparseIndexerParams(numBlocks: number, indexHeads: number, indexDim: number, topBlocks: number): Uint32Array {
  return new Uint32Array([
    requireU32(numBlocks, "numBlocks", 1),
    requireU32(indexHeads, "indexHeads", 1),
    requireU32(indexDim, "indexDim", 1),
    requireU32(topBlocks, "topBlocks", 0),
  ]);
}

export function sparseAttnParams(
  nHeads: number,
  nKvHeads: number,
  headSize: number,
  seqLen: number,
  pos: number,
  blockSize: number,
  numSelected: number,
): Uint32Array {
  const checkedHeads = requireU32(nHeads, "nHeads", 1);
  const checkedKvHeads = requireU32(nKvHeads, "nKvHeads", 1);
  if (checkedHeads % checkedKvHeads !== 0) {
    throw new Error(`Invalid GQA head ratio: nHeads (${checkedHeads}) must be a multiple of nKvHeads (${checkedKvHeads})`);
  }
  const checkedHeadSize = requireU32(headSize, "headSize", 1);
  const checkedSeqLen = requireU32(seqLen, "seqLen", 1);
  const checkedPos = requireU32(pos, "pos", 0);
  if (checkedPos >= checkedSeqLen) {
    throw new Error(`Invalid pos: ${checkedPos} must be < seqLen (${checkedSeqLen})`);
  }
  const checkedBlockSize = requireU32(blockSize, "blockSize", 1);
  const checkedNumSelected = requireU32(numSelected, "numSelected", 0);
  return new Uint32Array([
    checkedHeads,
    checkedKvHeads,
    checkedHeadSize,
    checkedSeqLen,
    checkedPos,
    checkedBlockSize,
    checkedNumSelected,
    0,
  ]);
}

/** T3139.2.3: WGSL shader for Qwen4 learned Sparse Attention Indexer Q/K projection + optional RMSNorm + K cache write. */
export const SPARSE_INDEXER_PROJECT = /* wgsl */ `
struct SparseIndexerProjectParams {
  dim: u32,
  index_heads: u32,
  index_dim: u32,
  pos: u32,
  seq_len: u32,
  has_q_norm: u32,
  has_k_norm: u32,
  eps: f32,
}

@group(0) @binding(0) var<storage, read> xb: array<f32>;
@group(0) @binding(1) var<storage, read> q_proj: array<f32>;
@group(0) @binding(2) var<storage, read> k_proj: array<f32>;
@group(0) @binding(3) var<storage, read> qk_norm: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_index_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_cache_out: array<f32>;
@group(0) @binding(6) var<uniform> p: SparseIndexerProjectParams;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) tid: u32) {
  let group = wg.x;
  let is_k = group == p.index_heads;
  if (group > p.index_heads) { return; }
  if (is_k && p.pos >= p.seq_len) { return; }

  var sum_sq = 0.0;
  for (var d = tid; d < p.index_dim; d += 64u) {
    var acc = 0.0;
    if (is_k) {
      let row_off = d * p.dim;
      for (var i = 0u; i < p.dim; i++) {
        acc += k_proj[row_off + i] * xb[i];
      }
      k_cache_out[p.pos * p.index_dim + d] = acc;
    } else {
      let row_off = (group * p.index_dim + d) * p.dim;
      for (var i = 0u; i < p.dim; i++) {
        acc += q_proj[row_off + i] * xb[i];
      }
      q_index_out[group * p.index_dim + d] = acc;
    }
    sum_sq += acc * acc;
  }

  let do_norm = select(p.has_q_norm != 0u, p.has_k_norm != 0u, is_k);
  if (!do_norm) { return; }

  partial[tid] = sum_sq;
  workgroupBarrier();
  for (var half = 32u; half > 0u; half >>= 1u) {
    if (tid < half) { partial[tid] += partial[tid + half]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(partial[0] / f32(p.index_dim) + p.eps);
  let norm_off = select(0u, p.index_dim, is_k);
  for (var d = tid; d < p.index_dim; d += 64u) {
    let w = qk_norm[norm_off + d];
    if (is_k) {
      let idx = p.pos * p.index_dim + d;
      k_cache_out[idx] = k_cache_out[idx] * inv_rms * w;
    } else {
      let idx = group * p.index_dim + d;
      q_index_out[idx] = q_index_out[idx] * inv_rms * w;
    }
  }
}
`;

export function sparseIndexerProjectParams(
  dim: number,
  indexHeads: number,
  indexDim: number,
  pos: number,
  seqLen: number,
  eps = 1e-6,
  hasQNorm = false,
  hasKNorm = false,
): Uint8Array<ArrayBuffer> {
  const checkedDim = requireU32(dim, "dim", 1);
  const checkedHeads = requireU32(indexHeads, "indexHeads", 1);
  const checkedIndexDim = requireU32(indexDim, "indexDim", 1);
  const checkedPos = requireU32(pos, "pos", 0);
  const checkedSeqLen = requireU32(seqLen, "seqLen", 1);
  if (checkedPos >= checkedSeqLen) {
    throw new Error(`Invalid pos: ${checkedPos} must be < seqLen (${checkedSeqLen})`);
  }
  if (!Number.isFinite(eps) || eps <= 0) {
    throw new Error(`Invalid eps: expected positive finite number, got ${String(eps)}`);
  }
  const buf = new ArrayBuffer(32);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = checkedDim;
  u32[1] = checkedHeads;
  u32[2] = checkedIndexDim;
  u32[3] = checkedPos;
  u32[4] = checkedSeqLen;
  u32[5] = hasQNorm ? 1 : 0;
  u32[6] = hasKNorm ? 1 : 0;
  f32[7] = eps;
  return new Uint8Array(buf);
}
