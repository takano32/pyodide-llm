// @module sparse_attn
// T837.3.1, T1062: Qwen Sparse Attention WGSL compute kernel for 4-token block Indexer scoring.
// Includes non-multiple workgroup and storage buffer length guards plus zero-dimension protection.

struct SparseIndexerParams {
  num_blocks: u32,
  index_heads: u32,
  index_dim: u32,
  top_blocks: u32,
}

@group(0) @binding(0) var<storage, read> sp_q_index: array<f32>;
@group(0) @binding(1) var<storage, read> sp_k_blocks: array<f32>;
@group(0) @binding(2) var<storage, read_write> sp_block_scores: array<f32>;
@group(0) @binding(3) var<uniform> sp_ip: SparseIndexerParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x;
  if (b >= sp_ip.num_blocks || b >= arrayLength(&sp_block_scores)) { return; }
  if (sp_ip.index_dim == 0u || sp_ip.index_heads == 0u) {
    sp_block_scores[b] = 0.0;
    return;
  }
  let k_base = b * sp_ip.index_dim;
  if (k_base + sp_ip.index_dim > arrayLength(&sp_k_blocks)) {
    sp_block_scores[b] = 0.0;
    return;
  }
  if (sp_ip.index_heads * sp_ip.index_dim > arrayLength(&sp_q_index)) {
    sp_block_scores[b] = 0.0;
    return;
  }
  let scale = inverseSqrt(f32(sp_ip.index_dim));
  var total = 0.0;
  for (var h = 0u; h < sp_ip.index_heads; h++) {
    let q_base = h * sp_ip.index_dim;
    var dot_v = 0.0;
    for (var d = 0u; d < sp_ip.index_dim; d++) {
      dot_v += sp_q_index[q_base + d] * sp_k_blocks[k_base + d];
    }
    total += dot_v * scale;
  }
  sp_block_scores[b] = total / f32(sp_ip.index_heads);
}
