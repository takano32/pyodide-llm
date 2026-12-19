// @module bidirectional_attn_mask
// @source src/runtime/shaders/extended-kernels-2.ts
// Non-causal bidirectional attention padding mask helper (BERT/Nomic-BERT/ModernBERT).

struct AttnMaskParams {
    n_heads: u32,
    seq_len: u32,
    mask_value: f32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read_write> scores: array<f32>;
@group(0) @binding(1) var<storage, read> padding_mask: array<u32>;
@group(0) @binding(2) var<uniform> params: AttnMaskParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_heads * params.seq_len * params.seq_len;
    if (idx >= total) {
        return;
    }
    let key_pos = idx % params.seq_len;
    // Non-causal bidirectional mask: allow all valid key positions regardless of query position.
    if (padding_mask[key_pos] == 0u) {
        scores[idx] = params.mask_value;
    }
}
