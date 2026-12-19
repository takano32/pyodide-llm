// @module mla_compressed_kv_proj
// @source src/runtime/shaders/extended-kernels-2.ts
// Multi-Head Latent Attention (MLA) compressed KV latent and RoPE key projection.

struct MlaProjParams {
    dim: u32,
    kv_lora_rank: u32,
    qk_rope_head_dim: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w_dkv: array<f32>;
@group(0) @binding(2) var<storage, read> w_kr: array<f32>;
@group(0) @binding(3) var<storage, read_write> c_kv: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_rope: array<f32>;
@group(0) @binding(5) var<uniform> params: MlaProjParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    let total_out = params.kv_lora_rank + params.qk_rope_head_dim;
    if (out_idx >= total_out) {
        return;
    }
    if (out_idx < params.kv_lora_rank) {
        let base = out_idx * params.dim;
        var acc = 0.0;
        for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
            acc = acc + w_dkv[base + k] * x[k];
        }
        c_kv[out_idx] = acc;
    } else {
        let r_idx = out_idx - params.kv_lora_rank;
        let base = r_idx * params.dim;
        var acc = 0.0;
        for (var k: u32 = 0u; k < params.dim; k = k + 1u) {
            acc = acc + w_kr[base + k] * x[k];
        }
        k_rope[r_idx] = acc;
    }
}
