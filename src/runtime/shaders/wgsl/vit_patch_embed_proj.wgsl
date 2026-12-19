// @module vit_patch_embed_proj
// @source src/runtime/shaders/extended-kernels-2.ts
// ViT flattened patch embedding linear projection with optional bias.

struct VitPatchParams {
    num_patches: u32,
    patch_dim: u32,
    hidden_dim: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<storage, read> patches: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: VitPatchParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_patches * params.hidden_dim;
    if (idx >= total) {
        return;
    }
    let p = idx / params.hidden_dim;
    let h = idx % params.hidden_dim;
    let p_base = p * params.patch_dim;
    let w_base = h * params.patch_dim;
    var acc = 0.0;
    if (params.has_bias != 0u) {
        acc = bias[h];
    }
    for (var k: u32 = 0u; k < params.patch_dim; k = k + 1u) {
        acc = acc + patches[p_base + k] * weight[w_base + k];
    }
    out[idx] = acc;
}
