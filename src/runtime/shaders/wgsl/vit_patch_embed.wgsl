// @module vit_patch_embed
// T879.2, T1066: WebGPU ViT patch projection + bias + interpolated positional embedding add
// with arbitrary-resolution / padded patch storage bounds guards.

struct VitPatchParams {
  num_patches: u32,
  patch_dim: u32,
  embed_dim: u32,
  has_pos_embed: u32,
}

@group(0) @binding(0) var<storage, read> vp_patches: array<f32>;
@group(0) @binding(1) var<storage, read> vp_weight: array<f32>;
@group(0) @binding(2) var<storage, read> vp_bias: array<f32>;
@group(0) @binding(3) var<storage, read> vp_pos_embed: array<f32>;
@group(0) @binding(4) var<storage, read_write> vp_out: array<f32>;
@group(0) @binding(5) var<uniform> vp_p: VitPatchParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let n = id.y;
  if (d >= vp_p.embed_dim || n >= vp_p.num_patches) { return; }
  let out_idx = n * vp_p.embed_dim + d;
  if (out_idx >= arrayLength(&vp_out) || d >= arrayLength(&vp_bias)) { return; }
  let p_base = n * vp_p.patch_dim;
  let w_base = d * vp_p.patch_dim;
  if (p_base + vp_p.patch_dim > arrayLength(&vp_patches) || w_base + vp_p.patch_dim > arrayLength(&vp_weight)) {
    vp_out[out_idx] = 0.0;
    return;
  }
  var acc = vp_bias[d];
  for (var k = 0u; k < vp_p.patch_dim; k++) {
    acc += vp_patches[p_base + k] * vp_weight[w_base + k];
  }
  if (vp_p.has_pos_embed != 0u && out_idx < arrayLength(&vp_pos_embed)) {
    acc += vp_pos_embed[out_idx];
  }
  vp_out[out_idx] = acc;
}
