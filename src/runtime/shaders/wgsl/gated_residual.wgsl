// @module gated_residual
// T838.2.2: Gated Residuals WGSL compute kernel for 4-stream residual mixing and gated write.

struct GatedResidualParams {
  dim: u32,
  streams: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> gr_streams_in: array<f32>;
@group(0) @binding(1) var<storage, read> gr_sublayer_out: array<f32>;
@group(0) @binding(2) var<storage, read> gr_beta: array<f32>;
@group(0) @binding(3) var<storage, read> gr_mix: array<f32>;
@group(0) @binding(4) var<storage, read_write> gr_streams_out: array<f32>;
@group(0) @binding(5) var<uniform> gr_p: GatedResidualParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let i = id.y;
  if (d >= gr_p.dim || i >= gr_p.streams) { return; }
  if (i >= arrayLength(&gr_beta) || d >= arrayLength(&gr_sublayer_out) || i * gr_p.dim + d >= arrayLength(&gr_streams_out)) { return; }
  var acc = gr_beta[i] * gr_sublayer_out[d];
  let mix_row = i * gr_p.streams;
  for (var j = 0u; j < gr_p.streams; j++) {
    acc += gr_mix[mix_row + j] * gr_streams_in[j * gr_p.dim + d];
  }
  gr_streams_out[i * gr_p.dim + d] = acc;
}
