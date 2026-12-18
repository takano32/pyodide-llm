// @module mxfp4
// T877.1: OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent, block size 32) native WebGPU row-vector multiply (decode).

struct Mxfp4Params {
  rows: u32,
  cols: u32,
  tokens: u32,
  add_residual: u32,
}

@group(0) @binding(0) var<storage, read> mx_blocks: array<u32>;
@group(0) @binding(1) var<storage, read> mx_scales: array<u32>;
@group(0) @binding(2) var<storage, read> mx_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> mx_y: array<f32>;
@group(0) @binding(4) var<uniform> mx_p: Mxfp4Params;

const MXFP4_LUT = array<f32, 16>(
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

fn e8m0_scale(e: u32) -> f32 {
  if (e == 255u) { return 0.0; }
  if (e == 0u) { return bitcast<f32>(0x00400000u); }
  return bitcast<f32>(e << 23u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  if (row >= mx_p.rows) { return; }
  if (row >= arrayLength(&mx_y)) { return; }
  let blocks_per_row = mx_p.cols / 32u;
  let words_per_row = blocks_per_row * 4u;
  let w_base = row * words_per_row;
  let s_base = row * blocks_per_row;
  var acc = 0.0;

  for (var b = 0u; b < blocks_per_row; b++) {
    let s_idx = s_base + b;
    let e = (mx_scales[s_idx >> 2u] >> ((s_idx & 3u) * 8u)) & 0xFFu;
    let scale = e8m0_scale(e);
    let col0 = b * 32u;
    let w_off = w_base + b * 4u;
    var block_dot = 0.0;
    for (var wi = 0u; wi < 4u; wi++) {
      let word = mx_blocks[w_off + wi];
      let c0 = col0 + wi * 8u;
      for (var k = 0u; k < 8u; k++) {
        let code = (word >> (k * 4u)) & 0xFu;
        block_dot += MXFP4_LUT[code] * mx_x[c0 + k];
      }
    }
    acc += block_dot * scale;
  }

  if (mx_p.add_residual != 0u) {
    mx_y[row] = mx_y[row] + acc;
  } else {
    mx_y[row] = acc;
  }
}
