// @module mxfp4_matmul
// T877.2: OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent, block size 32) native WebGPU batched matrix multiply (prefill).

struct Mxfp4MatmulParams {
  rows: u32,
  cols: u32,
  tokens: u32,
  add_residual: u32,
}

@group(0) @binding(0) var<storage, read> mxm_blocks: array<u32>;
@group(0) @binding(1) var<storage, read> mxm_scales: array<u32>;
@group(0) @binding(2) var<storage, read> mxm_x: array<f32>;
@group(0) @binding(3) var<storage, read_write> mxm_y: array<f32>;
@group(0) @binding(4) var<uniform> mxm_p: Mxfp4MatmulParams;

const MXFP4_MATMUL_LUT = array<f32, 16>(
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

fn e8m0_matmul_scale(e: u32) -> f32 {
  if (e == 255u) { return 0.0; }
  if (e == 0u) { return bitcast<f32>(0x00400000u); }
  return bitcast<f32>(e << 23u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let tok = id.y;
  if (row >= mxm_p.rows || tok >= mxm_p.tokens) { return; }
  if (tok * mxm_p.rows + row >= arrayLength(&mxm_y)) { return; }
  let blocks_per_row = mxm_p.cols / 32u;
  let words_per_row = blocks_per_row * 4u;
  let w_base = row * words_per_row;
  let s_base = row * blocks_per_row;
  let x_base = tok * mxm_p.cols;
  let y_idx = tok * mxm_p.rows + row;
  var acc = 0.0;

  for (var b = 0u; b < blocks_per_row; b++) {
    let s_idx = s_base + b;
    let e = (mxm_scales[s_idx >> 2u] >> ((s_idx & 3u) * 8u)) & 0xFFu;
    let scale = e8m0_matmul_scale(e);
    let col0 = b * 32u;
    let w_off = w_base + b * 4u;
    var block_dot = 0.0;
    for (var wi = 0u; wi < 4u; wi++) {
      let word = mxm_blocks[w_off + wi];
      let c0 = x_base + col0 + wi * 8u;
      for (var k = 0u; k < 8u; k++) {
        let code = (word >> (k * 4u)) & 0xFu;
        block_dot += MXFP4_MATMUL_LUT[code] * mxm_x[c0 + k];
      }
    }
    acc += block_dot * scale;
  }

  if (mxm_p.add_residual != 0u) {
    mxm_y[y_idx] = mxm_y[y_idx] + acc;
  } else {
    mxm_y[y_idx] = acc;
  }
}
