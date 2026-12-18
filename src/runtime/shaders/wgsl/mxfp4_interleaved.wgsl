// @module mxfp4_interleaved
// T3007.3: GGML type 39 interleaved MXFP4 (17 bytes/block: 1-byte E8M0 + 16-byte FP4 E2M1 nibbles)
// native WebGPU matvec/matmul supporting both 2D dense matrices and 3D MoE expert byte offsets.

struct Mxfp4InterleavedParams {
  rows: u32,
  cols: u32,
  tokens: u32,
  add_residual: u32,
  base_byte_offset: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
}

@group(0) @binding(0) var<storage, read> mx_raw: array<u32>;
@group(0) @binding(1) var<storage, read> mx_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> mx_y: array<f32>;
@group(0) @binding(3) var<uniform> mx_p: Mxfp4InterleavedParams;

const MXFP4_LUT = array<f32, 16>(
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

fn e8m0_scale(e: u32) -> f32 {
  if (e == 255u) { return 0.0; }
  if (e == 0u) { return bitcast<f32>(0x00400000u); }
  return bitcast<f32>(e << 23u);
}

fn read_byte(byte_off: u32) -> u32 {
  return (mx_raw[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let tok = id.y;
  if (row >= mx_p.rows || tok >= mx_p.tokens) { return; }
  if (tok * mx_p.rows + row >= arrayLength(&mx_y)) { return; }

  let blocks_per_row = mx_p.cols / 32u;
  let row_bytes = blocks_per_row * 17u;
  let row_base = mx_p.base_byte_offset + row * row_bytes;
  let x_base = tok * mx_p.cols;
  var acc = 0.0;

  for (var b = 0u; b < blocks_per_row; b++) {
    let blk_off = row_base + b * 17u;
    let e = read_byte(blk_off);
    let scale = e8m0_scale(e);
    if (scale != 0.0) {
      let col0 = x_base + b * 32u;
      var block_dot = 0.0;
      for (var bi = 0u; bi < 16u; bi++) {
        let packed = read_byte(blk_off + 1u + bi);
        let lo = packed & 0xFu;
        let hi = (packed >> 4u) & 0xFu;
        let c = col0 + bi * 2u;
        block_dot += MXFP4_LUT[lo] * mx_x[c] + MXFP4_LUT[hi] * mx_x[c + 1u];
      }
      acc += block_dot * scale;
    }
  }

  let y_idx = tok * mx_p.rows + row;
  if (mx_p.add_residual != 0u) {
    mx_y[y_idx] = mx_y[y_idx] + acc;
  } else {
    mx_y[y_idx] = acc;
  }
}
