// shaders/mlx4.ts (T325): WebGPU WGSL shader and JS reference for MLX 4-bit affine group-64 matrix-vector multiply.
// Weights are packed 8 nibbles per u32 (LSB-first), with per-group scale and bias: w = f32(q) * scale + bias.

export const MLX4_GROUP = 64;
export const MLX4_PER_WORD = 8;

/** WGSL compute shader for 4-bit affine matrix-vector multiplication (y[r] = sum_c (q[r,c] * scale + bias) * x[c]). */
export function matvecMlx4(group = MLX4_GROUP) {
  return `
struct Params { rows: u32, cols: u32, wordsPerRow: u32, groupsPerRow: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> biases: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= p.rows) { return; }
  var acc = 0.0;
  let wBase = row * p.wordsPerRow;
  let gBase = row * p.groupsPerRow;
  for (var g: u32 = 0u; g < p.groupsPerRow; g = g + 1u) {
    let s = scales[gBase + g];
    let b = biases[gBase + g];
    let colStart = g * ${group}u;
    let wordStart = wBase + g * ${group / MLX4_PER_WORD}u;
    var dot = 0.0;
    var xsum = 0.0;
    for (var wi: u32 = 0u; wi < ${group / MLX4_PER_WORD}u; wi = wi + 1u) {
      let word = w[wordStart + wi];
      let c0 = colStart + wi * 8u;
      for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let q = f32((word >> (k * 4u)) & 0xFu);
        let xv = x[c0 + k];
        dot = dot + q * xv;
        xsum = xsum + xv;
      }
    }
    acc = acc + dot * s + xsum * b;
  }
  y[row] = acc;
}
`;
}

/** Reference JS implementation of MLX 4-bit affine group-64 matrix-vector multiplication. */
export function matvecMlx4LikeCpu(
  w: Uint32Array,
  scales: Float32Array,
  biases: Float32Array,
  x: Float32Array,
  rows: number,
  cols: number,
  group = MLX4_GROUP,
): Float32Array {
  const out = new Float32Array(rows);
  const wordsPerRow = cols / MLX4_PER_WORD;
  const groupsPerRow = cols / group;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const wBase = r * wordsPerRow;
    const gBase = r * groupsPerRow;
    for (let g = 0; g < groupsPerRow; g++) {
      const s = scales[gBase + g];
      const b = biases[gBase + g];
      const colStart = g * group;
      const wordStart = wBase + g * (group / MLX4_PER_WORD);
      let dot = 0;
      let xsum = 0;
      for (let wi = 0; wi < group / MLX4_PER_WORD; wi++) {
        const word = w[wordStart + wi];
        const c0 = colStart + wi * 8;
        for (let k = 0; k < 8; k++) {
          const q = (word >>> (k * 4)) & 0xf;
          const xv = x[c0 + k];
          dot += q * xv;
          xsum += xv;
        }
      }
      acc += dot * s + xsum * b;
    }
    out[r] = acc;
  }
  return out;
}
