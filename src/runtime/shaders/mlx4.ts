// shaders/mlx4.ts (T325, T1840): WebGPU WGSL shader and JS reference for MLX 4-bit affine group-64 matrix-vector multiply.
// Weights are packed 8 nibbles per u32 (LSB-first), with per-group scale and bias: w = f32(q) * scale + bias.

export const MLX4_GROUP = 64;
export const MLX4_PER_WORD = 8;
export const MAX_MLX4_GROUP = 65_536;

function assertMlx4Group(group: number): number {
  if (!Number.isSafeInteger(group) || group < MLX4_PER_WORD || group > MAX_MLX4_GROUP) {
    throw new Error(`mlx4: group must be a safe integer in [${MLX4_PER_WORD}, ${MAX_MLX4_GROUP}], got ${String(group)}`);
  }
  if (group % MLX4_PER_WORD !== 0) {
    throw new Error(`mlx4: group (${group}) must be a multiple of ${MLX4_PER_WORD}`);
  }
  return group;
}

function assertPositiveInt(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`mlx4: ${name} must be a positive safe integer, got ${String(value)}`);
  }
  return value;
}

function assertFiniteFloat32(buf: Float32Array, minLength: number, name: string): void {
  if (!(buf instanceof Float32Array)) {
    throw new Error(`mlx4: ${name} must be a Float32Array`);
  }
  if (buf.length < minLength) {
    throw new Error(`mlx4: ${name} length (${buf.length}) is smaller than required (${minLength})`);
  }
  for (let i = 0; i < minLength; i++) {
    const v = buf[i];
    if (v === undefined || !Number.isFinite(v)) {
      throw new Error(`mlx4: ${name}[${i}] is non-finite (${String(v)})`);
    }
  }
}

/** Default group-64 MLX 4-bit affine matrix-vector WGSL shader registered in ENGINE. */
export const MLX4_MATVEC = `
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
    let colStart = g * 64u;
    let wordStart = wBase + g * 8u;
    var dot = 0.0;
    var xsum = 0.0;
    for (var wi: u32 = 0u; wi < 8u; wi = wi + 1u) {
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

/** Build 16-byte uniform buffer for `MLX4_MATVEC` / `matvecMlx4`. */
export function mlx4MatvecParams(rows: number, cols: number, group = MLX4_GROUP): Uint32Array<ArrayBuffer> {
  const gSize = assertMlx4Group(group);
  const rCount = assertPositiveInt(rows, "rows");
  const cCount = assertPositiveInt(cols, "cols");
  if (cCount % gSize !== 0) {
    throw new Error(`mlx4: cols (${cCount}) must be a multiple of group (${gSize})`);
  }
  return new Uint32Array([rCount, cCount, cCount / MLX4_PER_WORD, cCount / gSize]);
}

/** WGSL compute shader for 4-bit affine matrix-vector multiplication (y[r] = sum_c (q[r,c] * scale + bias) * x[c]). */
export function matvecMlx4(group = MLX4_GROUP): string {
  const g = assertMlx4Group(group);
  const wordsPerGroup = g / MLX4_PER_WORD;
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
    let colStart = g * ${g}u;
    let wordStart = wBase + g * ${wordsPerGroup}u;
    var dot = 0.0;
    var xsum = 0.0;
    for (var wi: u32 = 0u; wi < ${wordsPerGroup}u; wi = wi + 1u) {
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
  const gSize = assertMlx4Group(group);
  const rCount = assertPositiveInt(rows, "rows");
  const cCount = assertPositiveInt(cols, "cols");
  if (cCount % gSize !== 0) {
    throw new Error(`mlx4: cols (${cCount}) must be a multiple of group (${gSize})`);
  }

  const wordsPerGroup = gSize / MLX4_PER_WORD;
  const wordsPerRow = cCount / MLX4_PER_WORD;
  const groupsPerRow = cCount / gSize;

  if (!(w instanceof Uint32Array)) {
    throw new Error("mlx4: w must be a Uint32Array");
  }
  if (w.length < rCount * wordsPerRow) {
    throw new Error(`mlx4: w length (${w.length}) is smaller than required (${rCount * wordsPerRow})`);
  }
  assertFiniteFloat32(scales, rCount * groupsPerRow, "scales");
  assertFiniteFloat32(biases, rCount * groupsPerRow, "biases");
  assertFiniteFloat32(x, cCount, "x");

  const out = new Float32Array(rCount);
  for (let r = 0; r < rCount; r++) {
    let acc = 0;
    const wBase = r * wordsPerRow;
    const gBase = r * groupsPerRow;
    for (let g = 0; g < groupsPerRow; g++) {
      const s = scales[gBase + g] ?? 0;
      const b = biases[gBase + g] ?? 0;
      const colStart = g * gSize;
      const wordStart = wBase + g * wordsPerGroup;
      let dot = 0;
      let xsum = 0;
      for (let wi = 0; wi < wordsPerGroup; wi++) {
        const word = w[wordStart + wi] ?? 0;
        const c0 = colStart + wi * MLX4_PER_WORD;
        for (let k = 0; k < MLX4_PER_WORD; k++) {
          const q = (word >>> (k * 4)) & 0xf;
          const xv = x[c0 + k] ?? 0;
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
