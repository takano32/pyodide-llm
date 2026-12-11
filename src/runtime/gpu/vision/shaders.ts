// src/runtime/gpu/vision/shaders.ts (T1057): ViT encoder types, inline WGSL helpers,
// and 2D RoPE table builder (split from src/runtime/gpu/vision.ts).

export type VitConfig = {
  nLayers: number;
  embedDim: number;
  nHeads: number;
  headDim: number;
  ffnDim: number;
  eps: number;
  mergeSize: number;
  projectionDim: number;
  patchDim: number;
  mergerHiddenDim: number;
};

export type VitLayerWeights = {
  ln1W: Float32Array;
  ln1B: Float32Array;
  qkvW: Float32Array;
  qkvB: Float32Array;
  outW: Float32Array;
  outB: Float32Array;
  ln2W: Float32Array;
  ln2B: Float32Array;
  ffnUpW: Float32Array;
  ffnUpB: Float32Array;
  ffnDownW: Float32Array;
  ffnDownB: Float32Array;
};

export type VitWeights = {
  config: VitConfig;
  patchW: Float32Array;
  patchB: Float32Array;
  posEmbed?: Float32Array | null;
  layers: VitLayerWeights[];
  postLnW: Float32Array;
  postLnB: Float32Array;
  mm0W: Float32Array;
  mm0B: Float32Array;
  mm2W: Float32Array;
  mm2B: Float32Array;
};

export type VitRunOptions = {
  gh: number;
  gw: number;
  ropeTheta?: number;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
  /**
   * T908.2.1: Encode patch embed, all ViT blocks, post-LN, and 2x2 Spatial Merger into one
   * GPUCommandEncoder submit. Defaults to true when `onProgress` is omitted.
   */
  singleSubmit?: boolean;
  /**
   * T1057: Release intermediate scratch GPU buffers immediately after readback finishes,
   * freeing VRAM between turns while retaining persistent ViT weights.
   */
  releaseScratchAfter?: boolean;
};

export type GpuLayerBufs = {
  ln1W: GPUBuffer;
  ln1B: GPUBuffer;
  qkvW: GPUBuffer;
  qkvB: GPUBuffer;
  outW: GPUBuffer;
  outB: GPUBuffer;
  ln2W: GPUBuffer;
  ln2B: GPUBuffer;
  ffnUpW: GPUBuffer;
  ffnUpB: GPUBuffer;
  ffnDownW: GPUBuffer;
  ffnDownB: GPUBuffer;
};

export type VitPipelines = {
  patch: GPUComputePipeline;
  ln: GPUComputePipeline;
  linear: GPUComputePipeline;
  ropeSplit: GPUComputePipeline;
  attn: GPUComputePipeline;
  merge: GPUComputePipeline;
};

export type VitScratchPool = {
  n: number;
  numTokens: number;
  outBytes: number;
  all: GPUBuffer[];
  bPatches: GPUBuffer;
  bCos: GPUBuffer;
  bSin: GPUBuffer;
  bX: GPUBuffer;
  bH: GPUBuffer;
  bQkv: GPUBuffer;
  bQ: GPUBuffer;
  bK: GPUBuffer;
  bV: GPUBuffer;
  bAtt: GPUBuffer;
  bAttFlat: GPUBuffer;
  bFfn: GPUBuffer;
  bMm0: GPUBuffer;
  bOut: GPUBuffer;
  bRead: GPUBuffer;
  uPatch: GPUBuffer;
  uLn: GPUBuffer;
  uQkv: GPUBuffer;
  uRope: GPUBuffer;
  uAttn: GPUBuffer;
  uOutRes: GPUBuffer;
  uFfnUp: GPUBuffer;
  uFfnDown: GPUBuffer;
  uMm0: GPUBuffer;
  uMm2: GPUBuffer;
};

export const VIT_LAYER_NORM_WGSL = /* wgsl */ `
struct LnParams { rows: u32, dim: u32, eps_bits: u32, pad0: u32 }
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read> b_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> p: LnParams;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  if (row >= p.rows) { return; }
  let base = row * p.dim;
  var mean = 0.0;
  for (var i = 0u; i < p.dim; i++) { mean += x_in[base + i]; }
  mean /= f32(p.dim);
  var var_sum = 0.0;
  for (var i = 0u; i < p.dim; i++) {
    let d = x_in[base + i] - mean;
    var_sum += d * d;
  }
  let inv = inverseSqrt(var_sum / f32(p.dim) + bitcast<f32>(p.eps_bits));
  for (var i = 0u; i < p.dim; i++) {
    y_out[base + i] = (x_in[base + i] - mean) * inv * w_in[i] + b_in[i];
  }
}
`;

export const VIT_LINEAR_WGSL = /* wgsl */ `
struct LinParams { rows: u32, in_dim: u32, out_dim: u32, flags: u32 }
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read> b_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> p: LinParams;
fn gelu_approx(v: f32) -> f32 {
  let c = 0.7978845608028654;
  return 0.5 * v * (1.0 + tanh(c * (v + 0.044715 * v * v * v)));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let o = id.x;
  let r = id.y;
  if (o >= p.out_dim || r >= p.rows) { return; }
  let x_base = r * p.in_dim;
  let w_base = o * p.in_dim;
  var acc = b_in[o];
  for (var k = 0u; k < p.in_dim; k++) {
    acc += x_in[x_base + k] * w_in[w_base + k];
  }
  if ((p.flags & 1u) != 0u) { acc = gelu_approx(acc); }
  let out_idx = r * p.out_dim + o;
  if ((p.flags & 2u) != 0u) {
    y_out[out_idx] = y_out[out_idx] + acc;
  } else {
    y_out[out_idx] = acc;
  }
}
`;

export const VIT_ROPE_SPLIT_WGSL = /* wgsl */ `
struct RopeParams { n: u32, n_heads: u32, head_dim: u32, pad0: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> cos_t: array<f32>;
@group(0) @binding(2) var<storage, read> sin_t: array<f32>;
@group(0) @binding(3) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_out: array<f32>;
@group(0) @binding(6) var<uniform> p: RopeParams;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let tok = id.y;
  let h = id.z;
  if (d >= p.head_dim || tok >= p.n || h >= p.n_heads) { return; }
  let embed = p.n_heads * p.head_dim;
  let half = p.head_dim / 2u;
  let partner = select(d - half, d + half, d < half);
  let sign = select(1.0, -1.0, d < half);
  let q_base = tok * 3u * embed + h * p.head_dim;
  let k_base = q_base + embed;
  let v_base = k_base + embed;
  let cs = cos_t[tok * p.head_dim + d];
  let sn = sin_t[tok * p.head_dim + d];
  let dst = (h * p.n + tok) * p.head_dim + d;
  q_out[dst] = qkv[q_base + d] * cs + sign * qkv[q_base + partner] * sn;
  k_out[dst] = qkv[k_base + d] * cs + sign * qkv[k_base + partner] * sn;
  v_out[dst] = qkv[v_base + d];
}
`;

export const VIT_MERGE_HEADS_WGSL = /* wgsl */ `
struct MergeParams { n: u32, n_heads: u32, head_dim: u32, pad0: u32 }
@group(0) @binding(0) var<storage, read> att: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(2) var<uniform> p: MergeParams;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let tok = id.y;
  let h = id.z;
  if (d >= p.head_dim || tok >= p.n || h >= p.n_heads) { return; }
  let src = (h * p.n + tok) * p.head_dim + d;
  let dst = tok * p.n_heads * p.head_dim + h * p.head_dim + d;
  out_buf[dst] = att[src];
}
`;

const EPS_U32 = new Uint32Array(1);
const EPS_F32 = new Float32Array(EPS_U32.buffer);
export function f32Bits(v: number): number {
  EPS_F32[0] = v;
  return EPS_U32[0];
}

/** Build 2D RoPE cos/sin tables [gh * gw, headDim] matching Qwen3VLVision._rope_2d(). */
export function buildVitRope2D(
  gh: number,
  gw: number,
  mergeSize: number,
  headDim: number,
  theta = 10000,
): { cos: Float32Array; sin: Float32Array } {
  const n = gh * gw;
  const rowIds = new Float32Array(n);
  const colIds = new Float32Array(n);
  let idx = 0;
  for (let by = 0; by < gh / mergeSize; by++) {
    for (let bx = 0; bx < gw / mergeSize; bx++) {
      for (let my = 0; my < mergeSize; my++) {
        for (let mx = 0; mx < mergeSize; mx++) {
          rowIds[idx] = by * mergeSize + my;
          colIds[idx] = bx * mergeSize + mx;
          idx++;
        }
      }
    }
  }
  const rotDim = Math.floor(headDim / 2);
  const halfRot = Math.floor(rotDim / 2);
  const invFreq = new Float32Array(halfRot);
  for (let i = 0; i < halfRot; i++) {
    invFreq[i] = 1.0 / theta ** ((2 * i) / rotDim);
  }
  const cos = new Float32Array(n * headDim);
  const sin = new Float32Array(n * headDim);
  for (let p = 0; p < n; p++) {
    const base = p * headDim;
    const r = rowIds[p];
    const c = colIds[p];
    for (let i = 0; i < halfRot; i++) {
      const fr = r * invFreq[i];
      const fc = c * invFreq[i];
      const cfr = Math.cos(fr);
      const sfr = Math.sin(fr);
      const cfc = Math.cos(fc);
      const sfc = Math.sin(fc);
      cos[base + i] = cfr;
      sin[base + i] = sfr;
      cos[base + halfRot + i] = cfc;
      sin[base + halfRot + i] = sfc;
      cos[base + rotDim + i] = cfr;
      sin[base + rotDim + i] = sfr;
      cos[base + rotDim + halfRot + i] = cfc;
      sin[base + rotDim + halfRot + i] = sfc;
    }
  }
  return { cos, sin };
}
