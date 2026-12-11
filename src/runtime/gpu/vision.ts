// src/runtime/gpu/vision.ts (T887.1.1, T887.1.2): Standalone WebGPU ViT encoder runner
// matching src/python/engine/mmproj.py (Qwen3-VL / Qwen3.5-VL / Qwen4-VL vision tower):
// patch embed + 2D RoPE + bidirectional multi-head attention + GELU FFN + 2x2 Spatial Merger MLP,
// with per-layer progress callback and AbortSignal cancellation.
import { VIT_ATTN, VIT_PATCH_EMBED, vitAttnParams, vitPatchParams } from "../shaders/vit.ts";
import { layoutCacheFor, withGpuErrorScope } from "./pipeline-cache.ts";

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
};

const VIT_LAYER_NORM_WGSL = /* wgsl */ `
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

const VIT_LINEAR_WGSL = /* wgsl */ `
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

const VIT_ROPE_SPLIT_WGSL = /* wgsl */ `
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

const VIT_MERGE_HEADS_WGSL = /* wgsl */ `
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
function f32Bits(v: number): number {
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

type GpuLayerBufs = {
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

type VitScratchPool = {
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

/** Standalone WebGPU ViT encoder runner (patch embed -> N blocks -> post LN -> 2x2 Spatial Merger MLP). */
export class WebGpuVisionRunner {
  readonly config: VitConfig;
  private readonly device: GPUDevice;
  private readonly owned: GPUBuffer[] = [];
  private scratch: VitScratchPool | null = null;
  private scratchAllocations = 0;
  private scratchHits = 0;
  private readonly patchPipe: GPUComputePipeline;
  private readonly lnPipe: GPUComputePipeline;
  private readonly linearPipe: GPUComputePipeline;
  private readonly ropeSplitPipe: GPUComputePipeline;
  private readonly attnPipe: GPUComputePipeline;
  private readonly mergePipe: GPUComputePipeline;
  private readonly patchW: GPUBuffer;
  private readonly patchB: GPUBuffer;
  private readonly posEmbed: GPUBuffer;
  private readonly hasPosEmbed: boolean;
  private readonly layers: GpuLayerBufs[];
  private readonly postLnW: GPUBuffer;
  private readonly postLnB: GPUBuffer;
  private readonly mm0W: GPUBuffer;
  private readonly mm0B: GPUBuffer;
  private readonly mm2W: GPUBuffer;
  private readonly mm2B: GPUBuffer;

  constructor(device: GPUDevice, weights: VitWeights) {
    this.device = device;
    this.config = weights.config;
    const mkPipe = (code: string) =>
      device.createComputePipeline({
        layout: layoutCacheFor(device).resolveLayout(code),
        compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      });
    this.patchPipe = mkPipe(VIT_PATCH_EMBED);
    this.lnPipe = mkPipe(VIT_LAYER_NORM_WGSL);
    this.linearPipe = mkPipe(VIT_LINEAR_WGSL);
    this.ropeSplitPipe = mkPipe(VIT_ROPE_SPLIT_WGSL);
    this.attnPipe = mkPipe(VIT_ATTN);
    this.mergePipe = mkPipe(VIT_MERGE_HEADS_WGSL);

    this.patchW = this.uploadF32(weights.patchW);
    this.patchB = this.uploadF32(weights.patchB);
    this.hasPosEmbed = Boolean(weights.posEmbed && weights.posEmbed.length > 0);
    this.posEmbed = this.uploadF32(weights.posEmbed && weights.posEmbed.length > 0 ? weights.posEmbed : new Float32Array(4));
    this.layers = weights.layers.map((lw) => ({
      ln1W: this.uploadF32(lw.ln1W),
      ln1B: this.uploadF32(lw.ln1B),
      qkvW: this.uploadF32(lw.qkvW),
      qkvB: this.uploadF32(lw.qkvB),
      outW: this.uploadF32(lw.outW),
      outB: this.uploadF32(lw.outB),
      ln2W: this.uploadF32(lw.ln2W),
      ln2B: this.uploadF32(lw.ln2B),
      ffnUpW: this.uploadF32(lw.ffnUpW),
      ffnUpB: this.uploadF32(lw.ffnUpB),
      ffnDownW: this.uploadF32(lw.ffnDownW),
      ffnDownB: this.uploadF32(lw.ffnDownB),
    }));
    this.postLnW = this.uploadF32(weights.postLnW);
    this.postLnB = this.uploadF32(weights.postLnB);
    this.mm0W = this.uploadF32(weights.mm0W);
    this.mm0B = this.uploadF32(weights.mm0B);
    this.mm2W = this.uploadF32(weights.mm2W);
    this.mm2B = this.uploadF32(weights.mm2B);
  }

  private uploadF32(data: Float32Array, ephemeral?: GPUBuffer[]): GPUBuffer {
    const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buf = this.device.createBuffer({ size, usage: 0x80 | 0x08 }); // STORAGE | COPY_DST
    const copy = new Float32Array(data.length);
    copy.set(data);
    this.device.queue.writeBuffer(buf, 0, copy);
    if (ephemeral) ephemeral.push(buf);
    else this.owned.push(buf);
    return buf;
  }

  private allocStorage(bytes: number, ephemeral: GPUBuffer[], extraUsage = 0): GPUBuffer {
    const size = Math.max(16, Math.ceil(bytes / 16) * 16);
    const buf = this.device.createBuffer({ size, usage: 0x80 | 0x08 | extraUsage });
    ephemeral.push(buf);
    return buf;
  }

  private uploadUniform(words: Uint32Array<ArrayBuffer>, ephemeral: GPUBuffer[]): GPUBuffer {
    const size = Math.max(16, Math.ceil(words.byteLength / 16) * 16);
    const buf = this.device.createBuffer({ size, usage: 0x40 | 0x08 }); // UNIFORM | COPY_DST
    this.device.queue.writeBuffer(buf, 0, words);
    ephemeral.push(buf);
    return buf;
  }

  private dispatchPass(
    encoder: GPUCommandEncoder,
    pipe: GPUComputePipeline,
    buffers: GPUBuffer[],
    dx: number,
    dy = 1,
    dz = 1,
  ): void {
    const group = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(dx, dy, dz);
    pass.end();
  }

  private writeF32(buf: GPUBuffer, data: Float32Array): void {
    const copy = new Float32Array(data.length);
    copy.set(data);
    this.device.queue.writeBuffer(buf, 0, copy);
  }

  private releaseScratch(): void {
    if (!this.scratch) return;
    for (const buf of this.scratch.all) buf.destroy();
    this.scratch = null;
  }

  /** T908.2.2: Acquire or reuse intermediate tensor GPU scratch buffers keyed by (n, numTokens). */
  private acquireScratch(n: number, numTokens: number, outBytes: number): VitScratchPool {
    if (this.scratch && this.scratch.n === n && this.scratch.numTokens === numTokens && this.scratch.outBytes === outBytes) {
      this.scratchHits += 1;
      return this.scratch;
    }
    this.releaseScratch();
    const { embedDim, nHeads, headDim, ffnDim, eps, mergeSize, projectionDim, patchDim, mergerHiddenDim } = this.config;
    const mergedDim = mergeSize * mergeSize * embedDim;
    const all: GPUBuffer[] = [];
    const bPatches = this.allocStorage(n * patchDim * 4, all);
    const bCos = this.allocStorage(n * headDim * 4, all);
    const bSin = this.allocStorage(n * headDim * 4, all);
    const bX = this.allocStorage(n * embedDim * 4, all);
    const bH = this.allocStorage(n * embedDim * 4, all);
    const bQkv = this.allocStorage(n * 3 * embedDim * 4, all);
    const bQ = this.allocStorage(n * embedDim * 4, all);
    const bK = this.allocStorage(n * embedDim * 4, all);
    const bV = this.allocStorage(n * embedDim * 4, all);
    const bAtt = this.allocStorage(n * embedDim * 4, all);
    const bAttFlat = this.allocStorage(n * embedDim * 4, all);
    const bFfn = this.allocStorage(n * ffnDim * 4, all);
    const bMm0 = this.allocStorage(numTokens * mergerHiddenDim * 4, all);
    const bOut = this.allocStorage(outBytes, all, 0x04); // COPY_SRC
    const bRead = this.device.createBuffer({ size: Math.max(16, Math.ceil(outBytes / 16) * 16), usage: 0x01 | 0x08 }); // MAP_READ | COPY_DST
    all.push(bRead);

    const uPatch = this.uploadUniform(vitPatchParams(n, patchDim, embedDim, this.hasPosEmbed), all);
    const uLn = this.uploadUniform(new Uint32Array([n, embedDim, f32Bits(eps), 0]), all);
    const uQkv = this.uploadUniform(new Uint32Array([n, embedDim, 3 * embedDim, 0]), all);
    const uRope = this.uploadUniform(new Uint32Array([n, nHeads, headDim, 0]), all);
    const uAttn = this.uploadUniform(vitAttnParams(n, nHeads, headDim), all);
    const uOutRes = this.uploadUniform(new Uint32Array([n, embedDim, embedDim, 2]), all);
    const uFfnUp = this.uploadUniform(new Uint32Array([n, embedDim, ffnDim, 1]), all);
    const uFfnDown = this.uploadUniform(new Uint32Array([n, ffnDim, embedDim, 2]), all);
    const uMm0 = this.uploadUniform(new Uint32Array([numTokens, mergedDim, mergerHiddenDim, 1]), all);
    const uMm2 = this.uploadUniform(new Uint32Array([numTokens, mergerHiddenDim, projectionDim, 0]), all);

    this.scratchAllocations += 1;
    this.scratch = {
      n,
      numTokens,
      outBytes,
      all,
      bPatches,
      bCos,
      bSin,
      bX,
      bH,
      bQkv,
      bQ,
      bK,
      bV,
      bAtt,
      bAttFlat,
      bFfn,
      bMm0,
      bOut,
      bRead,
      uPatch,
      uLn,
      uQkv,
      uRope,
      uAttn,
      uOutRes,
      uFfnUp,
      uFfnDown,
      uMm0,
      uMm2,
    };
    return this.scratch;
  }

  /** Inspect GPU scratch pool reuse statistics (T908.2.2). */
  poolStats(): { allocations: number; hits: number; pooledBuffers: number } {
    return {
      allocations: this.scratchAllocations,
      hits: this.scratchHits,
      pooledBuffers: this.scratch ? this.scratch.all.length : 0,
    };
  }

  private encodeLayer(enc: GPUCommandEncoder, lw: GpuLayerBufs, s: VitScratchPool, n: number): void {
    const { embedDim, nHeads, headDim, ffnDim } = this.config;
    this.dispatchPass(enc, this.lnPipe, [s.bX, lw.ln1W, lw.ln1B, s.bH, s.uLn], Math.ceil(n / 64));
    this.dispatchPass(enc, this.linearPipe, [s.bH, lw.qkvW, lw.qkvB, s.bQkv, s.uQkv], Math.ceil((3 * embedDim) / 64), n);
    this.dispatchPass(enc, this.ropeSplitPipe, [s.bQkv, s.bCos, s.bSin, s.bQ, s.bK, s.bV, s.uRope], Math.ceil(headDim / 64), n, nHeads);
    this.dispatchPass(enc, this.attnPipe, [s.bQ, s.bK, s.bV, s.bAtt, s.uAttn], Math.ceil(headDim / 64), n, nHeads);
    this.dispatchPass(enc, this.mergePipe, [s.bAtt, s.bAttFlat, s.uRope], Math.ceil(headDim / 64), n, nHeads);
    this.dispatchPass(enc, this.linearPipe, [s.bAttFlat, lw.outW, lw.outB, s.bX, s.uOutRes], Math.ceil(embedDim / 64), n);
    this.dispatchPass(enc, this.lnPipe, [s.bX, lw.ln2W, lw.ln2B, s.bH, s.uLn], Math.ceil(n / 64));
    this.dispatchPass(enc, this.linearPipe, [s.bH, lw.ffnUpW, lw.ffnUpB, s.bFfn, s.uFfnUp], Math.ceil(ffnDim / 64), n);
    this.dispatchPass(enc, this.linearPipe, [s.bFfn, lw.ffnDownW, lw.ffnDownB, s.bX, s.uFfnDown], Math.ceil(embedDim / 64), n);
  }

  /** Run the full ViT + 2x2 Spatial Merger forward pass on WebGPU and read back [numTokens, projectionDim] f32. */
  async encodePatches(patches: Float32Array, opts: VitRunOptions): Promise<Float32Array> {
    opts.signal?.throwIfAborted();
    const { nLayers, embedDim, headDim, mergeSize, projectionDim, mergerHiddenDim } = this.config;
    const n = opts.gh * opts.gw;
    const mergeFactor = mergeSize * mergeSize;
    const numTokens = Math.floor(n / mergeFactor);
    const outBytes = numTokens * projectionDim * 4;
    const { cos, sin } = buildVitRope2D(opts.gh, opts.gw, mergeSize, headDim, opts.ropeTheta ?? 10000);

    const s = await withGpuErrorScope(this.device, "vision ViT encode", () => {
      const pool = this.acquireScratch(n, numTokens, outBytes);
      this.writeF32(pool.bPatches, patches);
      this.writeF32(pool.bCos, cos);
      this.writeF32(pool.bSin, sin);

      // T908.2.1: Consolidate patch embed + all ViT blocks + post-LN + 2x2 Spatial Merger into
      // a single command encoder submit by default when per-layer progress is not requested.
      const useSingleSubmit = opts.singleSubmit ?? !opts.onProgress;
      if (useSingleSubmit) {
        const enc = this.device.createCommandEncoder();
        this.dispatchPass(enc, this.patchPipe, [pool.bPatches, this.patchW, this.patchB, this.posEmbed, pool.bX, pool.uPatch], Math.ceil(embedDim / 64), n);
        for (let i = 0; i < nLayers; i++) {
          this.encodeLayer(enc, this.layers[i], pool, n);
        }
        this.dispatchPass(enc, this.lnPipe, [pool.bX, this.postLnW, this.postLnB, pool.bH, pool.uLn], Math.ceil(n / 64));
        this.dispatchPass(enc, this.linearPipe, [pool.bH, this.mm0W, this.mm0B, pool.bMm0, pool.uMm0], Math.ceil(mergerHiddenDim / 64), numTokens);
        this.dispatchPass(enc, this.linearPipe, [pool.bMm0, this.mm2W, this.mm2B, pool.bOut, pool.uMm2], Math.ceil(projectionDim / 64), numTokens);
        enc.copyBufferToBuffer(pool.bOut, 0, pool.bRead, 0, outBytes);
        this.device.queue.submit([enc.finish()]);
        opts.onProgress?.(nLayers, nLayers);
      } else {
      // Per-layer submissions (enables responsive progress reporting & AbortSignal cancellation)
      {
        const enc = this.device.createCommandEncoder();
        this.dispatchPass(enc, this.patchPipe, [pool.bPatches, this.patchW, this.patchB, this.posEmbed, pool.bX, pool.uPatch], Math.ceil(embedDim / 64), n);
        this.device.queue.submit([enc.finish()]);
      }
      for (let i = 0; i < nLayers; i++) {
        opts.signal?.throwIfAborted();
        const enc = this.device.createCommandEncoder();
        this.encodeLayer(enc, this.layers[i], pool, n);
        this.device.queue.submit([enc.finish()]);
        opts.onProgress?.(i + 1, nLayers);
      }
      opts.signal?.throwIfAborted();
      {
        const enc = this.device.createCommandEncoder();
        this.dispatchPass(enc, this.lnPipe, [pool.bX, this.postLnW, this.postLnB, pool.bH, pool.uLn], Math.ceil(n / 64));
        this.dispatchPass(enc, this.linearPipe, [pool.bH, this.mm0W, this.mm0B, pool.bMm0, pool.uMm0], Math.ceil(mergerHiddenDim / 64), numTokens);
        this.dispatchPass(enc, this.linearPipe, [pool.bMm0, this.mm2W, this.mm2B, pool.bOut, pool.uMm2], Math.ceil(projectionDim / 64), numTokens);
        enc.copyBufferToBuffer(pool.bOut, 0, pool.bRead, 0, outBytes);
        this.device.queue.submit([enc.finish()]);
      }
    }
      return pool;
    });

    await s.bRead.mapAsync(1); // GPUMapMode.READ
    const result = new Float32Array(s.bRead.getMappedRange(0, outBytes).slice(0));
    s.bRead.unmap();
    return result;
  }

  /** Destroy all persistent GPU weight buffers and pooled scratch buffers owned by this runner. */
  destroy(): void {
    this.releaseScratch();
    for (const buf of this.owned) buf.destroy();
    this.owned.length = 0;
  }
}

/** Pure-TS CPU reference of the full ViT + 2x2 Spatial Merger forward pass (mirrors engine/mmproj.py). */
export function encodeVitLikeCpu(patches: Float32Array, weights: VitWeights, opts: VitRunOptions): Float32Array {
  const { nLayers, embedDim, nHeads, headDim, ffnDim, eps, mergeSize, projectionDim, patchDim, mergerHiddenDim } = weights.config;
  const n = opts.gh * opts.gw;
  const mergeFactor = mergeSize * mergeSize;
  const numTokens = Math.floor(n / mergeFactor);
  const mergedDim = mergeFactor * embedDim;

  const gelu = (v: number) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));
  const ln = (src: Float32Array, w: Float32Array, b: Float32Array, rows: number, dim: number) => {
    const out = new Float32Array(rows * dim);
    for (let r = 0; r < rows; r++) {
      const base = r * dim;
      let mean = 0;
      for (let i = 0; i < dim; i++) mean += src[base + i];
      mean /= dim;
      let vsum = 0;
      for (let i = 0; i < dim; i++) {
        const d = src[base + i] - mean;
        vsum += d * d;
      }
      const inv = 1 / Math.sqrt(vsum / dim + eps);
      for (let i = 0; i < dim; i++) out[base + i] = (src[base + i] - mean) * inv * w[i] + b[i];
    }
    return out;
  };
  const linear = (src: Float32Array, w: Float32Array, b: Float32Array, rows: number, inDim: number, outDim: number, useGelu = false, res?: Float32Array) => {
    const out = res ? new Float32Array(res) : new Float32Array(rows * outDim);
    for (let r = 0; r < rows; r++) {
      const xBase = r * inDim;
      const oBase = r * outDim;
      for (let o = 0; o < outDim; o++) {
        const wBase = o * inDim;
        let acc = b[o];
        for (let k = 0; k < inDim; k++) acc += src[xBase + k] * w[wBase + k];
        if (useGelu) acc = gelu(acc);
        out[oBase + o] = res ? out[oBase + o] + acc : acc;
      }
    }
    return out;
  };

  let x = linear(patches, weights.patchW, weights.patchB, n, patchDim, embedDim);
  if (weights.posEmbed) {
    for (let i = 0; i < x.length; i++) x[i] += weights.posEmbed[i];
  }
  const { cos, sin } = buildVitRope2D(opts.gh, opts.gw, mergeSize, headDim, opts.ropeTheta ?? 10000);
  const scale = 1 / Math.sqrt(headDim);
  const half = Math.floor(headDim / 2);

  for (let i = 0; i < nLayers; i++) {
    opts.signal?.throwIfAborted();
    const lw = weights.layers[i];
    const h = ln(x, lw.ln1W, lw.ln1B, n, embedDim);
    const qkv = linear(h, lw.qkvW, lw.qkvB, n, embedDim, 3 * embedDim);
    const q = new Float32Array(n * embedDim);
    const k = new Float32Array(n * embedDim);
    const v = new Float32Array(n * embedDim);
    for (let hd = 0; hd < nHeads; hd++) {
      for (let tok = 0; tok < n; tok++) {
        const qBase = tok * 3 * embedDim + hd * headDim;
        const kBase = qBase + embedDim;
        const vBase = kBase + embedDim;
        const dstBase = (hd * n + tok) * headDim;
        for (let d = 0; d < headDim; d++) {
          const partner = d < half ? d + half : d - half;
          const sign = d < half ? -1 : 1;
          const cs = cos[tok * headDim + d];
          const sn = sin[tok * headDim + d];
          q[dstBase + d] = qkv[qBase + d] * cs + sign * qkv[qBase + partner] * sn;
          k[dstBase + d] = qkv[kBase + d] * cs + sign * qkv[kBase + partner] * sn;
          v[dstBase + d] = qkv[vBase + d];
        }
      }
    }
    const attFlat = new Float32Array(n * embedDim);
    const scores = new Float32Array(n);
    for (let hd = 0; hd < nHeads; hd++) {
      const hBase = hd * n * headDim;
      for (let qi = 0; qi < n; qi++) {
        const qBase = hBase + qi * headDim;
        let maxS = -Infinity;
        for (let j = 0; j < n; j++) {
          const kBase = hBase + j * headDim;
          let dot = 0;
          for (let d = 0; d < headDim; d++) dot += q[qBase + d] * k[kBase + d];
          const s = dot * scale;
          scores[j] = s;
          if (s > maxS) maxS = s;
        }
        let sum = 0;
        for (let j = 0; j < n; j++) {
          scores[j] = Math.exp(scores[j] - maxS);
          sum += scores[j];
        }
        const inv = sum > 0 ? 1 / sum : 0;
        const outBase = qi * embedDim + hd * headDim;
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let j = 0; j < n; j++) acc += scores[j] * inv * v[hBase + j * headDim + d];
          attFlat[outBase + d] = acc;
        }
      }
    }
    x = linear(attFlat, lw.outW, lw.outB, n, embedDim, embedDim, false, x);
    const h2 = ln(x, lw.ln2W, lw.ln2B, n, embedDim);
    const ffn = linear(h2, lw.ffnUpW, lw.ffnUpB, n, embedDim, ffnDim, true);
    x = linear(ffn, lw.ffnDownW, lw.ffnDownB, n, ffnDim, embedDim, false, x);
    opts.onProgress?.(i + 1, nLayers);
  }

  const xNorm = ln(x, weights.postLnW, weights.postLnB, n, embedDim);
  const mmHidden = linear(xNorm, weights.mm0W, weights.mm0B, numTokens, mergedDim, mergerHiddenDim, true);
  return linear(mmHidden, weights.mm2W, weights.mm2B, numTokens, mergerHiddenDim, projectionDim);
}
