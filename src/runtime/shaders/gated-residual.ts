// shaders/gated-residual.ts (T838.2.2): WGSL shader exports and uniform packers for Gated Residuals.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

const GATED_RESIDUAL_MAX_U32 = 0xffff_ffff;

function assertPositiveU32(value: number, name: string): void {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > GATED_RESIDUAL_MAX_U32) {
    throw new Error(`gated-residual: ${name} must be a positive u32 integer, got ${value}`);
  }
}

export const GATED_RESIDUAL_MIX = WGSL_MODULES.gated_residual;
export const ERGO_PER_DIM_RESIDUAL = WGSL_MODULES.ergo_residual;

export function gatedResidualParams(dim: number, streams: number): Uint32Array<ArrayBuffer> {
  assertPositiveU32(dim, "dim");
  assertPositiveU32(streams, "streams");
  if (dim * streams > GATED_RESIDUAL_MAX_U32) {
    throw new Error(`gated-residual: dim * streams (${dim * streams}) exceeds u32 index limit`);
  }
  return new Uint32Array([dim, streams, 0, 0]);
}

export function ergoResidualParams(dim: number, eps: number, useSigmoid: boolean): Uint8Array<ArrayBuffer> {
  assertPositiveU32(dim, "dim");
  if (typeof eps !== "number" || !Number.isFinite(eps) || eps <= 0) {
    throw new Error(`gated-residual: eps must be a positive finite number, got ${eps}`);
  }
  if (typeof useSigmoid !== "boolean") {
    throw new Error(`gated-residual: useSigmoid must be a boolean, got ${typeof useSigmoid}`);
  }
  const out = new ArrayBuffer(16);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = useSigmoid ? 1 : 0;
  f32[2] = eps;
  u32[3] = 0;
  return new Uint8Array(out);
}

/** T3139.2.3: Qwen4 4-stream low-rank Hyper-Connection mix (per-stream RMSNorm + low-rank SiLU down + optional inject + sigmoid-gated up + stream mean). */
export const HYPER_CONNECTION_MIX = /* wgsl */ `
struct HyperConnectionMixParams {
  num_streams: u32,
  dim: u32,
  rank: u32,
  has_inject: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> streams: array<f32>;
@group(0) @binding(1) var<storage, read> hc_norm: array<f32>;
@group(0) @binding(2) var<storage, read> hc_down_inject: array<f32>;
@group(0) @binding(3) var<storage, read> hc_up: array<f32>;
@group(0) @binding(4) var<storage, read_write> mixed_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> inject_out: array<f32>;
@group(0) @binding(6) var<uniform> p: HyperConnectionMixParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let hc_dim = p.num_streams * p.dim;
  let inv_s = 1.0 / f32(p.num_streams);

  // Compute optional inject weights on the first num_streams threads
  if (p.has_inject != 0u && d < p.num_streams) {
    let row = (p.rank + d) * hc_dim;
    var acc = 0.0;
    for (var s = 0u; s < p.num_streams; s++) {
      let s_off = s * p.dim;
      var ss = 0.0;
      for (var k = 0u; k < p.dim; k++) {
        let v = streams[s_off + k];
        ss += v * v;
      }
      let inv_rms = inverseSqrt(ss / f32(p.dim) + p.eps);
      for (var k = 0u; k < p.dim; k++) {
        let n_val = streams[s_off + k] * inv_rms * hc_norm[s_off + k];
        acc += hc_down_inject[row + s_off + k] * n_val;
      }
    }
    let scaled = acc * inv_s;
    inject_out[d] = 2.0 / (1.0 + exp(clamp(-scaled, -80.0, 80.0)));
  }

  if (d >= p.dim) { return; }

  // Precompute per-stream inverse RMS for this thread
  var inv_rms_s: array<f32, 16>;
  for (var s = 0u; s < p.num_streams; s++) {
    let s_off = s * p.dim;
    var ss = 0.0;
    for (var k = 0u; k < p.dim; k++) {
      let v = streams[s_off + k];
      ss += v * v;
    }
    inv_rms_s[s] = inverseSqrt(ss / f32(p.dim) + p.eps);
  }

  // Accumulate stream-mean sigmoid-gated up-projection for feature d
  var mixed_acc = 0.0;
  for (var s = 0u; s < p.num_streams; s++) {
    let idx = s * p.dim + d;
    let up_row = idx * p.rank;
    var up_acc = 0.0;
    for (var r = 0u; r < p.rank; r++) {
      let down_row = r * hc_dim;
      var down_acc = 0.0;
      for (var s2 = 0u; s2 < p.num_streams; s2++) {
        let s2_off = s2 * p.dim;
        let ir = inv_rms_s[s2];
        for (var k = 0u; k < p.dim; k++) {
          let n_val = streams[s2_off + k] * ir * hc_norm[s2_off + k];
          down_acc += hc_down_inject[down_row + s2_off + k] * n_val;
        }
      }
      let scaled = down_acc * inv_s;
      let down_silu = scaled / (1.0 + exp(clamp(-scaled, -80.0, 80.0)));
      up_acc += hc_up[up_row + r] * down_silu;
    }
    let gate = 1.0 / (1.0 + exp(clamp(-up_acc, -80.0, 80.0)));
    let n_d = streams[idx] * inv_rms_s[s] * hc_norm[idx];
    mixed_acc += gate * n_d;
  }
  mixed_out[d] = mixed_acc * inv_s;
}
`;

/** T3139.2.3: Qwen4 Hyper-Connection stream injection: streams_out[s, d] = streams_in[s, d] + inject[s] * sublayer_out[d]. */
export const HYPER_CONNECTION_COMBINE = /* wgsl */ `
struct HyperConnectionCombineParams {
  num_streams: u32,
  dim: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<storage, read> streams_in: array<f32>;
@group(0) @binding(1) var<storage, read> sublayer_out: array<f32>;
@group(0) @binding(2) var<storage, read> inject_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> streams_out: array<f32>;
@group(0) @binding(4) var<uniform> p: HyperConnectionCombineParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let d = id.x;
  let s = id.y;
  if (d >= p.dim || s >= p.num_streams) { return; }
  let idx = s * p.dim + d;
  streams_out[idx] = streams_in[idx] + inject_in[s] * sublayer_out[d];
}
`;

/** T3139.2.3: Qwen4 N-gram PLE conditional memory step matching `qwen4PleStepCpu`. */
export const NGRAM_PLE_STEP = /* wgsl */ `
struct NgramPleParams {
  dim: u32,
  v_dim: u32,
  embed_dim: u32,
  conv_kernel: u32,
  eps: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> ple_emb: array<f32>;
@group(0) @binding(2) var<storage, read> ple_kv: array<f32>;
@group(0) @binding(3) var<storage, read> ple_conv1d: array<f32>;
@group(0) @binding(4) var<storage, read> ple_norms: array<f32>;
@group(0) @binding(5) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(7) var<uniform> p: NgramPleParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  if (idx >= p.dim) { return; }
  let s = idx / p.v_dim;
  let d = idx % p.v_dim;
  let s_off = s * p.v_dim;
  let key_bytes = p.dim * p.embed_dim;

  // 1. Per-stream RMSNorm of hidden (q) and kRaw = ple_key * ple_emb, then dot -> sigmoid gate
  var q_ss = 0.0;
  var k_ss = 0.0;
  for (var j = 0u; j < p.v_dim; j++) {
    let qv = hidden[s_off + j];
    q_ss += qv * qv;
    let k_row = (s_off + j) * p.embed_dim;
    var kv = 0.0;
    for (var e = 0u; e < p.embed_dim; e++) {
      kv += ple_kv[k_row + e] * ple_emb[e];
    }
    k_ss += kv * kv;
  }
  let inv_q = inverseSqrt(q_ss / f32(p.v_dim) + p.eps);
  let inv_k = inverseSqrt(k_ss / f32(p.v_dim) + p.eps);

  var dot = 0.0;
  for (var j = 0u; j < p.v_dim; j++) {
    let q_normed = hidden[s_off + j] * inv_q * ple_norms[s_off + j];
    let k_row = (s_off + j) * p.embed_dim;
    var kv = 0.0;
    for (var e = 0u; e < p.embed_dim; e++) {
      kv += ple_kv[k_row + e] * ple_emb[e];
    }
    let k_normed = kv * inv_k * ple_norms[p.dim + s_off + j];
    dot += q_normed * k_normed;
  }
  let score = clamp(dot * inverseSqrt(f32(p.v_dim)), -60.0, 60.0);
  let gate = 1.0 / (1.0 + exp(-score));

  // 2. Compute vBase[d] and gv[idx]
  let v_row = key_bytes + d * p.embed_dim;
  var v_val = 0.0;
  for (var e = 0u; e < p.embed_dim; e++) {
    v_val += ple_kv[v_row + e] * ple_emb[e];
  }
  let gv_idx = gate * v_val;

  // 3. Causal depthwise conv1d across stream elements for stream RMSNorm
  let state_taps = p.conv_kernel - 1u;
  var conv_ss = 0.0;
  var conv_self = 0.0;
  for (var j = 0u; j < p.v_dim; j++) {
    let ch = s_off + j;
    let vj_row = key_bytes + j * p.embed_dim;
    var vj_val = 0.0;
    for (var e = 0u; e < p.embed_dim; e++) {
      vj_val += ple_kv[vj_row + e] * ple_emb[e];
    }
    let gv_j = gate * vj_val;
    var c_val = 0.0;
    for (var tap = 0u; tap < state_taps; tap++) {
      c_val += ple_conv1d[tap * p.dim + ch] * conv_state[tap * p.dim + ch];
    }
    c_val += ple_conv1d[state_taps * p.dim + ch] * gv_j;
    conv_ss += c_val * c_val;
    if (j == d) { conv_self = c_val; }
  }
  let inv_c = inverseSqrt(conv_ss / f32(p.v_dim) + p.eps);
  let conv_normed = conv_self * inv_c * ple_norms[2u * p.dim + idx];
  let clipped = clamp(conv_normed, -60.0, 60.0);
  let act = conv_normed / (1.0 + exp(-clipped));

  // 4. Shift conv_state in place for channel idx and write output
  if (state_taps > 0u) {
    for (var tap = 0u; tap + 1u < state_taps; tap++) {
      conv_state[tap * p.dim + idx] = conv_state[(tap + 1u) * p.dim + idx];
    }
    conv_state[(state_taps - 1u) * p.dim + idx] = gv_idx;
  }
  out_buf[idx] = hidden[idx] + gv_idx + act;
}
`;

export function hyperConnectionMixParams(
  numStreams: number,
  dim: number,
  rank: number,
  eps: number,
  hasInject: boolean,
): Uint8Array<ArrayBuffer> {
  assertPositiveU32(numStreams, "numStreams");
  if (numStreams > 16) throw new Error(`gated-residual: numStreams (${numStreams}) exceeds shader limit 16`);
  assertPositiveU32(dim, "dim");
  assertPositiveU32(rank, "rank");
  if (typeof eps !== "number" || !Number.isFinite(eps) || eps <= 0) {
    throw new Error(`gated-residual: eps must be a positive finite number, got ${eps}`);
  }
  const out = new ArrayBuffer(32);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = numStreams;
  u32[1] = dim;
  u32[2] = rank;
  u32[3] = hasInject ? 1 : 0;
  f32[4] = eps;
  u32[5] = 0;
  u32[6] = 0;
  u32[7] = 0;
  return new Uint8Array(out);
}

export function hyperConnectionCombineParams(numStreams: number, dim: number): Uint32Array<ArrayBuffer> {
  assertPositiveU32(numStreams, "numStreams");
  assertPositiveU32(dim, "dim");
  return new Uint32Array([numStreams, dim, 0, 0]);
}

export function ngramPleStepParams(
  dim: number,
  vDim: number,
  embedDim: number,
  convKernel: number,
  eps = 1e-6,
): Uint8Array<ArrayBuffer> {
  assertPositiveU32(dim, "dim");
  assertPositiveU32(vDim, "vDim");
  if (dim % vDim !== 0) {
    throw new Error(`gated-residual: vDim (${vDim}) must divide dim (${dim})`);
  }
  assertPositiveU32(embedDim, "embedDim");
  assertPositiveU32(convKernel, "convKernel");
  if (typeof eps !== "number" || !Number.isFinite(eps) || eps <= 0) {
    throw new Error(`gated-residual: eps must be a positive finite number, got ${eps}`);
  }
  const out = new ArrayBuffer(32);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = vDim;
  u32[2] = embedDim;
  u32[3] = convKernel;
  f32[4] = eps;
  u32[5] = 0;
  u32[6] = 0;
  u32[7] = 0;
  return new Uint8Array(out);
}
