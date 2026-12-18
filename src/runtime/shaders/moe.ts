// shaders/moe.ts (T836.4.1, T1841): Sparse MoE WGSL shaders (router + Top-K selection, active expert gate/up,
// and active expert down + weighted accumulate) plus uniform builders and CPU reference helper.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const MOE_ROUTER_TOPK = WGSL_MODULES.moe;
export const ERGO_MOE_ROUTER_TOPK = WGSL_MODULES.ergo_moe;
export const MOE_INDIRECT_ARGS = WGSL_MODULES.moe_indirect_args;
export const MOE_INDIRECT_GATE_UP_OFFSET = 0;
export const MOE_INDIRECT_DOWN_ACCUM_OFFSET = 16;
export const MOE_INDIRECT_BUFFER_BYTES = 32;

export type MoeActivation = "silu" | "gelu" | "relu2" | "gpt_oss_swiglu";

export const GPT_OSS_SWIGLU_ALPHA = 1.702;

const MOE_MAX_U32 = 0xffff_ffff;
const VALID_ACTIVATIONS: readonly string[] = ["silu", "gelu", "gelu_erf", "relu2", "gpt_oss_swiglu"] as const;

function assertU32(value: number, label: string, min = 0): void {
  if (!Number.isSafeInteger(value) || value < min || value > MOE_MAX_U32) {
    throw new Error(`Invalid MoE uniform ${label}: expected integer in [${min}, ${MOE_MAX_U32}], got ${String(value)}.`);
  }
}

/** WGSL shader: active expert SwiGLU/GeGLU gate & up projections for selected Top-K experts. */
export function moeExpertGateUpShader({ activation }: { activation: MoeActivation }): string {
  if (typeof activation !== "string" || !VALID_ACTIVATIONS.includes(activation)) {
    throw new Error(`Unsupported MoE activation: ${String(activation)}.`);
  }
  const actExpr =
    activation === "gpt_oss_swiglu"
      ? "let gc = min(g, p.swiglu_limit); let uc = clamp(u, -p.swiglu_limit, p.swiglu_limit); let out_v = (uc + 1.0) * gc / (1.0 + exp(clamp(-p.swiglu_alpha * gc, -80.0, 80.0)));"
      : activation === "relu2"
        ? "let r = max(g, 0.0); let out_v = r * r * u;"
        : activation === "gelu"
          ? "let out_v = 0.5 * g * (1.0 + tanh(0.79788456 * (g + 0.044715 * g * g * g))) * u;"
          : "let out_v = (g / (1.0 + exp(-g))) * u;";
  return /* wgsl */ `
struct MoeExpertParams {
  dim: u32,
  expert_dim: u32,
  experts: u32,
  top_k: u32,
  layer_stride: u32,
  x_stride: u32,
  tokens: u32,
  layer: u32,
  has_bias: u32,
  swiglu_limit: f32,
  swiglu_alpha: f32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w1: array<f32>;
@group(0) @binding(2) var<storage, read> w3: array<f32>;
@group(0) @binding(3) var<storage, read> topk_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> hidden_out: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeExpertParams;
@group(0) @binding(6) var<storage, read> b1: array<f32>;
@group(0) @binding(7) var<storage, read> b3: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let slot_tok = id.y;
  let total_slots = p.tokens * p.top_k;
  if (row >= p.expert_dim || slot_tok >= total_slots) { return; }
  let token = slot_tok / p.top_k;
  let eid = topk_idx[slot_tok];
  let x_base = token * p.x_stride;
  let exp_base = (p.layer * p.experts + eid) * p.expert_dim * p.dim + row * p.dim;
  var g = 0.0;
  var u = 0.0;
  for (var i = 0u; i < p.dim; i++) {
    let xv = x_in[x_base + i];
    g += w1[exp_base + i] * xv;
    u += w3[exp_base + i] * xv;
  }
  if (p.has_bias != 0u) {
    let b_idx = (p.layer * p.experts + eid) * p.expert_dim + row;
    g += b1[b_idx];
    u += b3[b_idx];
  }
  ${actExpr}
  hidden_out[slot_tok * p.expert_dim + row] = out_v;
}
`;
}

/** WGSL shader: active expert down projection + weighted accumulation across Top-K slots into out. */
export const MOE_EXPERT_DOWN_ACCUM = /* wgsl */ `
struct MoeDownParams {
  dim: u32,
  expert_dim: u32,
  experts: u32,
  top_k: u32,
  out_stride: u32,
  add_residual: u32,
  tokens: u32,
  layer: u32,
  has_bias: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> hidden_in: array<f32>;
@group(0) @binding(1) var<storage, read> w2: array<f32>;
@group(0) @binding(2) var<storage, read> topk_idx: array<u32>;
@group(0) @binding(3) var<storage, read> topk_weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeDownParams;
@group(0) @binding(6) var<storage, read> b2: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let token = id.y;
  if (row >= p.dim || token >= p.tokens) { return; }
  var total = 0.0;
  let slot_base = token * p.top_k;
  for (var k = 0u; k < p.top_k; k++) {
    let slot = slot_base + k;
    let eid = topk_idx[slot];
    let weight = topk_weight[slot];
    let h_base = slot * p.expert_dim;
    let w_base = (p.layer * p.experts + eid) * p.dim * p.expert_dim + row * p.expert_dim;
    var acc = 0.0;
    for (var i = 0u; i < p.expert_dim; i++) {
      acc += w2[w_base + i] * hidden_in[h_base + i];
    }
    if (p.has_bias != 0u) {
      acc += b2[(p.layer * p.experts + eid) * p.dim + row];
    }
    total += weight * acc;
  }
  let out_idx = token * p.out_stride + row;
  if (p.add_residual != 0u) {
    out_buf[out_idx] = out_buf[out_idx] + total;
  } else {
    out_buf[out_idx] = total;
  }
}
`;

export function moeRouterParams(
  dim: number,
  experts: number,
  topK: number,
  normTopK: boolean,
  layerOffset: number,
  xStride: number,
  tokens: number,
  hasBias = false,
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(layerOffset, "layerOffset", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  return new Uint32Array([dim, experts, topK, normTopK ? 1 : 0, layerOffset, xStride, tokens, hasBias ? 1 : 0]);
}

export function ergoMoeRouterParams(
  dim: number,
  experts: number,
  topK: number,
  normTopK: boolean,
  layerOffset: number,
  xStride: number,
  tokens: number,
  hasBias: boolean,
  scalingFactor: number,
): Uint8Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(layerOffset, "layerOffset", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  if (!Number.isFinite(scalingFactor)) {
    throw new Error(`Invalid MoE uniform scalingFactor: expected finite number, got ${String(scalingFactor)}.`);
  }
  const out = new ArrayBuffer(48);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = experts;
  u32[2] = topK;
  u32[3] = normTopK ? 1 : 0;
  u32[4] = layerOffset;
  u32[5] = xStride;
  u32[6] = tokens;
  u32[7] = hasBias ? 1 : 0;
  f32[8] = scalingFactor;
  return new Uint8Array(out);
}

export function moeExpertParams(
  dim: number,
  expertDim: number,
  experts: number,
  topK: number,
  layerStride: number,
  xStride: number,
  tokens: number,
  layer: number,
  hasBias = false,
  swigluLimit = 7.0,
  swigluAlpha = GPT_OSS_SWIGLU_ALPHA,
): Uint8Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(expertDim, "expertDim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(layerStride, "layerStride", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  if (!Number.isFinite(swigluLimit) || swigluLimit <= 0) {
    throw new Error(`Invalid MoE uniform swigluLimit: expected positive finite number, got ${String(swigluLimit)}.`);
  }
  if (!Number.isFinite(swigluAlpha) || swigluAlpha <= 0) {
    throw new Error(`Invalid MoE uniform swigluAlpha: expected positive finite number, got ${String(swigluAlpha)}.`);
  }
  const out = new ArrayBuffer(48);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = expertDim;
  u32[2] = experts;
  u32[3] = topK;
  u32[4] = layerStride;
  u32[5] = xStride;
  u32[6] = tokens;
  u32[7] = layer;
  u32[8] = hasBias ? 1 : 0;
  f32[9] = swigluLimit;
  f32[10] = swigluAlpha;
  u32[11] = 0;
  return new Uint8Array(out);
}

export function moeDownParams(
  dim: number,
  expertDim: number,
  experts: number,
  topK: number,
  outStride: number,
  addResidual: boolean,
  tokens: number,
  layer: number,
  hasBias = false,
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(expertDim, "expertDim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(outStride, "outStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  return new Uint32Array([dim, expertDim, experts, topK, outStride, addResidual ? 1 : 0, tokens, layer, hasBias ? 1 : 0, 0, 0, 0]);
}

/** CPU reference matching MOE_ROUTER_TOPK softmax + deterministic Top-K + optional norm_topk. */
export function moeRouteLikeCpu(
  logits: Float32Array,
  topK: number,
  normTopK: boolean,
  bias?: Float32Array | null,
): { indices: Uint32Array<ArrayBuffer>; weights: Float32Array<ArrayBuffer> } {
  const n = logits.length;
  if (n === 0) {
    throw new Error("moeRouteLikeCpu requires at least one expert logit.");
  }
  if (!Number.isSafeInteger(topK) || topK < 1 || topK > n) {
    throw new Error(`Invalid moeRouteLikeCpu topK (${String(topK)}): expected integer in [1, ${n}].`);
  }
  if (bias && bias.length !== n) {
    throw new Error(`Invalid moeRouteLikeCpu bias length (${bias.length}): expected ${n}.`);
  }
  const eff = new Float32Array(n);
  for (let e = 0; e < n; e++) {
    if (!Number.isFinite(logits[e])) {
      throw new Error(`Invalid moeRouteLikeCpu logit at index ${e}: expected finite number, got ${String(logits[e])}.`);
    }
    let v = logits[e];
    if (bias) {
      if (!Number.isFinite(bias[e])) {
        throw new Error(`Invalid moeRouteLikeCpu bias at index ${e}: expected finite number, got ${String(bias[e])}.`);
      }
      v += bias[e];
    }
    eff[e] = v;
  }
  const probs = new Float32Array(n);
  let maxV = eff[0];
  for (let e = 1; e < n; e++) if (eff[e] > maxV) maxV = eff[e];
  let sum = 0;
  for (let e = 0; e < n; e++) {
    const p = Math.exp(eff[e] - maxV);
    probs[e] = p;
    sum += p;
  }
  const invSum = sum > 0 ? 1 / sum : 0;
  for (let e = 0; e < n; e++) probs[e] *= invSum;
  const indices = new Uint32Array(topK);
  const weights = new Float32Array(topK);
  let wSum = 0;
  for (let k = 0; k < topK; k++) {
    let bestE = 0;
    let bestP = -1;
    for (let e = 0; e < n; e++) {
      if (probs[e] > bestP) {
        bestP = probs[e];
        bestE = e;
      }
    }
    indices[k] = bestE;
    weights[k] = bestP;
    probs[bestE] = -2;
    wSum += bestP;
  }
  if (normTopK && wSum > 0) {
    for (let k = 0; k < topK; k++) weights[k] /= wSum;
  }
  return { indices, weights };
}

/** T3139.2.2: WGSL shader for MoE shared expert gate & up projection with configurable gated activation. */
export function moeSharedExpertGateUpShader({ activation }: { activation: MoeActivation }): string {
  if (typeof activation !== "string" || !VALID_ACTIVATIONS.includes(activation)) {
    throw new Error(`Unsupported MoE shared expert activation: ${String(activation)}.`);
  }
  const actExpr =
    activation === "gpt_oss_swiglu"
      ? "let gc = min(g, p.swiglu_limit); let uc = clamp(u, -p.swiglu_limit, p.swiglu_limit); let out_v = (uc + 1.0) * gc / (1.0 + exp(clamp(-p.swiglu_alpha * gc, -80.0, 80.0)));"
      : activation === "relu2"
        ? "let r = max(g, 0.0); let out_v = r * r * u;"
        : activation === "gelu"
          ? "let out_v = 0.5 * g * (1.0 + tanh(0.79788456 * (g + 0.044715 * g * g * g))) * u;"
          : "let out_v = (g / (1.0 + exp(clamp(-g, -80.0, 80.0)))) * u;";
  return /* wgsl */ `
struct MoeSharedGateUpParams {
  dim: u32,
  shared_dim: u32,
  x_stride: u32,
  tokens: u32,
  layer: u32,
  swiglu_limit: f32,
  swiglu_alpha: f32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> sw1: array<f32>;
@group(0) @binding(2) var<storage, read> sw3: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden_out: array<f32>;
@group(0) @binding(4) var<uniform> p: MoeSharedGateUpParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let token = id.y;
  if (row >= p.shared_dim || token >= p.tokens) { return; }
  let x_base = token * p.x_stride;
  let w_base = (p.layer * p.shared_dim + row) * p.dim;
  var g = 0.0;
  var u = 0.0;
  for (var i = 0u; i < p.dim; i++) {
    let xv = x_in[x_base + i];
    g += sw1[w_base + i] * xv;
    u += sw3[w_base + i] * xv;
  }
  ${actExpr}
  hidden_out[token * p.shared_dim + row] = out_v;
}
`;
}

/** T3139.2.2: WGSL shader for MoE shared expert down projection + optional sigmoid gate accumulation into out_buf. */
export const MOE_SHARED_EXPERT_DOWN_ACCUM = /* wgsl */ `
struct MoeSharedDownParams {
  dim: u32,
  shared_dim: u32,
  x_stride: u32,
  out_stride: u32,
  tokens: u32,
  layer: u32,
  has_shared_gate: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> hidden_in: array<f32>;
@group(0) @binding(1) var<storage, read> sw2: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read> shared_gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeSharedDownParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let token = id.y;
  if (row >= p.dim || token >= p.tokens) { return; }
  let h_base = token * p.shared_dim;
  let w_base = (p.layer * p.dim + row) * p.shared_dim;
  var acc = 0.0;
  for (var i = 0u; i < p.shared_dim; i++) {
    acc += sw2[w_base + i] * hidden_in[h_base + i];
  }
  if (p.has_shared_gate != 0u) {
    let g_base = p.layer * p.dim;
    let x_base = token * p.x_stride;
    var g_dot = 0.0;
    for (var j = 0u; j < p.dim; j++) {
      g_dot += shared_gate[g_base + j] * x_in[x_base + j];
    }
    let gate = 1.0 / (1.0 + exp(clamp(-g_dot, -80.0, 80.0)));
    acc *= gate;
  }
  let out_idx = token * p.out_stride + row;
  out_buf[out_idx] = out_buf[out_idx] + acc;
}
`;

/** Pack uniform parameters for `moeSharedExpertGateUpShader` (32 bytes). */
export function moeSharedGateUpParams(
  dim: number,
  sharedDim: number,
  xStride: number,
  tokens = 1,
  layer = 0,
  swigluLimit = 7.0,
  swigluAlpha = GPT_OSS_SWIGLU_ALPHA,
): Uint8Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(sharedDim, "sharedDim", 1);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  if (!Number.isFinite(swigluLimit) || swigluLimit <= 0) {
    throw new Error(`Invalid MoE shared swigluLimit: expected positive finite number, got ${String(swigluLimit)}.`);
  }
  if (!Number.isFinite(swigluAlpha) || swigluAlpha <= 0) {
    throw new Error(`Invalid MoE shared swigluAlpha: expected positive finite number, got ${String(swigluAlpha)}.`);
  }
  const buf = new ArrayBuffer(32);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = dim;
  u32[1] = sharedDim;
  u32[2] = xStride;
  u32[3] = tokens;
  u32[4] = layer;
  f32[5] = swigluLimit;
  f32[6] = swigluAlpha;
  u32[7] = 0;
  return new Uint8Array(buf);
}

/** Pack uniform parameters for `MOE_SHARED_EXPERT_DOWN_ACCUM` (32 bytes). */
export function moeSharedDownParams(
  dim: number,
  sharedDim: number,
  xStride: number,
  outStride: number,
  tokens = 1,
  layer = 0,
  hasSharedGate = false,
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(sharedDim, "sharedDim", 1);
  assertU32(xStride, "xStride", dim);
  assertU32(outStride, "outStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  return new Uint32Array([dim, sharedDim, xStride, outStride, tokens, layer, hasSharedGate ? 1 : 0, 0]);
}

/** Pack uniform parameters for `MOE_INDIRECT_ARGS` (32 bytes, 16-byte aligned). */
export function moeIndirectArgsParams(
  tokens: number,
  topK: number,
  experts: number,
  expertDim: number,
  dim: number,
): Uint32Array<ArrayBuffer> {
  assertU32(tokens, "tokens", 1);
  assertU32(topK, "topK", 1);
  assertU32(experts, "experts", 1);
  if (topK > experts) throw new Error(`Invalid MoE indirect topK (${topK}): exceeds experts (${experts}).`);
  assertU32(expertDim, "expertDim", 1);
  assertU32(dim, "dim", 1);
  return new Uint32Array([tokens, topK, experts, expertDim, dim, 0, 0, 0]);
}
