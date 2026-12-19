// shaders/moe.ts (T836.4.1, T1841, T3160.3.1): Sparse MoE WGSL shaders (router + Top-K selection,
// active expert gate/up, and active expert down + weighted accumulate) plus uniform builders and CPU reference helper.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const MOE_ROUTER_TOPK = WGSL_MODULES.moe;
export const ERGO_MOE_ROUTER_TOPK = WGSL_MODULES.ergo_moe;
export const MOE_INDIRECT_ARGS = WGSL_MODULES.moe_indirect_args;
/** WGSL shader: active expert down projection + weighted accumulation across Top-K slots into out. */
export const MOE_EXPERT_DOWN_ACCUM = WGSL_MODULES.moe_expert_down_accum;
/** T3139.2.2: WGSL shader for MoE shared expert down projection + optional sigmoid gate accumulation into out_buf. */
export const MOE_SHARED_EXPERT_DOWN_ACCUM = WGSL_MODULES.moe_shared_expert_down_accum;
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

function assertPositiveFinite(value: number, label: string): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`Invalid ${label}: expected positive finite number, got ${String(value)}.`);
  }
}

function assertTopKWithinExperts(topK: number, experts: number, scope: string): void {
  if (topK > experts) {
    throw new Error(`Invalid ${scope} topK (${topK}): exceeds experts (${experts}).`);
  }
}

function moeGateUpActivationExpr(activation: MoeActivation, errorPrefix: string, clampSilu: boolean): string {
  if (typeof activation !== "string" || !VALID_ACTIVATIONS.includes(activation)) {
    throw new Error(`Unsupported ${errorPrefix}: ${String(activation)}.`);
  }
  if (activation === "gpt_oss_swiglu") {
    return "let gc = min(g, p.swiglu_limit); let uc = clamp(u, -p.swiglu_limit, p.swiglu_limit); let out_v = (uc + 1.0) * gc / (1.0 + exp(clamp(-p.swiglu_alpha * gc, -80.0, 80.0)));";
  }
  if (activation === "relu2") {
    return "let r = max(g, 0.0); let out_v = r * r * u;";
  }
  if (activation === "gelu") {
    return "let out_v = 0.5 * g * (1.0 + tanh(0.79788456 * (g + 0.044715 * g * g * g))) * u;";
  }
  return clampSilu
    ? "let out_v = (g / (1.0 + exp(clamp(-g, -80.0, 80.0)))) * u;"
    : "let out_v = (g / (1.0 + exp(-g))) * u;";
}

function moeGateUpDotLoop(wGate: string, wUp: string, wBase: string): string {
  return /* wgsl */ `  var g = 0.0;
  var u = 0.0;
  for (var i = 0u; i < p.dim; i++) {
    let xv = x_in[x_base + i];
    g += ${wGate}[${wBase} + i] * xv;
    u += ${wUp}[${wBase} + i] * xv;
  }`;
}

/** WGSL shader: active expert SwiGLU/GeGLU gate & up projections for selected Top-K experts. */
export function moeExpertGateUpShader({ activation }: { activation: MoeActivation }): string {
  const actExpr = moeGateUpActivationExpr(activation, "MoE activation", false);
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
${moeGateUpDotLoop("w1", "w3", "exp_base")}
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

function validateRouterUniforms(
  dim: number,
  experts: number,
  topK: number,
  layerOffset: number,
  xStride: number,
  tokens: number,
): void {
  assertU32(dim, "dim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  assertTopKWithinExperts(topK, experts, "MoE uniform");
  assertU32(layerOffset, "layerOffset", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
}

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
  validateRouterUniforms(dim, experts, topK, layerOffset, xStride, tokens);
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
  validateRouterUniforms(dim, experts, topK, layerOffset, xStride, tokens);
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
  assertTopKWithinExperts(topK, experts, "MoE uniform");
  assertU32(layerStride, "layerStride", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  assertPositiveFinite(swigluLimit, "MoE uniform swigluLimit");
  assertPositiveFinite(swigluAlpha, "MoE uniform swigluAlpha");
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
  assertTopKWithinExperts(topK, experts, "MoE uniform");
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
  const actExpr = moeGateUpActivationExpr(activation, "MoE shared expert activation", true);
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
${moeGateUpDotLoop("sw1", "sw3", "w_base")}
  ${actExpr}
  hidden_out[token * p.shared_dim + row] = out_v;
}
`;
}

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
  assertPositiveFinite(swigluLimit, "MoE shared swigluLimit");
  assertPositiveFinite(swigluAlpha, "MoE shared swigluAlpha");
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
  assertTopKWithinExperts(topK, experts, "MoE indirect");
  assertU32(expertDim, "expertDim", 1);
  assertU32(dim, "dim", 1);
  return new Uint32Array([tokens, topK, experts, expertDim, dim, 0, 0, 0]);
}
