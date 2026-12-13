// shaders/moe.ts (T836.4.1, T1841): Sparse MoE WGSL shaders (router + Top-K selection, active expert gate/up,
// and active expert down + weighted accumulate) plus uniform builders and CPU reference helper.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const MOE_ROUTER_TOPK = WGSL_MODULES.moe;
export const ERGO_MOE_ROUTER_TOPK = WGSL_MODULES.ergo_moe;

export type MoeActivation = "silu" | "gelu" | "relu2";

const MOE_MAX_U32 = 0xffff_ffff;
const VALID_ACTIVATIONS: readonly string[] = ["silu", "gelu", "gelu_erf", "relu2"] as const;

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
    activation === "relu2"
      ? "let r = max(g, 0.0); let act = r * r;"
      : activation === "gelu"
        ? "let act = 0.5 * g * (1.0 + tanh(0.79788456 * (g + 0.044715 * g * g * g)));"
        : "let act = g / (1.0 + exp(-g));";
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
}

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> w1: array<f32>;
@group(0) @binding(2) var<storage, read> w3: array<f32>;
@group(0) @binding(3) var<storage, read> topk_idx: array<u32>;
@group(0) @binding(4) var<storage, read_write> hidden_out: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeExpertParams;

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
  ${actExpr}
  hidden_out[slot_tok * p.expert_dim + row] = act * u;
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
}

@group(0) @binding(0) var<storage, read> hidden_in: array<f32>;
@group(0) @binding(1) var<storage, read> w2: array<f32>;
@group(0) @binding(2) var<storage, read> topk_idx: array<u32>;
@group(0) @binding(3) var<storage, read> topk_weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: MoeDownParams;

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
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(layerOffset, "layerOffset", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  return new Uint32Array([dim, experts, topK, normTopK ? 1 : 0, layerOffset, xStride, tokens, 0]);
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
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(expertDim, "expertDim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(layerStride, "layerStride", 0);
  assertU32(xStride, "xStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  return new Uint32Array([dim, expertDim, experts, topK, layerStride, xStride, tokens, layer]);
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
): Uint32Array<ArrayBuffer> {
  assertU32(dim, "dim", 1);
  assertU32(expertDim, "expertDim", 1);
  assertU32(experts, "experts", 1);
  assertU32(topK, "topK", 1);
  if (topK > experts) throw new Error(`Invalid MoE uniform topK (${topK}): exceeds experts (${experts}).`);
  assertU32(outStride, "outStride", dim);
  assertU32(tokens, "tokens", 1);
  assertU32(layer, "layer", 0);
  return new Uint32Array([dim, expertDim, experts, topK, outStride, addResidual ? 1 : 0, tokens, layer]);
}

/** CPU reference matching MOE_ROUTER_TOPK softmax + deterministic Top-K + optional norm_topk. */
export function moeRouteLikeCpu(
  logits: Float32Array,
  topK: number,
  normTopK: boolean,
): { indices: Uint32Array<ArrayBuffer>; weights: Float32Array<ArrayBuffer> } {
  const n = logits.length;
  if (n === 0) {
    throw new Error("moeRouteLikeCpu requires at least one expert logit.");
  }
  if (!Number.isSafeInteger(topK) || topK < 1 || topK > n) {
    throw new Error(`Invalid moeRouteLikeCpu topK (${String(topK)}): expected integer in [1, ${n}].`);
  }
  for (let e = 0; e < n; e++) {
    if (!Number.isFinite(logits[e])) {
      throw new Error(`Invalid moeRouteLikeCpu logit at index ${e}: expected finite number, got ${String(logits[e])}.`);
    }
  }
  const probs = new Float32Array(n);
  let maxV = logits[0];
  for (let e = 1; e < n; e++) if (logits[e] > maxV) maxV = logits[e];
  let sum = 0;
  for (let e = 0; e < n; e++) {
    const p = Math.exp(logits[e] - maxV);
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
