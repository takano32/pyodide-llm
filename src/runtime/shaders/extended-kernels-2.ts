// shaders/extended-kernels-2.ts (T3088, T3160.3.1): Standalone TypeScript wiring for extended WGSL kernels
// matching `src/python/engine/gpu_extended_shaders.py`:
// - mla_compressed_kv_proj (DeepSeek-V2/V3 MLA compressed KV latent + RoPE key projection)
// - moe_sigmoid_group_topk (DeepSeek-V3 sigmoid + bias group-limited Top-K MoE router)
// - bidirectional_attn_mask (BERT/Nomic-BERT/ModernBERT non-causal padding mask helper)
// - vit_patch_embed_proj (ViT/VLM flattened patch embedding linear projection)
import { WGSL_MODULES } from "./wgsl-bundle.ts";

const EK2_MAX_U32 = 0xffff_ffff;
const ek2F32 = Math.fround;

export type ExtendedKernel2Name =
  | "mla_compressed_kv_proj"
  | "moe_sigmoid_group_topk"
  | "bidirectional_attn_mask"
  | "vit_patch_embed_proj";

export type ExtendedKernel2BufferType = "read-only-storage" | "storage" | "uniform";

export interface ExtendedKernel2Binding {
  readonly binding: number;
  readonly bufferType: ExtendedKernel2BufferType;
}

export interface ExtendedKernel2Spec {
  readonly name: ExtendedKernel2Name;
  readonly family: string;
  readonly entryPoint: "main";
  readonly workgroupSize: readonly [number, number, number];
  readonly layoutSignature: string;
  readonly fallbackStatus: "cpu_fallback_template";
  readonly description: string;
  readonly bindings: readonly ExtendedKernel2Binding[];
  readonly wgsl: string;
}

export interface MlaCompressedKvProjResult {
  readonly cKv: Float32Array;
  readonly kRope: Float32Array;
}

export interface MoeSigmoidGroupTopkOptions {
  readonly nGroups: number;
  readonly topkGroups: number;
  readonly topK: number;
  readonly routedScaling?: number;
}

export interface MoeSigmoidGroupTopkResult {
  readonly indices: Int32Array;
  readonly weights: Float32Array;
}

function ek2AssertPositiveU32(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value < 1 || value > EK2_MAX_U32) {
    throw new Error(`extended-kernels-2: ${name} must be a positive u32 integer, got ${value}`);
  }
  return value;
}

function ek2AssertFiniteNumber(value: number, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`extended-kernels-2: ${name} must be a finite number, got ${value}`);
  }
  return value;
}

function ek2SigmoidF32(x: number): number {
  const neg = ek2F32(-x);
  const clamped = neg < -80 ? -80 : neg > 80 ? 80 : neg;
  return ek2F32(1 / ek2F32(1 + ek2F32(Math.exp(clamped))));
}

// ---------------------------------------------------------------------------
// WGSL source templates (bundled from src/runtime/shaders/wgsl/*.wgsl)
// ---------------------------------------------------------------------------

export const MLA_COMPRESSED_KV_PROJ: string = WGSL_MODULES.mla_compressed_kv_proj;
export const MOE_SIGMOID_GROUP_TOPK: string = WGSL_MODULES.moe_sigmoid_group_topk;
export const BIDIRECTIONAL_ATTN_MASK: string = WGSL_MODULES.bidirectional_attn_mask;
export const VIT_PATCH_EMBED_PROJ: string = WGSL_MODULES.vit_patch_embed_proj;

export function mlaCompressedKvProjWgsl(): string {
  return MLA_COMPRESSED_KV_PROJ;
}

export function moeSigmoidGroupTopkWgsl(): string {
  return MOE_SIGMOID_GROUP_TOPK;
}

export function bidirectionalAttnMaskWgsl(): string {
  return BIDIRECTIONAL_ATTN_MASK;
}

export function vitPatchEmbedProjWgsl(): string {
  return VIT_PATCH_EMBED_PROJ;
}

// ---------------------------------------------------------------------------
// Metadata catalog & dispatch helpers
// ---------------------------------------------------------------------------

export const EXTENDED_KERNELS_2_SPECS: readonly ExtendedKernel2Spec[] = [
  {
    name: "mla_compressed_kv_proj",
    family: "deepseek_v2/deepseek_v3",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:r|1:r|2:r|3:rw|4:rw|5:u",
    fallbackStatus: "cpu_fallback_template",
    description: "Multi-Head Latent Attention (MLA) compressed KV latent and RoPE key projection.",
    bindings: [
      { binding: 0, bufferType: "read-only-storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "read-only-storage" },
      { binding: 3, bufferType: "storage" },
      { binding: 4, bufferType: "storage" },
      { binding: 5, bufferType: "uniform" },
    ],
    wgsl: MLA_COMPRESSED_KV_PROJ,
  },
  {
    name: "moe_sigmoid_group_topk",
    family: "deepseek_v3/moe",
    entryPoint: "main",
    workgroupSize: [1, 1, 1],
    layoutSignature: "0:r|1:r|2:rw|3:rw|4:u",
    fallbackStatus: "cpu_fallback_template",
    description: "Sigmoid + bias group-limited Top-K MoE router with normalized scaling.",
    bindings: [
      { binding: 0, bufferType: "read-only-storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "storage" },
      { binding: 3, bufferType: "storage" },
      { binding: 4, bufferType: "uniform" },
    ],
    wgsl: MOE_SIGMOID_GROUP_TOPK,
  },
  {
    name: "bidirectional_attn_mask",
    family: "bert/nomic_bert/modernbert",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:rw|1:r|2:u",
    fallbackStatus: "cpu_fallback_template",
    description: "Non-causal bidirectional attention padding mask helper.",
    bindings: [
      { binding: 0, bufferType: "storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "uniform" },
    ],
    wgsl: BIDIRECTIONAL_ATTN_MASK,
  },
  {
    name: "vit_patch_embed_proj",
    family: "vit/vlm",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:r|1:r|2:r|3:rw|4:u",
    fallbackStatus: "cpu_fallback_template",
    description: "ViT flattened patch embedding linear projection with optional bias.",
    bindings: [
      { binding: 0, bufferType: "read-only-storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "read-only-storage" },
      { binding: 3, bufferType: "storage" },
      { binding: 4, bufferType: "uniform" },
    ],
    wgsl: VIT_PATCH_EMBED_PROJ,
  },
];

export const EXTENDED_KERNELS_2_BY_NAME: Readonly<Record<ExtendedKernel2Name, ExtendedKernel2Spec>> = {
  mla_compressed_kv_proj: EXTENDED_KERNELS_2_SPECS[0],
  moe_sigmoid_group_topk: EXTENDED_KERNELS_2_SPECS[1],
  bidirectional_attn_mask: EXTENDED_KERNELS_2_SPECS[2],
  vit_patch_embed_proj: EXTENDED_KERNELS_2_SPECS[3],
};

export function extendedKernels2RegistryJson(): Array<Omit<ExtendedKernel2Spec, "wgsl">> {
  return EXTENDED_KERNELS_2_SPECS.map((spec) => ({
    name: spec.name,
    family: spec.family,
    entryPoint: spec.entryPoint,
    workgroupSize: [spec.workgroupSize[0], spec.workgroupSize[1], spec.workgroupSize[2]] as const,
    layoutSignature: spec.layoutSignature,
    fallbackStatus: spec.fallbackStatus,
    description: spec.description,
    bindings: spec.bindings.map((b) => ({ binding: b.binding, bufferType: b.bufferType })),
  }));
}

export function dispatchGroupsFor(
  spec: ExtendedKernel2Spec,
  x: number,
  y = 1,
  z = 1,
): readonly [number, number, number] {
  ek2AssertPositiveU32(x, "x");
  ek2AssertPositiveU32(y, "y");
  ek2AssertPositiveU32(z, "z");
  const [wx, wy, wz] = spec.workgroupSize;
  return [Math.ceil(x / wx), Math.ceil(y / wy), Math.ceil(z / wz)];
}

// ---------------------------------------------------------------------------
// Uniform buffer packers (exact WGSL struct layouts)
// ---------------------------------------------------------------------------

export function mlaCompressedKvProjParams(
  dim: number,
  kvLoraRank: number,
  qkRopeHeadDim: number,
): Uint32Array<ArrayBuffer> {
  const checkedDim = ek2AssertPositiveU32(dim, "dim");
  const checkedRank = ek2AssertPositiveU32(kvLoraRank, "kvLoraRank");
  const checkedRope = ek2AssertPositiveU32(qkRopeHeadDim, "qkRopeHeadDim");
  if (checkedRank + checkedRope > EK2_MAX_U32) {
    throw new Error("extended-kernels-2: kvLoraRank + qkRopeHeadDim exceeds u32 limit");
  }
  return new Uint32Array([checkedDim, checkedRank, checkedRope, 0]);
}

export function moeSigmoidGroupTopkParams(
  nExperts: number,
  nGroups: number,
  topkGroups: number,
  topK: number,
  routedScaling = 1.0,
): Uint8Array<ArrayBuffer> {
  const checkedExperts = ek2AssertPositiveU32(nExperts, "nExperts");
  const checkedGroups = ek2AssertPositiveU32(nGroups, "nGroups");
  const checkedTopkGroups = ek2AssertPositiveU32(topkGroups, "topkGroups");
  const checkedTopK = ek2AssertPositiveU32(topK, "topK");
  const checkedScaling = ek2AssertFiniteNumber(routedScaling, "routedScaling");
  if (checkedExperts % checkedGroups !== 0) {
    throw new Error(`extended-kernels-2: nExperts (${checkedExperts}) must be divisible by nGroups (${checkedGroups})`);
  }
  if (checkedTopkGroups > checkedGroups) {
    throw new Error(`extended-kernels-2: topkGroups (${checkedTopkGroups}) must be <= nGroups (${checkedGroups})`);
  }
  const groupSize = checkedExperts / checkedGroups;
  if (checkedTopK > checkedTopkGroups * groupSize) {
    throw new Error(
      `extended-kernels-2: topK (${checkedTopK}) exceeds active expert pool (${checkedTopkGroups * groupSize})`,
    );
  }
  const buffer = new ArrayBuffer(32);
  const u32 = new Uint32Array(buffer);
  const f32 = new Float32Array(buffer);
  u32[0] = checkedExperts;
  u32[1] = checkedGroups;
  u32[2] = checkedTopkGroups;
  u32[3] = checkedTopK;
  f32[4] = ek2F32(checkedScaling);
  u32[5] = 0;
  u32[6] = 0;
  u32[7] = 0;
  return new Uint8Array(buffer);
}

export function bidirectionalAttnMaskParams(
  nHeads: number,
  seqLen: number,
  maskValue = -1e9,
): Uint8Array<ArrayBuffer> {
  const checkedHeads = ek2AssertPositiveU32(nHeads, "nHeads");
  const checkedSeq = ek2AssertPositiveU32(seqLen, "seqLen");
  const checkedMask = ek2AssertFiniteNumber(maskValue, "maskValue");
  if (checkedHeads * checkedSeq * checkedSeq > EK2_MAX_U32) {
    throw new Error("extended-kernels-2: nHeads * seqLen * seqLen exceeds u32 limit");
  }
  const buffer = new ArrayBuffer(16);
  const u32 = new Uint32Array(buffer);
  const f32 = new Float32Array(buffer);
  u32[0] = checkedHeads;
  u32[1] = checkedSeq;
  f32[2] = ek2F32(checkedMask);
  u32[3] = 0;
  return new Uint8Array(buffer);
}

export function vitPatchEmbedProjParams(
  numPatches: number,
  patchDim: number,
  hiddenDim: number,
  hasBias: boolean,
): Uint32Array<ArrayBuffer> {
  const checkedPatches = ek2AssertPositiveU32(numPatches, "numPatches");
  const checkedPatchDim = ek2AssertPositiveU32(patchDim, "patchDim");
  const checkedHidden = ek2AssertPositiveU32(hiddenDim, "hiddenDim");
  if (checkedPatches * checkedHidden > EK2_MAX_U32) {
    throw new Error("extended-kernels-2: numPatches * hiddenDim exceeds u32 limit");
  }
  return new Uint32Array([checkedPatches, checkedPatchDim, checkedHidden, hasBias ? 1 : 0]);
}

// ---------------------------------------------------------------------------
// CPU reference implementations (float32 parity with gpu_extended_shaders.py)
// ---------------------------------------------------------------------------

/**
 * Reference MLA compressed KV & RoPE key projection matching `mla_compressed_kv_proj`.
 * `x` is `[dim]`, `wDkv` is row-major `[kvLoraRank, dim]`, `wKr` is row-major `[qkRopeHeadDim, dim]`.
 */
export function refMlaCompressedKvProj(
  x: Float32Array | ArrayLike<number>,
  wDkv: Float32Array | ArrayLike<number>,
  wKr: Float32Array | ArrayLike<number>,
  dim: number,
  kvLoraRank: number,
  qkRopeHeadDim: number,
): MlaCompressedKvProjResult {
  const d = ek2AssertPositiveU32(dim, "dim");
  const r = ek2AssertPositiveU32(kvLoraRank, "kvLoraRank");
  const rope = ek2AssertPositiveU32(qkRopeHeadDim, "qkRopeHeadDim");
  if (x.length !== d) {
    throw new Error(`extended-kernels-2: x length (${x.length}) must equal dim (${d})`);
  }
  if (wDkv.length !== r * d) {
    throw new Error(`extended-kernels-2: wDkv length (${wDkv.length}) must equal kvLoraRank * dim (${r * d})`);
  }
  if (wKr.length !== rope * d) {
    throw new Error(`extended-kernels-2: wKr length (${wKr.length}) must equal qkRopeHeadDim * dim (${rope * d})`);
  }

  const cKv = new Float32Array(r);
  for (let i = 0; i < r; i++) {
    const base = i * d;
    let acc = 0;
    for (let k = 0; k < d; k++) {
      acc = ek2F32(acc + ek2F32(ek2F32(wDkv[base + k]) * ek2F32(x[k])));
    }
    cKv[i] = acc;
  }

  const kRope = new Float32Array(rope);
  for (let i = 0; i < rope; i++) {
    const base = i * d;
    let acc = 0;
    for (let k = 0; k < d; k++) {
      acc = ek2F32(acc + ek2F32(ek2F32(wKr[base + k]) * ek2F32(x[k])));
    }
    kRope[i] = acc;
  }

  return { cKv, kRope };
}

/**
 * Reference sigmoid + bias group-limited Top-K MoE router matching `moe_sigmoid_group_topk`.
 */
export function refMoeSigmoidGroupTopk(
  logits: Float32Array | ArrayLike<number>,
  bias: Float32Array | ArrayLike<number>,
  options: MoeSigmoidGroupTopkOptions,
): MoeSigmoidGroupTopkResult {
  const nExperts = logits.length;
  if (nExperts <= 0 || bias.length !== nExperts) {
    throw new Error(
      `extended-kernels-2: logits (${logits.length}) and bias (${bias.length}) must be matching non-empty arrays`,
    );
  }
  const nGroups = ek2AssertPositiveU32(options.nGroups, "nGroups");
  const topkGroups = ek2AssertPositiveU32(options.topkGroups, "topkGroups");
  const topK = ek2AssertPositiveU32(options.topK, "topK");
  const routedScaling = ek2AssertFiniteNumber(options.routedScaling ?? 1.0, "routedScaling");

  if (nExperts % nGroups !== 0) {
    throw new Error(`extended-kernels-2: nExperts (${nExperts}) must be divisible by nGroups (${nGroups})`);
  }
  if (topkGroups > nGroups) {
    throw new Error(`extended-kernels-2: topkGroups (${topkGroups}) must be in [1, ${nGroups}]`);
  }
  const groupSize = nExperts / nGroups;
  if (topK > topkGroups * groupSize) {
    throw new Error(`extended-kernels-2: topK (${topK}) exceeds active expert pool (${topkGroups * groupSize})`);
  }

  const scores = new Float32Array(nExperts);
  const biased = new Float32Array(nExperts);
  const activeMask = new Uint8Array(nExperts);

  for (let i = 0; i < nExperts; i++) {
    const s = ek2SigmoidF32(ek2F32(logits[i]));
    scores[i] = s;
    biased[i] = ek2F32(s + ek2F32(bias[i]));
  }

  const groupScores = new Float32Array(nGroups);
  const groupUsed = new Uint8Array(nGroups);
  for (let g = 0; g < nGroups; g++) {
    const start = g * groupSize;
    let best1 = Number.NEGATIVE_INFINITY;
    let best2 = Number.NEGATIVE_INFINITY;
    for (let j = 0; j < groupSize; j++) {
      const val = biased[start + j];
      if (val > best1) {
        best2 = best1;
        best1 = val;
      } else if (val > best2) {
        best2 = val;
      }
    }
    groupScores[g] = groupSize > 1 ? ek2F32(best1 + best2) : best1;
  }

  // Deterministic tie-breaking by ascending group index matching WGSL scan.
  for (let pick = 0; pick < topkGroups; pick++) {
    let bestG = 0;
    let bestVal = Number.NEGATIVE_INFINITY;
    for (let g = 0; g < nGroups; g++) {
      if (groupUsed[g] === 0 && groupScores[g] > bestVal) {
        bestVal = groupScores[g];
        bestG = g;
      }
    }
    groupUsed[bestG] = 1;
    const start = bestG * groupSize;
    for (let j = 0; j < groupSize; j++) {
      activeMask[start + j] = 1;
    }
  }

  // Select topK experts among active groups using biased scores.
  const indices = new Int32Array(topK);
  const weights = new Float32Array(topK);
  let sumW = 0;
  for (let k = 0; k < topK; k++) {
    let bestE = 0;
    let bestB = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < nExperts; i++) {
      if (activeMask[i] === 1 && biased[i] > bestB) {
        bestB = biased[i];
        bestE = i;
      }
    }
    activeMask[bestE] = 2;
    indices[k] = bestE;
    const w = scores[bestE];
    weights[k] = w;
    sumW = ek2F32(sumW + w);
  }

  const inv = sumW > 0 ? ek2F32(routedScaling / sumW) : 0;
  for (let k = 0; k < topK; k++) {
    weights[k] = ek2F32(weights[k] * inv);
  }
  return { indices, weights };
}

/**
 * Reference non-causal bidirectional attention padding mask matching `bidirectional_attn_mask`.
 * `scores` is flat `[nHeads, seqLen, seqLen]`, `paddingMask` is `[seqLen]`.
 */
export function refBidirectionalAttnMask(
  scores: Float32Array | ArrayLike<number>,
  paddingMask: Uint32Array | Int32Array | ArrayLike<number>,
  nHeads: number,
  seqLen: number,
  maskValue = -1e9,
): Float32Array {
  const h = ek2AssertPositiveU32(nHeads, "nHeads");
  const s = ek2AssertPositiveU32(seqLen, "seqLen");
  const mv = ek2F32(ek2AssertFiniteNumber(maskValue, "maskValue"));
  const total = h * s * s;
  if (scores.length !== total) {
    throw new Error(`extended-kernels-2: scores length (${scores.length}) must equal nHeads * seqLen * seqLen (${total})`);
  }
  if (paddingMask.length !== s) {
    throw new Error(`extended-kernels-2: paddingMask length (${paddingMask.length}) must equal seqLen (${s})`);
  }
  const out = new Float32Array(total);
  for (let idx = 0; idx < total; idx++) {
    const keyPos = idx % s;
    out[idx] = paddingMask[keyPos] === 0 ? mv : ek2F32(scores[idx]);
  }
  return out;
}

/**
 * Reference ViT patch embedding linear projection matching `vit_patch_embed_proj`.
 * `patches` is row-major `[numPatches, patchDim]`, `weight` is row-major `[hiddenDim, patchDim]`.
 */
export function refVitPatchEmbedProj(
  patches: Float32Array | ArrayLike<number>,
  weight: Float32Array | ArrayLike<number>,
  numPatches: number,
  patchDim: number,
  hiddenDim: number,
  bias?: Float32Array | ArrayLike<number> | null,
): Float32Array {
  const np = ek2AssertPositiveU32(numPatches, "numPatches");
  const pd = ek2AssertPositiveU32(patchDim, "patchDim");
  const hd = ek2AssertPositiveU32(hiddenDim, "hiddenDim");
  if (patches.length !== np * pd) {
    throw new Error(`extended-kernels-2: patches length (${patches.length}) must equal numPatches * patchDim (${np * pd})`);
  }
  if (weight.length !== hd * pd) {
    throw new Error(`extended-kernels-2: weight length (${weight.length}) must equal hiddenDim * patchDim (${hd * pd})`);
  }
  if (bias != null && bias.length !== hd) {
    throw new Error(`extended-kernels-2: bias length (${bias.length}) must equal hiddenDim (${hd})`);
  }

  const out = new Float32Array(np * hd);
  for (let p = 0; p < np; p++) {
    const pBase = p * pd;
    for (let h = 0; h < hd; h++) {
      const wBase = h * pd;
      let acc = bias != null ? ek2F32(bias[h]) : 0;
      for (let k = 0; k < pd; k++) {
        acc = ek2F32(acc + ek2F32(ek2F32(patches[pBase + k]) * ek2F32(weight[wBase + k])));
      }
      out[p * hd + h] = acc;
    }
  }
  return out;
}
