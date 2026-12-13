// shaders/vit.ts (T879.2): WebGPU ViT patch embedding & bidirectional multi-head attention
// WGSL shader exports, uniform packers, and JS CPU references.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const VIT_PATCH_EMBED = WGSL_MODULES.vit_patch_embed;
export const VIT_ATTN = WGSL_MODULES.vit_attn;

const VIT_MAX_U32 = 0xffffffff;

function requirePositiveU32(value: number, label: string): void {
  if (!Number.isInteger(value) || value <= 0 || value > VIT_MAX_U32) {
    throw new Error(`shaders/vit: ${label} must be a positive u32 integer, got ${String(value)}`);
  }
}

function requireU32Product(product: number, label: string): void {
  if (!Number.isSafeInteger(product) || product <= 0 || product > VIT_MAX_U32) {
    throw new Error(`shaders/vit: ${label} exceeds u32 bounds (${String(product)})`);
  }
}

function requireLength(arr: Float32Array, minLen: number, label: string): void {
  if (arr.length < minLen) {
    throw new Error(`shaders/vit: ${label} length ${arr.length} is smaller than required ${minLen}`);
  }
}

export function vitPatchParams(
  numPatches: number,
  patchDim: number,
  embedDim: number,
  hasPosEmbed = true,
): Uint32Array<ArrayBuffer> {
  requirePositiveU32(numPatches, "numPatches");
  requirePositiveU32(patchDim, "patchDim");
  requirePositiveU32(embedDim, "embedDim");
  requireU32Product(numPatches * patchDim, "numPatches * patchDim");
  requireU32Product(embedDim * patchDim, "embedDim * patchDim");
  requireU32Product(numPatches * embedDim, "numPatches * embedDim");
  return new Uint32Array([numPatches, patchDim, embedDim, hasPosEmbed ? 1 : 0]);
}

export function vitAttnParams(numPatches: number, nHeads: number, headDim: number): Uint32Array<ArrayBuffer> {
  requirePositiveU32(numPatches, "numPatches");
  requirePositiveU32(nHeads, "nHeads");
  requirePositiveU32(headDim, "headDim");
  requireU32Product(nHeads * numPatches * headDim, "nHeads * numPatches * headDim");
  return new Uint32Array([numPatches, nHeads, headDim, 0]);
}

/** Reference JS implementation of ViT patch projection + bias + optional pos_embed add. */
export function vitPatchEmbedLikeCpu(
  patches: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  posEmbed: Float32Array | null,
  numPatches: number,
  patchDim: number,
  embedDim: number,
): Float32Array {
  requirePositiveU32(numPatches, "numPatches");
  requirePositiveU32(patchDim, "patchDim");
  requirePositiveU32(embedDim, "embedDim");
  const patchElems = numPatches * patchDim;
  const weightElems = embedDim * patchDim;
  const outElems = numPatches * embedDim;
  requireU32Product(patchElems, "numPatches * patchDim");
  requireU32Product(weightElems, "embedDim * patchDim");
  requireU32Product(outElems, "numPatches * embedDim");
  requireLength(patches, patchElems, "patches");
  requireLength(weight, weightElems, "weight");
  requireLength(bias, embedDim, "bias");
  if (posEmbed !== null) requireLength(posEmbed, outElems, "posEmbed");

  const out = new Float32Array(outElems);
  for (let n = 0; n < numPatches; n++) {
    const pBase = n * patchDim;
    const oBase = n * embedDim;
    for (let d = 0; d < embedDim; d++) {
      const wBase = d * patchDim;
      let acc = bias[d];
      for (let k = 0; k < patchDim; k++) acc += patches[pBase + k] * weight[wBase + k];
      if (posEmbed) acc += posEmbed[oBase + d];
      out[oBase + d] = acc;
    }
  }
  return out;
}

/** Reference JS implementation of bidirectional multi-head ViT scaled dot-product attention. */
export function vitAttnLikeCpu(
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  numPatches: number,
  nHeads: number,
  headDim: number,
): Float32Array {
  requirePositiveU32(numPatches, "numPatches");
  requirePositiveU32(nHeads, "nHeads");
  requirePositiveU32(headDim, "headDim");
  const totalElems = nHeads * numPatches * headDim;
  requireU32Product(totalElems, "nHeads * numPatches * headDim");
  requireLength(q, totalElems, "q");
  requireLength(k, totalElems, "k");
  requireLength(v, totalElems, "v");

  const out = new Float32Array(totalElems);
  const scale = 1 / Math.sqrt(headDim);
  const scores = new Float32Array(numPatches);
  for (let h = 0; h < nHeads; h++) {
    const hBase = h * numPatches * headDim;
    for (let qi = 0; qi < numPatches; qi++) {
      const qBase = hBase + qi * headDim;
      let maxS = -Infinity;
      for (let j = 0; j < numPatches; j++) {
        const kBase = hBase + j * headDim;
        let dot = 0;
        for (let i = 0; i < headDim; i++) dot += q[qBase + i] * k[kBase + i];
        const s = dot * scale;
        scores[j] = s;
        if (s > maxS) maxS = s;
      }
      let sum = 0;
      if (Number.isFinite(maxS)) {
        for (let j = 0; j < numPatches; j++) {
          const w = Math.exp(scores[j] - maxS);
          scores[j] = w;
          sum += w;
        }
      } else {
        scores.fill(0);
      }
      const inv = Number.isFinite(sum) && sum > 0 ? 1 / sum : 0;
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let j = 0; j < numPatches; j++) acc += scores[j] * inv * v[hBase + j * headDim + d];
        out[qBase + d] = acc;
      }
    }
  }
  return out;
}
