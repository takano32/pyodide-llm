// src/runtime/gpu/vision/cpu-ref.ts (T1057): Pure-TS CPU reference of the full ViT + 2x2 Spatial Merger
// forward pass (mirrors src/python/engine/mmproj.py; split from src/runtime/gpu/vision.ts).

import { buildVitRope2D } from "./shaders.ts";
import type { VitRunOptions, VitWeights } from "./shaders.ts";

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
