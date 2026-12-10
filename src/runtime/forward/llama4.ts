// forward/llama4.ts (T960.3.2): Llama 4 (llama4_text) CPU/WASM forward path
// supporting iRoPE (RoPE bypass on NoPE layers), long-context query temperature scaling,
// Chunked Local Attention, and Shared + Routed Top-K MoE with pluggable GEMV hook.

import { type GemvFn, defaultGemvCpu } from "./mla.ts";

export type Llama4ConfigCpu = {
  readonly dim: number;
  readonly nLayers: number;
  readonly nHeads: number;
  readonly nKvHeads: number;
  readonly headDim: number;
  readonly vocabSize: number;
  readonly maxSeqLen: number;
  readonly ropeTheta: number;
  readonly rmsNormEps: number;
  readonly attentionChunkSize: number;
  readonly nopeLayers: readonly boolean[];
  readonly useTemperatureTuning: boolean;
  readonly floorScale: number;
  readonly attnScale: number;
  readonly useQkNorm: boolean;
  readonly nExperts: number;
  readonly topK: number;
  readonly expertDim: number;
  readonly sharedDim: number;
  readonly denseDim: number;
  readonly moeLayers: readonly boolean[];
  readonly routerAct: "sigmoid" | "softmax";
  readonly normTopkProb: boolean;
};

export type Llama4LayerWeightsCpu = {
  readonly attNorm: Float32Array;
  readonly ffnNorm: Float32Array;
  readonly wq: Float32Array;
  readonly wk: Float32Array;
  readonly wv: Float32Array;
  readonly wo: Float32Array;
  // MoE layer weights
  readonly routerWeight?: Float32Array;
  readonly expertW1?: Float32Array;
  readonly expertW2?: Float32Array;
  readonly expertW3?: Float32Array;
  readonly sharedW1?: Float32Array;
  readonly sharedW2?: Float32Array;
  readonly sharedW3?: Float32Array;
  // Dense layer weights
  readonly w1?: Float32Array;
  readonly w2?: Float32Array;
  readonly w3?: Float32Array;
};

export type Llama4ModelWeightsCpu = {
  readonly embedTokens: Float32Array;
  readonly finalNorm: Float32Array;
  readonly lmHead: Float32Array;
  readonly layers: readonly Llama4LayerWeightsCpu[];
};

export function nopeTemperatureScale(pos: number, floorScale = 8192, attnScale = 0.1): number {
  return Math.log(Math.floor((pos + 1) / floorScale) + 1) * attnScale + 1;
}

export function chunkedAttentionStart(pos: number, chunkSize: number): number {
  if (chunkSize <= 0) {
    throw new Error(`chunkSize must be positive, got ${chunkSize}`);
  }
  return Math.floor(pos / chunkSize) * chunkSize;
}

export class Llama4KvCacheCpu {
  readonly nLayers: number;
  readonly maxSeqLen: number;
  readonly nKvHeads: number;
  readonly headDim: number;
  readonly k: Float32Array;
  readonly v: Float32Array;

  constructor(nLayers: number, maxSeqLen: number, nKvHeads: number, headDim: number) {
    this.nLayers = nLayers;
    this.maxSeqLen = maxSeqLen;
    this.nKvHeads = nKvHeads;
    this.headDim = headDim;
    const total = nLayers * maxSeqLen * nKvHeads * headDim;
    this.k = new Float32Array(total);
    this.v = new Float32Array(total);
  }

  reset(): void {
    this.k.fill(0);
    this.v.fill(0);
  }

  offset(layer: number, pos: number, kvHead: number): number {
    return ((layer * this.maxSeqLen + pos) * this.nKvHeads + kvHead) * this.headDim;
  }

  write(layer: number, pos: number, kVec: Float32Array, vVec: Float32Array): void {
    const stride = this.nKvHeads * this.headDim;
    const base = (layer * this.maxSeqLen + pos) * stride;
    this.k.set(kVec.subarray(0, stride), base);
    this.v.set(vVec.subarray(0, stride), base);
  }
}

function rmsNormOut(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void {
  const n = x.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[i] = x[i] * inv * weight[i];
}

function rmsNormHeadsInPlace(vec: Float32Array, nHeads: number, headDim: number, eps: number): void {
  for (let h = 0; h < nHeads; h++) {
    const off = h * headDim;
    let ss = 0;
    for (let d = 0; d < headDim; d++) {
      const v = vec[off + d];
      ss += v * v;
    }
    const inv = 1 / Math.sqrt(ss / headDim + eps);
    for (let d = 0; d < headDim; d++) vec[off + d] *= inv;
  }
}

function applyRopeInPlace(vec: Float32Array, nHeads: number, headDim: number, pos: number, theta: number): void {
  for (let i = 0; i < headDim; i += 2) {
    const freq = 1 / Math.pow(theta, i / headDim);
    const angle = pos * freq;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    for (let h = 0; h < nHeads; h++) {
      const idx = h * headDim + i;
      const v0 = vec[idx];
      const v1 = vec[idx + 1];
      vec[idx] = v0 * cos - v1 * sin;
      vec[idx + 1] = v0 * sin + v1 * cos;
    }
  }
}

function siluVal(v: number): number {
  const clamped = Math.max(-80, Math.min(80, -v));
  return v / (1 + Math.exp(clamped));
}

function sigmoidVal(v: number): number {
  const clamped = Math.max(-80, Math.min(80, -v));
  return 1 / (1 + Math.exp(clamped));
}

function swigluExpert(
  x: Float32Array,
  w1: Float32Array,
  w2: Float32Array,
  w3: Float32Array,
  hiddenDim: number,
  dim: number,
  gemv: GemvFn,
): Float32Array {
  const gate = new Float32Array(hiddenDim);
  const up = new Float32Array(hiddenDim);
  gemv(w1, x, hiddenDim, dim, gate);
  gemv(w3, x, hiddenDim, dim, up);
  for (let i = 0; i < hiddenDim; i++) {
    gate[i] = siluVal(gate[i]) * up[i];
  }
  const out = new Float32Array(dim);
  gemv(w2, gate, dim, hiddenDim, out);
  return out;
}

export function llama4LayerForwardStepCpu(
  x: Float32Array,
  pos: number,
  layerIdx: number,
  cfg: Llama4ConfigCpu,
  w: Llama4LayerWeightsCpu,
  cache: Llama4KvCacheCpu,
  gemv: GemvFn = defaultGemvCpu,
): Float32Array {
  const isNope = cfg.nopeLayers[layerIdx];
  const isMoe = cfg.moeLayers[layerIdx];
  const qDim = cfg.nHeads * cfg.headDim;
  const kvDim = cfg.nKvHeads * cfg.headDim;

  // 1. Pre-attention RMSNorm + QKV
  const xb = new Float32Array(cfg.dim);
  rmsNormOut(x, w.attNorm, cfg.rmsNormEps, xb);

  const q = new Float32Array(qDim);
  const k = new Float32Array(kvDim);
  const v = new Float32Array(kvDim);
  gemv(w.wq, xb, qDim, cfg.dim, q);
  gemv(w.wk, xb, kvDim, cfg.dim, k);
  gemv(w.wv, xb, kvDim, cfg.dim, v);

  // 2. iRoPE: apply RoPE only on RoPE layers, bypass on NoPE layers
  if (!isNope) {
    applyRopeInPlace(q, cfg.nHeads, cfg.headDim, pos, cfg.ropeTheta);
    applyRopeInPlace(k, cfg.nKvHeads, cfg.headDim, pos, cfg.ropeTheta);
    if (cfg.useQkNorm) {
      rmsNormHeadsInPlace(q, cfg.nHeads, cfg.headDim, cfg.rmsNormEps);
      rmsNormHeadsInPlace(k, cfg.nKvHeads, cfg.headDim, cfg.rmsNormEps);
    }
  } else if (cfg.useTemperatureTuning) {
    const temp = nopeTemperatureScale(pos, cfg.floorScale, cfg.attnScale);
    for (let i = 0; i < qDim; i++) q[i] *= temp;
  }

  cache.write(layerIdx, pos, k, v);

  // 3. Attention: global [0..pos] for NoPE, chunked [chunkStart..pos] for RoPE
  const start = isNope ? 0 : chunkedAttentionStart(pos, cfg.attentionChunkSize);
  const len = pos - start + 1;
  const group = cfg.nHeads / cfg.nKvHeads;
  const scale = 1 / Math.sqrt(cfg.headDim);
  const scores = new Float32Array(len);
  const attnOut = new Float32Array(qDim);

  for (let h = 0; h < cfg.nHeads; h++) {
    const kvH = Math.floor(h / group);
    const qBase = h * cfg.headDim;
    let maxScore = -Infinity;
    for (let t = 0; t < len; t++) {
      const kOff = cache.offset(layerIdx, start + t, kvH);
      let dot = 0;
      for (let d = 0; d < cfg.headDim; d++) dot += q[qBase + d] * cache.k[kOff + d];
      const s = dot * scale;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }
    let sumExp = 0;
    for (let t = 0; t < len; t++) {
      const e = Math.exp(scores[t] - maxScore);
      scores[t] = e;
      sumExp += e;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let d = 0; d < cfg.headDim; d++) {
      let acc = 0;
      for (let t = 0; t < len; t++) {
        const vOff = cache.offset(layerIdx, start + t, kvH);
        acc += scores[t] * invSum * cache.v[vOff + d];
      }
      attnOut[qBase + d] = acc;
    }
  }

  const projOut = new Float32Array(cfg.dim);
  gemv(w.wo, attnOut, cfg.dim, qDim, projOut);
  const h1 = new Float32Array(cfg.dim);
  for (let i = 0; i < cfg.dim; i++) h1[i] = x[i] + projOut[i];

  // 4. Post-attention RMSNorm + Shared/Routed MoE or Dense SwiGLU
  const xn = new Float32Array(cfg.dim);
  rmsNormOut(h1, w.ffnNorm, cfg.rmsNormEps, xn);
  const ffnOut = new Float32Array(cfg.dim);

  if (isMoe) {
    if (
      !w.routerWeight ||
      !w.expertW1 ||
      !w.expertW2 ||
      !w.expertW3 ||
      !w.sharedW1 ||
      !w.sharedW2 ||
      !w.sharedW3
    ) {
      throw new Error(`Missing MoE or shared expert weights for layer ${layerIdx}`);
    }
    const logits = new Float32Array(cfg.nExperts);
    gemv(w.routerWeight, xn, cfg.nExperts, cfg.dim, logits);

    const kCount = Math.min(cfg.topK, cfg.nExperts);
    const ranked = Array.from({ length: cfg.nExperts }, (_, i) => i);
    const scoresForRank = new Float32Array(cfg.nExperts);
    if (cfg.routerAct === "softmax") {
      let m = -Infinity;
      for (let e = 0; e < cfg.nExperts; e++) if (logits[e] > m) m = logits[e];
      let s = 0;
      for (let e = 0; e < cfg.nExperts; e++) {
        scoresForRank[e] = Math.exp(logits[e] - m);
        s += scoresForRank[e];
      }
      for (let e = 0; e < cfg.nExperts; e++) scoresForRank[e] /= s;
    } else {
      for (let e = 0; e < cfg.nExperts; e++) scoresForRank[e] = logits[e];
    }
    ranked.sort((a, b) => scoresForRank[b] - scoresForRank[a] || a - b);
    const topIds = ranked.slice(0, kCount);
    const topWeights = new Float32Array(kCount);
    let weightSum = 0;
    for (let i = 0; i < kCount; i++) {
      const raw = cfg.routerAct === "sigmoid" ? sigmoidVal(logits[topIds[i]]) : scoresForRank[topIds[i]];
      topWeights[i] = raw;
      weightSum += raw;
    }
    if (cfg.normTopkProb && weightSum > 0) {
      for (let i = 0; i < kCount; i++) topWeights[i] /= weightSum;
    }

    const w1Stride = cfg.expertDim * cfg.dim;
    const w2Stride = cfg.dim * cfg.expertDim;
    for (let i = 0; i < kCount; i++) {
      const eid = topIds[i];
      const eOut = swigluExpert(
        xn,
        w.expertW1.subarray(eid * w1Stride, (eid + 1) * w1Stride),
        w.expertW2.subarray(eid * w2Stride, (eid + 1) * w2Stride),
        w.expertW3.subarray(eid * w1Stride, (eid + 1) * w1Stride),
        cfg.expertDim,
        cfg.dim,
        gemv,
      );
      const rw = topWeights[i];
      for (let d = 0; d < cfg.dim; d++) ffnOut[d] += rw * eOut[d];
    }

    const sharedOut = swigluExpert(xn, w.sharedW1, w.sharedW2, w.sharedW3, cfg.sharedDim, cfg.dim, gemv);
    for (let d = 0; d < cfg.dim; d++) ffnOut[d] += sharedOut[d];
  } else {
    if (!w.w1 || !w.w2 || !w.w3) {
      throw new Error(`Missing dense FFN weights for layer ${layerIdx}`);
    }
    const denseOut = swigluExpert(xn, w.w1, w.w2, w.w3, cfg.denseDim, cfg.dim, gemv);
    ffnOut.set(denseOut);
  }

  const out = new Float32Array(cfg.dim);
  for (let i = 0; i < cfg.dim; i++) out[i] = h1[i] + ffnOut[i];
  return out;
}

export function llama4ForwardStepCpu(
  tokenId: number,
  pos: number,
  cfg: Llama4ConfigCpu,
  model: Llama4ModelWeightsCpu,
  cache: Llama4KvCacheCpu,
  gemv: GemvFn = defaultGemvCpu,
): Float32Array {
  let x: Float32Array = new Float32Array(model.embedTokens.subarray(tokenId * cfg.dim, (tokenId + 1) * cfg.dim));
  for (let l = 0; l < cfg.nLayers; l++) {
    x = llama4LayerForwardStepCpu(x, pos, l, cfg, model.layers[l], cache, gemv);
  }
  const xNorm = new Float32Array(cfg.dim);
  rmsNormOut(x, model.finalNorm, cfg.rmsNormEps, xNorm);
  const logits = new Float32Array(cfg.vocabSize);
  gemv(model.lmHead, xNorm, cfg.vocabSize, cfg.dim, logits);
  return logits;
}
