// forward/rwkv7.ts (T961.2.2): RWKV-7 (Goose) constant-memory O(1) RNN runtime path,
// memory estimation, non-rewindable state check, and optional WASM SIMD128 `rwkv7_wkv` kernel hook.

import { type GemvFn, defaultGemvCpu } from "./mla.ts";

const DECAY_SCALE = -0.6065306597;

export type Rwkv7ConfigCpu = {
  readonly dim: number;
  readonly nLayers: number;
  readonly nHeads: number;
  readonly headDim: number;
  readonly vocabSize: number;
  readonly ffnDim: number;
  readonly decayLora: number;
  readonly aLora: number;
  readonly gLora: number;
  readonly layerNormEps: number;
  readonly groupNormEps: number;
};

export type Rwkv7LayerWeightsCpu = {
  readonly ln1W: Float32Array;
  readonly ln1B: Float32Array;
  readonly ln2W: Float32Array;
  readonly ln2B: Float32Array;
  readonly xR: Float32Array;
  readonly xW: Float32Array;
  readonly xK: Float32Array;
  readonly xV: Float32Array;
  readonly xA: Float32Array;
  readonly xG: Float32Array;
  readonly wR: Float32Array;
  readonly wK: Float32Array;
  readonly wV: Float32Array;
  readonly wO: Float32Array;
  readonly w0: Float32Array;
  readonly w1: Float32Array;
  readonly w2: Float32Array;
  readonly a0: Float32Array;
  readonly a1: Float32Array;
  readonly a2: Float32Array;
  readonly g1: Float32Array;
  readonly g2: Float32Array;
  readonly kK: Float32Array;
  readonly kA: Float32Array;
  readonly rK: Float32Array;
  readonly lnXW: Float32Array;
  readonly lnXB: Float32Array;
  readonly ffnXK: Float32Array;
  readonly ffnKey: Float32Array;
  readonly ffnValue: Float32Array;
};

export type Rwkv7ModelWeightsCpu = {
  readonly embedTokens: Float32Array;
  readonly lnOutW: Float32Array;
  readonly lnOutB: Float32Array;
  readonly head: Float32Array;
  readonly layers: readonly Rwkv7LayerWeightsCpu[];
};

export type Rwkv7MemoryEstimate = {
  readonly stateBytes: number;
  readonly kvCacheBytes: number;
  readonly totalDynamicBytes: number;
  readonly seqLenIndependent: true;
  readonly rewindable: boolean;
  readonly transformerKvBytesAtSeqLen: number;
  readonly savingsRatio: number;
};

/**
 * T961.2.2: Constant O(1) memory estimator for RWKV-7 vs equivalent Transformer KV cache.
 * Dynamic memory is strictly independent of `seqLen` (`kvCacheBytes === 0`).
 */
export function estimateRwkv7Memory(cfg: Rwkv7ConfigCpu, seqLen: number): Rwkv7MemoryEstimate {
  const stateBytes = cfg.nLayers * (2 * cfg.dim + cfg.nHeads * cfg.headDim * cfg.headDim) * 4;
  const transformerKvBytes = 2 * cfg.nLayers * Math.max(0, seqLen) * cfg.nHeads * cfg.headDim * 4;
  const savingsRatio = transformerKvBytes > 0 ? 1 - stateBytes / transformerKvBytes : 0;
  return {
    stateBytes,
    kvCacheBytes: 0,
    totalDynamicBytes: stateBytes,
    seqLenIndependent: true,
    rewindable: false,
    transformerKvBytesAtSeqLen: transformerKvBytes,
    savingsRatio,
  };
}

/**
 * T961.2.2: Non-rewindable state decision for O(1) recurrent models.
 * Rewinding to an earlier token position requires either a saved snapshot or a full reset.
 */
export function canRewindRwkv7Position(targetPos: number, currentPos: number, hasSnapshotAtTarget: boolean): boolean {
  if (targetPos === currentPos) return true;
  if (targetPos > currentPos) return false;
  return hasSnapshotAtTarget;
}

export type Rwkv7SnapshotCpu = {
  readonly pos: number;
  readonly attXPrev: Float32Array;
  readonly wkvState: Float32Array;
  readonly ffnXPrev: Float32Array;
};

export class Rwkv7StateCpu {
  readonly nLayers: number;
  readonly dim: number;
  readonly nHeads: number;
  readonly headDim: number;
  pos = 0;
  readonly attXPrev: Float32Array;
  readonly wkvState: Float32Array;
  readonly ffnXPrev: Float32Array;

  constructor(nLayers: number, dim: number, nHeads: number, headDim: number) {
    this.nLayers = nLayers;
    this.dim = dim;
    this.nHeads = nHeads;
    this.headDim = headDim;
    this.attXPrev = new Float32Array(nLayers * dim);
    this.wkvState = new Float32Array(nLayers * nHeads * headDim * headDim);
    this.ffnXPrev = new Float32Array(nLayers * dim);
  }

  get kvCacheBytes(): number {
    return 0;
  }

  get memoryBytes(): number {
    return this.attXPrev.byteLength + this.wkvState.byteLength + this.ffnXPrev.byteLength;
  }

  reset(): void {
    this.pos = 0;
    this.attXPrev.fill(0);
    this.wkvState.fill(0);
    this.ffnXPrev.fill(0);
  }

  snapshot(): Rwkv7SnapshotCpu {
    return {
      pos: this.pos,
      attXPrev: this.attXPrev.slice(),
      wkvState: this.wkvState.slice(),
      ffnXPrev: this.ffnXPrev.slice(),
    };
  }

  restore(snap: Rwkv7SnapshotCpu): void {
    if (
      snap.attXPrev.length !== this.attXPrev.length ||
      snap.wkvState.length !== this.wkvState.length ||
      snap.ffnXPrev.length !== this.ffnXPrev.length
    ) {
      throw new Error("RWKV-7 snapshot size mismatch");
    }
    this.pos = snap.pos;
    this.attXPrev.set(snap.attXPrev);
    this.wkvState.set(snap.wkvState);
    this.ffnXPrev.set(snap.ffnXPrev);
  }
}

export type Rwkv7WkvKernelFn = (
  out: Float32Array,
  state: Float32Array,
  nextState: Float32Array,
  r: Float32Array,
  w: Float32Array,
  k: Float32Array,
  v: Float32Array,
  kk: Float32Array,
  a: Float32Array,
  nHeads: number,
  headDim: number,
) => void;

export function defaultRwkv7WkvCpu(
  out: Float32Array,
  state: Float32Array,
  nextState: Float32Array,
  r: Float32Array,
  w: Float32Array,
  k: Float32Array,
  v: Float32Array,
  kk: Float32Array,
  a: Float32Array,
  nHeads: number,
  headDim: number,
): void {
  const headStride = headDim * headDim;
  for (let h = 0; h < nHeads; h++) {
    const vecOff = h * headDim;
    const matOff = h * headStride;
    for (let i = 0; i < headDim; i++) {
      const rowOff = matOff + i * headDim;
      let sa = 0;
      for (let j = 0; j < headDim; j++) {
        sa += state[rowOff + j] * kk[vecOff + j];
      }
      const vi = v[vecOff + i];
      let yi = 0;
      for (let j = 0; j < headDim; j++) {
        const sNew = state[rowOff + j] * w[vecOff + j] - sa * (kk[vecOff + j] * a[vecOff + j]) + vi * k[vecOff + j];
        nextState[rowOff + j] = sNew;
        yi += sNew * r[vecOff + j];
      }
      out[vecOff + i] = yi;
    }
  }
}

function layerNormOut(x: Float32Array, weight: Float32Array, bias: Float32Array, eps: number, out: Float32Array): void {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    varSum += d * d;
  }
  const inv = 1 / Math.sqrt(varSum / n + eps);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
  }
}

function groupNormHeads(
  x: Float32Array,
  weight: Float32Array,
  bias: Float32Array,
  nHeads: number,
  headDim: number,
  eps: number,
  out: Float32Array,
): void {
  for (let h = 0; h < nHeads; h++) {
    const off = h * headDim;
    let mean = 0;
    for (let d = 0; d < headDim; d++) mean += x[off + d];
    mean /= headDim;
    let varSum = 0;
    for (let d = 0; d < headDim; d++) {
      const c = x[off + d] - mean;
      varSum += c * c;
    }
    const inv = 1 / Math.sqrt(varSum / headDim + eps);
    for (let d = 0; d < headDim; d++) {
      out[off + d] = (x[off + d] - mean) * inv * weight[off + d] + bias[off + d];
    }
  }
}

function sigmoidVal(v: number): number {
  const clamped = Math.max(-80, Math.min(80, -v));
  return 1 / (1 + Math.exp(clamped));
}

export function rwkv7ForwardStepCpu(
  tokenId: number,
  cfg: Rwkv7ConfigCpu,
  model: Rwkv7ModelWeightsCpu,
  state: Rwkv7StateCpu,
  gemv: GemvFn = defaultGemvCpu,
  wkvKernel: Rwkv7WkvKernelFn = defaultRwkv7WkvCpu,
): Float32Array {
  const dim = cfg.dim;
  const x = new Float32Array(model.embedTokens.subarray(tokenId * dim, (tokenId + 1) * dim));
  const xn = new Float32Array(dim);
  const dx = new Float32Array(dim);
  const xr = new Float32Array(dim);
  const xw = new Float32Array(dim);
  const xk = new Float32Array(dim);
  const xv = new Float32Array(dim);
  const xa = new Float32Array(dim);
  const xg = new Float32Array(dim);
  const r = new Float32Array(dim);
  const k = new Float32Array(dim);
  const v = new Float32Array(dim);
  const wMid = new Float32Array(cfg.decayLora);
  const wRaw = new Float32Array(dim);
  const decay = new Float32Array(dim);
  const aMid = new Float32Array(cfg.aLora);
  const aRaw = new Float32Array(dim);
  const a = new Float32Array(dim);
  const gMid = new Float32Array(cfg.gLora);
  const g = new Float32Array(dim);
  const kk = new Float32Array(dim);
  const kTilde = new Float32Array(dim);
  const y = new Float32Array(dim);
  const yNorm = new Float32Array(dim);
  const attOut = new Float32Array(dim);
  const ffnMid = new Float32Array(cfg.ffnDim);
  const ffnOut = new Float32Array(dim);
  const layerMatSize = cfg.nHeads * cfg.headDim * cfg.headDim;
  const nextS = new Float32Array(layerMatSize);

  for (let l = 0; l < cfg.nLayers; l++) {
    const lw = model.layers[l];
    const prevOff = l * dim;
    const matOff = l * layerMatSize;

    // 1. Time-Mixing
    layerNormOut(x, lw.ln1W, lw.ln1B, cfg.layerNormEps, xn);
    for (let i = 0; i < dim; i++) {
      dx[i] = state.attXPrev[prevOff + i] - xn[i];
      state.attXPrev[prevOff + i] = xn[i];
      xr[i] = xn[i] + dx[i] * lw.xR[i];
      xw[i] = xn[i] + dx[i] * lw.xW[i];
      xk[i] = xn[i] + dx[i] * lw.xK[i];
      xv[i] = xn[i] + dx[i] * lw.xV[i];
      xa[i] = xn[i] + dx[i] * lw.xA[i];
      xg[i] = xn[i] + dx[i] * lw.xG[i];
    }

    gemv(lw.wR, xr, dim, dim, r);
    gemv(lw.wK, xk, dim, dim, k);
    gemv(lw.wV, xv, dim, dim, v);

    gemv(lw.w1, xw, cfg.decayLora, dim, wMid);
    for (let i = 0; i < cfg.decayLora; i++) wMid[i] = Math.tanh(wMid[i]);
    gemv(lw.w2, wMid, dim, cfg.decayLora, wRaw);
    for (let i = 0; i < dim; i++) decay[i] = Math.exp(DECAY_SCALE * sigmoidVal(lw.w0[i] + wRaw[i]));

    gemv(lw.a1, xa, cfg.aLora, dim, aMid);
    gemv(lw.a2, aMid, dim, cfg.aLora, aRaw);
    for (let i = 0; i < dim; i++) a[i] = sigmoidVal(lw.a0[i] + aRaw[i]);

    gemv(lw.g1, xg, cfg.gLora, dim, gMid);
    for (let i = 0; i < cfg.gLora; i++) gMid[i] = sigmoidVal(gMid[i]);
    gemv(lw.g2, gMid, dim, cfg.gLora, g);

    for (let h = 0; h < cfg.nHeads; h++) {
      const off = h * cfg.headDim;
      let ss = 0;
      for (let d = 0; d < cfg.headDim; d++) {
        const val = k[off + d] * lw.kK[off + d];
        kk[off + d] = val;
        ss += val * val;
      }
      const inv = 1 / Math.sqrt(ss + 1e-12);
      for (let d = 0; d < cfg.headDim; d++) {
        kk[off + d] *= inv;
        kTilde[off + d] = k[off + d] * (1 + (a[off + d] - 1) * lw.kA[off + d]);
      }
    }

    const sSlice = state.wkvState.subarray(matOff, matOff + layerMatSize);
    wkvKernel(y, sSlice, nextS, r, decay, kTilde, v, kk, a, cfg.nHeads, cfg.headDim);
    sSlice.set(nextS);

    groupNormHeads(y, lw.lnXW, lw.lnXB, cfg.nHeads, cfg.headDim, cfg.groupNormEps, yNorm);
    for (let h = 0; h < cfg.nHeads; h++) {
      const off = h * cfg.headDim;
      let bonusDot = 0;
      for (let d = 0; d < cfg.headDim; d++) {
        bonusDot += r[off + d] * kTilde[off + d] * lw.rK[off + d];
      }
      for (let d = 0; d < cfg.headDim; d++) {
        yNorm[off + d] = (yNorm[off + d] + bonusDot * v[off + d]) * g[off + d];
      }
    }
    gemv(lw.wO, yNorm, dim, dim, attOut);
    for (let i = 0; i < dim; i++) x[i] += attOut[i];

    // 2. Channel-Mixing
    layerNormOut(x, lw.ln2W, lw.ln2B, cfg.layerNormEps, xn);
    for (let i = 0; i < dim; i++) {
      xk[i] = xn[i] + (state.ffnXPrev[prevOff + i] - xn[i]) * lw.ffnXK[i];
      state.ffnXPrev[prevOff + i] = xn[i];
    }
    gemv(lw.ffnKey, xk, cfg.ffnDim, dim, ffnMid);
    for (let i = 0; i < cfg.ffnDim; i++) {
      const p = ffnMid[i] > 0 ? ffnMid[i] : 0;
      ffnMid[i] = p * p;
    }
    gemv(lw.ffnValue, ffnMid, dim, cfg.ffnDim, ffnOut);
    for (let i = 0; i < dim; i++) x[i] += ffnOut[i];
  }

  state.pos += 1;
  layerNormOut(x, model.lnOutW, model.lnOutB, cfg.layerNormEps, xn);
  const logits = new Float32Array(cfg.vocabSize);
  gemv(model.head, xn, cfg.vocabSize, dim, logits);
  return logits;
}
