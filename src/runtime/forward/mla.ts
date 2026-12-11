// forward/mla.ts (T957.2.1 & T957.2.2): DeepSeek Multi-Head Latent Attention (MLA)
// compressed latent KV cache, WASM-SIMD-hookable low-rank projection GEMV path, and
// compressed latent KV read/expand + online-softmax attention.

export type MlaConfigCpu = {
  readonly dim: number;
  readonly nHeads: number;
  readonly kvLoraRank: number;
  readonly qkNopeHeadDim: number;
  readonly qkRopeHeadDim: number;
  readonly vHeadDim: number;
  readonly qLoraRank?: number;
  readonly ropeTheta?: number;
  readonly rmsNormEps?: number;
};

export type MlaWeightsCpu = {
  /** Direct Q projection [nHeads * (dNope + dRope), dim] when qLoraRank is omitted. */
  readonly wQ?: Float32Array;
  /** Low-rank Q down-projection [qLoraRank, dim] when qLoraRank is set. */
  readonly wDq?: Float32Array;
  readonly qANorm?: Float32Array;
  /** Low-rank Q up-projection [nHeads * (dNope + dRope), qLoraRank] when qLoraRank is set. */
  readonly wUq?: Float32Array;
  /** Compressed KV latent projection [kvLoraRank, dim]. */
  readonly wDkv: Float32Array;
  /** Decoupled RoPE key projection [qkRopeHeadDim, dim]. */
  readonly wKr: Float32Array;
  /** RMSNorm weight for compressed KV latent [kvLoraRank]. */
  readonly kvANorm: Float32Array;
  /** Expanded K-nope projection per head [nHeads * qkNopeHeadDim * kvLoraRank]. */
  readonly wUk: Float32Array;
  /** Expanded V projection per head [nHeads * vHeadDim * kvLoraRank]. */
  readonly wUv: Float32Array;
  /** Output projection [dim, nHeads * vHeadDim]. */
  readonly wO: Float32Array;
};

/** Pluggable GEMV kernel (connects to existing WASM SIMD GEMV when available, or CPU fallback). */
export type GemvFn = (weight: Float32Array, input: Float32Array, rows: number, cols: number, out: Float32Array) => void;

export function defaultGemvCpu(
  weight: Float32Array,
  input: Float32Array,
  rows: number,
  cols: number,
  out: Float32Array,
): void {
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += weight[base + c] * input[c];
    }
    out[r] = sum;
  }
}

/** Compressed latent KV cache storing `[c_kv (kvLoraRank) || k_rope (qkRopeHeadDim)]` per token (T957.2.2). */
export class MlaCompressedCacheCpu {
  readonly nLayers: number;
  readonly maxSeqLen: number;
  readonly kvLoraRank: number;
  readonly qkRopeHeadDim: number;
  readonly slotDim: number;
  readonly data: Float32Array;

  constructor(nLayers: number, maxSeqLen: number, kvLoraRank: number, qkRopeHeadDim: number) {
    if (nLayers <= 0 || maxSeqLen <= 0 || kvLoraRank <= 0 || qkRopeHeadDim <= 0) {
      throw new Error("MlaCompressedCacheCpu dimensions must be positive");
    }
    this.nLayers = nLayers;
    this.maxSeqLen = maxSeqLen;
    this.kvLoraRank = kvLoraRank;
    this.qkRopeHeadDim = qkRopeHeadDim;
    this.slotDim = kvLoraRank + qkRopeHeadDim;
    this.data = new Float32Array(nLayers * maxSeqLen * this.slotDim);
  }

  reset(): void {
    this.data.fill(0);
  }

  slotOffset(layer: number, pos: number): number {
    return (layer * this.maxSeqLen + pos) * this.slotDim;
  }

  update(layer: number, pos: number, cKv: Float32Array, kRope: Float32Array): void {
    const off = this.slotOffset(layer, pos);
    this.data.set(cKv.subarray(0, this.kvLoraRank), off);
    this.data.set(kRope.subarray(0, this.qkRopeHeadDim), off + this.kvLoraRank);
  }

  readSlot(layer: number, pos: number): { cKv: Float32Array; kRope: Float32Array } {
    const off = this.slotOffset(layer, pos);
    return {
      cKv: this.data.subarray(off, off + this.kvLoraRank),
      kRope: this.data.subarray(off + this.kvLoraRank, off + this.slotDim),
    };
  }

  memoryBytes(): number {
    return this.data.byteLength;
  }

  compressionRatio(nKvHeads: number, headDim: number): number {
    const gqaBytes = this.nLayers * this.maxSeqLen * 2 * nKvHeads * headDim * 4;
    return gqaBytes > 0 ? 1 - this.memoryBytes() / gqaBytes : 0;
  }
}

function rmsNormInPlace(vec: Float32Array, weight: Float32Array, eps: number): void {
  const n = vec.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += vec[i] * vec[i];
  const inv = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) vec[i] = vec[i] * inv * weight[i];
}

function applyDecoupledRopeInPlace(vec: Float32Array, offset: number, dRope: number, pos: number, theta: number): void {
  for (let i = 0; i < dRope; i += 2) {
    const freq = 1 / Math.pow(theta, i / dRope);
    const angle = pos * freq;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const v0 = vec[offset + i];
    const v1 = vec[offset + i + 1];
    vec[offset + i] = v0 * cos - v1 * sin;
    vec[offset + i + 1] = v0 * sin + v1 * cos;
  }
}

/**
 * Single-token DeepSeek MLA forward step on CPU/WASM (T957.2.1 & T957.2.2).
 *
 * Uses absorbed `q_nope @ W_UK` scoring against the compressed latent KV cache with online softmax,
 * then projects the attended latent context through `W_UV` and `W_O`.
 */
export function mlaForwardStepCpu(
  x: Float32Array,
  pos: number,
  layer: number,
  cfg: MlaConfigCpu,
  weights: MlaWeightsCpu,
  cache: MlaCompressedCacheCpu,
  gemv: GemvFn = defaultGemvCpu,
): Float32Array {
  const eps = cfg.rmsNormEps ?? 1e-6;
  const theta = cfg.ropeTheta ?? 10000;
  const qkHeadDim = cfg.qkNopeHeadDim + cfg.qkRopeHeadDim;

  // 1. Query projection
  const qFull = new Float32Array(cfg.nHeads * qkHeadDim);
  if (cfg.qLoraRank !== undefined && cfg.qLoraRank !== null) {
    if (!weights.wDq || !weights.qANorm || !weights.wUq) {
      throw new Error("Low-rank Q weights (wDq, qANorm, wUq) are required when qLoraRank is set");
    }
    const cQ = new Float32Array(cfg.qLoraRank);
    gemv(weights.wDq, x, cfg.qLoraRank, cfg.dim, cQ);
    rmsNormInPlace(cQ, weights.qANorm, eps);
    gemv(weights.wUq, cQ, cfg.nHeads * qkHeadDim, cfg.qLoraRank, qFull);
  } else {
    if (!weights.wQ) throw new Error("Direct Q weight (wQ) is required when qLoraRank is omitted");
    gemv(weights.wQ, x, cfg.nHeads * qkHeadDim, cfg.dim, qFull);
  }

  for (let h = 0; h < cfg.nHeads; h++) {
    applyDecoupledRopeInPlace(qFull, h * qkHeadDim + cfg.qkNopeHeadDim, cfg.qkRopeHeadDim, pos, theta);
  }

  // 2. Compressed KV latent + decoupled RoPE key -> update cache
  const cKvNow = new Float32Array(cfg.kvLoraRank);
  gemv(weights.wDkv, x, cfg.kvLoraRank, cfg.dim, cKvNow);
  rmsNormInPlace(cKvNow, weights.kvANorm, eps);

  const kRopeNow = new Float32Array(cfg.qkRopeHeadDim);
  gemv(weights.wKr, x, cfg.qkRopeHeadDim, cfg.dim, kRopeNow);
  applyDecoupledRopeInPlace(kRopeNow, 0, cfg.qkRopeHeadDim, pos, theta);

  cache.update(layer, pos, cKvNow, kRopeNow);

  // 3. Absorbed compressed-KV online-softmax attention per head
  const scale = 1 / Math.sqrt(qkHeadDim);
  const concat = new Float32Array(cfg.nHeads * cfg.vHeadDim);
  const qAbs = new Float32Array(cfg.kvLoraRank);
  const latentCtx = new Float32Array(cfg.kvLoraRank);
  const headOut = new Float32Array(cfg.vHeadDim);

  for (let h = 0; h < cfg.nHeads; h++) {
    const qBase = h * qkHeadDim;
    const ukBase = h * cfg.qkNopeHeadDim * cfg.kvLoraRank;

    // qAbs[c] = sum_d qNope[d] * wUk[h, d, c]
    qAbs.fill(0);
    for (let d = 0; d < cfg.qkNopeHeadDim; d++) {
      const qv = qFull[qBase + d];
      const rowOff = ukBase + d * cfg.kvLoraRank;
      for (let c = 0; c < cfg.kvLoraRank; c++) {
        qAbs[c] += qv * weights.wUk[rowOff + c];
      }
    }

    // Online softmax over positions 0..pos reading directly from compressed cache
    let maxScore = -Infinity;
    let sumExp = 0;
    latentCtx.fill(0);

    for (let t = 0; t <= pos; t++) {
      const { cKv, kRope } = cache.readSlot(layer, t);
      let score = 0;
      for (let c = 0; c < cfg.kvLoraRank; c++) score += qAbs[c] * cKv[c];
      for (let r = 0; r < cfg.qkRopeHeadDim; r++) score += qFull[qBase + cfg.qkNopeHeadDim + r] * kRope[r];
      score *= scale;

      if (score > maxScore) {
        const rescale = maxScore === -Infinity ? 0 : Math.exp(maxScore - score);
        sumExp = sumExp * rescale + 1;
        for (let c = 0; c < cfg.kvLoraRank; c++) {
          latentCtx[c] = latentCtx[c] * rescale + cKv[c];
        }
        maxScore = score;
      } else {
        const w = Math.exp(score - maxScore);
        sumExp += w;
        for (let c = 0; c < cfg.kvLoraRank; c++) {
          latentCtx[c] += w * cKv[c];
        }
      }
    }

    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let c = 0; c < cfg.kvLoraRank; c++) latentCtx[c] *= invSum;

    // Project attended latent context through W_UV[h] -> headOut (vHeadDim)
    const uvSlice = weights.wUv.subarray(
      h * cfg.vHeadDim * cfg.kvLoraRank,
      (h + 1) * cfg.vHeadDim * cfg.kvLoraRank,
    );
    gemv(uvSlice, latentCtx, cfg.vHeadDim, cfg.kvLoraRank, headOut);
    concat.set(headOut, h * cfg.vHeadDim);
  }

  // 4. Output projection W_O
  const out = new Float32Array(cfg.dim);
  gemv(weights.wO, concat, cfg.dim, cfg.nHeads * cfg.vHeadDim, out);
  return out;
}
