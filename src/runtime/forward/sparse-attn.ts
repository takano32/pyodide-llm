// forward/sparse-attn.ts (T837.2.1, T837.2.2): CPU implementation of Qwen Sparse Attention
// (4-token block Indexer scoring, deterministic Top-K block selection, and selected-block causal attention).

/** Aggregate per-token indexer keys (seqLen * indexDim) up to `pos` inclusive into block means (numBlocks * indexDim). */
export function aggregateKeyBlocksCpu(
  kIndex: Float32Array,
  pos: number,
  indexDim: number,
  blockSize = 4,
): Float32Array {
  const len = pos + 1;
  const numBlocks = Math.ceil(len / blockSize);
  const out = new Float32Array(numBlocks * indexDim);
  for (let b = 0; b < numBlocks; b++) {
    const start = b * blockSize;
    const end = Math.min(start + blockSize, len);
    const inv = 1 / (end - start);
    const outOff = b * indexDim;
    for (let t = start; t < end; t++) {
      const kOff = t * indexDim;
      for (let d = 0; d < indexDim; d++) out[outOff + d] += kIndex[kOff + d];
    }
    for (let d = 0; d < indexDim; d++) out[outOff + d] *= inv;
  }
  return out;
}

/** Select up to `topBlocks` block indices deterministically (always keeping the latest block, sorted ascending). */
export function selectSparseBlocksCpu(
  qIndex: Float32Array,
  kBlocks: Float32Array,
  numBlocks: number,
  indexHeads: number,
  indexDim: number,
  topBlocks: number,
): Int32Array {
  if (topBlocks < 1) throw new Error("topBlocks must be >= 1");
  if (numBlocks <= topBlocks) {
    const all = new Int32Array(numBlocks);
    for (let b = 0; b < numBlocks; b++) all[b] = b;
    return all;
  }
  const scale = 1 / Math.sqrt(indexDim);
  const invHeads = 1 / indexHeads;
  const scores = new Float32Array(numBlocks);
  for (let b = 0; b < numBlocks; b++) {
    const kOff = b * indexDim;
    let total = 0;
    for (let h = 0; h < indexHeads; h++) {
      const qOff = h * indexDim;
      let dot = 0;
      for (let d = 0; d < indexDim; d++) dot += qIndex[qOff + d] * kBlocks[kOff + d];
      total += dot * scale;
    }
    scores[b] = total * invHeads;
  }

  const latest = numBlocks - 1;
  if (topBlocks === 1) return new Int32Array([latest]);

  const picked = new Int32Array(topBlocks);
  const work = scores.slice(0, latest);
  for (let i = 0; i < topBlocks - 1; i++) {
    let bestB = 0;
    let bestS = -Infinity;
    for (let b = 0; b < latest; b++) {
      if (work[b] > bestS) {
        bestS = work[b];
        bestB = b;
      }
    }
    picked[i] = bestB;
    work[bestB] = -Infinity;
  }
  picked[topBlocks - 1] = latest;
  picked.sort();
  return picked;
}

/** Causal multi-head / GQA sparse attention attending only to tokens in `selectedBlocks`. */
export function sparseAttentionCpu(opts: {
  q: Float32Array;
  keys: Float32Array;
  values: Float32Array;
  selectedBlocks: Int32Array;
  pos: number;
  seqLen: number;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  blockSize?: number;
}): Float32Array {
  const { q, keys, values, selectedBlocks, pos, seqLen, nHeads, nKvHeads, headSize, blockSize = 4 } = opts;
  const kvMul = nHeads / nKvHeads;
  const scale = 1 / Math.sqrt(headSize);
  const limit = pos + 1;

  const tokIndices: number[] = [];
  for (let i = 0; i < selectedBlocks.length; i++) {
    const start = selectedBlocks[i] * blockSize;
    const end = Math.min(start + blockSize, limit);
    for (let t = start; t < end; t++) tokIndices.push(t);
  }
  const m = tokIndices.length;
  const out = new Float32Array(nHeads * headSize);
  if (m === 0) return out;
  const att = new Float32Array(m);

  for (let h = 0; h < nHeads; h++) {
    const kvh = (h / kvMul) | 0;
    const qOff = h * headSize;
    const kvHeadBase = kvh * seqLen * headSize;

    let maxS = -Infinity;
    for (let idx = 0; idx < m; idx++) {
      const t = tokIndices[idx];
      const kOff = kvHeadBase + t * headSize;
      let dot = 0;
      for (let d = 0; d < headSize; d++) dot += q[qOff + d] * keys[kOff + d];
      const s = dot * scale;
      att[idx] = s;
      if (s > maxS) maxS = s;
    }

    let sum = 0;
    for (let idx = 0; idx < m; idx++) {
      const p = Math.exp(att[idx] - maxS);
      att[idx] = p;
      sum += p;
    }
    const invSum = sum > 0 ? 1 / sum : 0;

    for (let idx = 0; idx < m; idx++) {
      const w = att[idx] * invSum;
      const vOff = kvHeadBase + tokIndices[idx] * headSize;
      for (let d = 0; d < headSize; d++) out[qOff + d] += w * values[vOff + d];
    }
  }
  return out;
}

/**
 * T908.1.1: Policy-9 CPU/GPU auto-routing thresholds for Sparse Attention.
 * Grounded in real iPhone Safari measurement (T876 / 2026-12-10-iphone-safari.md):
 * Sparse Attention measured 0.10x (GPU ÷ CPU) at 256 ctx · top-8×4 because WebGPU
 * dispatch overhead dominates at small context lengths and small selected-block counts.
 */
export type SparseAttnGpuThresholds = {
  /** Minimum context length (`pos + 1`) required before routing Sparse Attention to WebGPU. */
  readonly minContextLen: number;
  /** Minimum selected block count required before routing Sparse Attention to WebGPU. */
  readonly minSelectedBlocks: number;
  /** Minimum attended tokens (`numSelected * blockSize`) required before routing to WebGPU. */
  readonly minAttendedTokens: number;
  /** Minimum measured GPU/CPU speedup ratio required to keep WebGPU routing enabled. */
  readonly minGpuSpeedupRatio: number;
};

export const SPARSE_ATTN_GPU_THRESHOLDS: SparseAttnGpuThresholds = {
  minContextLen: 1024,
  minSelectedBlocks: 16,
  minAttendedTokens: 64,
  minGpuSpeedupRatio: 1.0,
};

export type SparseAttnRouteOptions = {
  pos: number;
  numSelected: number;
  blockSize?: number;
  measuredGpuToCpuRatio?: number | null;
  forceBackend?: "cpu" | "gpu";
  thresholds?: Partial<SparseAttnGpuThresholds>;
};

export type SparseAttnRouteDecision = {
  useGpu: boolean;
  reason: string;
};

/** Decide whether Sparse Attention should execute on WebGPU or fall back to CPU (Policy 9). */
export function shouldUseSparseAttnGpu(opts: SparseAttnRouteOptions): SparseAttnRouteDecision {
  if (opts.forceBackend === "gpu") return { useGpu: true, reason: "forced-gpu" };
  if (opts.forceBackend === "cpu") return { useGpu: false, reason: "forced-cpu" };

  const minContextLen = opts.thresholds?.minContextLen ?? SPARSE_ATTN_GPU_THRESHOLDS.minContextLen;
  const minSelectedBlocks = opts.thresholds?.minSelectedBlocks ?? SPARSE_ATTN_GPU_THRESHOLDS.minSelectedBlocks;
  const minAttendedTokens = opts.thresholds?.minAttendedTokens ?? SPARSE_ATTN_GPU_THRESHOLDS.minAttendedTokens;
  const minGpuSpeedupRatio = opts.thresholds?.minGpuSpeedupRatio ?? SPARSE_ATTN_GPU_THRESHOLDS.minGpuSpeedupRatio;

  const ratio = opts.measuredGpuToCpuRatio;
  if (typeof ratio === "number" && Number.isFinite(ratio) && ratio < minGpuSpeedupRatio) {
    return {
      useGpu: false,
      reason: `measured-ratio-below-threshold (${ratio.toFixed(2)}x < ${minGpuSpeedupRatio.toFixed(2)}x)`,
    };
  }

  const contextLen = Math.max(0, opts.pos + 1);
  if (contextLen < minContextLen) {
    return {
      useGpu: false,
      reason: `context-below-threshold (${contextLen} < ${minContextLen})`,
    };
  }

  const blockSize = Math.max(1, opts.blockSize ?? 4);
  const attendedTokens = Math.max(0, opts.numSelected) * blockSize;
  if (opts.numSelected < minSelectedBlocks || attendedTokens < minAttendedTokens) {
    return {
      useGpu: false,
      reason: `selected-blocks-below-threshold (${opts.numSelected}x${blockSize}=${attendedTokens} < ${minSelectedBlocks} blocks / ${minAttendedTokens} tokens)`,
    };
  }

  return { useGpu: true, reason: "above-gpu-threshold" };
}


function rmsNorm1dInto(vec: Float32Array, offset: number, weight: Float32Array, len: number, eps: number): void {
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const v = vec[offset + i];
    sumSq += v * v;
  }
  const inv = Math.fround(1 / Math.sqrt(sumSq / len + eps));
  for (let i = 0; i < len; i++) {
    vec[offset + i] = Math.fround(Math.fround(vec[offset + i] * inv) * weight[i]);
  }
}

/** T3009.3: Project normalized hidden state `xb` into MQA indexer queries `(indexHeads * indexDim)` and shared key `(indexDim)`. */
export function projectIndexerQkCpu(opts: {
  xb: Float32Array;
  qProj: Float32Array;
  kProj: Float32Array;
  qNorm?: Float32Array | null;
  kNorm?: Float32Array | null;
  dim: number;
  indexHeads: number;
  indexDim: number;
  eps?: number;
}): { qIndex: Float32Array; kIndex: Float32Array } {
  const { xb, qProj, kProj, qNorm = null, kNorm = null, dim, indexHeads, indexDim, eps = 1e-6 } = opts;
  const qRows = indexHeads * indexDim;
  if (xb.length < dim) throw new Error(`xb length (${xb.length}) < dim (${dim})`);
  if (qProj.length < qRows * dim) throw new Error(`qProj length (${qProj.length}) < ${qRows * dim}`);
  if (kProj.length < indexDim * dim) throw new Error(`kProj length (${kProj.length}) < ${indexDim * dim}`);

  const qIndex = new Float32Array(qRows);
  for (let r = 0; r < qRows; r++) {
    const rowOff = r * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += qProj[rowOff + d] * xb[d];
    qIndex[r] = Math.fround(acc);
  }
  if (qNorm) {
    if (qNorm.length < indexDim) throw new Error(`qNorm length (${qNorm.length}) < indexDim (${indexDim})`);
    for (let h = 0; h < indexHeads; h++) {
      rmsNorm1dInto(qIndex, h * indexDim, qNorm, indexDim, eps);
    }
  }

  const kIndex = new Float32Array(indexDim);
  for (let r = 0; r < indexDim; r++) {
    const rowOff = r * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += kProj[rowOff + d] * xb[d];
    kIndex[r] = Math.fround(acc);
  }
  if (kNorm) {
    if (kNorm.length < indexDim) throw new Error(`kNorm length (${kNorm.length}) < indexDim (${indexDim})`);
    rmsNorm1dInto(kIndex, 0, kNorm, indexDim, eps);
  }
  return { qIndex, kIndex };
}

export type CheckpointSparseIndexer = {
  projectAndCache: (layer: number, pos: number, xb: Float32Array) => { qIndex: Float32Array; kCache: Float32Array };
  clear: () => void;
};

/** T3009.3: Stateful per-attending-layer Qwen4 sparse indexer backed by checkpoint float32 tensors in WASM memory. */
export function createCheckpointSparseIndexer(opts: {
  getMemoryF32: () => Float32Array;
  qProjOff: number;
  kProjOff: number;
  qNormOff: number;
  kNormOff: number;
  attendingLayers: number;
  seqLen: number;
  dim: number;
  indexHeads: number;
  indexDim: number;
  eps: number;
}): CheckpointSparseIndexer {
  const { getMemoryF32, qProjOff, kProjOff, qNormOff, kNormOff, attendingLayers, seqLen, dim, indexHeads, indexDim, eps } = opts;
  const qStride = indexHeads * indexDim * dim;
  const kStride = indexDim * dim;
  const kCaches: Float32Array[] = Array.from({ length: attendingLayers }, () => new Float32Array(seqLen * indexDim));

  return {
    projectAndCache(layer: number, pos: number, xb: Float32Array) {
      const F = getMemoryF32();
      const qBase = qProjOff / 4 + layer * qStride;
      const kBase = kProjOff / 4 + layer * kStride;
      const qNorm = qNormOff ? F.subarray(qNormOff / 4 + layer * indexDim, qNormOff / 4 + (layer + 1) * indexDim) : null;
      const kNorm = kNormOff ? F.subarray(kNormOff / 4 + layer * indexDim, kNormOff / 4 + (layer + 1) * indexDim) : null;
      const { qIndex, kIndex } = projectIndexerQkCpu({
        xb,
        qProj: F.subarray(qBase, qBase + qStride),
        kProj: F.subarray(kBase, kBase + kStride),
        qNorm,
        kNorm,
        dim,
        indexHeads,
        indexDim,
        eps,
      });
      const kCache = kCaches[layer];
      kCache.set(kIndex, pos * indexDim);
      return { qIndex, kCache };
    },
    clear() {
      for (const cache of kCaches) cache.fill(0);
    },
  };
}
