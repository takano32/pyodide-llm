// forward/ngram-ple.ts (T839.2.1, T839.2.2, hardened in T1727): OPFS on-demand N-gram Embedding (PLE)
// row reader, Q4/Q8 dequantizer, bounded LRU cache, and target-layer residual addition.

export type PleQuant = "int8" | "int4";

export type PleRowReader = (offset: number, bytes: number, dst: Uint8Array) => void;

export const DEFAULT_PLE_PRIME = 1_000_003;

function requireSafeInt(value: number, name: string, min: number): number {
  if (!Number.isSafeInteger(value) || value < min) {
    throw new Error(`Invalid ${name}: expected integer >= ${min}, got ${value}`);
  }
  return value;
}

/** Deterministic polynomial rolling hash over the last `n` tokens, matching Python `ngram_bucket`. */
export function ngramBucket(tokens: readonly number[], n: number, buckets: number, prime = DEFAULT_PLE_PRIME): number {
  if (!Number.isSafeInteger(n) || n < 1 || !Number.isSafeInteger(buckets) || buckets < 1) {
    throw new Error(`Invalid n-gram parameters: n=${n}, buckets=${buckets}`);
  }
  requireSafeInt(prime, "prime", 1);
  const bBig = BigInt(buckets);
  const pBig = BigInt(prime);
  const pad = Math.max(0, n - tokens.length);
  let h = 0n;
  for (let i = 0; i < pad; i++) {
    h = (h * pBig + 1n) % bBig;
  }
  const start = Math.max(0, tokens.length - n);
  for (let i = start; i < tokens.length; i++) {
    const rawTok = tokens[i];
    if (!Number.isSafeInteger(rawTok) || rawTok < 0) {
      throw new Error(`Invalid token at index ${i}: ${rawTok}`);
    }
    const tok = BigInt(rawTok);
    h = (h * pBig + tok + 1n) % bBig;
  }
  return Number(h);
}

/** Byte stride of one quantized PLE row: 4-byte little-endian f32 scale + quantized payload. */
export function pleRowStride(dim: number, quant: PleQuant): number {
  requireSafeInt(dim, "dim", 1);
  if (quant !== "int8" && quant !== "int4") {
    throw new Error(`Unsupported PLE quant format: ${String(quant)}`);
  }
  return quant === "int8" ? 4 + dim : 4 + Math.ceil(dim / 2);
}

/** Decode one quantized PLE row from `bytes` into float32 [dim]. */
const SCALE_BYTES = new Uint8Array(4);
const SCALE_F32 = new Float32Array(SCALE_BYTES.buffer);

export function dequantizePleRow(bytes: Uint8Array, dim: number, quant: PleQuant, out = new Float32Array(dim)): Float32Array {
  const requiredBytes = pleRowStride(dim, quant);
  if (bytes.length < requiredBytes) {
    throw new Error(`PLE row buffer too small: got ${bytes.length} bytes, need at least ${requiredBytes}`);
  }
  if (out.length < dim) {
    throw new Error(`PLE output buffer too small: got ${out.length} elements, need at least ${dim}`);
  }
  SCALE_BYTES[0] = bytes[0];
  SCALE_BYTES[1] = bytes[1];
  SCALE_BYTES[2] = bytes[2];
  SCALE_BYTES[3] = bytes[3];
  const scale = SCALE_F32[0];
  if (!Number.isFinite(scale)) {
    throw new Error(`Non-finite PLE row scale: ${scale}`);
  }
  if (quant === "int8") {
    for (let i = 0; i < dim; i++) {
      const u = bytes[4 + i];
      const q = u >= 128 ? u - 256 : u;
      out[i] = Math.fround(q * scale);
    }
    return out;
  }
  for (let i = 0; i < dim; i++) {
    const byte = bytes[4 + (i >> 1)];
    const nib = (i & 1) === 0 ? byte & 0xf : (byte >> 4) & 0xf;
    out[i] = Math.fround((nib - 8) * scale);
  }
  return out;
}

export type NgramPleOptions = {
  n: number;
  buckets: number;
  dim: number;
  targetLayer: number;
  quant: PleQuant;
  baseOffset?: number;
  cacheRows?: number;
  readRow: PleRowReader;
};

/** Bounded-memory OPFS on-demand N-gram PLE table reader with LRU row cache. */
export class NgramPleReader {
  readonly n: number;
  readonly buckets: number;
  readonly dim: number;
  readonly targetLayer: number;
  readonly quant: PleQuant;
  readonly stride: number;
  private readonly baseOffset: number;
  private readonly maxRows: number;
  private readonly readRow: PleRowReader;
  private readonly scratch: Uint8Array;
  private readonly cache = new Map<number, Float32Array>();
  private disposed = false;
  hits = 0;
  misses = 0;

  constructor(opts: NgramPleOptions) {
    this.n = requireSafeInt(opts.n, "n", 1);
    this.buckets = requireSafeInt(opts.buckets, "buckets", 1);
    this.dim = requireSafeInt(opts.dim, "dim", 1);
    this.targetLayer = requireSafeInt(opts.targetLayer, "targetLayer", 0);
    this.quant = opts.quant;
    this.stride = pleRowStride(this.dim, this.quant);
    this.baseOffset = requireSafeInt(opts.baseOffset ?? 0, "baseOffset", 0);
    if (this.baseOffset + this.buckets * this.stride > Number.MAX_SAFE_INTEGER) {
      throw new Error(`PLE table byte range exceeds MAX_SAFE_INTEGER: baseOffset=${this.baseOffset}, buckets=${this.buckets}, stride=${this.stride}`);
    }
    this.maxRows = opts.cacheRows === undefined ? 256 : requireSafeInt(opts.cacheRows, "cacheRows", 1);
    if (typeof opts.readRow !== "function") {
      throw new Error("readRow must be a function");
    }
    this.readRow = opts.readRow;
    this.scratch = new Uint8Array(this.stride);
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  get cacheSize(): number {
    return this.cache.size;
  }

  /** Clear cached decoded rows and wipe the reusable scratch buffer. */
  clearCache(): void {
    this.cache.clear();
    this.scratch.fill(0);
  }

  /** Release cached rows and mark this reader closed (idempotent). */
  dispose(): void {
    if (this.disposed) return;
    this.clearCache();
    this.disposed = true;
  }

  lookup(tokens: readonly number[]): Float32Array {
    if (this.disposed) {
      throw new Error("NgramPleReader has been disposed");
    }
    const bucket = ngramBucket(tokens, this.n, this.buckets);
    const cached = this.cache.get(bucket);
    if (cached) {
      this.hits++;
      this.cache.delete(bucket);
      this.cache.set(bucket, cached);
      return cached;
    }
    this.misses++;
    this.scratch.fill(0);
    let decoded: Float32Array;
    try {
      this.readRow(this.baseOffset + bucket * this.stride, this.stride, this.scratch);
      decoded = dequantizePleRow(this.scratch, this.dim, this.quant);
    } finally {
      this.scratch.fill(0);
    }
    if (this.cache.size >= this.maxRows) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) this.cache.delete(oldest);
    }
    this.cache.set(bucket, decoded);
    return decoded;
  }

  /** Add the N-gram PLE vector in-place to `hidden` only when `layer === targetLayer`. */
  addToLayer(hidden: Float32Array, tokens: readonly number[], layer: number): boolean {
    if (this.disposed) {
      throw new Error("NgramPleReader has been disposed");
    }
    requireSafeInt(layer, "layer", 0);
    if (layer !== this.targetLayer) return false;
    if (hidden.length < this.dim) {
      throw new Error(`hidden buffer too small: got ${hidden.length}, need at least ${this.dim}`);
    }
    const row = this.lookup(tokens);
    for (let i = 0; i < this.dim; i++) hidden[i] += row[i];
    return true;
  }
}


function pleRmsNorm(vec: Float32Array, weight: Float32Array, eps: number): Float32Array {
  const len = vec.length;
  let sumSq = 0;
  for (let i = 0; i < len; i++) sumSq += vec[i] * vec[i];
  const inv = Math.fround(1 / Math.sqrt(sumSq / len + eps));
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = Math.fround(Math.fround(vec[i] * inv) * weight[i]);
  return out;
}

/** T3009.3: Look up a Qwen4 N-gram PLE embedding vector from a flat float32 table `(buckets * embedDim)`. */
export function qwen4PleEmbedCpu(opts: {
  tokens: readonly number[];
  table: Float32Array;
  buckets: number;
  embedDim: number;
  n: number;
  headVocabSizes?: readonly number[];
  headOffsets?: readonly number[];
  layerMultipliers?: readonly number[];
  projDim?: number;
  prime?: number;
}): Float32Array {
  const { tokens, table, buckets, embedDim, n, headVocabSizes, headOffsets, layerMultipliers, projDim, prime = DEFAULT_PLE_PRIME } = opts;
  requireSafeInt(buckets, "buckets", 1);
  requireSafeInt(embedDim, "embedDim", 1);
  if (table.length < buckets * embedDim) {
    throw new Error(`PLE table too small: got ${table.length}, need ${buckets * embedDim}`);
  }
  if (headVocabSizes && headVocabSizes.length > 0) {
    const numHeads = headVocabSizes.length;
    if (projDim !== undefined && projDim === numHeads * embedDim) {
      const out = new Float32Array(projDim);
      for (let h = 0; h < numHeads; h++) {
        const vs = headVocabSizes[h];
        const off = headOffsets && h < headOffsets.length ? headOffsets[h] : 0;
        const mult = layerMultipliers && h < layerMultipliers.length ? layerMultipliers[h] : prime;
        const b = ngramBucket(tokens, n, vs, mult);
        const rowIdx = (off + b) % buckets;
        const rowOff = rowIdx * embedDim;
        out.set(table.subarray(rowOff, rowOff + embedDim), h * embedDim);
      }
      return out;
    }
    const out = new Float32Array(embedDim);
    for (let h = 0; h < numHeads; h++) {
      const vs = headVocabSizes[h];
      const off = headOffsets && h < headOffsets.length ? headOffsets[h] : 0;
      const mult = layerMultipliers && h < layerMultipliers.length ? layerMultipliers[h] : prime;
      const b = ngramBucket(tokens, n, vs, mult);
      const rowIdx = (off + b) % buckets;
      const rowOff = rowIdx * embedDim;
      for (let d = 0; d < embedDim; d++) out[d] += table[rowOff + d];
    }
    const inv = Math.fround(1 / numHeads);
    for (let d = 0; d < embedDim; d++) out[d] = Math.fround(out[d] * inv);
    return out;
  }
  const out = new Float32Array(embedDim);
  const b = ngramBucket(tokens, n, buckets, prime);
  out.set(table.subarray(b * embedDim, (b + 1) * embedDim));
  return out;
}

/** T3009.3: Qwen4 N-gram PLE conditional memory forward step matching Python `qwen4_ple_step`. */
export function qwen4PleStepCpu(opts: {
  hidden: Float32Array;
  pleEmb: Float32Array;
  convState: Float32Array;
  pleKey: Float32Array;
  pleValue: Float32Array;
  pleConv1d: Float32Array;
  pleNormConv: Float32Array;
  pleNormKey: Float32Array;
  pleNormQuery: Float32Array;
  dim: number;
  embedDim: number;
  convKernel: number;
  vDim?: number;
  eps?: number;
}): { out: Float32Array; nextState: Float32Array } {
  const {
    hidden, pleEmb, convState, pleKey, pleValue, pleConv1d,
    pleNormConv, pleNormKey, pleNormQuery, dim, embedDim, convKernel, vDim = dim, eps = 1e-6,
  } = opts;
  requireSafeInt(dim, "dim", 1);
  requireSafeInt(vDim, "vDim", 1);
  requireSafeInt(embedDim, "embedDim", 1);
  requireSafeInt(convKernel, "convKernel", 1);
  if (dim % vDim !== 0) {
    throw new Error(`qwen4PleStepCpu: vDim (${vDim}) must divide dim (${dim})`);
  }
  const streams = dim / vDim;

  const kRaw = new Float32Array(dim);
  for (let r = 0; r < dim; r++) {
    const rowOff = r * embedDim;
    let accK = 0;
    for (let d = 0; d < embedDim; d++) accK += pleKey[rowOff + d] * pleEmb[d];
    kRaw[r] = Math.fround(accK);
  }
  const vBase = new Float32Array(vDim);
  for (let r = 0; r < vDim; r++) {
    const rowOff = r * embedDim;
    let accV = 0;
    for (let d = 0; d < embedDim; d++) accV += pleValue[rowOff + d] * pleEmb[d];
    vBase[r] = Math.fround(accV);
  }

  const invSqrtV = 1 / Math.sqrt(vDim);
  const gv = new Float32Array(dim);
  for (let s = 0; s < streams; s++) {
    const sOff = s * vDim;
    const qS = pleRmsNorm(hidden.subarray(sOff, sOff + vDim), pleNormQuery.subarray(sOff, sOff + vDim), eps);
    const kS = pleRmsNorm(kRaw.subarray(sOff, sOff + vDim), pleNormKey.subarray(sOff, sOff + vDim), eps);
    let dot = 0;
    for (let d = 0; d < vDim; d++) dot += qS[d] * kS[d];
    const score = Math.max(-60, Math.min(60, dot * invSqrtV));
    const gate = Math.fround(1 / (1 + Math.exp(-score)));
    for (let d = 0; d < vDim; d++) gv[sOff + d] = Math.fround(gate * vBase[d]);
  }

  const convOut = new Float32Array(dim);
  const stateTaps = convKernel - 1;
  for (let tap = 0; tap < stateTaps; tap++) {
    const wOff = tap * dim;
    const sOff = tap * dim;
    for (let d = 0; d < dim; d++) convOut[d] += pleConv1d[wOff + d] * convState[sOff + d];
  }
  const lastWOff = stateTaps * dim;
  for (let d = 0; d < dim; d++) convOut[d] = Math.fround(convOut[d] + pleConv1d[lastWOff + d] * gv[d]);

  const nextState = new Float32Array(stateTaps * dim);
  if (stateTaps > 0) {
    if (stateTaps > 1) nextState.set(convState.subarray(dim, stateTaps * dim), 0);
    nextState.set(gv, (stateTaps - 1) * dim);
  }

  const out = new Float32Array(dim);
  for (let s = 0; s < streams; s++) {
    const sOff = s * vDim;
    const convNormed = pleRmsNorm(convOut.subarray(sOff, sOff + vDim), pleNormConv.subarray(sOff, sOff + vDim), eps);
    for (let d = 0; d < vDim; d++) {
      const c = convNormed[d];
      const clipped = Math.max(-60, Math.min(60, c));
      const act = Math.fround(c / (1 + Math.exp(-clipped)));
      out[sOff + d] = Math.fround(hidden[sOff + d] + gv[sOff + d] + act);
    }
  }
  return { out, nextState };
}

export type CheckpointNgramPle = {
  hasLayer: (layer: number) => boolean;
  reset: () => void;
  applyLayer: (hidden: Float32Array, tokens: readonly number[], layer: number) => boolean;
};

/** T3009.3: Stateful checkpoint-backed Qwen4 N-gram PLE runtime reading float32 tensors from WASM memory. */
export function createCheckpointNgramPle(opts: {
  getMemoryF32: () => Float32Array;
  tableOff: number;
  conv1dOff: number;
  keyOff: number;
  valueOff: number;
  normConvOff: number;
  normKeyOff: number;
  normQueryOff: number;
  n: number;
  buckets: number;
  dim: number;
  pleDim?: number;
  embedDim: number;
  projDim?: number;
  convKernel: number;
  layers: readonly number[];
  headVocabSizes?: readonly number[];
  headOffsets?: readonly number[];
  layerMultipliers?: readonly number[];
  eps: number;
}): CheckpointNgramPle {
  const {
    getMemoryF32, tableOff, conv1dOff, keyOff, valueOff, normConvOff, normKeyOff, normQueryOff,
    n, buckets, dim, pleDim = dim, embedDim, projDim = embedDim, convKernel, layers,
    headVocabSizes, headOffsets, layerMultipliers, eps,
  } = opts;
  const layerMap = new Map<number, number>();
  layers.forEach((layer, idx) => layerMap.set(layer, idx));
  const convStates = layers.map(() => new Float32Array(Math.max(0, convKernel - 1) * pleDim));
  const convStride = convKernel * pleDim;
  const keyStride = pleDim * projDim;
  const valStride = dim * projDim;

  return {
    hasLayer(layer: number) {
      return layerMap.has(layer);
    },
    reset() {
      for (const s of convStates) s.fill(0);
    },
    applyLayer(hidden: Float32Array, tokens: readonly number[], layer: number) {
      const pIdx = layerMap.get(layer);
      if (pIdx === undefined) return false;
      const F = getMemoryF32();
      const table = F.subarray(tableOff / 4, tableOff / 4 + buckets * embedDim);
      const pleEmb = qwen4PleEmbedCpu({
        tokens, table, buckets, embedDim, n, headVocabSizes, headOffsets, layerMultipliers, projDim,
      });
      const { out, nextState } = qwen4PleStepCpu({
        hidden,
        pleEmb,
        convState: convStates[pIdx],
        pleKey: F.subarray(keyOff / 4 + pIdx * keyStride, keyOff / 4 + (pIdx + 1) * keyStride),
        pleValue: F.subarray(valueOff / 4 + pIdx * valStride, valueOff / 4 + (pIdx + 1) * valStride),
        pleConv1d: F.subarray(conv1dOff / 4 + pIdx * convStride, conv1dOff / 4 + (pIdx + 1) * convStride),
        pleNormConv: F.subarray(normConvOff / 4 + pIdx * pleDim, normConvOff / 4 + (pIdx + 1) * pleDim),
        pleNormKey: F.subarray(normKeyOff / 4 + pIdx * pleDim, normKeyOff / 4 + (pIdx + 1) * pleDim),
        pleNormQuery: F.subarray(normQueryOff / 4 + pIdx * pleDim, normQueryOff / 4 + (pIdx + 1) * pleDim),
        dim: pleDim,
        vDim: dim,
        embedDim: projDim,
        convKernel,
        eps,
      });
      convStates[pIdx].set(nextState);
      hidden.set(out);
      return true;
    },
  };
}
