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
    if (!Number.isFinite(rawTok)) {
      throw new Error(`Invalid token at index ${i}: ${rawTok}`);
    }
    const tok = BigInt(rawTok >>> 0);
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
