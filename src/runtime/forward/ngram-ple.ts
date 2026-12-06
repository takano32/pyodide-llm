// forward/ngram-ple.ts (T839.2.1, T839.2.2): OPFS on-demand N-gram Embedding (PLE)
// row reader, Q4/Q8 dequantizer, bounded LRU cache, and target-layer residual addition.

export type PleQuant = "int8" | "int4";

export type PleRowReader = (offset: number, bytes: number, dst: Uint8Array) => void;

export const DEFAULT_PLE_PRIME = 1_000_003;

/** Deterministic polynomial rolling hash over the last `n` tokens, matching Python `ngram_bucket`. */
export function ngramBucket(tokens: readonly number[], n: number, buckets: number, prime = DEFAULT_PLE_PRIME): number {
  if (n < 1 || buckets < 1) throw new Error(`Invalid n-gram parameters: n=${n}, buckets=${buckets}`);
  const bBig = BigInt(buckets);
  const pBig = BigInt(prime);
  const pad = Math.max(0, n - tokens.length);
  let h = 0n;
  for (let i = 0; i < pad; i++) {
    h = (h * pBig + 1n) % bBig;
  }
  const start = Math.max(0, tokens.length - n);
  for (let i = start; i < tokens.length; i++) {
    const tok = BigInt(tokens[i] >>> 0);
    h = (h * pBig + tok + 1n) % bBig;
  }
  return Number(h);
}

/** Byte stride of one quantized PLE row: 4-byte little-endian f32 scale + quantized payload. */
export function pleRowStride(dim: number, quant: PleQuant): number {
  return quant === "int8" ? 4 + dim : 4 + Math.ceil(dim / 2);
}

/** Decode one quantized PLE row from `bytes` into float32 [dim]. */
const SCALE_BYTES = new Uint8Array(4);
const SCALE_F32 = new Float32Array(SCALE_BYTES.buffer);

export function dequantizePleRow(bytes: Uint8Array, dim: number, quant: PleQuant, out = new Float32Array(dim)): Float32Array {
  SCALE_BYTES[0] = bytes[0];
  SCALE_BYTES[1] = bytes[1];
  SCALE_BYTES[2] = bytes[2];
  SCALE_BYTES[3] = bytes[3];
  const scale = SCALE_F32[0];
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
  hits = 0;
  misses = 0;

  constructor(opts: NgramPleOptions) {
    this.n = opts.n;
    this.buckets = opts.buckets;
    this.dim = opts.dim;
    this.targetLayer = opts.targetLayer;
    this.quant = opts.quant;
    this.stride = pleRowStride(opts.dim, opts.quant);
    this.baseOffset = opts.baseOffset ?? 0;
    this.maxRows = Math.max(1, opts.cacheRows ?? 256);
    this.readRow = opts.readRow;
    this.scratch = new Uint8Array(this.stride);
  }

  lookup(tokens: readonly number[]): Float32Array {
    const bucket = ngramBucket(tokens, this.n, this.buckets);
    const cached = this.cache.get(bucket);
    if (cached) {
      this.hits++;
      this.cache.delete(bucket);
      this.cache.set(bucket, cached);
      return cached;
    }
    this.misses++;
    this.readRow(this.baseOffset + bucket * this.stride, this.stride, this.scratch);
    const decoded = dequantizePleRow(this.scratch, this.dim, this.quant);
    if (this.cache.size >= this.maxRows) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) this.cache.delete(oldest);
    }
    this.cache.set(bucket, decoded);
    return decoded;
  }

  /** Add the N-gram PLE vector in-place to `hidden` only when `layer === targetLayer`. */
  addToLayer(hidden: Float32Array, tokens: readonly number[], layer: number): boolean {
    if (layer !== this.targetLayer) return false;
    const row = this.lookup(tokens);
    for (let i = 0; i < this.dim; i++) hidden[i] += row[i];
    return true;
  }
}
