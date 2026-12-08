// src/runtime/convert/stream-writer.ts (T888.2.1): Pure-TS chunked streaming quantizer and
// checkpoint writer (float32 / float16 / int8 / int6 / ternary / binary + llama.cpp block passthrough),
// bit-for-bit compatible with src/python/convert/stream.py, convert/checkpoint.py, and engine/packing.py.

export type QuantDtype = "float32" | "float16" | "int8" | "int6" | "ternary" | "binary";

export type BlockKind =
  | "Q2_K"
  | "Q3_K"
  | "Q4_K"
  | "Q5_K"
  | "Q6_K"
  | "IQ2_XXS"
  | "IQ2_XS"
  | "IQ3_XXS"
  | "IQ1_S"
  | "IQ3_S"
  | "IQ2_S"
  | "IQ4_XS"
  | "IQ1_M";

export type TensorKind = QuantDtype | BlockKind | "uint8";

export type SourceDtype = "F32" | "F16" | "BF16" | "Q8_0" | BlockKind;

export const LLAMA_BLOCK_VALUES = 256;

export const LLAMA_BLOCK_BYTES: Record<BlockKind, number> = {
  Q2_K: 84,
  Q3_K: 110,
  Q4_K: 144,
  Q5_K: 176,
  Q6_K: 210,
  IQ2_XXS: 66,
  IQ2_XS: 74,
  IQ3_XXS: 98,
  IQ1_S: 50,
  IQ3_S: 110,
  IQ2_S: 82,
  IQ4_XS: 136,
  IQ1_M: 56,
};

export function isLlamaBlockKind(kind: string): kind is BlockKind {
  return Object.hasOwn(LLAMA_BLOCK_BYTES, kind);
}

export type TensorPlacement = {
  kind: TensorKind;
  offset: number;
  scales: number;
  group: number;
  rowLength: number;
};

export type CheckpointSinkLike = {
  write(offset: number, bytes: Uint8Array): void;
};

export type StreamStepSpec = {
  name: string;
  begin: number;
  end: number;
  sourceDtype: SourceDtype;
  shape: number[];
  placement: TensorPlacement;
  firstElem: number;
  passthrough?: boolean;
  rowOrder?: number[];
};

export type StreamBoundaryState = {
  step: number;
  begin: number;
  done: number;
  total: number;
};

const F32_SCRATCH_BUF = new ArrayBuffer(4);
const F32_SCRATCH_U32 = new Uint32Array(F32_SCRATCH_BUF);
const F32_SCRATCH_F32 = new Float32Array(F32_SCRATCH_BUF);

/** IEEE-754 round-half-to-even matching NumPy np.rint(). */
export function rintEven(x: number): number {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff < 0.5) return fl;
  if (diff > 0.5) return fl + 1;
  return fl % 2 === 0 ? fl : fl + 1;
}

/** Largest power of two <= 32 that divides row length (matches engine/packing.py group32). */
export function group32(length: number): number {
  let size = 32;
  while (size > 1 && length % size !== 0) size >>= 1;
  return size;
}

/** Decode IEEE-754 float16 (uint16 bits) to float32. */
export function f16ToF32(h: number): number {
  const sign = (h >>> 15) & 1;
  const exp = (h >>> 10) & 0x1f;
  const frac = h & 0x3ff;
  let bits: number;
  if (exp === 0) {
    if (frac === 0) {
      bits = sign << 31;
    } else {
      let f = frac;
      let e = -14;
      while ((f & 0x400) === 0) {
        f <<= 1;
        e--;
      }
      f &= 0x3ff;
      bits = (sign << 31) | ((e + 127) << 23) | (f << 13);
    }
  } else if (exp === 31) {
    bits = (sign << 31) | (0xff << 23) | (frac << 13);
  } else {
    bits = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
  }
  F32_SCRATCH_U32[0] = bits >>> 0;
  return F32_SCRATCH_F32[0];
}

/** Encode float32 to IEEE-754 float16 (uint16 bits) with round-to-nearest-even (matches NumPy float16). */
export function f32ToF16(value: number): number {
  F32_SCRATCH_F32[0] = value;
  const bits = F32_SCRATCH_U32[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;

  if (exp === 0xff) {
    if (mant === 0) return sign | 0x7c00; // Inf
    return sign | 0x7e00 | (mant >>> 13); // NaN
  }
  const newExp = exp - 127 + 15;
  if (newExp >= 31) return sign | 0x7c00; // overflow -> Inf
  if (newExp <= 0) {
    if (newExp < -10) return sign; // underflow -> 0
    const m = mant | 0x800000;
    const shift = 14 - newExp;
    const half = 1 << (shift - 1);
    const rem = m & ((1 << shift) - 1);
    let q = m >>> shift;
    if (rem > half || (rem === half && (q & 1) !== 0)) q++;
    return sign | q;
  }
  const rem = mant & 0x1fff;
  let q = mant >>> 13;
  if (rem > 0x1000 || (rem === 0x1000 && (q & 1) !== 0)) {
    q++;
    if (q === 0x400) {
      q = 0;
      const bumped = newExp + 1;
      if (bumped >= 31) return sign | 0x7c00;
      return sign | (bumped << 10);
    }
  }
  return sign | (newExp << 10) | q;
}

/** Stored (valueBytes, scaleBytes) for `count` elements in `kind` with group size `group`. */
export function storedBytes(kind: TensorKind, count: number, group: number): [number, number] {
  if (kind === "float32") return [count * 4, 0];
  if (kind === "float16") return [count * 2, 0];
  if (kind === "uint8") return [count, 0];
  if (isLlamaBlockKind(kind)) {
    return [(count / LLAMA_BLOCK_VALUES) * LLAMA_BLOCK_BYTES[kind], 0];
  }
  const groups = count / group;
  if (kind === "int8") return [count, groups * 4];
  if (kind === "int6") return [groups * 24, groups * 4];
  if (kind === "ternary") return [groups * 32, groups * 2];
  return [groups * 16, groups * 2]; // binary
}

/** Quantize float32 rows to int8 (group32) with float32 scales, bit-exact with engine/packing.py quantize(). */
export function quantizeInt8Rows(values: Float32Array, rowLength: number): { packed: Uint8Array; scales: Float32Array } {
  const g = group32(rowLength);
  if (values.length % g !== 0) {
    throw new Error(`quantizeInt8Rows: length ${values.length} not divisible by group ${g}`);
  }
  const nGroups = values.length / g;
  const packed = new Uint8Array(values.length);
  const scales = new Float32Array(nGroups);
  for (let grp = 0; grp < nGroups; grp++) {
    const base = grp * g;
    let maxAbs = 0;
    for (let i = 0; i < g; i++) {
      const a = Math.abs(values[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = Math.fround(maxAbs / 127);
    scales[grp] = scale;
    if (scale > 0) {
      for (let i = 0; i < g; i++) {
        let q = rintEven(Math.fround(values[base + i] / scale));
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        packed[base + i] = q & 0xff;
      }
    }
  }
  return { packed, scales };
}

/** Quantize float32 rows to int6 (24 B/group of 32) with float32 scales, bit-exact with engine/packing.py six(). */
export function quantizeInt6Rows(values: Float32Array, rowLength: number): { packed: Uint8Array; scales: Float32Array } {
  if (rowLength % 32 !== 0 || values.length % 32 !== 0) {
    throw new Error(`quantizeInt6Rows: row length ${rowLength} must be a multiple of 32`);
  }
  const nGroups = values.length / 32;
  const packed = new Uint8Array(nGroups * 24);
  const scales = new Float32Array(nGroups);
  const sixBits = new Uint8Array(32);

  for (let grp = 0; grp < nGroups; grp++) {
    const base = grp * 32;
    let maxAbs = 0;
    for (let i = 0; i < 32; i++) {
      const a = Math.abs(values[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = Math.fround(maxAbs / 31);
    scales[grp] = Math.fround(scale / 4);
    if (scale > 0) {
      for (let i = 0; i < 32; i++) {
        let q = rintEven(Math.fround(values[base + i] / scale));
        if (q < -32) q = -32;
        else if (q > 31) q = 31;
        sixBits[i] = (((q * 4) & 0xff) >>> 2) & 63;
      }
    } else {
      sixBits.fill(0);
    }
    const outBase = grp * 24;
    for (let j = 0; j < 16; j++) {
      packed[outBase + j] = (sixBits[j] & 15) | ((sixBits[j + 16] & 15) << 4);
    }
    for (let k = 0; k < 8; k++) {
      const t0 = sixBits[k] >>> 4;
      const t1 = sixBits[k + 8] >>> 4;
      const t2 = sixBits[k + 16] >>> 4;
      const t3 = sixBits[k + 24] >>> 4;
      packed[outBase + 16 + k] = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6);
    }
  }
  return { packed, scales };
}

/** Pack exact ternary float32 rows (groups of 128, 32 B/group + float16 scales), bit-exact with packing.py ternary(). */
export function quantizeTernaryRows(values: Float32Array, rowLength: number): { packed: Uint8Array; scales: Uint16Array } {
  if (rowLength % 128 !== 0 || values.length % 128 !== 0) {
    throw new Error(`quantizeTernaryRows: row length ${rowLength} must be a multiple of 128`);
  }
  const nGroups = values.length / 128;
  const packed = new Uint8Array(nGroups * 32);
  const scales = new Uint16Array(nGroups);
  for (let grp = 0; grp < nGroups; grp++) {
    const base = grp * 128;
    let maxAbs = 0;
    for (let i = 0; i < 128; i++) {
      const a = Math.abs(values[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const h = f32ToF16(maxAbs);
    if (f16ToF32(h) !== maxAbs) {
      throw new Error("These weights are not ternary: scale cannot be represented exactly in float16.");
    }
    scales[grp] = h;
    const outBase = grp * 32;
    for (let b = 0; b < 32; b++) {
      let byte = 0;
      for (let p = 0; p < 4; p++) {
        const v = values[base + b * 4 + p];
        const s = v > 0 ? 1 : v < 0 ? -1 : 0;
        if (Math.fround(s * maxAbs) !== v) {
          throw new Error("These weights are not ternary: value is neither 0 nor +/- scale.");
        }
        byte |= (s + 1) << (p * 2);
      }
      packed[outBase + b] = byte;
    }
  }
  return { packed, scales };
}

/** Pack exact binary float32 rows (groups of 128, 16 B/group + float16 scales), bit-exact with packing.py binary(). */
export function quantizeBinaryRows(values: Float32Array, rowLength: number): { packed: Uint8Array; scales: Uint16Array } {
  if (rowLength % 128 !== 0 || values.length % 128 !== 0) {
    throw new Error(`quantizeBinaryRows: row length ${rowLength} must be a multiple of 128`);
  }
  const nGroups = values.length / 128;
  const packed = new Uint8Array(nGroups * 16);
  const scales = new Uint16Array(nGroups);
  for (let grp = 0; grp < nGroups; grp++) {
    const base = grp * 128;
    let maxAbs = 0;
    for (let i = 0; i < 128; i++) {
      const a = Math.abs(values[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const h = f32ToF16(maxAbs);
    if (f16ToF32(h) !== maxAbs) {
      throw new Error("These weights are not binary: scale cannot be represented exactly in float16.");
    }
    scales[grp] = h;
    const outBase = grp * 16;
    for (let c = 0; c < 16; c++) {
      let byte = 0;
      for (let hHalf = 0; hHalf < 2; hHalf++) {
        for (let p = 0; p < 4; p++) {
          const v = values[base + hHalf * 64 + c * 4 + p];
          const s = v >= 0 ? 1 : -1;
          if (Math.fround(s * maxAbs) !== v || (maxAbs > 0 && v === 0)) {
            throw new Error("These weights are not binary: value is not +/- scale.");
          }
          if (v > 0) byte |= 1 << (hHalf * 4 + p);
        }
      }
      packed[outBase + c] = byte;
    }
  }
  return { packed, scales };
}

/** Decode source tensor bytes (F32, F16, BF16, Q8_0) into a Float32Array. */
export function decodeSourceFloats(sourceDtype: SourceDtype, raw: Uint8Array): Float32Array {
  if (sourceDtype === "F32") {
    if (raw.byteOffset % 4 === 0) {
      return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength >>> 2);
    }
    const copy = raw.slice();
    return new Float32Array(copy.buffer, 0, copy.byteLength >>> 2);
  }
  if (sourceDtype === "F16") {
    const count = raw.byteLength >>> 1;
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const h = raw[i * 2] | (raw[i * 2 + 1] << 8);
      out[i] = f16ToF32(h);
    }
    return out;
  }
  if (sourceDtype === "BF16") {
    const count = raw.byteLength >>> 1;
    const out = new Float32Array(count);
    const u32 = new Uint32Array(out.buffer, out.byteOffset, count);
    for (let i = 0; i < count; i++) {
      u32[i] = (raw[i * 2] | (raw[i * 2 + 1] << 8)) << 16;
    }
    return out;
  }
  if (sourceDtype === "Q8_0") {
    const nBlocks = Math.floor(raw.byteLength / 34);
    const out = new Float32Array(nBlocks * 32);
    for (let b = 0; b < nBlocks; b++) {
      const base = b * 34;
      const scale = f16ToF32(raw[base] | (raw[base + 1] << 8));
      const dst = b * 32;
      for (let i = 0; i < 32; i++) {
        const u = raw[base + 2 + i];
        const q = u >= 128 ? u - 256 : u;
        out[dst + i] = Math.fround(q * scale);
      }
    }
    return out;
  }
  throw new Error(`decodeSourceFloats: ${sourceDtype} must be handled via passthrough block copy`);
}

/** Byte length of `count` elements in `sourceDtype`. */
export function sourceByteLength(sourceDtype: SourceDtype, count: number): number {
  if (sourceDtype === "F32") return count * 4;
  if (sourceDtype === "F16" || sourceDtype === "BF16") return count * 2;
  if (sourceDtype === "Q8_0") return (count / 32) * 34;
  return (count / LLAMA_BLOCK_VALUES) * LLAMA_BLOCK_BYTES[sourceDtype];
}

/**
 * Pure-TS checkpoint writer mirroring Python `convert/checkpoint.py`'s `Writer`.
 * Writes the 28-byte `<7i` header, quantized or float tensor chunks, and raw llama.cpp passthrough blocks.
 */
export class CheckpointWriter {
  private readonly out: Uint8Array | null;
  private readonly sink: CheckpointSinkLike | null;

  constructor(header: readonly number[], target: Uint8Array | CheckpointSinkLike) {
    if (header.length !== 7) {
      throw new Error(`Checkpoint header must have 7 int32 entries, got ${header.length}`);
    }
    if (target instanceof Uint8Array) {
      this.out = target;
      this.sink = null;
    } else {
      this.out = null;
      this.sink = target;
    }
    const hdrBuf = new ArrayBuffer(28);
    const hdrI32 = new Int32Array(hdrBuf);
    for (let i = 0; i < 7; i++) hdrI32[i] = header[i];
    this.put(0, new Uint8Array(hdrBuf));
  }

  put(offset: number, bytes: Uint8Array): void {
    if (this.sink !== null) {
      this.sink.write(offset, bytes);
    } else if (this.out !== null) {
      this.out.set(bytes, offset);
    }
  }

  /** Write float32 values (whole rows) into `place` starting at element `firstElem`. */
  writeFloats(place: TensorPlacement, firstElem: number, values: Float32Array): void {
    if (place.kind === "float32") {
      const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
      this.put(place.offset + firstElem * 4, bytes);
      return;
    }
    if (place.kind === "float16") {
      const u16 = new Uint16Array(values.length);
      for (let i = 0; i < values.length; i++) u16[i] = f32ToF16(values[i]);
      this.put(place.offset + firstElem * 2, new Uint8Array(u16.buffer));
      return;
    }
    if (place.kind === "int8") {
      const { packed, scales } = quantizeInt8Rows(values, place.rowLength);
      const [valOff] = storedBytes("int8", firstElem, place.group);
      this.put(place.offset + valOff, packed);
      this.put(place.scales + (firstElem / place.group) * 4, new Uint8Array(scales.buffer));
      return;
    }
    if (place.kind === "int6") {
      const { packed, scales } = quantizeInt6Rows(values, place.rowLength);
      const [valOff] = storedBytes("int6", firstElem, place.group);
      this.put(place.offset + valOff, packed);
      this.put(place.scales + (firstElem / place.group) * 4, new Uint8Array(scales.buffer));
      return;
    }
    if (place.kind === "ternary") {
      const { packed, scales } = quantizeTernaryRows(values, place.rowLength);
      const [valOff] = storedBytes("ternary", firstElem, place.group);
      this.put(place.offset + valOff, packed);
      this.put(place.scales + (firstElem / place.group) * 2, new Uint8Array(scales.buffer));
      return;
    }
    if (place.kind === "binary") {
      const { packed, scales } = quantizeBinaryRows(values, place.rowLength);
      const [valOff] = storedBytes("binary", firstElem, place.group);
      this.put(place.offset + valOff, packed);
      this.put(place.scales + (firstElem / place.group) * 2, new Uint8Array(scales.buffer));
      return;
    }
    throw new Error(`writeFloats: unsupported target kind ${place.kind}`);
  }

  /**
   * Passthrough copy of raw llama.cpp block bytes directly into the checkpoint (zero dequant/requant).
   * Mirrors Python `Writer.copy(index, first, raw, at)`.
   */
  copyBlocks(place: TensorPlacement, firstElem: number, raw: Uint8Array, byteAt = 0): void {
    const [valOff] = storedBytes(place.kind, firstElem, place.group);
    this.put(place.offset + valOff + byteAt, raw);
  }
}

/**
 * Chunked streaming converter mirroring Python `convert/stream.py` (`Stream` + `Kept`):
 * feeds source bytes in arbitrary chunk sizes, quantizes row chunks (int8/int6/ternary/binary/f32/f16)
 * or passthrough-copies llama.cpp blocks, and maintains resumable tensor-boundary state.
 */
export class StreamCheckpointConverter {
  readonly writer: CheckpointWriter;
  readonly steps: StreamStepSpec[];
  readonly total: number;
  private readonly pieceBytes: number;
  private position: number;
  private stepIdx = 0;
  private done = 0;
  private firstInTensor = 0;
  private pending = new Uint8Array(0);
  private boundary: StreamBoundaryState;

  constructor(
    writer: CheckpointWriter,
    steps: readonly StreamStepSpec[],
    opts: { start?: number; pieceBytes?: number } = {},
  ) {
    this.writer = writer;
    this.steps = [...steps].sort((a, b) => a.begin - b.begin);
    this.position = opts.start ?? 0;
    this.pieceBytes = opts.pieceBytes ?? 1024 * 1024;
    let totalElems = 0;
    for (const s of this.steps) {
      let prod = 1;
      for (const d of s.shape) prod *= d;
      totalElems += prod;
    }
    this.total = totalElems;
    const firstBegin = this.steps.length > 0 ? this.steps[0].begin : this.position;
    this.boundary = { step: 0, begin: firstBegin, done: 0, total: this.total };
  }

  get state(): StreamBoundaryState {
    return { ...this.boundary };
  }

  /** Resume streaming conversion at a verified tensor boundary (mirrors Python Stream.resume). */
  resume(saved: { step: number; begin: number; done: number; total?: number }): number {
    if (saved.total !== undefined && saved.total !== this.total) {
      throw new Error(`Resume total mismatch: recorded ${saved.total}, expected ${this.total}.`);
    }
    if (saved.step < 0 || saved.step > this.steps.length) {
      throw new Error(`Resume step out of range: ${saved.step}.`);
    }
    const expectedBegin =
      saved.step < this.steps.length
        ? this.steps[saved.step].begin
        : this.steps.length > 0
          ? this.steps[this.steps.length - 1].end
          : this.position;
    if (saved.begin !== expectedBegin) {
      throw new Error(`Resume offset mismatch at step ${saved.step}: recorded ${saved.begin}, expected ${expectedBegin}.`);
    }
    this.stepIdx = saved.step;
    this.position = saved.begin;
    this.done = saved.done;
    this.firstInTensor = 0;
    this.pending = new Uint8Array(0);
    this.boundary = { step: saved.step, begin: saved.begin, done: saved.done, total: this.total };
    return saved.begin;
  }

  private appendPending(chunk: Uint8Array): void {
    if (this.pending.byteLength === 0) {
      this.pending = chunk.slice();
      return;
    }
    const merged = new Uint8Array(this.pending.byteLength + chunk.byteLength);
    merged.set(this.pending, 0);
    merged.set(chunk, this.pending.byteLength);
    this.pending = merged;
  }

  /** Feed the next chunk of source bytes (any size). Returns `{ done, total }`. */
  feed(chunk: Uint8Array): { done: number; total: number } {
    let offset = 0;
    while (offset < chunk.byteLength && this.stepIdx < this.steps.length) {
      const step = this.steps[this.stepIdx];
      const here = this.position + offset;
      if (here < step.begin) {
        offset += Math.min(step.begin - here, chunk.byteLength - offset);
        continue;
      }
      const take = Math.min(step.end - here, chunk.byteLength - offset);
      const piece = chunk.subarray(offset, offset + take);
      const isLast = here + take === step.end;
      this.processStepChunk(step, piece, isLast);
      offset += take;
      if (isLast) {
        this.stepIdx++;
        this.pending = new Uint8Array(0);
        this.firstInTensor = 0;
        const nextBegin = this.stepIdx < this.steps.length ? this.steps[this.stepIdx].begin : step.end;
        this.boundary = { step: this.stepIdx, begin: nextBegin, done: this.done, total: this.total };
      }
    }
    this.position += chunk.byteLength;
    return { done: this.done, total: this.total };
  }

  private processStepChunk(step: StreamStepSpec, chunk: Uint8Array, isLast: boolean): void {
    if (step.passthrough && isLlamaBlockKind(step.placement.kind)) {
      const blockSize = LLAMA_BLOCK_BYTES[step.placement.kind];
      if (!step.rowOrder) {
        this.writer.copyBlocks(step.placement, step.firstElem, chunk, this.firstInTensor);
        const prevBlocks = Math.floor(this.firstInTensor / blockSize);
        const nextBlocks = Math.floor((this.firstInTensor + chunk.byteLength) / blockSize);
        this.done += (nextBlocks - prevBlocks) * LLAMA_BLOCK_VALUES;
        this.firstInTensor += chunk.byteLength;
        return;
      }
      this.appendPending(chunk);
      if (!isLast) return;
      const rows = step.shape[0];
      const rowCols = step.shape[1];
      const rowBytes = sourceByteLength(step.sourceDtype, rowCols);
      const permuted = new Uint8Array(step.rowOrder.length * rowBytes);
      for (let i = 0; i < step.rowOrder.length; i++) {
        const srcRow = step.rowOrder[i];
        if (srcRow < 0 || srcRow >= rows) {
          throw new Error(`Invalid rowOrder index ${srcRow} for ${step.name}`);
        }
        permuted.set(this.pending.subarray(srcRow * rowBytes, (srcRow + 1) * rowBytes), i * rowBytes);
      }
      this.writer.copyBlocks(step.placement, step.firstElem, permuted, 0);
      this.done += step.rowOrder.length * rowCols;
      return;
    }

    this.appendPending(chunk);
    const is1D = step.shape.length === 1;
    const rowElems = is1D ? step.shape[0] : step.shape.slice(1).reduce((a, b) => a * b, 1);
    const rowBytes = sourceByteLength(step.sourceDtype, rowElems);
    const whole = is1D || Boolean(step.rowOrder);
    let readyRows = whole ? (isLast ? (is1D ? 1 : step.shape[0]) : 0) : Math.floor(this.pending.byteLength / rowBytes);
    if (readyRows === 0 || (this.pending.byteLength < this.pieceBytes && !isLast)) return;

    const takeBytes = readyRows * rowBytes;
    const rawSlice = this.pending.subarray(0, takeBytes);
    let floats = decodeSourceFloats(step.sourceDtype, rawSlice);
    if (step.rowOrder && !is1D) {
      const permuted = new Float32Array(step.rowOrder.length * rowElems);
      for (let i = 0; i < step.rowOrder.length; i++) {
        const srcRow = step.rowOrder[i];
        permuted.set(floats.subarray(srcRow * rowElems, (srcRow + 1) * rowElems), i * rowElems);
      }
      floats = permuted;
      readyRows = step.rowOrder.length;
    }
    this.writer.writeFloats(step.placement, step.firstElem + this.firstInTensor, floats);
    this.done += floats.length;
    this.firstInTensor += whole ? 0 : floats.length;
    this.pending = takeBytes < this.pending.byteLength ? this.pending.slice(takeBytes) : new Uint8Array(0);
  }

  finish(): void {
    if (this.stepIdx < this.steps.length || this.done !== this.total) {
      throw new Error(`The stream ended before all tensors were converted (${this.done}/${this.total}).`);
    }
  }
}
