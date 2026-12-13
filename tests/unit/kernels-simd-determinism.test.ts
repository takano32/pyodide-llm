import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const BUILT_DIR = resolve(REPO_ROOT, "src/runtime/built");

type WasmFn = (...args: number[]) => unknown;

function getWasmFn(exports: WebAssembly.Exports, name: string): WasmFn {
  const value = exports[name];
  if (typeof value !== "function") {
    throw new Error(`Missing wasm export function: ${name}`);
  }
  return (...args: number[]) => Reflect.apply(value, undefined, args);
}

function instantiateKernel(filename: string, memory: WebAssembly.Memory): WebAssembly.Instance {
  const bytes = readFileSync(resolve(BUILT_DIR, filename));
  const mod = new WebAssembly.Module(bytes);
  return new WebAssembly.Instance(mod, { env: { memory } });
}

function makeDeterministicF32(length: number, seed: number): Float32Array {
  const out = new Float32Array(length);
  let state = seed >>> 0;
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const unit = (state / 0xffffffff) * 2 - 1;
    out[i] = Math.fround(unit * 1.75);
  }
  return out;
}

function makeDeterministicI8(length: number, seed: number, minVal: number, maxVal: number): Int8Array {
  const out = new Int8Array(length);
  const span = maxVal - minVal + 1;
  let state = seed >>> 0;
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = minVal + (state % span);
  }
  return out;
}

function snapshotBits(view: Float32Array): Uint32Array {
  return new Uint32Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
}

function f32ToOrderedInt(bits: number): number {
  return (bits & 0x80000000) !== 0 ? 0x80000000 - (bits >>> 0) : bits >>> 0;
}

function ulpDistance(bitsA: number, bitsB: number): number {
  return Math.abs(f32ToOrderedInt(bitsA) - f32ToOrderedInt(bitsB));
}

describe("WASM SIMD numerical determinism & cross-engine bit-parity (T1984)", () => {
  it("produces bit-identical results across repeated mul_mat_vec_f32 and rms_norm calls", () => {
    const memory = new WebAssembly.Memory({ initial: 4 });
    const plain = instantiateKernel("simdkernel_plain.wasm", memory);
    const mulMatVecF32 = getWasmFn(plain.exports, "mul_mat_vec_f32");
    const rmsNorm = getWasmFn(plain.exports, "rms_norm");

    const n = 160;
    const rows = 8;
    const xOff = 0;
    const wOff = 1024;
    const outOff = 16384;
    const normWOff = 20480;
    const normOutOff = 24576;

    new Float32Array(memory.buffer, xOff, n).set(makeDeterministicF32(n, 0x12345678));
    new Float32Array(memory.buffer, wOff, rows * n).set(makeDeterministicF32(rows * n, 0x9abcdef0));
    new Float32Array(memory.buffer, normWOff, n).set(makeDeterministicF32(n, 0x2468ace0));

    const outView = new Float32Array(memory.buffer, outOff, rows);
    const normView = new Float32Array(memory.buffer, normOutOff, n);

    mulMatVecF32(outOff, xOff, wOff, n, 0, rows);
    const baselineMatvec = snapshotBits(outView);
    for (let run = 0; run < 4; run++) {
      outView.fill(0);
      mulMatVecF32(outOff, xOff, wOff, n, 0, rows);
      expect(snapshotBits(outView)).toEqual(baselineMatvec);
    }
    for (const v of outView) {
      expect(Number.isFinite(v)).toBe(true);
    }

    rmsNorm(normOutOff, xOff, normWOff, n, 1e-5);
    const baselineNorm = snapshotBits(normView);
    for (let run = 0; run < 4; run++) {
      normView.fill(0);
      rmsNorm(normOutOff, xOff, normWOff, n, 1e-5);
      expect(snapshotBits(normView)).toEqual(baselineNorm);
    }
    for (const v of normView) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it("keeps standard SIMD vs relaxed SIMD mul_mat_vec_q8 within <= 8 ULP on matched 7-bit quantized inputs and bit-identical across repeats", () => {
    const memory = new WebAssembly.Memory({ initial: 4 });
    const plain = instantiateKernel("simdkernel_plain.wasm", memory);
    const relaxed = instantiateKernel("simdkernel_relaxed_plain.wasm", memory);

    const int8Sums = getWasmFn(plain.exports, "int8_sums");
    const plainMatvecQ8 = getWasmFn(plain.exports, "mul_mat_vec_q8");
    const relaxedMatvecQ8 = getWasmFn(relaxed.exports, "mul_mat_vec_q8");

    const n = 160; // 5 groups of 32: exercises 4-group SIMD body + 1-group tail
    const groupsPerRow = n / 32;
    const rows = 8;

    const xqPlainOff = 0;
    const xqRelaxedOff = 512;
    const xsOff = 1024;
    const wqOff = 2048;
    const wsOff = 8192;
    const wcOff = 12288;
    const outPlainOff = 16384;
    const outRelaxedOff = 20480;

    // Choose signed int8 activations in [-64, 63] so xq_relaxed = xq_plain + 64 fits in [0, 127] losslessly
    const xqPlain = makeDeterministicI8(n, 0x11112222, -64, 63);
    const xqRelaxed = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      xqRelaxed[i] = (xqPlain[i] ?? 0) + 64;
    }

    new Int8Array(memory.buffer, xqPlainOff, n).set(xqPlain);
    new Uint8Array(memory.buffer, xqRelaxedOff, n).set(xqRelaxed);
    new Float32Array(memory.buffer, xsOff, groupsPerRow).set(makeDeterministicF32(groupsPerRow, 0x33334444));
    new Int8Array(memory.buffer, wqOff, rows * n).set(makeDeterministicI8(rows * n, 0x55556666, -127, 127));
    new Float32Array(memory.buffer, wsOff, rows * groupsPerRow).set(
      makeDeterministicF32(rows * groupsPerRow, 0x77778888),
    );

    int8Sums(wcOff, wqOff, rows * groupsPerRow);

    const plainOut = new Float32Array(memory.buffer, outPlainOff, rows);
    const relaxedOut = new Float32Array(memory.buffer, outRelaxedOff, rows);

    plainMatvecQ8(outPlainOff, xqPlainOff, xsOff, wqOff, wsOff, n, 0, rows);
    relaxedMatvecQ8(outRelaxedOff, xqRelaxedOff, xsOff, wqOff, wsOff, wcOff, n, 0, rows);

    const plainBits = snapshotBits(plainOut);
    const relaxedBits = snapshotBits(relaxedOut);

    // Standard SIMD scales 4 int32 lanes per group in f32x4 before hsum; relaxed SIMD reduces each group in exact i32
    // via groupSums before scaling once per group, so matched inputs agree to within a few ULPs (<= 8 ULP, < 1e-5 rel).
    for (let r = 0; r < rows; r++) {
      const a = plainOut[r] ?? 0;
      const b = relaxedOut[r] ?? 0;
      expect(Number.isFinite(a)).toBe(true);
      expect(Number.isFinite(b)).toBe(true);
      expect(ulpDistance(plainBits[r] ?? 0, relaxedBits[r] ?? 0)).toBeLessThanOrEqual(8);
      expect(Math.abs(a - b) / Math.max(1, Math.abs(a))).toBeLessThan(1e-5);
    }

    // Verify repeated execution is 0-ULP bit-identical on both engines
    for (let run = 0; run < 4; run++) {
      plainOut.fill(0);
      relaxedOut.fill(0);
      plainMatvecQ8(outPlainOff, xqPlainOff, xsOff, wqOff, wsOff, n, 0, rows);
      relaxedMatvecQ8(outRelaxedOff, xqRelaxedOff, xsOff, wqOff, wsOff, wcOff, n, 0, rows);
      expect(snapshotBits(plainOut)).toEqual(plainBits);
      expect(snapshotBits(relaxedOut)).toEqual(relaxedBits);
    }
  });

  it("matches relaxed mul_mat_q8 4x4 tiles + remainders bit-for-bit against mul_mat_vec_q8", () => {
    const memory = new WebAssembly.Memory({ initial: 8 });
    const plain = instantiateKernel("simdkernel_plain.wasm", memory);
    const relaxed = instantiateKernel("simdkernel_relaxed_plain.wasm", memory);

    const quantizeX = getWasmFn(plain.exports, "quantize_x");
    const int8Sums = getWasmFn(plain.exports, "int8_sums");
    const relaxedMatvecQ8 = getWasmFn(relaxed.exports, "mul_mat_vec_q8");
    const relaxedMatQ8 = getWasmFn(relaxed.exports, "mul_mat_q8");

    const n = 160;
    const groupsPerRow = n / 32;
    const rows = 7; // 4 tiled rows + 3 remainder rows
    const count = 6; // 4 tiled tokens + 2 remainder tokens
    const frameBytes = 256; // >= n (160) + groupsPerRow * 4 (20), 16-byte aligned
    const outStrideBytes = rows * 4;

    const xFloatOff = 0;
    const framesOff = 8192;
    const xsRelOffset = n; // xs follows xq within each token frame
    const wqOff = 16384;
    const wsOff = 24576;
    const wcOff = 28672;
    const tileOutOff = 32768;
    const refOutOff = 40960;

    new Int8Array(memory.buffer, wqOff, rows * n).set(makeDeterministicI8(rows * n, 0x0a0b0c0d, -127, 127));
    new Float32Array(memory.buffer, wsOff, rows * groupsPerRow).set(
      makeDeterministicF32(rows * groupsPerRow, 0x1a2b3c4d),
    );
    int8Sums(wcOff, wqOff, rows * groupsPerRow);

    for (let t = 0; t < count; t++) {
      const fOff = xFloatOff + t * n * 4;
      new Float32Array(memory.buffer, fOff, n).set(makeDeterministicF32(n, 0x1000 + t * 97));
      const xqOff = framesOff + t * frameBytes;
      const xsOff = xqOff + xsRelOffset;
      quantizeX(xqOff, xsOff, fOff, n, 64);
    }

    relaxedMatQ8(
      tileOutOff,
      framesOff,
      framesOff + xsRelOffset,
      wqOff,
      wsOff,
      wcOff,
      n,
      0,
      rows,
      count,
      outStrideBytes,
      frameBytes,
    );

    for (let t = 0; t < count; t++) {
      const xqOff = framesOff + t * frameBytes;
      const xsOff = xqOff + xsRelOffset;
      relaxedMatvecQ8(refOutOff + t * outStrideBytes, xqOff, xsOff, wqOff, wsOff, wcOff, n, 0, rows);
    }

    const tileBits = snapshotBits(new Float32Array(memory.buffer, tileOutOff, count * rows));
    const refBits = snapshotBits(new Float32Array(memory.buffer, refOutOff, count * rows));
    expect(tileBits).toEqual(refBits);
  });

  it("bounds standard quantize_x(0) vs relaxed quantize_x(64) end-to-end divergence tightly relative to dot-product L2 norm", () => {
    const memory = new WebAssembly.Memory({ initial: 4 });
    const plain = instantiateKernel("simdkernel_plain.wasm", memory);
    const relaxed = instantiateKernel("simdkernel_relaxed_plain.wasm", memory);

    const quantizeX = getWasmFn(plain.exports, "quantize_x");
    const int8Sums = getWasmFn(plain.exports, "int8_sums");
    const plainMatvecQ8 = getWasmFn(plain.exports, "mul_mat_vec_q8");
    const relaxedMatvecQ8 = getWasmFn(relaxed.exports, "mul_mat_vec_q8");

    const n = 256;
    const groupsPerRow = n / 32;
    const rows = 8;

    const xOff = 0;
    const xq0Off = 2048;
    const xs0Off = 3072;
    const xq64Off = 4096;
    const xs64Off = 5120;
    const wqOff = 8192;
    const wsOff = 16384;
    const wcOff = 20480;
    const out0Off = 24576;
    const out64Off = 28672;

    const xData = makeDeterministicF32(n, 0xfeedface);
    const wData = makeDeterministicI8(rows * n, 0xcafebabe, -127, 127);
    new Float32Array(memory.buffer, xOff, n).set(xData);
    new Int8Array(memory.buffer, wqOff, rows * n).set(wData);
    const ws = new Float32Array(rows * groupsPerRow);
    ws.fill(1 / 127);
    new Float32Array(memory.buffer, wsOff, rows * groupsPerRow).set(ws);

    quantizeX(xq0Off, xs0Off, xOff, n, 0);
    quantizeX(xq64Off, xs64Off, xOff, n, 64);
    int8Sums(wcOff, wqOff, rows * groupsPerRow);

    plainMatvecQ8(out0Off, xq0Off, xs0Off, wqOff, wsOff, n, 0, rows);
    relaxedMatvecQ8(out64Off, xq64Off, xs64Off, wqOff, wsOff, wcOff, n, 0, rows);

    const out0 = new Float32Array(memory.buffer, out0Off, rows);
    const out64 = new Float32Array(memory.buffer, out64Off, rows);

    let xNormSq = 0;
    for (const v of xData) xNormSq += v * v;
    const xNorm = Math.sqrt(xNormSq);

    for (let r = 0; r < rows; r++) {
      let wNormSq = 0;
      for (let j = 0; j < n; j++) {
        const w = (wData[r * n + j] ?? 0) / 127;
        wNormSq += w * w;
      }
      const normScale = xNorm * Math.sqrt(wNormSq);
      const a = out0[r] ?? 0;
      const b = out64[r] ?? 0;
      expect(Number.isFinite(a)).toBe(true);
      expect(Number.isFinite(b)).toBe(true);
      // 7-bit vs 8-bit activation quantization noise stays well below 0.5% of ||x||_2 * ||w||_2
      expect(Math.abs(a - b) / normScale).toBeLessThan(0.005);
    }
  });

  it("handles subnormal, zero, and NaN inputs deterministically without silent corruption", () => {
    const memory = new WebAssembly.Memory({ initial: 4 });
    const plain = instantiateKernel("simdkernel_plain.wasm", memory);
    const relaxed = instantiateKernel("simdkernel_relaxed_plain.wasm", memory);

    const mulMatVecF32 = getWasmFn(plain.exports, "mul_mat_vec_f32");
    const rmsNorm = getWasmFn(plain.exports, "rms_norm");
    const quantizeX = getWasmFn(plain.exports, "quantize_x");
    const int8Sums = getWasmFn(plain.exports, "int8_sums");
    const plainMatvecQ8 = getWasmFn(plain.exports, "mul_mat_vec_q8");
    const relaxedMatvecQ8 = getWasmFn(relaxed.exports, "mul_mat_vec_q8");

    const n = 64;
    const groupsPerRow = n / 32;
    const xOff = 0;
    const wOff = 1024;
    const outOff = 2048;
    const xqOff = 4096;
    const xsOff = 5120;
    const wqOff = 6144;
    const wsOff = 7168;
    const wcOff = 8192;

    // Fill x with IEEE-754 float32 subnormals (bit patterns 0x00000001 and 0x80000001)
    const xBits = new Uint32Array(memory.buffer, xOff, n);
    for (let i = 0; i < n; i++) {
      xBits[i] = i % 2 === 0 ? 0x00000001 : 0x80000001;
    }
    const wF32 = new Float32Array(memory.buffer, wOff, n);
    wF32.fill(1.0);

    const outView = new Float32Array(memory.buffer, outOff, n);
    mulMatVecF32(outOff, xOff, wOff, n, 0, 1);
    const subnormalDotFirst = snapshotBits(new Float32Array(memory.buffer, outOff, 1));
    expect(Number.isFinite(outView[0] ?? Number.NaN)).toBe(true);
    mulMatVecF32(outOff, xOff, wOff, n, 0, 1);
    expect(snapshotBits(new Float32Array(memory.buffer, outOff, 1))).toEqual(subnormalDotFirst);

    rmsNorm(outOff, xOff, wOff, n, 1e-5);
    const subnormalNormFirst = snapshotBits(outView);
    for (const v of outView) {
      expect(Number.isFinite(v)).toBe(true);
    }
    rmsNorm(outOff, xOff, wOff, n, 1e-5);
    expect(snapshotBits(outView)).toEqual(subnormalNormFirst);

    // All-zero activations through quantize_x(0) and quantize_x(64) must remain finite (no 0/0 NaN)
    new Float32Array(memory.buffer, xOff, n).fill(0);
    new Int8Array(memory.buffer, wqOff, n).fill(12);
    new Float32Array(memory.buffer, wsOff, groupsPerRow).fill(0.5);
    int8Sums(wcOff, wqOff, groupsPerRow);

    quantizeX(xqOff, xsOff, xOff, n, 0);
    plainMatvecQ8(outOff, xqOff, xsOff, wqOff, wsOff, n, 0, 1);
    expect(outView[0]).toBe(0);

    quantizeX(xqOff, xsOff, xOff, n, 64);
    relaxedMatvecQ8(outOff, xqOff, xsOff, wqOff, wsOff, wcOff, n, 0, 1);
    expect(outView[0]).toBe(0);

    // NaN propagation must be deterministic in both mul_mat_vec_f32 and rms_norm
    const xF32 = new Float32Array(memory.buffer, xOff, n);
    xF32.fill(1.0);
    xF32[17] = Number.NaN;
    mulMatVecF32(outOff, xOff, wOff, n, 0, 1);
    expect(Number.isNaN(outView[0] ?? 0)).toBe(true);
    rmsNorm(outOff, xOff, wOff, n, 1e-5);
    expect(Number.isNaN(outView[0] ?? 0)).toBe(true);
  });
});
