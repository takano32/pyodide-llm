// shaders/mxfp4.ts (T877.1, T877.2): OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent) WGSL exports,
// uniform parameter packers, and CPU reference implementations.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const MXFP4_BLOCK = 32;
export const MXFP4_PER_WORD = 8;

export const MXFP4_LUT = [
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
] as const;

export const MXFP4_MATVEC = WGSL_MODULES.mxfp4;
export const MXFP4_MATMUL = WGSL_MODULES.mxfp4_matmul;

export function mxfp4Params(rows: number, cols: number, tokens = 1, addResidual = false) {
  return new Uint32Array([rows, cols, tokens, addResidual ? 1 : 0]);
}

const E8M0_U32 = new Uint32Array(1);
const E8M0_F32 = new Float32Array(E8M0_U32.buffer);

/** Convert one uint8 E8M0 shared exponent (bias 127) to float32 power of two (255 -> 0.0). */
export function e8m0ToFloat32(e: number): number {
  const u = e & 0xff;
  if (u === 255) return 0;
  if (u === 0) {
    E8M0_U32[0] = 0x00400000;
    return E8M0_F32[0];
  }
  E8M0_U32[0] = u << 23;
  return E8M0_F32[0];
}

/** Reference JS implementation of MXFP4 decode row-vector multiply (y[r] = sum_c dequant(W[r,c]) * x[c]). */
export function matvecMxfp4LikeCpu(
  blocks: Uint32Array,
  scales: Uint32Array,
  x: Float32Array,
  rows: number,
  cols: number,
  initOut?: Float32Array,
): Float32Array {
  const out = initOut ? new Float32Array(initOut) : new Float32Array(rows);
  const blocksPerRow = cols / MXFP4_BLOCK;
  const wordsPerRow = blocksPerRow * 4;
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    const wBase = r * wordsPerRow;
    const sBase = r * blocksPerRow;
    for (let b = 0; b < blocksPerRow; b++) {
      const sIdx = sBase + b;
      const e = (scales[sIdx >>> 2] >>> ((sIdx & 3) * 8)) & 0xff;
      const scale = e8m0ToFloat32(e);
      const col0 = b * MXFP4_BLOCK;
      const wOff = wBase + b * 4;
      let blockDot = 0;
      for (let wi = 0; wi < 4; wi++) {
        const word = blocks[wOff + wi];
        const c0 = col0 + wi * 8;
        for (let k = 0; k < 8; k++) {
          const code = (word >>> (k * 4)) & 0xf;
          blockDot += MXFP4_LUT[code] * x[c0 + k];
        }
      }
      acc += blockDot * scale;
    }
    out[r] = initOut ? out[r] + acc : acc;
  }
  return out;
}

/** Reference JS implementation of MXFP4 batched prefill matmul (Y[t, r] = sum_c dequant(W[r,c]) * X[t,c]). */
export function matmulMxfp4LikeCpu(
  blocks: Uint32Array,
  scales: Uint32Array,
  x: Float32Array,
  rows: number,
  cols: number,
  tokens: number,
  initOut?: Float32Array,
): Float32Array {
  const out = initOut ? new Float32Array(initOut) : new Float32Array(tokens * rows);
  for (let t = 0; t < tokens; t++) {
    const xRow = x.subarray(t * cols, (t + 1) * cols);
    const yInit = initOut ? initOut.subarray(t * rows, (t + 1) * rows) : undefined;
    const yRow = matvecMxfp4LikeCpu(blocks, scales, xRow, rows, cols, yInit);
    out.set(yRow, t * rows);
  }
  return out;
}
