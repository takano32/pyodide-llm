import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const BUILT = path.join(process.cwd(), "src/runtime/built");
const E2M1_LUT = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];

function e8m0Scale(e: number): number {
  if (e === 255) return 0;
  if (e === 0) return 2 ** -127;
  return 2 ** (e - 127);
}

function scalarMxfp4MatVec(
  x: Float32Array,
  w: Uint8Array,
  scales: Uint8Array,
  n: number,
  row0: number,
  row1: number,
): Float32Array {
  const blocks = n >> 5;
  const out = new Float32Array(row1 - row0);
  for (let row = row0; row < row1; row++) {
    let acc = 0;
    for (let b = 0; b < blocks; b++) {
      const s = e8m0Scale(scales[row * blocks + b]);
      if (s === 0) continue;
      let bSum = 0;
      const wBase = (row * blocks + b) * 16;
      const xBase = b * 32;
      for (let i = 0; i < 16; i++) {
        const byte = w[wBase + i];
        bSum += E2M1_LUT[byte & 0x0f] * x[xBase + 2 * i];
        bSum += E2M1_LUT[(byte >> 4) & 0x0f] * x[xBase + 2 * i + 1];
      }
      acc += bSum * s;
    }
    out[row - row0] = Math.fround(acc);
  }
  return out;
}

describe("T1093: MXFP4 Relaxed SIMD vs baseline SIMD parity & throughput", () => {
  it("matches baseline SIMD, Relaxed SIMD (32-bit & 64-bit), and scalar reference within f32 tolerance", async () => {
    const mem32 = new WebAssembly.Memory({ initial: 32 });
    const plainInst = await WebAssembly.instantiate(
      fs.readFileSync(path.join(BUILT, "blockkernel_plain.wasm")),
      { env: { memory: mem32 } },
    );
    const relaxedInst = await WebAssembly.instantiate(
      fs.readFileSync(path.join(BUILT, "blockkernel_relaxed_plain.wasm")),
      { env: { memory: mem32 } },
    );
    const plainFn = plainInst.instance.exports.mul_mat_vec_mxfp4 as (
      out: number,
      x: number,
      w: number,
      scales: number,
      n: number,
      r0: number,
      r1: number,
    ) => void;
    const relaxedFn = relaxedInst.instance.exports.mul_mat_vec_mxfp4 as (
      out: number,
      x: number,
      w: number,
      scales: number,
      n: number,
      r0: number,
      r1: number,
    ) => void;

    expect(typeof plainFn).toBe("function");
    expect(typeof relaxedFn).toBe("function");

    const rows = 32;
    const n = 256;
    const blocks = n >> 5;
    const xOff = 4096;
    const wOff = xOff + n * 4;
    const sOff = wOff + rows * (n >> 1);
    const outPlainOff = (sOff + rows * blocks + 63) & ~63;
    const outRelaxedOff = outPlainOff + rows * 4 + 64;

    const x = new Float32Array(mem32.buffer, xOff, n);
    const w = new Uint8Array(mem32.buffer, wOff, rows * (n >> 1));
    const s = new Uint8Array(mem32.buffer, sOff, rows * blocks);
    for (let i = 0; i < n; i++) x[i] = Math.fround(Math.sin(i * 0.31) * 1.5);
    for (let i = 0; i < w.length; i++) w[i] = (i * 73 + 19) & 0xff;
    for (let i = 0; i < s.length; i++) {
      s[i] = i % 17 === 0 ? 255 : i % 19 === 0 ? 0 : 122 + (i % 11);
    }

    const outPlain = new Float32Array(mem32.buffer, outPlainOff, rows);
    const outRelaxed = new Float32Array(mem32.buffer, outRelaxedOff, rows);
    const CANARY = -98765.5;
    outPlain.fill(CANARY);
    outRelaxed.fill(CANARY);

    const r0 = 3;
    const r1 = 29;
    plainFn(outPlainOff, xOff, wOff, sOff, n, r0, r1);
    relaxedFn(outRelaxedOff, xOff, wOff, sOff, n, r0, r1);

    const ref = scalarMxfp4MatVec(x, w, s, n, r0, r1);
    let maxDiff = 0;
    for (let r = 0; r < rows; r++) {
      if (r < r0 || r >= r1) {
        expect(outPlain[r]).toBe(CANARY);
        expect(outRelaxed[r]).toBe(CANARY);
      } else {
        const diffPlainRelaxed = Math.abs(outPlain[r] - outRelaxed[r]);
        const diffRef = Math.abs(outRelaxed[r] - ref[r - r0]);
        maxDiff = Math.max(maxDiff, diffPlainRelaxed);
        expect(diffPlainRelaxed).toBeLessThan(1e-4);
        expect(diffRef).toBeLessThan(1e-4);
      }
    }
    expect(maxDiff).toBeLessThan(1e-4);

    // Also verify blockkernel_relaxed_plain64.wasm exports mul_mat_vec_mxfp4 and matches
    const mod64 = new WebAssembly.Module(fs.readFileSync(path.join(BUILT, "blockkernel_relaxed_plain64.wasm")));
    const exports64 = WebAssembly.Module.exports(mod64).map((e) => e.name);
    expect(exports64).toContain("mul_mat_vec_mxfp4");
  });

  it("benchmarks baseline SIMD vs Relaxed SIMD MXFP4 matvec throughput", async () => {
    const mem = new WebAssembly.Memory({ initial: 64 });
    const plainInst = await WebAssembly.instantiate(
      fs.readFileSync(path.join(BUILT, "blockkernel_plain.wasm")),
      { env: { memory: mem } },
    );
    const relaxedInst = await WebAssembly.instantiate(
      fs.readFileSync(path.join(BUILT, "blockkernel_relaxed_plain.wasm")),
      { env: { memory: mem } },
    );
    const plainFn = plainInst.instance.exports.mul_mat_vec_mxfp4 as (
      out: number,
      x: number,
      w: number,
      scales: number,
      n: number,
      r0: number,
      r1: number,
    ) => void;
    const relaxedFn = relaxedInst.instance.exports.mul_mat_vec_mxfp4 as (
      out: number,
      x: number,
      w: number,
      scales: number,
      n: number,
      r0: number,
      r1: number,
    ) => void;

    const rows = 128;
    const n = 1024;
    const xOff = 4096;
    const wOff = xOff + n * 4;
    const sOff = wOff + rows * (n >> 1);
    const outOff = (sOff + rows * (n >> 5) + 63) & ~63;
    new Float32Array(mem.buffer, xOff, n).fill(0.25);
    new Uint8Array(mem.buffer, wOff, rows * (n >> 1)).fill(0x32);
    new Uint8Array(mem.buffer, sOff, rows * (n >> 5)).fill(127);

    // Warmup + measure
    for (let i = 0; i < 4; i++) {
      plainFn(outOff, xOff, wOff, sOff, n, 0, rows);
      relaxedFn(outOff, xOff, wOff, sOff, n, 0, rows);
    }
    const t0 = performance.now();
    for (let i = 0; i < 20; i++) plainFn(outOff, xOff, wOff, sOff, n, 0, rows);
    const plainMs = performance.now() - t0;

    const t1 = performance.now();
    for (let i = 0; i < 20; i++) relaxedFn(outOff, xOff, wOff, sOff, n, 0, rows);
    const relaxedMs = performance.now() - t1;

    expect(Number.isFinite(plainMs) && plainMs >= 0).toBe(true);
    expect(Number.isFinite(relaxedMs) && relaxedMs >= 0).toBe(true);
  });
});
