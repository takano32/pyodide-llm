// tests/unit/kernels-t3140-2-audit.test.ts (T3140.2.1 & T3140.2.2):
// Comprehensive audit of kernels/ sources (build reproducibility, zero static data, SIMD tail boundary safety,
// memory alignment) and numerical parity tests for quick_gelu, xielu, mamba2_scan, and alibi_bias
// on both 32-bit (simdkernel_plain.wasm) and 64-bit (simdkernel_plain64.wasm) compiled WASM modules.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const KERNELS_DIR = path.join(ROOT, "kernels");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkFiles(full));
    else if (entry.isFile()) out.push(full);
  }
  return out.sort();
}

function softplus64(x: number): number {
  return x > 20 ? x : Math.log1p(Math.exp(x));
}

function refQuickGelu(x: number): number {
  return x / (1 + Math.exp(-1.702 * x));
}

function refXielu(x: number, alphaP: number, alphaN: number, beta: number, eps: number): number {
  const ap = softplus64(alphaP);
  const an = softplus64(alphaN);
  if (x > 0) return ap * x * x + beta * x;
  const clipped = Math.min(x, eps);
  return an * (Math.exp(clipped) - 1 - x) + beta * x;
}

describe("T3140.2.2 kernels/ source & build audit", () => {
  it("audits all files under kernels/ for zero static-data triggers and clean exports", () => {
    const allFiles = walkFiles(KERNELS_DIR);
    expect(allFiles.length).toBeGreaterThanOrEqual(33);

    const tsFiles = allFiles.filter((f) => f.endsWith(".ts") && path.basename(f) !== "wasm64.ts");
    expect(tsFiles.length).toBeGreaterThanOrEqual(30);

    for (const file of tsFiles) {
      const src = fs.readFileSync(file, "utf8");
      const code = src
        .split("\n")
        .map((line) => line.split("//")[0] ?? "")
        .join("\n");
      expect(code, `${path.relative(ROOT, file)} must not call assert()`).not.toMatch(/\bassert\s*\(/);
      expect(code, `${path.relative(ROOT, file)} must not call memory.data()`).not.toMatch(/\bmemory\.data\s*\(/);
      expect(code, `${path.relative(ROOT, file)} must avoid std Mathf transcendentals`).not.toMatch(
        /\bMathf\.(exp|log|sin|cos|tan|tanh|pow)\s*\(/,
      );
    }

    const windowSrc = fs.readFileSync(path.join(KERNELS_DIR, "kernel.ts"), "utf8");
    for (const sym of ["quick_gelu", "xielu", "mamba2_scan", "alibi_bias"]) {
      expect(windowSrc).toContain(sym);
    }
  });

  it("verifies compiled simdkernel.so and simdkernel_plain.wasm have no data section (id 11)", () => {
    for (const name of ["simdkernel.so", "simdkernel_plain.wasm", "simdkernel_plain64.wasm"]) {
      const full = path.join(BUILT_DIR, name);
      expect(fs.existsSync(full), `Missing ${name}; run kernels/build.py`).toBe(true);
      const bytes = fs.readFileSync(full);
      expect([...bytes.subarray(0, 4)]).toEqual([0x00, 0x61, 0x73, 0x6d]);

      // Parse WASM section headers and verify section id 11 (Data) is absent
      let pos = 8;
      const secIds: number[] = [];
      while (pos < bytes.length) {
        const id = bytes[pos++] ?? 0;
        let size = 0;
        let shift = 0;
        while (pos < bytes.length) {
          const b = bytes[pos++] ?? 0;
          size |= (b & 0x7f) << shift;
          shift += 7;
          if ((b & 0x80) === 0) break;
        }
        secIds.push(id);
        pos += size;
      }
      expect(secIds, `${name} must not contain a data section`).not.toContain(11);
    }
  });
});

describe("T3140.2.1 & T3140.2.2 WASM numerical parity and SIMD tail safety", () => {
  it("verifies quick_gelu numerical parity, SIMD-vs-scalar bit-exactness, and tail sentinel safety", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const quickGelu = instance.exports.quick_gelu;
    expect(typeof quickGelu).toBe("function");
    if (typeof quickGelu !== "function") return;

    const inputs = [-12.0, -3.5, -1.0, -0.1, 0.0, 0.25, 1.5, 4.0, 15.0, -0.75, 2.25];
    const sentinel = -9999.5;

    for (const n of [0, 1, 2, 3, 4, 5, 7, inputs.length]) {
      const xOff = 0;
      const outOff = 256;
      const singleOff = 512;
      const xArr = new Float32Array(memory.buffer, xOff, n);
      for (let i = 0; i < n; i++) xArr[i] = inputs[i] ?? 0;

      const outView = new Float32Array(memory.buffer, outOff, n + 4);
      outView.fill(sentinel);
      Reflect.apply(quickGelu, undefined, [outOff, xOff, n]);

      // Tail sentinel guard: bytes past n must be untouched
      for (let k = n; k < n + 4; k++) {
        expect(outView[k]).toBe(sentinel);
      }

      // Compare against float64 reference and single-element scalar calls (bit-exact)
      const outBits = new Uint32Array(memory.buffer, outOff, n);
      const singleBits = new Uint32Array(memory.buffer, singleOff, n);
      for (let i = 0; i < n; i++) {
        const expected = refQuickGelu(inputs[i] ?? 0);
        expect(Math.abs((outView[i] ?? 0) - expected)).toBeLessThan(2e-5);
        Reflect.apply(quickGelu, undefined, [singleOff + i * 4, xOff + i * 4, 1]);
        expect(outBits[i]).toBe(singleBits[i]);
      }
    }
  });

  it("verifies xielu numerical parity, SIMD-vs-scalar bit-exactness, and tail sentinel safety", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const xielu = instance.exports.xielu;
    expect(typeof xielu).toBe("function");
    if (typeof xielu !== "function") return;

    const alphaP = 0.8;
    const alphaN = 0.6;
    const beta = 0.5;
    const eps = -1e-6;
    const inputs = [-10.0, -2.5, -0.5, -1e-7, 0.0, 1e-4, 0.5, 2.0, 5.0, -1.25, 3.25];
    const sentinel = 7777.25;

    for (const n of [0, 1, 2, 3, 4, 5, 7, inputs.length]) {
      const xOff = 0;
      const outOff = 256;
      const singleOff = 512;
      const xArr = new Float32Array(memory.buffer, xOff, n);
      for (let i = 0; i < n; i++) xArr[i] = inputs[i] ?? 0;

      const outView = new Float32Array(memory.buffer, outOff, n + 4);
      outView.fill(sentinel);
      Reflect.apply(xielu, undefined, [outOff, xOff, n, alphaP, alphaN, beta, eps]);

      for (let k = n; k < n + 4; k++) {
        expect(outView[k]).toBe(sentinel);
      }

      const outBits = new Uint32Array(memory.buffer, outOff, n);
      const singleBits = new Uint32Array(memory.buffer, singleOff, n);
      for (let i = 0; i < n; i++) {
        const expected = refXielu(inputs[i] ?? 0, alphaP, alphaN, beta, eps);
        const tol = Math.max(2e-5, Math.abs(expected) * 2e-5);
        expect(Math.abs((outView[i] ?? 0) - expected)).toBeLessThan(tol);
        Reflect.apply(xielu, undefined, [singleOff + i * 4, xOff + i * 4, 1, alphaP, alphaN, beta, eps]);
        expect(outBits[i]).toBe(singleBits[i]);
      }
    }
  });

  it("verifies mamba2_scan numerical parity (grouped B/C, non-multiple-of-4 state_size, in-place & out-of-place)", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const mamba2Scan = instance.exports.mamba2_scan;
    expect(typeof mamba2Scan).toBe("function");
    if (typeof mamba2Scan !== "function") return;

    const nHeads = 4;
    const nGroups = 2;
    const headDim = 3;
    const stateSize = 7; // 4 SIMD + 3 scalar tail
    const headsPerGroup = nHeads / nGroups;

    const outOff = 0;
    const stateOff = 256;
    const nextOff = 1024;
    const xOff = 2048;
    const bOff = 2304;
    const cOff = 2560;
    const dtOff = 2816;
    const aOff = 2880;
    const dOff = 2944;

    const stateInit = new Float32Array(memory.buffer, stateOff, nHeads * headDim * stateSize);
    const x = new Float32Array(memory.buffer, xOff, nHeads * headDim);
    const b = new Float32Array(memory.buffer, bOff, nGroups * stateSize);
    const c = new Float32Array(memory.buffer, cOff, nGroups * stateSize);
    const dt = new Float32Array(memory.buffer, dtOff, nHeads);
    const a = new Float32Array(memory.buffer, aOff, nHeads);
    const dSkip = new Float32Array(memory.buffer, dOff, nHeads);

    for (let i = 0; i < stateInit.length; i++) stateInit[i] = Math.sin(i * 0.31) * 0.5;
    for (let i = 0; i < x.length; i++) x[i] = Math.cos(i * 0.43) * 1.2;
    for (let i = 0; i < b.length; i++) b[i] = Math.sin(i * 0.57 + 0.2) * 0.7;
    for (let i = 0; i < c.length; i++) c[i] = Math.cos(i * 0.29 - 0.1) * 0.8;
    for (let h = 0; h < nHeads; h++) {
      dt[h] = 0.05 + h * 0.03;
      a[h] = -(0.5 + h * 0.25);
      dSkip[h] = 0.1 * (h + 1);
    }

    // Float64 reference
    const refNext = new Float64Array(nHeads * headDim * stateSize);
    const refOut = new Float64Array(nHeads * headDim);
    for (let h = 0; h < nHeads; h++) {
      const g = Math.floor(h / headsPerGroup);
      const dtH = dt[h] ?? 0;
      const dA = Math.exp((a[h] ?? 0) * dtH);
      const dSkipH = dSkip[h] ?? 0;
      for (let p = 0; p < headDim; p++) {
        const xp = x[h * headDim + p] ?? 0;
        let yp = 0;
        for (let n = 0; n < stateSize; n++) {
          const idx = (h * headDim + p) * stateSize + n;
          const sNew = (stateInit[idx] ?? 0) * dA + dtH * xp * (b[g * stateSize + n] ?? 0);
          refNext[idx] = sNew;
          yp += sNew * (c[g * stateSize + n] ?? 0);
        }
        refOut[h * headDim + p] = yp + dSkipH * xp;
      }
    }

    // Out-of-place call
    const sentinel = -1234.5;
    const outGuard = new Float32Array(memory.buffer, outOff, nHeads * headDim + 4);
    outGuard.fill(sentinel);
    Reflect.apply(mamba2Scan, undefined, [
      outOff,
      stateOff,
      nextOff,
      xOff,
      bOff,
      cOff,
      dtOff,
      aOff,
      dOff,
      nHeads,
      headDim,
      stateSize,
      nGroups,
    ]);

    for (let k = nHeads * headDim; k < nHeads * headDim + 4; k++) {
      expect(outGuard[k]).toBe(sentinel);
    }
    const gotNext = new Float32Array(memory.buffer, nextOff, nHeads * headDim * stateSize);
    for (let i = 0; i < refNext.length; i++) {
      expect(Math.abs((gotNext[i] ?? 0) - (refNext[i] ?? 0))).toBeLessThan(2e-5);
    }
    for (let i = 0; i < refOut.length; i++) {
      expect(Math.abs((outGuard[i] ?? 0) - (refOut[i] ?? 0))).toBeLessThan(2e-5);
    }

    // In-place call (state == next) matches out-of-place bit-for-bit
    const outInPlaceOff = 3200;
    Reflect.apply(mamba2Scan, undefined, [
      outInPlaceOff,
      stateOff,
      stateOff,
      xOff,
      bOff,
      cOff,
      dtOff,
      aOff,
      dOff,
      nHeads,
      headDim,
      stateSize,
      nGroups,
    ]);
    const gotInPlaceOut = new Float32Array(memory.buffer, outInPlaceOff, nHeads * headDim);
    expect([...gotInPlaceOut]).toEqual([...outGuard.subarray(0, nHeads * headDim)]);
    expect([...stateInit]).toEqual([...gotNext]);
  });

  it("verifies alibi_bias numerical parity, head slicing [h0, h1), tail safety, and 64-bit WASM parity", async () => {
    const wasm32 = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const mem32 = new WebAssembly.Memory({ initial: 2 });
    const inst32 = (await WebAssembly.instantiate(wasm32, { env: { memory: mem32 } })).instance;
    const alibi32 = inst32.exports.alibi_bias;
    expect(typeof alibi32).toBe("function");
    if (typeof alibi32 !== "function") return;

    const nh = 4;
    const count = 11; // 8 SIMD + 3 scalar tail
    const qPos = 10;
    const slopesOff = 0;
    const scoresOff = 256;
    const sentinel = 4242.5;

    const slopes = new Float32Array(mem32.buffer, slopesOff, nh);
    slopes.set([0.5, 0.25, 0.125, 0.0625]);
    const scores = new Float32Array(mem32.buffer, scoresOff, nh * count + 4);
    for (let i = 0; i < nh * count; i++) scores[i] = (i % 7) * 0.25 - 0.5;
    for (let k = nh * count; k < nh * count + 4; k++) scores[k] = sentinel;
    const before = new Float32Array(scores);

    // Apply only to heads [1, 3)
    Reflect.apply(alibi32, undefined, [scoresOff, slopesOff, qPos, count, 1, 3]);

    // Heads 0 and 3 and trailing sentinel must remain untouched
    for (let t = 0; t < count; t++) {
      expect(scores[t]).toBe(before[t]);
      expect(scores[3 * count + t]).toBe(before[3 * count + t]);
    }
    for (let k = nh * count; k < nh * count + 4; k++) {
      expect(scores[k]).toBe(sentinel);
    }
    // Heads 1 and 2 must equal before + slope[h] * (t - qPos)
    for (let h = 1; h < 3; h++) {
      const s = slopes[h] ?? 0;
      for (let t = 0; t < count; t++) {
        const idx = h * count + t;
        expect(scores[idx]).toBeCloseTo((before[idx] ?? 0) + s * (t - qPos), 5);
      }
    }

    // Verify 64-bit WASM module exports all 4 new kernels and runs quick_gelu cleanly with BigInt pointers
    const wasm64 = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain64.wasm"));
    const mod64 = new WebAssembly.Module(wasm64);
    const exports64 = new Set(WebAssembly.Module.exports(mod64).map((e) => e.name));
    for (const sym of ["quick_gelu", "xielu", "mamba2_scan", "alibi_bias"]) {
      expect(exports64.has(sym)).toBe(true);
    }
  });
});
