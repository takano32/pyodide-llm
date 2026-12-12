import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type ActivationExports = {
  gelu: (out: number, x: number, b: number, n: number) => void;
  swiglu: (out: number, h1: number, h3: number, n: number) => void;
  geglu: (out: number, h1: number, h3: number, n: number) => void;
  geglu_erf: (out: number, h1: number, h3: number, n: number) => void;
  reglu2: (out: number, h1: number, h3: number, n: number) => void;
};

function erfApprox64(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1.0 - poly * Math.exp(-ax * ax));
}

describe("T1097: kernels/kernel/activations.ts SiLU / GELU (tanh & erf) / ReLU^2 SIMD precision and parity", () => {
  it("preserves SIMD 4-lane + scalar tail parity structure and usize addressing", () => {
    const src = readFileSync(resolve(ROOT, "kernels", "kernel", "activations.ts"), "utf8");
    for (const fn of ["export function gelu(", "export function swiglu(", "export function geglu(", "export function geglu_erf(", "export function reglu2("]) {
      assert.ok(src.includes(fn), `missing ${fn}`);
    }
    assert.match(src, /vexp\(/);
    assert.match(src, /fexp\(/);
    assert.match(src, /const o = <usize>j << 2;/);
  });

  it("matches f64 references within tight bounds and maintains bit-exact SIMD vs scalar tail parity", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 4 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as ActivationExports;

    // Include extreme tails (-100..100), dense [-10..10], zeros, and non-multiple-of-4 length (1027)
    const n = 1027;
    const h1 = new Float32Array(n);
    const h3 = new Float32Array(n);
    const specials = [-100, -88, -20, -10, -5, -1, -0.5, -0.0, 0.0, 0.5, 1, 5, 10, 20, 88, 100];
    for (let i = 0; i < n; i++) {
      h1[i] = i < specials.length ? (specials[i] ?? 0) : -12.0 + (24.0 * i) / (n - 1);
      h3[i] = 0.25 + ((i % 9) - 4) * 0.15;
    }

    const outOff = 1024;
    const h1Off = 8192;
    const h3Off = 16384;
    const buf = memory.buffer;

    const runFn = (fn: (out: number, a: number, b: number, len: number) => void, len: number): Float32Array => {
      new Float32Array(buf, h1Off, len).set(h1.subarray(0, len));
      new Float32Array(buf, h3Off, len).set(h3.subarray(0, len));
      fn(outOff, h1Off, h3Off, len);
      return new Float32Array(buf, outOff, len).slice();
    };

    const swiOut = runFn(exp.swiglu, n);
    const gegluOut = runFn(exp.geglu, n);
    const erfOut = runFn(exp.geglu_erf, n);
    const relu2Out = runFn(exp.reglu2, n);

    let maxSwiErr = 0;
    let maxGeluTanhErr = 0;
    let maxGeluErfErr = 0;

    for (let i = 0; i < n; i++) {
      const x = h1[i] ?? 0;
      const y = h3[i] ?? 0;

      const refSwi = (x / (1.0 + Math.exp(-x))) * y;
      maxSwiErr = Math.max(maxSwiErr, Math.abs((swiOut[i] ?? 0) - refSwi));

      const inner = Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x);
      const refGeluTanh = 0.5 * x * (1.0 + Math.tanh(inner)) * y;
      maxGeluTanhErr = Math.max(maxGeluTanhErr, Math.abs((gegluOut[i] ?? 0) - refGeluTanh));

      const refGeluErf = 0.5 * x * (1.0 + erfApprox64(x / Math.SQRT2)) * y;
      maxGeluErfErr = Math.max(maxGeluErfErr, Math.abs((erfOut[i] ?? 0) - refGeluErf));

      const r = Math.max(x, 0);
      const refRelu2 = Math.fround(Math.fround(r * r) * y);
      assert.equal(relu2Out[i], refRelu2, `reglu2 bit-exact mismatch at i=${i}`);
    }

    assert.ok(maxSwiErr < 2e-5, `swiglu max error too high: ${maxSwiErr}`);
    assert.ok(maxGeluTanhErr < 2e-5, `geglu (tanh) max error too high: ${maxGeluTanhErr}`);
    assert.ok(maxGeluErfErr < 2e-5, `geglu_erf max error too high: ${maxGeluErfErr}`);

    // Bit-exact SIMD vs scalar-tail parity check: run length=3 (all scalar) vs first 3 lanes of length=4 (all SIMD)
    for (const fn of [exp.swiglu, exp.geglu, exp.geglu_erf, exp.reglu2]) {
      const simd4 = runFn(fn, 4);
      const scalar3 = runFn(fn, 3);
      const s4u = new Uint32Array(simd4.buffer, simd4.byteOffset, 3);
      const s3u = new Uint32Array(scalar3.buffer, scalar3.byteOffset, 3);
      assert.deepEqual(s3u, s4u, "SIMD 4-lane and scalar tail must be bit-identical");
    }

    // Deep-stack (62-layer 27B-class) error accumulation check for geglu_erf
    let curWasm = new Float32Array([0.4, -0.7, 1.1, -0.2]);
    const curRef = Array.from(curWasm);
    const gate = new Float32Array([0.5, 0.5, 0.5, 0.5]);
    for (let layer = 0; layer < 62; layer++) {
      new Float32Array(buf, h1Off, 4).set(curWasm);
      new Float32Array(buf, h3Off, 4).set(gate);
      exp.geglu_erf(outOff, h1Off, h3Off, 4);
      const act = new Float32Array(buf, outOff, 4);
      for (let i = 0; i < 4; i++) {
        curWasm[i] = Math.fround((curWasm[i] ?? 0) * 0.92 + (act[i] ?? 0) * 0.08);
        const rx = curRef[i] ?? 0;
        const rAct = 0.5 * rx * (1.0 + erfApprox64(rx / Math.SQRT2)) * 0.5;
        curRef[i] = rx * 0.92 + rAct * 0.08;
      }
    }
    for (let i = 0; i < 4; i++) {
      assert.ok(
        Math.abs((curWasm[i] ?? 0) - (curRef[i] ?? 0)) < 1e-5,
        `62-layer drift too large at lane ${i}`,
      );
    }
  });
});
