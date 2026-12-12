import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type QuantizeExports = {
  quantize_x: (xq: number, xs: number, x: number, n: number, bias: number) => void;
  quantize6_x: (out: number, xs: number, x: number, n: number) => void;
};

function roundHalfToEven(v: number): number {
  const r = Math.round(v);
  if (Math.abs(v - Math.floor(v) - 0.5) < 1e-7) {
    const fl = Math.floor(v);
    return fl % 2 === 0 ? fl : fl + 1;
  }
  return r;
}

describe("T1098: kernels/kernel/quantize.ts branchless SIMD horizontal absmax reduction", () => {
  it("uses branchless v128.shuffle horizontal max in groupMax and 4-way ILP in groupLargest", () => {
    const src = readFileSync(resolve(ROOT, "kernels", "kernel", "quantize.ts"), "utf8");
    assert.match(src, /v128\.shuffle<i32>\(m, m, 2, 3, 0, 1\)/);
    assert.match(src, /v128\.shuffle<i32>\(m2, m2, 1, 0, 3, 2\)/);
    assert.match(src, /let l0 = f32x4\.splat\(0\), l1 = f32x4\.splat\(0\), l2 = f32x4\.splat\(0\), l3 = f32x4\.splat\(0\);/);
  });

  it("produces bit-exact scales and quantized bytes for bias=0 and bias=64 including zeros, -0, and lane-extremes", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 4 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as QuantizeExports;

    const groups = 8;
    const n = groups * 32;
    const x = new Float32Array(n);
    // Group 0: all +0.0
    // Group 1: all -0.0
    for (let j = 0; j < 32; j++) x[32 + j] = -0.0;
    // Groups 2..5: peak placed in each of the 4 SIMD lanes (0, 1, 2, 3) with negative sign
    for (let lane = 0; lane < 4; lane++) {
      const base = (2 + lane) * 32;
      for (let j = 0; j < 32; j++) x[base + j] = ((j * 7) % 13) * 0.1 - 0.6;
      x[base + lane] = -(17.5 + lane * 3.25);
    }
    // Groups 6..7: varied mixed values
    for (let i = 6 * 32; i < n; i++) {
      x[i] = Math.sin(i * 1.37) * 9.5;
    }

    const xOff = 1024;
    const xqOff = 4096;
    const xsOff = 8192;
    const buf = memory.buffer;
    new Float32Array(buf, xOff, n).set(x);

    for (const bias of [0, 64] as const) {
      const qmax = bias === 0 ? 127.0 : 63.0;
      exp.quantize_x(xqOff, xsOff, xOff, n, bias);
      const gotScales = new Float32Array(buf, xsOff, groups).slice();
      const gotQ =
        bias === 0
          ? new Int8Array(buf, xqOff, n).slice()
          : new Uint8Array(buf, xqOff, n).slice();

      for (let g = 0; g < groups; g++) {
        let amax = 0;
        for (let j = 0; j < 32; j++) {
          const av = Math.abs(x[g * 32 + j] ?? 0);
          if (av > amax) amax = av;
        }
        const wantScale = Math.fround(amax / qmax);
        assert.ok(
          Object.is(gotScales[g], wantScale),
          `scale mismatch at bias=${bias} g=${g}: got=${gotScales[g]} want=${wantScale}`,
        );
        for (let j = 0; j < 32; j++) {
          const v = x[g * 32 + j] ?? 0;
          const want =
            wantScale === 0
              ? bias
              : Math.max(-qmax, Math.min(qmax, roundHalfToEven(Math.fround(v / wantScale)))) + bias;
          assert.equal(gotQ[g * 32 + j], want, `q mismatch at bias=${bias} g=${g} j=${j}`);
        }
      }
    }
  });
});
