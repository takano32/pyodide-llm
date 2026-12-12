import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type Q6PlainExports = {
  mul_mat_vec_q6: (
    xout: number,
    xq: number,
    xs: number,
    wq: number,
    ws: number,
    n: number,
    r0: number,
    r1: number,
  ) => void;
  six_sums: (out: number, w: number, groups: number) => void;
};

type Q6RelaxedExports = {
  mul_mat_vec_q6: (
    xout: number,
    xq: number,
    xs: number,
    wq: number,
    ws: number,
    wc: number,
    n: number,
    r0: number,
    r1: number,
  ) => void;
};

function packSixGroup(values: Int8Array, offset: number): Uint8Array {
  const out = new Uint8Array(24);
  for (let j = 0; j < 16; j++) {
    const a = (values[offset + j] ?? 0) & 0xff;
    const b = (values[offset + j + 16] ?? 0) & 0xff;
    out[j] = ((a >> 2) & 0x0f) | (((b >> 2) & 0x0f) << 4);
  }
  for (let k = 0; k < 8; k++) {
    const v0 = ((values[offset + k] ?? 0) >> 6) & 0x03;
    const v1 = ((values[offset + k + 8] ?? 0) >> 6) & 0x03;
    const v2 = ((values[offset + k + 16] ?? 0) >> 6) & 0x03;
    const v3 = ((values[offset + k + 24] ?? 0) >> 6) & 0x03;
    out[16 + k] = v0 | (v1 << 2) | (v2 << 4) | (v3 << 6);
  }
  return out;
}

describe("T1096: kernels/six.ts & kernels/relaxed/six.ts int6 unpack, cache-line stride, and parity", () => {
  it("preserves 8-instruction unpack and 4-group cache-line unroll invariants in source", () => {
    const sixSrc = readFileSync(resolve(ROOT, "kernels", "six.ts"), "utf8");
    const relaxedSrc = readFileSync(resolve(ROOT, "kernels", "relaxed", "six.ts"), "utf8");

    assert.match(sixSrc, /v128\.load64_splat\(p \+ 16\)/);
    assert.match(sixSrc, /i16x8\.mul\(/);
    assert.match(sixSrc, /v128\.bitselect\(/);
    assert.doesNotMatch(sixSrc, /swizzle/);

    assert.match(relaxedSrc, /const ng4 = ng & ~3;/);
    assert.match(relaxedSrc, /dot6\(p \+ 72, o \+ 96\)/);
    assert.match(relaxedSrc, /i32x4\.relaxed_dot_i8x16_i7x16_add_s/);
    assert.match(relaxedSrc, /for \(; g < ng; g\+\+\)/);
  });

  it("matches JS reference across all 64 int6 bit patterns, non-multiple-of-4 group tails, and plain/relaxed binaries", async () => {
    const plainBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const relaxedBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_relaxed_plain.wasm"));

    const pMemory = new WebAssembly.Memory({ initial: 4 });
    const rMemory = new WebAssembly.Memory({ initial: 4 });
    const plain = (await WebAssembly.instantiate(plainBytes, { env: { memory: pMemory } })).instance
      .exports as unknown as Q6PlainExports;
    const relaxed = (await WebAssembly.instantiate(relaxedBytes, { env: { memory: rMemory } })).instance
      .exports as unknown as Q6RelaxedExports;

    const cases = [32, 64, 96, 128, 160, 224, 256, 512];
    const rows = 4;

    for (const n of cases) {
      const ng = n / 32;
      const wInt8 = new Int8Array(rows * n);
      for (let i = 0; i < wInt8.length; i++) {
        // Cover all 64 int6 values: -32..31 shifted left by 2 => -128..124 step 4
        const q6 = ((i * 13 + 7) & 63) - 32;
        wInt8[i] = q6 << 2;
      }

      const wPacked = new Uint8Array(rows * ng * 24);
      for (let r = 0; r < rows; r++) {
        for (let g = 0; g < ng; g++) {
          const grp = packSixGroup(wInt8, (r * ng + g) * 32);
          wPacked.set(grp, (r * ng + g) * 24);
        }
      }

      const xqPlain = new Int8Array(n);
      const xqRelaxed = new Uint8Array(n);
      for (let i = 0; i < n; i++) {
        const v = ((i * 29 + 11) % 127) - 63; // [-63, 63] fits signed i8 and biased +64 in [1, 127] (i7)
        xqPlain[i] = v;
        xqRelaxed[i] = v + 64;
      }

      const xs = new Float32Array(ng);
      const ws = new Float32Array(rows * ng);
      for (let g = 0; g < ng; g++) xs[g] = 0.015 + ((g % 7) + 1) * 0.005;
      for (let i = 0; i < ws.length; i++) ws[i] = 0.01 + ((i % 11) + 1) * 0.003;

      const ref = new Float32Array(rows);
      const refSums = new Int32Array(rows * ng);
      for (let r = 0; r < rows; r++) {
        let acc = 0;
        for (let g = 0; g < ng; g++) {
          let dot = 0;
          let wsum = 0;
          const base = (r * ng + g) * 32;
          for (let j = 0; j < 32; j++) {
            const wv = wInt8[base + j] ?? 0;
            wsum += wv;
            dot += wv * (xqPlain[g * 32 + j] ?? 0);
          }
          refSums[r * ng + g] = -64 * wsum;
          acc += dot * ((ws[r * ng + g] ?? 0) * (xs[g] ?? 0));
        }
        ref[r] = acc;
      }

      const xoutOff = 1024;
      const xqOff = 2048;
      const xsOff = 4096;
      const wqOff = 8192;
      const wsOff = 32768;
      const wcOff = 49152;

      // Plain execution
      const pMem = pMemory.buffer;
      new Int8Array(pMem, xqOff, n).set(xqPlain);
      new Float32Array(pMem, xsOff, ng).set(xs);
      new Uint8Array(pMem, wqOff, wPacked.length).set(wPacked);
      new Float32Array(pMem, wsOff, ws.length).set(ws);
      plain.six_sums(wcOff, wqOff, rows * ng);
      const plainSums = new Int32Array(pMem, wcOff, rows * ng).slice();
      assert.deepEqual(plainSums, refSums, `plain six_sums mismatch for n=${n}`);
      plain.mul_mat_vec_q6(xoutOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows);
      const plainOut = new Float32Array(pMem, xoutOff, rows).slice();

      // Relaxed execution (uses six_sums corrections from plain kernel)
      const rMem = rMemory.buffer;
      new Uint8Array(rMem, xqOff, n).set(xqRelaxed);
      new Float32Array(rMem, xsOff, ng).set(xs);
      new Uint8Array(rMem, wqOff, wPacked.length).set(wPacked);
      new Float32Array(rMem, wsOff, ws.length).set(ws);
      new Int32Array(rMem, wcOff, rows * ng).set(plainSums);
      relaxed.mul_mat_vec_q6(xoutOff, xqOff, xsOff, wqOff, wsOff, wcOff, n, 0, rows);
      const relaxedOut = new Float32Array(rMem, xoutOff, rows).slice();

      for (let r = 0; r < rows; r++) {
        const expected = ref[r] ?? 0;
        const pErr = Math.abs((plainOut[r] ?? 0) - expected);
        const rErr = Math.abs((relaxedOut[r] ?? 0) - expected);
        const tol = Math.max(1e-4, Math.abs(expected) * 1e-5);
        assert.ok(pErr <= tol, `plain mismatch at n=${n} r=${r}: err=${pErr}`);
        assert.ok(rErr <= tol, `relaxed mismatch at n=${n} r=${r}: err=${rErr}`);
      }
    }
  });
});
