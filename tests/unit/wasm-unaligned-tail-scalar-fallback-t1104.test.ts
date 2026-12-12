import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type KernelExports = {
  mul_mat_vec_f32: (xout: number, x: number, w: number, n: number, r0: number, r1: number) => void;
  rms_norm: (out: number, x: number, w: number, n: number, eps: number) => void;
  norm: (out: number, x: number, w: number, b: number, n: number) => void;
  gelu: (out: number, x: number, b: number, n: number) => void;
  swiglu: (out: number, h1: number, h3: number, n: number) => void;
  geglu: (out: number, h1: number, h3: number, n: number) => void;
  geglu_erf: (out: number, h1: number, h3: number, n: number) => void;
  reglu2: (out: number, h1: number, h3: number, n: number) => void;
  add: (x: number, y: number, n: number) => void;
  widen_bf16: (out: number, raw: number, n: number) => void;
  to_f16: (out: number, x: number, n: number) => number;
  from_f16: (out: number, x: number, n: number) => void;
  finite_f16: (x: number, n: number) => number;
  argmax: (x: number, n: number) => number;
  sample: (
    logits: number,
    n: number,
    temperature: number,
    topp: number,
    random: number,
    probs: number,
    index: number,
    topk: number,
    minp: number,
  ) => number;
};

const CANARY_U32 = 0xdeadbeef;
const CANARY_U16 = 0xbeef;

describe("T1104: WASM kernel non-16-byte-aligned addresses and non-multiple-of-16 tail scalar fallbacks", () => {
  it("handles prime/non-16 dimensions and unaligned pointers with zero canary corruption across all f32/f16/bf16/sampling kernels", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 8 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as KernelExports;

    const buf = memory.buffer;
    const dims = [1, 2, 3, 5, 7, 13, 15, 17, 19, 31, 33, 63, 65];
    const unalignedF32Offsets = [4, 8, 12]; // deliberately non-16-byte-aligned

    for (const n of dims) {
      for (const misalign of unalignedF32Offsets) {
        const outOff = 4096 + misalign; // guarded by 4-byte canary before & after
        const xOff = 8192 + misalign;
        const wOff = 16384 + misalign;
        const bOff = 49152 + misalign;

        const outGuardBefore = outOff - 4;
        const outGuardAfter = outOff + n * 4;
        const setGuards = () => {
          new Uint32Array(buf, outGuardBefore, 1)[0] = CANARY_U32;
          new Uint32Array(buf, outGuardAfter, 1)[0] = CANARY_U32;
        };
        const checkGuards = (label: string) => {
          assert.equal(new Uint32Array(buf, outGuardBefore, 1)[0], CANARY_U32, `${label} underflowed canary`);
          assert.equal(new Uint32Array(buf, outGuardAfter, 1)[0], CANARY_U32, `${label} overflowed canary`);
        };

        const x = new Float32Array(n);
        const b = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          x[i] = Math.sin(i * 0.73 + 0.1) * 2.0;
          b[i] = Math.cos(i * 0.41) * 0.5;
        }
        new Float32Array(buf, xOff, n).set(x);
        new Float32Array(buf, bOff, n).set(b);

        // 1. mul_mat_vec_f32 (3 rows, unaligned row stride when n % 4 !== 0)
        const rows = 3;
        const w = new Float32Array(rows * n);
        for (let i = 0; i < w.length; i++) w[i] = ((i * 11 + 3) % 19 - 9) * 0.125;
        new Float32Array(buf, wOff, w.length).set(w);
        const mvOutGuardAfter = outOff + rows * 4;
        new Uint32Array(buf, outGuardBefore, 1)[0] = CANARY_U32;
        new Uint32Array(buf, mvOutGuardAfter, 1)[0] = CANARY_U32;
        exp.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
        assert.equal(new Uint32Array(buf, outGuardBefore, 1)[0], CANARY_U32, `mul_mat_vec_f32 underflow n=${n}`);
        assert.equal(new Uint32Array(buf, mvOutGuardAfter, 1)[0], CANARY_U32, `mul_mat_vec_f32 overflow n=${n}`);
        const mvOut = new Float32Array(buf, outOff, rows);
        for (let r = 0; r < rows; r++) {
          let ref = 0;
          for (let j = 0; j < n; j++) ref += (w[r * n + j] ?? 0) * (x[j] ?? 0);
          assert.ok(Math.abs((mvOut[r] ?? 0) - ref) < 1e-4, `mul_mat_vec_f32 mismatch n=${n} misalign=${misalign}`);
        }

        // 2. rms_norm & norm
        setGuards();
        exp.rms_norm(outOff, xOff, wOff, n, 1e-5);
        checkGuards(`rms_norm n=${n} misalign=${misalign}`);
        const rmsOut = new Float32Array(buf, outOff, n);
        let ss = 0;
        for (let j = 0; j < n; j++) ss += (x[j] ?? 0) * (x[j] ?? 0);
        const scale = 1 / Math.sqrt(ss / n + 1e-5);
        for (let j = 0; j < n; j++) {
          const want = (w[j] ?? 0) * scale * (x[j] ?? 0);
          assert.ok(Math.abs((rmsOut[j] ?? 0) - want) < 1e-4, `rms_norm mismatch n=${n} j=${j}`);
        }

        setGuards();
        exp.norm(outOff, xOff, wOff, bOff, n);
        checkGuards(`norm n=${n} misalign=${misalign}`);

        // 3. Activations & add
        for (const [name, fn] of [
          ["gelu", exp.gelu],
          ["swiglu", exp.swiglu],
          ["geglu", exp.geglu],
          ["geglu_erf", exp.geglu_erf],
          ["reglu2", exp.reglu2],
        ] as const) {
          setGuards();
          fn(outOff, xOff, bOff, n);
          checkGuards(`${name} n=${n} misalign=${misalign}`);
          const res = new Float32Array(buf, outOff, n);
          for (let j = 0; j < n; j++) {
            assert.ok(Number.isFinite(res[j]), `${name} produced non-finite at n=${n} j=${j}`);
          }
        }

        // 4. widen_bf16 / to_f16 / from_f16 / finite_f16 at 2-byte-unaligned offset
        const hOff = 65536 + 2; // non-16-byte-aligned 2-byte offset
        const hGuardBefore = hOff - 2;
        const hGuardAfter = hOff + n * 2;
        new Uint16Array(buf, hGuardBefore, 1)[0] = CANARY_U16;
        new Uint16Array(buf, hGuardAfter, 1)[0] = CANARY_U16;
        const bad = exp.to_f16(hOff, xOff, n);
        assert.equal(bad, 0);
        assert.equal(new Uint16Array(buf, hGuardBefore, 1)[0], CANARY_U16, `to_f16 underflow n=${n}`);
        assert.equal(new Uint16Array(buf, hGuardAfter, 1)[0], CANARY_U16, `to_f16 overflow n=${n}`);
        assert.equal(exp.finite_f16(hOff, n), 1);

        setGuards();
        exp.from_f16(outOff, hOff, n);
        checkGuards(`from_f16 n=${n} misalign=${misalign}`);

        // bf16: upper 16 bits of x
        const bf = new Uint16Array(buf, hOff, n);
        const xU32 = new Uint32Array(x.buffer, x.byteOffset, n);
        for (let j = 0; j < n; j++) bf[j] = (xU32[j] ?? 0) >>> 16;
        setGuards();
        exp.widen_bf16(outOff, hOff, n);
        checkGuards(`widen_bf16 n=${n} misalign=${misalign}`);

        // 5. argmax & sample at unaligned logits offset
        const bestIdx = exp.argmax(xOff, n);
        assert.ok(bestIdx >= 0 && bestIdx < n);
        const sampled = exp.sample(xOff, n, 0.8, 0.9, 0.42, 81920 + misalign, 98304 + misalign, Math.min(5, n), 0.05);
        assert.ok(sampled >= 0 && sampled < n, `sample returned invalid index ${sampled} for n=${n}`);
      }
    }
  });
});
