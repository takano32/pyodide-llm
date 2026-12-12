import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const BUILT = path.join(ROOT, "src/runtime/built");
const TERNARY_SRC = fs.readFileSync(path.join(ROOT, "kernels/ternary.ts"), "utf8");

describe("T1094: ternary.ts 2-bit decode & swizzle vs bit-plane SIMD benchmark verification", () => {
  it("preserves 16-bit shift bit-plane decode without constant-recreation regression", () => {
    expect(TERNARY_SRC).toContain("i16x8.shr_u(v, 2 * p)");
    expect(TERNARY_SRC).toContain("v128.and(p == 0 ? v : i16x8.shr_u(v, 2 * p), three)");
    expect(TERNARY_SRC).toContain("export function fourSums");
  });

  it("verifies bit-exact parity across plain, relaxed, and relaxed_i16 ternary matvec and benchmarks throughput", async () => {
    const mem = new WebAssembly.Memory({ initial: 64 });
    const plain = (
      await WebAssembly.instantiate(fs.readFileSync(path.join(BUILT, "simdkernel_plain.wasm")), {
        env: { memory: mem },
      })
    ).instance.exports as {
      ternary_x: (out: number, xs: number, x: number, n: number) => void;
      mul_mat_vec_t2: (
        xout: number,
        xq: number,
        xs: number,
        wq: number,
        ws: number,
        n: number,
        r0: number,
        r1: number,
        three: number,
      ) => void;
    };
    const relaxed = (
      await WebAssembly.instantiate(fs.readFileSync(path.join(BUILT, "simdkernel_relaxed_plain.wasm")), {
        env: { memory: mem },
      })
    ).instance.exports as {
      mul_mat_vec_t2: (
        xout: number,
        xq: number,
        xs: number,
        wq: number,
        ws: number,
        n: number,
        r0: number,
        r1: number,
        three: number,
      ) => void;
      mul_mat_vec_t2_i16: (
        xout: number,
        xq: number,
        xs: number,
        wq: number,
        ws: number,
        n: number,
        r0: number,
        r1: number,
        three: number,
      ) => void;
    };

    const rows = 128;
    const n = 1024;
    const groups = n / 128;
    const xOff = 4096;
    const xqOff = xOff + n * 4;
    const xsOff = xqOff + n;
    const wqOff = (xsOff + (n / 32) * 8 + 63) & ~63;
    const wsOff = (wqOff + rows * (n / 4) + 63) & ~63;
    const outPlainOff = (wsOff + rows * groups * 2 + 63) & ~63;
    const outRelaxedOff = (outPlainOff + rows * 4 + 63) & ~63;
    const outI16Off = (outRelaxedOff + rows * 4 + 63) & ~63;

    const x = new Float32Array(mem.buffer, xOff, n);
    for (let i = 0; i < n; i++) x[i] = Math.fround(Math.sin(i * 0.17) * 2.0);
    plain.ternary_x(xqOff, xsOff, xOff, n);

    const wq = new Uint8Array(mem.buffer, wqOff, rows * (n / 4));
    for (let i = 0; i < wq.length; i++) {
      const c0 = (i * 3) % 3;
      const c1 = (i * 5 + 1) % 3;
      const c2 = (i * 7 + 2) % 3;
      const c3 = (i * 11) % 3;
      wq[i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
    }
    const ws = new Uint16Array(mem.buffer, wsOff, rows * groups);
    for (let i = 0; i < ws.length; i++) ws[i] = i % 2 === 0 ? 0x3c00 : 0x3800;

    plain.mul_mat_vec_t2(outPlainOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 3);
    relaxed.mul_mat_vec_t2(outRelaxedOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 3);
    relaxed.mul_mat_vec_t2_i16(outI16Off, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 3);

    const outPlain = new Float32Array(mem.buffer, outPlainOff, rows);
    const outRelaxed = new Float32Array(mem.buffer, outRelaxedOff, rows);
    const outI16 = new Float32Array(mem.buffer, outI16Off, rows);
    for (let r = 0; r < rows; r++) {
      expect(Number.isFinite(outPlain[r])).toBe(true);
      expect(outRelaxed[r]).toBe(outPlain[r]);
      expect(outI16[r]).toBe(outPlain[r]);
    }

    const t0 = performance.now();
    for (let it = 0; it < 20; it++) {
      plain.mul_mat_vec_t2(outPlainOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 3);
    }
    const plainMs = performance.now() - t0;

    const t1 = performance.now();
    for (let it = 0; it < 20; it++) {
      relaxed.mul_mat_vec_t2(outRelaxedOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 3);
    }
    const relaxedMs = performance.now() - t1;

    expect(Number.isFinite(plainMs) && plainMs >= 0).toBe(true);
    expect(Number.isFinite(relaxedMs) && relaxedMs >= 0).toBe(true);
  });
});
