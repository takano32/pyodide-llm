import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { spreadBits } from "../../src/runtime/gpu/packings.ts";

const ROOT = process.cwd();
const BUILT = path.join(ROOT, "src/runtime/built");
const BINARY_SRC = fs.readFileSync(path.join(ROOT, "kernels/binary.ts"), "utf8");
const SIGNS_SRC = fs.readFileSync(path.join(ROOT, "kernels/signs.ts"), "utf8");

describe("T1095: binary.ts 1-bit unrolled bitCodes & Bonsai parity verification", () => {
  it("preserves single-load 128-weight group and specialized bitCodes shifts", () => {
    expect(BINARY_SRC).toContain("k == 0 ? i8x16.add(v, v) : k == 1 ? v : i16x8.shr_u(v, k - 1)");
    expect(SIGNS_SRC).toContain("idof<P>() == idof<Ternary>() ? 32 : 16");
    expect(SIGNS_SRC).toContain("bitCodes(v, 4 * h + k, mask)");
  });

  it("matches mul_mat_vec_t2 bit-for-bit on equivalent ±1 weights across plain & relaxed WASM", async () => {
    const mem = new WebAssembly.Memory({ initial: 64 });
    const plain = (
      await WebAssembly.instantiate(fs.readFileSync(path.join(BUILT, "simdkernel_plain.wasm")), {
        env: { memory: mem },
      })
    ).instance.exports as {
      binary_x: (out: number, xs: number, x: number, n: number) => void;
      mul_mat_vec_b1: (
        xout: number,
        xq: number,
        xs: number,
        wq: number,
        ws: number,
        n: number,
        r0: number,
        r1: number,
        two: number,
      ) => void;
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
      mul_mat_vec_b1: (
        xout: number,
        xq: number,
        xs: number,
        wq: number,
        ws: number,
        n: number,
        r0: number,
        r1: number,
        two: number,
      ) => void;
    };

    const rows = 128;
    const n = 1024;
    const groups = n / 128;
    const xOff = 4096;
    const xqOff = xOff + n * 4;
    const xsOff = xqOff + n;
    const wbOff = (xsOff + (n / 32) * 8 + 63) & ~63;
    const wtOff = (wbOff + rows * (n / 8) + 63) & ~63;
    const wsOff = (wtOff + rows * (n / 4) + 63) & ~63;
    const outB1PlainOff = (wsOff + rows * groups * 2 + 63) & ~63;
    const outB1RelaxedOff = (outB1PlainOff + rows * 4 + 63) & ~63;
    const outT2Off = (outB1RelaxedOff + rows * 4 + 63) & ~63;

    const x = new Float32Array(mem.buffer, xOff, n);
    for (let i = 0; i < n; i++) x[i] = Math.fround(Math.cos(i * 0.23) * 1.75);
    plain.binary_x(xqOff, xsOff, xOff, n);

    const wb = new Uint8Array(mem.buffer, wbOff, rows * (n / 8));
    for (let i = 0; i < wb.length; i++) wb[i] = (i * 97 + 41) & 0xff;
    const wt = new Uint8Array(mem.buffer, wtOff, rows * (n / 4));
    spreadBits(wb, wt);

    const ws = new Uint16Array(mem.buffer, wsOff, rows * groups);
    for (let i = 0; i < ws.length; i++) ws[i] = i % 3 === 0 ? 0x3c00 : 0x3800;

    plain.mul_mat_vec_b1(outB1PlainOff, xqOff, xsOff, wbOff, wsOff, n, 0, rows, 2);
    relaxed.mul_mat_vec_b1(outB1RelaxedOff, xqOff, xsOff, wbOff, wsOff, n, 0, rows, 2);
    plain.mul_mat_vec_t2(outT2Off, xqOff, xsOff, wtOff, wsOff, n, 0, rows, 3);

    const outB1Plain = new Float32Array(mem.buffer, outB1PlainOff, rows);
    const outB1Relaxed = new Float32Array(mem.buffer, outB1RelaxedOff, rows);
    const outT2 = new Float32Array(mem.buffer, outT2Off, rows);
    for (let r = 0; r < rows; r++) {
      expect(Number.isFinite(outB1Plain[r])).toBe(true);
      expect(outB1Plain[r]).toBe(outT2[r]);
      expect(outB1Relaxed[r]).toBe(outT2[r]);
    }

    const t0 = performance.now();
    for (let it = 0; it < 20; it++) {
      relaxed.mul_mat_vec_b1(outB1RelaxedOff, xqOff, xsOff, wbOff, wsOff, n, 0, rows, 2);
    }
    const elapsedMs = performance.now() - t0;
    expect(Number.isFinite(elapsedMs) && elapsedMs >= 0).toBe(true);
  });
});
