// T1929: Audit & contract unit tests for kernels/six.ts — AssemblyScript SIMD int6
// bit-unpacking invariants, WASM64 usize pointer safety, built simdkernel_*.wasm sanity,
// and live WebAssembly verification of six_sums() and mul_mat_vec_q6().

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "kernels/six.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

/** Pack 32 signed int8 values (each a multiple of 4, i.e., int6 << 2) into a 24-byte int6 group. */
function packInt6Group(values: Int8Array): Uint8Array {
  expect(values.length).toBe(32);
  const out = new Uint8Array(24);
  for (let j = 0; j < 16; j++) {
    const a = (values[j] & 0xff) >>> 2; // 6-bit unsigned representation (0..63)
    const b = (values[j + 16] & 0xff) >>> 2;
    out[j] = (a & 0xf) | ((b & 0xf) << 4);
  }
  for (let k = 0; k < 8; k++) {
    const t0 = ((values[k] & 0xff) >>> 6) & 0x3;
    const t1 = ((values[k + 8] & 0xff) >>> 6) & 0x3;
    const t2 = ((values[k + 16] & 0xff) >>> 6) & 0x3;
    const t3 = ((values[k + 24] & 0xff) >>> 6) & 0x3;
    out[16 + k] = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6);
  }
  return out;
}

/** Exact lane-level JS simulation of kernels/six.ts sixTops + sixFirst + sixSecond. */
function unpackInt6GroupSim(group: Uint8Array): Int8Array {
  // v128.load64_splat(p + 16): bytes 16..23 duplicated across lanes 0..7 and 8..15
  const tBytes = new Uint8Array(16);
  for (let k = 0; k < 8; k++) {
    tBytes[k] = group[16 + k];
    tBytes[8 + k] = group[16 + k];
  }
  // i16x8.mul(..., i16x8(4, 4, 4, 4, 1, 1, 1, 1))
  const tView = new DataView(tBytes.buffer);
  for (let lane = 0; lane < 4; lane++) {
    const u16 = tView.getUint16(lane * 2, true);
    tView.setUint16(lane * 2, (u16 * 4) & 0xffff, true);
  }
  // sixFirst: bitselect(i16x8.shl(t, 4), i8x16.shl(low, 2), 0xC0)
  const tShl4 = new Uint8Array(16);
  const tShl4View = new DataView(tShl4.buffer);
  for (let lane = 0; lane < 8; lane++) {
    const u16 = tView.getUint16(lane * 2, true);
    tShl4View.setUint16(lane * 2, (u16 << 4) & 0xffff, true);
  }
  // sixSecond: bitselect(t, and(i16x8.shr_u(low, 2), 60), 0xC0)
  const lowShr2 = new Uint8Array(16);
  const lowView = new DataView(group.buffer, group.byteOffset, 16);
  const lowShr2View = new DataView(lowShr2.buffer);
  for (let lane = 0; lane < 8; lane++) {
    const u16 = lowView.getUint16(lane * 2, true);
    lowShr2View.setUint16(lane * 2, u16 >>> 2, true);
  }

  const out = new Int8Array(32);
  for (let j = 0; j < 16; j++) {
    const firstByte = (tShl4[j] & 0xc0) | (((group[j] << 2) & 0xff) & 0x3f);
    const secondByte = (tBytes[j] & 0xc0) | (lowShr2[j] & 60 & 0x3f);
    out[j] = (firstByte << 24) >> 24;
    out[16 + j] = (secondByte << 24) >> 24;
  }
  return out;
}

function isSixSumsFn(value: unknown): value is (out: number, w: number, groups: number) => void {
  return typeof value === "function";
}

function isMulMatVecQ6Fn(
  value: unknown,
): value is (
  xout: number,
  xq: number,
  xs: number,
  wq: number,
  ws: number,
  n: number,
  r0: number,
  r1: number,
) => void {
  return typeof value === "function";
}

describe("kernels/six.ts AssemblyScript source & WASM64 invariants (T1929)", () => {
  it("exports @inline sixTops(usize), sixFirst(v128, v128), and sixSecond(v128, v128) with usize pointer safety", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toMatch(/@inline\s+export\s+function\s+sixTops\s*\(\s*p:\s*usize\s*\):\s*v128/);
    expect(clean).toMatch(/@inline\s+export\s+function\s+sixFirst\s*\(\s*low:\s*v128,\s*t:\s*v128\s*\):\s*v128/);
    expect(clean).toMatch(/@inline\s+export\s+function\s+sixSecond\s*\(\s*low:\s*v128,\s*t:\s*v128\s*\):\s*v128/);
    expect(clean).not.toMatch(/sixTops\s*\(\s*p:\s*i32/);
    expect(clean).not.toContain("relaxed_");
  });

  it("uses exact constant bit-masks and 16-bit lane shifts without lookup tables", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toContain("v128.load64_splat(p + 16)");
    expect(clean).toContain("i16x8(4, 4, 4, 4, 1, 1, 1, 1)");
    expect(clean).toContain("v128.bitselect(i16x8.shl(t, 4), i8x16.shl(low, 2), i8x16.splat(-64))");
    expect(clean).toContain("v128.bitselect(t, v128.and(i16x8.shr_u(low, 2), i8x16.splat(60)), i8x16.splat(-64))");
  });

  it("round-trips all 64 signed int6 levels (-128..+124 step 4) with exact zero low bits", () => {
    const groupA = new Int8Array(32);
    const groupB = new Int8Array(32);
    for (let i = 0; i < 32; i++) {
      groupA[i] = -128 + i * 4; // -128 .. -4
      groupB[i] = i * 4; // 0 .. +124
    }
    for (const expected of [groupA, groupB]) {
      const packed = packInt6Group(expected);
      expect(packed.byteLength).toBe(24);
      const decoded = unpackInt6GroupSim(packed);
      expect(Array.from(decoded)).toEqual(Array.from(expected));
      for (const v of decoded) {
        expect(v & 3).toBe(0);
      }
    }
  });
});

describe("built simdkernel_*.wasm artifacts and live int6 execution (T1929)", () => {
  const expectedBuilt = [
    "simdkernel_plain.wasm",
    "simdkernel_shared.wasm",
    "simdkernel_plain64.wasm",
    "simdkernel_shared64.wasm",
    "simdkernel_relaxed_plain.wasm",
    "simdkernel_relaxed_shared.wasm",
    "simdkernel_relaxed_plain64.wasm",
    "simdkernel_relaxed_shared64.wasm",
  ] as const;

  it("verifies all 8 simdkernel_*.wasm binaries exist with valid WASM headers and sane sizes", () => {
    for (const file of expectedBuilt) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath), `${file} must exist`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${file} min size`).toBeGreaterThan(4096);
      expect(bytes.byteLength, `${file} max size`).toBeLessThan(131072);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
  });

  it("verifies six_sums() and mul_mat_vec_q6() in simdkernel_plain.wasm and simdkernel_shared.wasm", async () => {
    for (const [file, shared] of [
      ["simdkernel_plain.wasm", false],
      ["simdkernel_shared.wasm", true],
    ] as const) {
      const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, file));
      const memory = new WebAssembly.Memory({ initial: 2, maximum: 2, shared });
      const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });

      const sixSums: unknown = instance.exports.six_sums;
      const mulQ6: unknown = instance.exports.mul_mat_vec_q6;
      expect(isSixSumsFn(sixSums), `${file} exports six_sums`).toBe(true);
      expect(isMulMatVecQ6Fn(mulQ6), `${file} exports mul_mat_vec_q6`).toBe(true);
      if (!isSixSumsFn(sixSums) || !isMulMatVecQ6Fn(mulQ6)) continue;

      const memU8 = new Uint8Array(memory.buffer);
      const outOff = 256;
      const wOff = 1024;

      // Group 0: -128.. -4 (sum = -2112); Group 1: 0.. +124 (sum = +1984)
      const g0 = new Int8Array(32);
      const g1 = new Int8Array(32);
      let sum0 = 0;
      let sum1 = 0;
      for (let i = 0; i < 32; i++) {
        g0[i] = -128 + i * 4;
        g1[i] = i * 4;
        sum0 += g0[i];
        sum1 += g1[i];
      }
      memU8.set(packInt6Group(g0), wOff);
      memU8.set(packInt6Group(g1), wOff + 24);

      const outI32 = new Int32Array(memory.buffer, outOff, 4);
      outI32.fill(0x13572468);
      // Boundary: 0 and negative groups must not touch output
      sixSums(outOff, wOff, 0);
      sixSums(outOff, wOff, -1);
      expect(outI32[0]).toBe(0x13572468);

      sixSums(outOff, wOff, 2);
      expect(outI32[0]).toBe(-64 * sum0);
      expect(outI32[1]).toBe(-64 * sum1);
      expect(outI32[2]).toBe(0x13572468);

      // mul_mat_vec_q6: 2 rows x 32 cols (row 0 = g0, row 1 = g1)
      const xoutOff = 2048;
      const xqOff = 2304;
      const xsOff = 2560;
      const wsOff = 2816;
      const xq = new Int8Array(memory.buffer, xqOff, 32);
      xq.fill(2);
      const xs = new Float32Array(memory.buffer, xsOff, 1);
      xs[0] = 0.5;
      const ws = new Float32Array(memory.buffer, wsOff, 2);
      ws[0] = 1.0;
      ws[1] = 0.25;

      const xout = new Float32Array(memory.buffer, xoutOff, 4);
      xout.fill(-999.0);
      // Boundary: empty row slice r0 === r1 leaves canary intact
      mulQ6(xoutOff, xqOff, xsOff, wOff, wsOff, 32, 0, 0);
      expect(xout[0]).toBe(-999.0);

      mulQ6(xoutOff, xqOff, xsOff, wOff, wsOff, 32, 0, 2);
      expect(xout[0]).toBeCloseTo(sum0 * 2 * 0.5 * 1.0, 4);
      expect(xout[1]).toBeCloseTo(sum1 * 2 * 0.5 * 0.25, 4);
      expect(xout[2]).toBe(-999.0);
    }
  });
});
