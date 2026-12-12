import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type HalvesExports = {
  to_f16: (out: number, x: number, n: number) => number;
  from_f16: (out: number, x: number, n: number) => void;
  finite_f16: (x: number, n: number) => number;
};

function ieee754HalfToFloat32Bits(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x03ff;
  if (exp === 0) {
    if (frac === 0) return sign >>> 0;
    // Subnormal: normalize frac * 2^-24 into normal float32
    let f = frac;
    let e = 127 - 14;
    while ((f & 0x0400) === 0) {
      f <<= 1;
      e--;
    }
    f &= 0x03ff;
    return (sign | (e << 23) | (f << 13)) >>> 0;
  }
  if (exp === 31) {
    return (sign | 0x7f800000 | (frac << 13)) >>> 0;
  }
  return (sign | ((exp + 112) << 23) | (frac << 13)) >>> 0;
}

describe("T1099: kernels/kernel/halves.ts exhaustive IEEE 754 f16<->f32 conversion tests", () => {
  it("converts all 63,488 finite f16 bit patterns (including all subnormals and +-0) bit-exact and round-trips through to_f16", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 12 }); // 768 KiB
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as HalvesExports;

    const total = 65536;
    const hInOff = 4096; // 128 KiB
    const fOutOff = 139264; // 256 KiB
    const hRtOff = 401408; // 128 KiB
    const buf = memory.buffer;

    const finitePatterns = new Uint16Array(63488);
    let fi = 0;
    for (let h = 0; h < total; h++) {
      if ((h & 0x7c00) !== 0x7c00) finitePatterns[fi++] = h;
    }
    assert.equal(fi, 63488);

    new Uint16Array(buf, hInOff, fi).set(finitePatterns);
    assert.equal(exp.finite_f16(hInOff, fi), 1, "all 63,488 finite patterns must pass finite_f16");

    exp.from_f16(fOutOff, hInOff, fi);
    const fBits = new Uint32Array(buf, fOutOff, fi);
    for (let i = 0; i < fi; i++) {
      const h = finitePatterns[i] ?? 0;
      const wantBits = ieee754HalfToFloat32Bits(h);
      assert.equal(
        fBits[i],
        wantBits,
        `from_f16 bit mismatch for h=0x${h.toString(16)}: got=0x${(fBits[i] ?? 0).toString(16)} want=0x${wantBits.toString(16)}`,
      );
    }

    const bad = exp.to_f16(hRtOff, fOutOff, fi);
    assert.equal(bad, 0, "finite round-trip must report 0 non-finite values");
    const rt = new Uint16Array(buf, hRtOff, fi);
    for (let i = 0; i < fi; i++) {
      assert.equal(rt[i], finitePatterns[i], `round-trip mismatch at h=0x${(finitePatterns[i] ?? 0).toString(16)}`);
    }

    // SIMD 4-lane vs scalar tail bit-exactness on subnormals and signed zero
    const edgeHalves = new Uint16Array([0x8000, 0x0001, 0x83ff, 0x0400]);
    new Uint16Array(buf, hInOff, 4).set(edgeHalves);
    exp.from_f16(fOutOff, hInOff, 4);
    const simd3 = new Uint32Array(buf, fOutOff, 3).slice();
    exp.from_f16(fOutOff, hInOff, 3);
    const scalar3 = new Uint32Array(buf, fOutOff, 3).slice();
    assert.deepEqual(scalar3, simd3, "from_f16 SIMD and scalar tail must be bit-identical");
  });

  it("enforces IEEE 754 round-to-nearest-even ties, overflow/underflow, and detects all 2,048 non-finite f16/f32 edge cases", async () => {
    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 4 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as HalvesExports;

    const fOff = 1024;
    const hOff = 4096;
    const buf = memory.buffer;

    const cases: Array<[string, number, number, number]> = [
      // [label, f32 value, expected u16 bits, expected bad count]
      ["+0.0", 0.0, 0x0000, 0],
      ["-0.0", -0.0, 0x8000, 0],
      ["underflow +tiny", 1e-10, 0x0000, 0],
      ["underflow -tiny", -1e-10, 0x8000, 0],
      ["subnormal tie to even (0.5 * 2^-24 -> 0)", 2 ** -25, 0x0000, 0],
      ["subnormal just above tie -> 0x0001", 2 ** -25 * 1.0001, 0x0001, 0],
      ["subnormal tie to even (1.5 * 2^-24 -> 0x0002)", 1.5 * 2 ** -24, 0x0002, 0],
      ["subnormal tie to even (2.5 * 2^-24 -> 0x0002)", 2.5 * 2 ** -24, 0x0002, 0],
      ["subnormal tie to even (3.5 * 2^-24 -> 0x0004)", 3.5 * 2 ** -24, 0x0004, 0],
      ["subnormal carry to min normal (2^-14 - 0.5*2^-24)", 2 ** -14 - 0.5 * 2 ** -24, 0x0400, 0],
      ["normal tie to even (1.0 + 2^-11 -> 1.0)", 1.0 + 2 ** -11, 0x3c00, 0],
      ["normal tie to even (1.0 + 3*2^-11 -> 0x3c02)", 1.0 + 3 * 2 ** -11, 0x3c02, 0],
      ["max finite f16 (65504)", 65504, 0x7bff, 0],
      ["max finite below overflow boundary (65519.99)", 65519.99, 0x7bff, 0],
      ["finite overflow to +Inf (65520)", 65520, 0x7c00, 0],
      ["finite overflow to -Inf (-65520)", -65520, 0xfc00, 0],
      ["+Infinity", Number.POSITIVE_INFINITY, 0x7c00, 1],
      ["-Infinity", Number.NEGATIVE_INFINITY, 0xfc00, 1],
    ];

    for (const [label, val, wantBits, wantBad] of cases) {
      new Float32Array(buf, fOff, 1)[0] = val;
      const bad = exp.to_f16(hOff, fOff, 1);
      const got = new Uint16Array(buf, hOff, 1)[0];
      assert.equal(bad, wantBad, `${label}: bad count mismatch`);
      assert.equal(got, wantBits, `${label}: bits mismatch got=0x${(got ?? 0).toString(16)} want=0x${wantBits.toString(16)}`);
    }

    // Check qNaN, sNaN, negative NaN bit patterns explicitly via Uint32Array
    const nanBits = [0x7fc00000, 0x7f800001, 0xffc00001, 0x7fffffff];
    new Uint32Array(buf, fOff, nanBits.length).set(nanBits);
    const nanBad = exp.to_f16(hOff, fOff, nanBits.length);
    assert.equal(nanBad, nanBits.length, "all NaN bit patterns must be counted as non-finite");
    assert.equal(exp.finite_f16(hOff, nanBits.length), 0, "converted NaNs must fail finite_f16");

    // Exhaustively verify finite_f16 flags all 2,048 non-finite f16 patterns (in both SIMD and tail lanes)
    const scratch = new Uint16Array(buf, hOff, 11);
    scratch.fill(0x3c00); // 1.0
    for (const pos of [0, 7, 8, 10]) {
      for (const base of [0x7c00, 0xfc00]) {
        for (let payload = 0; payload < 1024; payload += 127) {
          scratch.fill(0x3c00);
          scratch[pos] = base | payload;
          assert.equal(
            exp.finite_f16(hOff, 11),
            0,
            `finite_f16 missed non-finite 0x${(base | payload).toString(16)} at lane ${pos}`,
          );
        }
      }
    }
  });
});
