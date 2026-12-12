// tests/unit/runtime-shaders-halves.test.ts (T1836): Exhaustive IEEE-754, WebGPU pack2x16float, and guard tests for src/runtime/shaders/halves.ts.
import { describe, expect, it } from "vitest";
import { halfToFloat } from "../../src/runtime/forward/memory.ts";
import { floatOfHalf, halvesOf } from "../../src/runtime/shaders/halves.ts";

describe("T1836: runtime/shaders/halves.ts IEEE-754 invariants, WebGPU f16 parity, and guards", () => {
  it("round-trips all 65,536 IEEE-754 binary16 bit patterns identically (finite, subnormal, ±0, ±Inf, NaN)", () => {
    const decoded = new Float32Array(65536);
    for (let bits = 0; bits < 65536; bits++) {
      decoded[bits] = floatOfHalf(bits);
    }

    const encoded = new Uint16Array(65536);
    const returned = halvesOf(decoded, encoded);
    expect(returned).toBe(encoded);

    for (let bits = 0; bits < 65536; bits++) {
      const exp = (bits >> 10) & 0x1f;
      const frac = bits & 0x3ff;
      if (exp === 31 && frac !== 0) {
        // NaN decodes to NaN and encodes to canonical quiet NaN with exponent 31 and non-zero fraction
        expect(Number.isNaN(decoded[bits])).toBe(true);
        expect((encoded[bits] & 0x7c00) === 0x7c00 && (encoded[bits] & 0x03ff) !== 0).toBe(true);
      } else {
        expect(encoded[bits]).toBe(bits);
      }
    }
    expect(Object.is(decoded[0x0000], 0)).toBe(true);
    expect(Object.is(decoded[0x8000], -0)).toBe(true);
    expect(decoded[0x7c00]).toBe(Number.POSITIVE_INFINITY);
    expect(decoded[0xfc00]).toBe(Number.NEGATIVE_INFINITY);
  });

  it("matches forward/memory.ts halfToFloat identically on all 65,536 float16 values", () => {
    for (let bits = 0; bits < 65536; bits++) {
      const a = floatOfHalf(bits);
      const b = halfToFloat(bits);
      if (Number.isNaN(a)) {
        expect(Number.isNaN(b)).toBe(true);
      } else {
        expect(Object.is(a, b)).toBe(true);
      }
    }
  });

  it("enforces IEEE-754 round-to-nearest-even across normal, subnormal, overflow, and underflow boundaries", () => {
    const out = new Uint16Array(1);
    const toHalf = (v: number): number => {
      halvesOf([v], out);
      return out[0];
    };

    // Normal ties-to-even around 1.0 (ulp = 2^-10, half-ulp = 2^-11)
    expect(toHalf(1.0 + 2 ** -11)).toBe(0x3c00); // ties to even (LSB 0)
    expect(toHalf(1.0 + 3 * 2 ** -11)).toBe(0x3c02); // ties to even (LSB 1 -> rounds up)
    expect(toHalf(1.0 + 2 ** -11 + 2 ** -23)).toBe(0x3c01); // strictly above midpoint -> rounds up

    // Max finite f16 = 65504 (0x7bff); midpoint to 65536 is 65520 (ties-to-even -> +Inf 0x7c00)
    expect(toHalf(65504)).toBe(0x7bff);
    expect(toHalf(65519)).toBe(0x7bff);
    expect(toHalf(65520)).toBe(0x7c00);
    expect(toHalf(-65520)).toBe(0xfc00);
    expect(toHalf(1e20)).toBe(0x7c00);
    expect(toHalf(-1e20)).toBe(0xfc00);

    // Subnormal-to-normal carry boundary: 1023.5 * 2^-24 rounds to even 1024 * 2^-24 = 2^-14 (0x0400)
    expect(toHalf(1023 * 2 ** -24)).toBe(0x03ff);
    expect(toHalf(1023.5 * 2 ** -24)).toBe(0x0400);

    // Underflow boundary: 2^-25 is half of least subnormal (2^-24) -> ties-to-even -> 0
    expect(toHalf(2 ** -25)).toBe(0x0000);
    expect(toHalf(-(2 ** -25))).toBe(0x8000);
    expect(toHalf(2 ** -25 + 2 ** -38)).toBe(0x0001);
    expect(toHalf(3 * 2 ** -25)).toBe(0x0002); // midpoint between 1 and 2 -> ties-to-even -> 2
    expect(toHalf(1e-30)).toBe(0x0000);
    expect(toHalf(-1e-30)).toBe(0x8000);
  });

  it("supports packed u32 bit words (WebGPU pack2x16float layout), empty inputs, and oversized reusable output buffers", () => {
    // Low 16 bits = 0x4000 (2.0), high 16 bits = 0x3c00 (1.0)
    const packed = (0x3c00 << 16) | 0x4000;
    expect(floatOfHalf(packed)).toBe(2.0);
    expect(floatOfHalf(packed >>> 16)).toBe(1.0);

    // Empty input is a no-op
    const emptyOut = new Uint16Array(0);
    expect(halvesOf([], emptyOut)).toBe(emptyOut);

    // Larger reusable buffer preserves untouched trailing slots
    const scratch = new Uint16Array([0xffff, 0xffff, 0x1234, 0x5678]);
    halvesOf([1.0, -2.0], scratch);
    expect(Array.from(scratch)).toEqual([0x3c00, 0xc000, 0x1234, 0x5678]);
  });

  it("throws explicit Error on undersized output buffer or non-finite bit patterns", () => {
    expect(() => halvesOf([1.0, 2.0, 3.0], new Uint16Array(2))).toThrowError(
      "halvesOf output length (2) is smaller than input length (3).",
    );
    expect(() => floatOfHalf(Number.NaN)).toThrowError(/finite numeric bit pattern/);
    expect(() => floatOfHalf(Number.POSITIVE_INFINITY)).toThrowError(/finite numeric bit pattern/);
    expect(() => floatOfHalf(Number.NEGATIVE_INFINITY)).toThrowError(/finite numeric bit pattern/);
  });
});
