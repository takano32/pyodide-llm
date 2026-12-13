// T2372: Audit & regression unit tests for src/runtime/benchmark/gpu/halves.ts —
// IEEE-754 float16 precision & exhaustive parity with shaders/halves.ts, D3D/WGSL
// rounding-neighbor classification (heldHalves), summary schema (halvesSaid),
// relative-error bounds (farthest), mobile low-memory / chunk-isolation invariants,
// and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { farthest, fromHalf, halvesSaid, heldHalves, toHalf } from "../../src/runtime/benchmark/gpu/halves.ts";
import { floatOfHalf } from "../../src/runtime/shaders/halves.ts";

const ROOT = process.cwd();
const SOURCE_PATH = path.resolve(ROOT, "src/runtime/benchmark/gpu/halves.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/gpu/halves.ts strict TS, chunk isolation & low-memory invariants (T2372)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, as casts, non-null assertions, or non-ambient Errors", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
    expect(clean).not.toContain("RangeError");
    expect(clean).not.toContain("TypeError");
    expect(clean).toMatch(/export\s*\{\s*toHalf,\s*fromHalf,\s*heldHalves,\s*halvesSaid,\s*farthest\s*\};/);
  });

  it("has zero static imports (preserving worker chunk isolation) and uses a single 4-byte scratch buffer", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/^\s*import\s+/m);
    expect(clean).toContain("const f32 = new Float32Array(1), bits32 = new Uint32Array(f32.buffer);");
    // Pure CPU helper: no GPU buffer allocations, timers, or DOM globals
    expect(clean).not.toMatch(/\b(createBuffer|setTimeout|setInterval|document|window)\b/);
  });
});

describe("toHalf / fromHalf IEEE-754 precision & exhaustive parity (T2372)", () => {
  it("matches shaders/halves.ts floatOfHalf bit-for-bit across all 65,536 uint16 patterns", () => {
    for (let h = 0; h < 0x10000; h++) {
      const a = fromHalf(h);
      const b = floatOfHalf(h);
      expect(Object.is(a, b), `mismatch at h=0x${h.toString(16)}`).toBe(true);
    }
  });

  it("round-trips every finite float16 (0x0000..0x7bff and 0x8000..0xfbff) including -0 and subnormals", () => {
    for (let sign = 0; sign <= 1; sign++) {
      const prefix = sign << 15;
      for (let mag = 0; mag <= 0x7bff; mag++) {
        const h = prefix | mag;
        expect(toHalf(fromHalf(h)), `round-trip failed at h=0x${h.toString(16)}`).toBe(h);
      }
    }
  });

  it("enforces ties-to-even rounding, subnormal boundaries, underflow to signed zero, and overflow to signed Infinity", () => {
    // Normal ties-to-even: 1.0 (0x3c00, even) + 0.5 ULP (2^-11) -> 0x3c00; 1.0 + 1.5 ULP -> 0x3c02 (even)
    expect(toHalf(1.0 + 2 ** -11)).toBe(0x3c00);
    expect(toHalf(1.0 + 3 * 2 ** -11)).toBe(0x3c02);
    // Subnormal ties-to-even: 0.5 * min_subnormal (2^-25) -> 0x0000; 1.5 * min_subnormal -> 0x0002
    expect(toHalf(2 ** -25)).toBe(0x0000);
    expect(toHalf(3 * 2 ** -25)).toBe(0x0002);
    // Underflow preserves sign
    expect(toHalf(1e-12)).toBe(0x0000);
    expect(toHalf(-1e-12)).toBe(0x8000);
    // Overflow to ±Infinity
    expect(toHalf(65520)).toBe(0x7c00);
    expect(toHalf(-65520)).toBe(0xfc00);
    expect(toHalf(Number.POSITIVE_INFINITY)).toBe(0x7c00);
    expect(toHalf(Number.NEGATIVE_INFINITY)).toBe(0xfc00);
  });
});

describe("heldHalves, halvesSaid, and farthest measurement & schema contracts (T2372)", () => {
  it("classifies exact, inward, outward, and far GPU float16 outputs and only accepts <=1 ULP neighbors into bits", () => {
    // Values chosen slightly between two adjacent float16s around 1.0 (ULP = 2^-10)
    const vExact = 1.0; // nearest 0x3c00
    const vInward = 1.0 + 0.6 * 2 ** -10; // nearest 0x3c01, inward neighbor 0x3c00
    const vOutward = 1.0 + 0.4 * 2 ** -10; // nearest 0x3c00, outward neighbor 0x3c01
    const vFar = 1.0; // nearest 0x3c00, GPU gives 2.0 (0x4000 -> far)

    const x = new Float64Array([vExact, vInward, vOutward, vFar]);
    const got = new Uint16Array([0x3c00, 0x3c00, 0x3c01, 0x4000]);

    const res = heldHalves(x, got);
    expect(res.same).toBe(1);
    expect(res.inward).toBe(1);
    expect(res.outward).toBe(1);
    expect(res.far).toBe(1);
    expect(Array.from(res.nearest)).toEqual([0x3c00, 0x3c01, 0x3c00, 0x3c00]);
    // Accepted neighbors take GPU bits; far mismatch keeps reference nearest (0x3c00)
    expect(Array.from(res.bits)).toEqual([0x3c00, 0x3c00, 0x3c01, 0x3c00]);

    // Supports Float32Array, plain number[], and empty arrays cleanly
    const empty = heldHalves([], new Uint16Array(0));
    expect(empty.same + empty.inward + empty.outward + empty.far).toBe(0);
    expect(empty.bits.length).toBe(0);

    const f32Input = new Float32Array([-0.5, 2 ** -16]);
    const f32Got = Uint16Array.from(f32Input, toHalf);
    const f32Res = heldHalves(f32Input, f32Got);
    expect(f32Res.same).toBe(2);
    expect(f32Res.far).toBe(0);
  });

  it("formats halvesSaid cleanly for all-nearest and mixed-rounding JSON report strings", () => {
    expect(halvesSaid([])).toBe("K and V 0 to the nearest float16");
    expect(halvesSaid([{ same: 128, inward: 0, outward: 0, far: 0 }])).toBe("K and V 128 to the nearest float16");
    const summary = halvesSaid([
      { same: 100, inward: 10, outward: 2, far: 0 },
      { same: 50, inward: 5, outward: 3, far: 1 },
    ]);
    expect(summary).toBe("K and V 150 to the nearest float16, 15 toward zero, 5 away from it, 1 farther");
    // JSON-serializable summary string
    expect(JSON.parse(JSON.stringify({ rounding: summary }))).toEqual({ rounding: summary });
  });

  it("computes relative max error in farthest() and propagates NaN on corrupt or zero-reference inputs", () => {
    expect(farthest([1, -2, 4], [1, -2, 4])).toBe(0);
    expect(farthest(new Float32Array([1.0, -2.5, 4.0]), new Float64Array([1.0, -2.0, 4.0]))).toBeCloseTo(0.125, 12);
    expect(Number.isNaN(farthest([0, 0], [0, 0]))).toBe(true);
    expect(Number.isNaN(farthest([Number.NaN, 1], [1, 1]))).toBe(true);
  });
});
