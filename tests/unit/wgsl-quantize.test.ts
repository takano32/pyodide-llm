import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { wgslConst, wgslFn } from "../../src/runtime/shaders/common.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const QUANTIZE_WGSL_PATH = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../src/runtime/shaders/wgsl/quantize.wgsl",
);

const f32Buf = new Float32Array(1);
const u32Buf = new Uint32Array(f32Buf.buffer);

function f32Bits(v: number): number {
  f32Buf[0] = v;
  return u32Buf[0];
}

function packedCpu(v: readonly [number, number, number, number]): number {
  const b0 = v[0] & 0xff;
  const b1 = v[1] & 0xff;
  const b2 = v[2] & 0xff;
  const b3 = v[3] & 0xff;
  return (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;
}

function scaleWordCpu(magnitude: number, scale: number): number {
  return magnitude >>> 0 >= 0x7f800000 ? (magnitude | 0x00400000) >>> 0 : f32Bits(scale);
}

function widenedSixCpu(low: number, top: number, bit: number): number {
  return (((low & 0x0f0f0f0f) << 2) | ((top << (6 - bit)) & 0xc0c0c0c0)) >>> 0;
}

describe("wgsl/quantize.wgsl Dawn/naga compatibility and contract audit", () => {
  const source = fs.readFileSync(QUANTIZE_WGSL_PATH, "utf8");
  const codeOnly = source.replace(/\/\/[^\n]*/g, "");

  it("matches WGSL_MODULES.quantize and declares valid WESL headers without optional extensions", () => {
    expect(minifyWgsl(source)).toBe(WGSL_MODULES.quantize.trim());
    expect(source).toContain("// @module quantize");
    expect(source).toContain("// @exports FLOAT_MAGNITUDE, packed, scale_word, widened_six");
    expect(codeOnly).not.toContain("enable f16");
    expect(codeOnly).not.toContain("enable subgroups");
    expect(codeOnly).not.toMatch(/\b(?:NaN|Infinity)\b/);
  });

  it("has balanced braces/parentheses and explicit u32 typed literals for Dawn/naga strictness", () => {
    let braces = 0;
    let parens = 0;
    for (const ch of codeOnly) {
      if (ch === "{") braces++;
      else if (ch === "}") braces--;
      else if (ch === "(") parens++;
      else if (ch === ")") parens--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);

    for (const literal of [
      "0x7fffffffu",
      "0xffu",
      "8u",
      "16u",
      "24u",
      "0x00400000u",
      "0x7f800000u",
      "0x0f0f0f0fu",
      "2u",
      "6u",
      "0xc0c0c0c0u",
    ]) {
      expect(codeOnly).toContain(literal);
    }

    expect(codeOnly).toContain("bitcast<vec4<u32>>(v)");
    expect(codeOnly).toContain("select(bitcast<u32>(scale), magnitude | 0x00400000u, magnitude >= 0x7f800000u)");
  });

  it("extracts FLOAT_MAGNITUDE and all 3 helper functions cleanly via wgslConst / wgslFn", () => {
    const constant = wgslConst(WGSL_MODULES.quantize, "FLOAT_MAGNITUDE");
    expect(constant).toContain("const FLOAT_MAGNITUDE: u32 = 0x7fffffffu;");

    const fns = wgslFn(WGSL_MODULES.quantize, "packed", "scale_word", "widened_six");
    expect(fns).toContain("fn packed(");
    expect(fns).toContain("fn scale_word(");
    expect(fns).toContain("fn widened_six(");
  });
});

describe("wgsl/quantize.wgsl bit-exact numerical invariants", () => {
  it("packs signed i8 lanes into u32 without sign-extension bleed", () => {
    const word = packedCpu([-128, -1, 0, 127]);
    expect(word).toBe(0x7f00ff80);

    // Unpack each lane back as signed i8.
    expect((word << 24) >> 24).toBe(-128);
    expect((word << 16) >> 24).toBe(-1);
    expect((word << 8) >> 24).toBe(0);
    expect(word >> 24).toBe(127);
  });

  it("preserves finite scales bit-for-bit and turns Inf/sNaN/qNaN magnitudes into quiet NaN", () => {
    const finiteScale = 0.03125;
    const finiteMag = f32Bits(-12.5) & 0x7fffffff;
    expect(scaleWordCpu(finiteMag, finiteScale)).toBe(f32Bits(finiteScale));

    // +0.0 and -0.0 have magnitude 0 -> finite scale preserved.
    expect(scaleWordCpu(f32Bits(-0.0) & 0x7fffffff, 0)).toBe(0);

    // +Inf and -Inf -> magnitude 0x7f800000 -> quiet NaN 0x7fc00000.
    const posInfMag = f32Bits(Number.POSITIVE_INFINITY) & 0x7fffffff;
    const negInfMag = f32Bits(Number.NEGATIVE_INFINITY) & 0x7fffffff;
    expect(scaleWordCpu(posInfMag, 1.0)).toBe(0x7fc00000);
    expect(scaleWordCpu(negInfMag, 1.0)).toBe(0x7fc00000);

    // Signaling NaN (0x7f800001) -> promoted to quiet NaN (0x7fc00001).
    expect(scaleWordCpu(0x7f800001, 1.0)).toBe(0x7fc00001);

    // Quiet NaN remains quiet NaN.
    const qnanMag = f32Bits(Number.NaN) & 0x7fffffff;
    const qnanWord = scaleWordCpu(qnanMag, 1.0);
    expect((qnanWord & 0x7fc00000) >>> 0).toBe(0x7fc00000);
  });

  it("widens 6-bit lanes cleanly across all valid bit offsets (0, 2, 4, 6)", () => {
    const low = 0xf4f3f2f1; // low nibbles: 1, 2, 3, 4 (upper nibbles must be masked off)
    for (const bit of [0, 2, 4, 6]) {
      // Place 2-bit codes (lane0=0, lane1=1, lane2=2, lane3=3) at bit offset `bit` of each byte.
      const top = ((0 << bit) | ((1 << bit) << 8) | ((2 << bit) << 16) | ((3 << bit) << 24)) >>> 0;
      const widened = widenedSixCpu(low, top, bit);

      // Each byte should have low nibble in bits [2..5] and 2-bit top code in bits [6..7], bits [0..1] = 0.
      expect(widened & 0xff).toBe((1 << 2) | (0 << 6));
      expect((widened >>> 8) & 0xff).toBe((2 << 2) | (1 << 6));
      expect((widened >>> 16) & 0xff).toBe((3 << 2) | (2 << 6));
      expect((widened >>> 24) & 0xff).toBe((4 << 2) | (3 << 6));
    }
  });
});
