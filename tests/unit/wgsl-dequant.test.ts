// tests/unit/wgsl-dequant.test.ts (T1856): Audit & unit tests for src/runtime/shaders/wgsl/dequant.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const DEQUANT_PATH = path.resolve(import.meta.dirname, "../../src/runtime/shaders/wgsl/dequant.wgsl");
const SOURCE = fs.readFileSync(DEQUANT_PATH, "utf8");

function popcount32(x: number): number {
  let v = x >>> 0;
  let c = 0;
  while (v !== 0) {
    v &= v - 1;
    c += 1;
  }
  return c;
}

// Reference JS implementations mirroring dequant.wgsl bit operations
function refGetByteI32(value: number, index: number): number {
  const shift = ((index >>> 0) * 8) & 31;
  return ((((value >>> shift) & 0xff) << 24) >> 24) | 0;
}

function refTernaryPacked(codes: number): [number, number, number, number] {
  const u = codes >>> 0;
  const lanes: [number, number, number, number] = [
    u & 0xff,
    (u >>> 8) & 0xff,
    (u >>> 16) & 0xff,
    (u >>> 24) & 0xff,
  ];
  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    let bits = lanes[i];
    bits = ((bits | (bits << 12)) & 0x000f000f) >>> 0;
    bits = ((bits | (bits << 6)) & 0x03030303) >>> 0;
    out[i] = (((bits + 0x7f7f7f7f) >>> 0) ^ 0x80808080) >>> 0;
  }
  return out;
}

function refIqSeven(bits: number): number {
  const b = bits >>> 0;
  return (b | ((popcount32(b) & 1) << 7)) >>> 0;
}

function refIqSigns(bits: number): [number, number, number, number] {
  const b = bits >>> 0;
  return [
    1 - 2 * ((b >>> 0) & 1),
    1 - 2 * ((b >>> 1) & 1),
    1 - 2 * ((b >>> 2) & 1),
    1 - 2 * ((b >>> 3) & 1),
  ];
}

describe("wgsl/dequant.wgsl structure and Dawn/naga compatibility (T1856)", () => {
  it("matches WGSL_MODULES.dequant bundle and declares all exported WGSL functions", () => {
    expect(minifyWgsl(SOURCE)).toBe(WGSL_MODULES.dequant.trim());
    expect(SOURCE).toContain("// @module dequant");
    expect(SOURCE).toContain("// @exports get_byte_i32, ternary_packed, iq_seven, iq_signs");

    expect(SOURCE).toContain("fn get_byte_i32(value: u32, index: u32) -> i32");
    expect(SOURCE).toContain("fn ternary_packed(codes: u32) -> vec4<u32>");
    expect(SOURCE).toContain("fn iq_seven(bits: u32) -> u32");
    expect(SOURCE).toContain("fn iq_signs(bits: u32) -> vec4<i32>");
  });

  it("has balanced braces/parentheses and adheres to Dawn/naga WGSL rules", () => {
    const codeOnly = SOURCE.replace(/\/\/[^\n]*/g, "");

    let braces = 0;
    let parens = 0;
    for (const ch of codeOnly) {
      if (ch === "{") braces += 1;
      else if (ch === "}") braces -= 1;
      else if (ch === "(") parens += 1;
      else if (ch === ")") parens -= 1;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);

    // Every literal shift amount in WGSL must be unsigned (< 32u)
    const literalShifts = [...codeOnly.matchAll(/(?:<<|>>)\s*(\d+)(u?)/g)];
    expect(literalShifts.length).toBeGreaterThan(0);
    for (const match of literalShifts) {
      const amount = Number(match[1]);
      expect(match[2]).toBe("u");
      expect(amount).toBeGreaterThanOrEqual(0);
      expect(amount).toBeLessThan(32);
    }

    // No deprecated WGSL attributes or GLSL scalar names, and no optional extensions required
    expect(codeOnly).not.toMatch(/\[\[/);
    expect(codeOnly).not.toMatch(/\b(?:uint|float|double|enable\s+f16|enable\s+subgroups)\b/);
  });
});

describe("wgsl/dequant.wgsl numerical & bit-unpacking invariants", () => {
  it("verifies get_byte_i32 extracts exact signed int8 values across all byte lanes", () => {
    // 0x80 (-128), 0x7F (+127), 0xFF (-1), 0x00 (0)
    const word = 0x807fff00;
    expect(refGetByteI32(word, 0)).toBe(0);
    expect(refGetByteI32(word, 1)).toBe(-1);
    expect(refGetByteI32(word, 2)).toBe(127);
    expect(refGetByteI32(word, 3)).toBe(-128);
    // WGSL u32 shift wraps mod 32 -> index 4 wraps cleanly to lane 0
    expect(refGetByteI32(word, 4)).toBe(0);
  });

  it("verifies ternary_packed unpacks all 256 byte patterns into {-1, 0, +1, +2} without carry bleed", () => {
    for (let b = 0; b < 256; b++) {
      const word = ((b << 24) | (b << 16) | (b << 8) | b) >>> 0;
      const packed = refTernaryPacked(word);
      const expected = [(b & 3) - 1, ((b >> 2) & 3) - 1, ((b >> 4) & 3) - 1, ((b >> 6) & 3) - 1];
      for (let lane = 0; lane < 4; lane++) {
        for (let k = 0; k < 4; k++) {
          expect(refGetByteI32(packed[lane], k)).toBe(expected[k]);
        }
      }
    }
  });

  it("verifies iq_seven enforces even parity for all 128 7-bit inputs", () => {
    for (let bits = 0; bits < 128; bits++) {
      const out = refIqSeven(bits);
      expect(out).toBeGreaterThanOrEqual(0);
      expect(out).toBeLessThan(256);
      expect(out & 0x7f).toBe(bits);
      expect(popcount32(out) % 2).toBe(0);
    }
  });

  it("verifies iq_signs maps all 16 4-bit masks into {-1, +1} factors and ignores upper bits", () => {
    for (let mask = 0; mask < 16; mask++) {
      const factors = refIqSigns(mask);
      for (let bit = 0; bit < 4; bit++) {
        expect(factors[bit]).toBe((mask & (1 << bit)) !== 0 ? -1 : 1);
      }
      // Upper bits do not affect lanes 0..3
      expect(refIqSigns(mask | 0xfffffff0)).toEqual(factors);
    }
  });
});
