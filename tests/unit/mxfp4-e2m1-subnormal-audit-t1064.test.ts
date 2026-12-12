import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

/** OCP MXFP4 E2M1 specification: 1 sign bit, 2 exponent bits (bias=1), 1 mantissa bit. */
function ocpE2M1Decode(code: number): number {
  const sign = (code >> 3) & 1 ? -1 : 1;
  const exp = (code >> 1) & 3;
  const mant = code & 1;
  if (exp === 0) {
    // Subnormal / zero: (-1)^s * 2^(1-1) * (0 + mant/2) = ±0.0 or ±0.5
    return sign * (mant * 0.5);
  }
  return sign * 2 ** (exp - 1) * (1 + mant * 0.5);
}

/** E8M0 shared exponent decoding matching mxfp4.wgsl / mxfp4_matmul.wgsl. */
function wgslE8M0Scale(e: number): number {
  if (e === 255) return 0.0;
  const u32 = new Uint32Array(1);
  const f32 = new Float32Array(u32.buffer);
  u32[0] = e === 0 ? 0x00400000 : (e << 23) >>> 0;
  return f32[0]!;
}

function parseWgslLut(wgsl: string, constName: string): number[] {
  const re = new RegExp(`const\\s+${constName}\\s*=\\s*array<f32,\\s*16>\\(([^)]+)\\)`);
  const match = wgsl.match(re);
  if (!match) throw new Error(`Missing ${constName}`);
  return match[1]!
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number);
}

describe("T1064 mxfp4.wgsl & mxfp4_matmul.wgsl E2M1 LUT & subnormal CPU/GPU error audit", () => {
  it("matches OCP MXFP4 E2M1 specification bit-for-bit across all 16 codes (including ±0.5 subnormals)", () => {
    const expected = Array.from({ length: 16 }, (_, code) => ocpE2M1Decode(code));
    const decodeLut = parseWgslLut(WGSL_MODULES.mxfp4, "MXFP4_LUT");
    const matmulLut = parseWgslLut(WGSL_MODULES.mxfp4_matmul, "MXFP4_MATMUL_LUT");

    expect(decodeLut).toHaveLength(16);
    expect(matmulLut).toHaveLength(16);
    for (let code = 0; code < 16; code += 1) {
      expect(Object.is(decodeLut[code], expected[code])).toBe(true);
      expect(Object.is(matmulLut[code], expected[code])).toBe(true);
    }
    // Explicitly verify E2M1 subnormals: 0x1 = +0.5, 0x9 = -0.5
    expect(decodeLut[0x1]).toBe(0.5);
    expect(decodeLut[0x9]).toBe(-0.5);
  });

  it("audits all 256 E8M0 shared exponents including e=0 subnormal (2^-127) and e=255 NaN-zero sentinel", () => {
    for (const wgsl of [WGSL_MODULES.mxfp4, WGSL_MODULES.mxfp4_matmul]) {
      expect(wgsl).toContain("if (e == 255u) { return 0.0; }");
      expect(wgsl).toContain("if (e == 0u) { return bitcast<f32>(0x00400000u); }");
      expect(wgsl).toContain("return bitcast<f32>(e << 23u);");
    }

    expect(wgslE8M0Scale(255)).toBe(0.0);
    expect(wgslE8M0Scale(0)).toBeCloseTo(2 ** -127, 45);
    expect(wgslE8M0Scale(127)).toBe(1.0);

    for (let e = 1; e <= 254; e += 1) {
      const actual = wgslE8M0Scale(e);
      const exact = 2 ** (e - 127);
      expect(actual).toBe(exact);
    }
  });

  it("verifies CPU FP64 vs WGSL f32 block dot-product parity on normal, E2M1-subnormal, e=0, and e=255 blocks", () => {
    const lut = parseWgslLut(WGSL_MODULES.mxfp4, "MXFP4_LUT");
    const testBlocks: Array<{ name: string; e: number; codes: number[] }> = [
      { name: "normal-mixed", e: 127, codes: Array.from({ length: 32 }, (_, i) => i & 15) },
      { name: "e2m1-subnormals-only", e: 125, codes: Array.from({ length: 32 }, (_, i) => (i % 2 === 0 ? 0x1 : 0x9)) },
      { name: "e8m0-subnormal-e0", e: 0, codes: Array.from({ length: 32 }, () => 0x7) },
      { name: "e8m0-nan-sentinel-255", e: 255, codes: Array.from({ length: 32 }, () => 0x7) },
    ];
    const x = Float32Array.from({ length: 32 }, (_, i) => Math.fround(((i % 9) - 4) * 0.375));

    for (const blk of testBlocks) {
      let cpuAcc = 0;
      let gpuBlockDot = 0;
      const scale = wgslE8M0Scale(blk.e);
      for (let i = 0; i < 32; i += 1) {
        const w = lut[blk.codes[i]!]!;
        cpuAcc += w * scale * x[i]!;
        gpuBlockDot = Math.fround(gpuBlockDot + Math.fround(w * x[i]!));
      }
      const gpuAcc = Math.fround(gpuBlockDot * scale);
      if (blk.e === 255) {
        expect(Math.abs(gpuAcc)).toBe(0);
        expect(Math.abs(cpuAcc)).toBe(0);
      } else {
        const relErr = Math.abs(cpuAcc) > 0 ? Math.abs(gpuAcc - cpuAcc) / Math.abs(cpuAcc) : Math.abs(gpuAcc - cpuAcc);
        expect(relErr).toBeLessThan(1e-6);
      }
    }
  });
});
