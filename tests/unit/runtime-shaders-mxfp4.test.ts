// T1842: Unit tests for src/runtime/shaders/mxfp4.ts — WGSL naga/Dawn compatibility,
// entry points/bindings, uniform packing, E8M0 decoding, CPU reference parity, and error handling.

import { describe, expect, it } from "vitest";
import {
  MXFP4_BLOCK,
  MXFP4_LUT,
  MXFP4_MATMUL,
  MXFP4_MATVEC,
  MXFP4_PER_WORD,
  e8m0ToFloat32,
  matmulMxfp4LikeCpu,
  matvecMxfp4LikeCpu,
  mxfp4Params,
} from "../../src/runtime/shaders/mxfp4.ts";

describe("MXFP4 WGSL invariants and naga/Dawn compatibility (T1842)", () => {
  it("exports non-empty WGSL modules with valid compute entry points, bindings, and uniform structs", () => {
    expect(MXFP4_BLOCK).toBe(32);
    expect(MXFP4_PER_WORD).toBe(8);
    expect(MXFP4_LUT).toHaveLength(16);

    for (const [label, wgsl] of [
      ["MXFP4_MATVEC", MXFP4_MATVEC],
      ["MXFP4_MATMUL", MXFP4_MATMUL],
    ] as const) {
      expect(typeof wgsl, `${label} type`).toBe("string");
      expect(wgsl.length, `${label} non-empty`).toBeGreaterThan(200);
      expect(wgsl, `${label} entry point`).toContain("@compute @workgroup_size(64)");
      expect(wgsl, `${label} main signature`).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
      expect(wgsl, `${label} binding 0 blocks`).toContain("@group(0) @binding(0) var<storage, read>");
      expect(wgsl, `${label} binding 1 scales`).toContain("@group(0) @binding(1) var<storage, read>");
      expect(wgsl, `${label} binding 2 x`).toContain("@group(0) @binding(2) var<storage, read>");
      expect(wgsl, `${label} binding 3 y`).toContain("@group(0) @binding(3) var<storage, read_write>");
      expect(wgsl, `${label} binding 4 uniform`).toContain("@group(0) @binding(4) var<uniform>");
      expect(wgsl, `${label} rows field`).toContain("rows: u32");
      expect(wgsl, `${label} cols field`).toContain("cols: u32");
      expect(wgsl, `${label} tokens field`).toContain("tokens: u32");
      expect(wgsl, `${label} add_residual field`).toContain("add_residual: u32");
      expect(wgsl, `${label} no shader-f16 requirement`).not.toContain("enable f16");
      expect(wgsl, `${label} no subgroups requirement`).not.toContain("enable subgroups");
    }

    expect(MXFP4_MATVEC).toContain("if (row >= mx_p.rows) { return; }");
    expect(MXFP4_MATMUL).toContain("if (row >= mxm_p.rows || tok >= mxm_p.tokens) { return; }");
  });

  it("keeps WGSL LUT constants synchronized with TypeScript MXFP4_LUT", () => {
    const lutEntries = Array.from(MXFP4_LUT);
    expect(lutEntries).toEqual([
      0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]);
    for (const wgsl of [MXFP4_MATVEC, MXFP4_MATMUL]) {
      expect(wgsl).toContain("0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0");
      expect(wgsl).toContain("-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0");
    }
  });
});

describe("mxfp4Params uniform packing and boundary validation (T1842)", () => {
  it("packs 16-byte Uint32Array for valid decode and prefill shapes", () => {
    const pVec = mxfp4Params(64, 32);
    expect(pVec).toBeInstanceOf(Uint32Array);
    expect(pVec.byteLength).toBe(16);
    expect(Array.from(pVec)).toEqual([64, 32, 1, 0]);

    const pMat = mxfp4Params(129, 256, 7, true);
    expect(pMat.byteLength).toBe(16);
    expect(Array.from(pMat)).toEqual([129, 256, 7, 1]);
  });

  it("rejects invalid rows, cols, tokens, and non-multiple-of-32 cols", () => {
    expect(() => mxfp4Params(0, 32)).toThrow(/invalid rows/);
    expect(() => mxfp4Params(-4, 32)).toThrow(/invalid rows/);
    expect(() => mxfp4Params(1.5, 32)).toThrow(/invalid rows/);
    expect(() => mxfp4Params(Number.NaN, 32)).toThrow(/invalid rows/);
    expect(() => mxfp4Params(64, 0)).toThrow(/invalid cols/);
    expect(() => mxfp4Params(64, 16)).toThrow(/multiple of 32/);
    expect(() => mxfp4Params(64, 48)).toThrow(/multiple of 32/);
    expect(() => mxfp4Params(64, 32, 0)).toThrow(/invalid tokens/);
    expect(() => mxfp4Params(64, 32, Number.POSITIVE_INFINITY)).toThrow(/invalid tokens/);
    expect(() => mxfp4Params(0x1_0000_0000, 32)).toThrow(/invalid rows/);
  });
});

describe("e8m0ToFloat32 edge cases and error handling (T1842)", () => {
  it("decodes subnormal (0), normal powers of two (1..254), and sentinel (255 -> 0)", () => {
    expect(e8m0ToFloat32(0)).toBe(2 ** -127);
    expect(e8m0ToFloat32(1)).toBe(2 ** -126);
    expect(e8m0ToFloat32(126)).toBe(0.5);
    expect(e8m0ToFloat32(127)).toBe(1.0);
    expect(e8m0ToFloat32(128)).toBe(2.0);
    expect(e8m0ToFloat32(254)).toBe(2 ** 127);
    expect(e8m0ToFloat32(255)).toBe(0.0);
  });

  it("rejects out-of-range, fractional, NaN, and infinite exponents", () => {
    expect(() => e8m0ToFloat32(-1)).toThrow(/invalid E8M0 exponent/);
    expect(() => e8m0ToFloat32(256)).toThrow(/invalid E8M0 exponent/);
    expect(() => e8m0ToFloat32(127.5)).toThrow(/invalid E8M0 exponent/);
    expect(() => e8m0ToFloat32(Number.NaN)).toThrow(/invalid E8M0 exponent/);
    expect(() => e8m0ToFloat32(Number.POSITIVE_INFINITY)).toThrow(/invalid E8M0 exponent/);
  });
});

describe("matvecMxfp4LikeCpu and matmulMxfp4LikeCpu (T1842)", () => {
  it("computes exact decode and multi-token prefill products including residual accumulation", () => {
    const rows = 2;
    const cols = 32;
    const tokens = 3;
    // Row 0: code 0x4 (+2.0), scale 128 (2.0) -> dequantized weight = 4.0
    // Row 1: code 0x9 (-0.5), scale 127 (1.0) -> dequantized weight = -0.5
    const blocks = new Uint32Array([
      0x44444444, 0x44444444, 0x44444444, 0x44444444,
      0x99999999, 0x99999999, 0x99999999, 0x99999999,
    ]);
    const scales = new Uint32Array([128 | (127 << 8)]);
    const x = new Float32Array(tokens * cols);
    for (let t = 0; t < tokens; t++) {
      x.fill(t + 1, t * cols, (t + 1) * cols);
    }

    const vec0 = matvecMxfp4LikeCpu(blocks, scales, x.subarray(0, cols), rows, cols);
    expect(Array.from(vec0)).toEqual([32 * 4.0, 32 * -0.5]);

    const initOut = new Float32Array([1, 2, 3, 4, 5, 6]);
    const mat = matmulMxfp4LikeCpu(blocks, scales, x, rows, cols, tokens, initOut);
    expect(Array.from(mat)).toEqual([
      1 + 32 * 4.0 * 1,
      2 + 32 * -0.5 * 1,
      3 + 32 * 4.0 * 2,
      4 + 32 * -0.5 * 2,
      5 + 32 * 4.0 * 3,
      6 + 32 * -0.5 * 3,
    ]);
  });

  it("rejects undersized blocks, scales, x, and initOut buffers and bad shapes", () => {
    const blocks = new Uint32Array(4);
    const scales = new Uint32Array(1);
    const x = new Float32Array(32);

    expect(() => matvecMxfp4LikeCpu(new Uint32Array(3), scales, x, 1, 32)).toThrow(/blocks too short/);
    expect(() => matvecMxfp4LikeCpu(blocks, new Uint32Array(0), x, 1, 32)).toThrow(/scales too short/);
    expect(() => matvecMxfp4LikeCpu(blocks, scales, new Float32Array(16), 1, 32)).toThrow(/x too short/);
    expect(() => matvecMxfp4LikeCpu(blocks, scales, x, 1, 32, new Float32Array(0))).toThrow(/initOut too short/);
    expect(() => matvecMxfp4LikeCpu(blocks, scales, x, 1, 24)).toThrow(/multiple of 32/);

    expect(() => matmulMxfp4LikeCpu(blocks, scales, x, 1, 32, 2)).toThrow(/x too short/);
    expect(() => matmulMxfp4LikeCpu(blocks, scales, new Float32Array(64), 1, 32, 2, new Float32Array(1))).toThrow(
      /initOut too short/,
    );
    expect(() => matmulMxfp4LikeCpu(blocks, scales, x, 1, 32, 0)).toThrow(/invalid tokens/);
  });
});
