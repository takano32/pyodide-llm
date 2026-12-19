import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { wgslFn } from "../../src/runtime/shaders/common.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const DP4A_WGSL_PATH = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../src/runtime/shaders/wgsl/dp4a.wgsl",
);

function pack4I8(b0: number, b1: number, b2: number, b3: number): number {
  return ((b0 & 0xff) | ((b1 & 0xff) << 8) | ((b2 & 0xff) << 16) | ((b3 & 0xff) << 24)) >>> 0;
}

function dot4I8PackedCpu(a: number, b: number): number {
  let sum = 0;
  for (let lane = 0; lane < 4; lane++) {
    const ai = (a << (24 - lane * 8)) >> 24;
    const bi = (b << (24 - lane * 8)) >> 24;
    sum += ai * bi;
  }
  return sum;
}

function blkDotCpu(a: readonly [number, number, number, number], w: readonly [number, number, number, number]): number {
  return (
    dot4I8PackedCpu(a[0], w[0]) +
    dot4I8PackedCpu(a[1], w[1]) +
    dot4I8PackedCpu(a[2], w[2]) +
    dot4I8PackedCpu(a[3], w[3])
  );
}

function blkSumCpu(a: readonly [number, number, number, number]): number {
  return blkDotCpu(a, [0x01010101, 0x01010101, 0x01010101, 0x01010101]);
}

describe("wgsl/dp4a.wgsl Dawn/naga compatibility and contract audit", () => {
  const source = fs.readFileSync(DP4A_WGSL_PATH, "utf8");

  it("matches WGSL_MODULES.dp4a and declares valid module headers and feature directive", () => {
    expect(minifyWgsl(source)).toBe(WGSL_MODULES.dp4a.trim());
    expect(source).toContain("// @module dp4a");
    expect(source).toContain("// @exports SDP8AI, blk_sum, blk_dot, BLK");
    expect(source).toContain("requires packed_4x8_integer_dot_product;");
    // Pure integer/f32 primitives must not require optional f16 or subgroups extensions.
    expect(source).not.toContain("enable f16");
    expect(source).not.toContain("enable subgroups");
    expect(source).not.toMatch(/\b(?:NaN|Infinity)\b/);
  });

  it("has balanced braces/parentheses, explicit typed literals, and in-bounds vec4 indices", () => {
    let braces = 0;
    let parens = 0;
    for (const ch of source) {
      if (ch === "{") braces++;
      else if (ch === "}") braces--;
      else if (ch === "(") parens++;
      else if (ch === ")") parens--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);

    // Every vec4<u32> subscript must be a compile-time constant in [0, 3].
    const indices = [...source.matchAll(/\[(\d+)\]/g)].map((m) => Number.parseInt(m[1], 10));
    expect(indices.length).toBeGreaterThan(0);
    for (const idx of indices) {
      expect(idx).toBeGreaterThanOrEqual(0);
      expect(idx).toBeLessThanOrEqual(3);
    }

    // Explicit u32 literal suffix for dot4I8Packed(u32, u32) Dawn/naga strictness.
    expect(source).toContain("0x01010101u");
    // Explicit i32 -> f32 conversions.
    expect(source).toContain("f32(local_sum) * scale");
    expect(source).toContain("f32(blk_dot(a0, w0))");
    expect(source).toContain("f32(blk_dot(a1, w1))");
  });

  it("extracts all 4 exported DP4A functions cleanly via wgslFn", () => {
    const fns = wgslFn(WGSL_MODULES.dp4a, "SDP8AI", "blk_sum", "blk_dot", "BLK");
    expect(fns).toContain("fn SDP8AI(");
    expect(fns).toContain("fn blk_sum(");
    expect(fns).toContain("fn blk_dot(");
    expect(fns).toContain("fn BLK(");
  });
});

describe("wgsl/dp4a.wgsl numerical stability and overflow bounds", () => {
  it("never overflows i32 or loses f32 integer precision even at worst-case i8=-128 inputs", () => {
    const allMin = pack4I8(-128, -128, -128, -128);
    const vecMin: readonly [number, number, number, number] = [allMin, allMin, allMin, allMin];

    const dot16 = blkDotCpu(vecMin, vecMin);
    expect(dot16).toBe(16 * 128 * 128); // 262,144
    expect(Math.fround(dot16)).toBe(dot16);

    const sdp32Sum = blkDotCpu(vecMin, vecMin) + blkDotCpu(vecMin, vecMin);
    expect(sdp32Sum).toBe(32 * 128 * 128); // 524,288
    expect(sdp32Sum).toBeLessThan(1 << 24); // exact in f32
    expect(Math.fround(sdp32Sum)).toBe(sdp32Sum);

    expect(blkSumCpu(vecMin)).toBe(-2048);
    const allMax = pack4I8(127, 127, 127, 127);
    expect(blkSumCpu([allMax, allMax, allMax, allMax])).toBe(2032);
  });

  it("matches exact affine superblock dequantization identity for BLK", () => {
    const a0Bytes = Array.from({ length: 16 }, (_, i) => (i % 7) - 3);
    const w0Bytes = Array.from({ length: 16 }, (_, i) => (i * 3) % 15);
    const a1Bytes = Array.from({ length: 16 }, (_, i) => 5 - (i % 11));
    const w1Bytes = Array.from({ length: 16 }, (_, i) => (i * 5 + 1) % 15);

    const pack16 = (bytes: number[]): readonly [number, number, number, number] => [
      pack4I8(bytes[0], bytes[1], bytes[2], bytes[3]),
      pack4I8(bytes[4], bytes[5], bytes[6], bytes[7]),
      pack4I8(bytes[8], bytes[9], bytes[10], bytes[11]),
      pack4I8(bytes[12], bytes[13], bytes[14], bytes[15]),
    ];

    const a0 = pack16(a0Bytes);
    const w0 = pack16(w0Bytes);
    const a1 = pack16(a1Bytes);
    const w1 = pack16(w1Bytes);

    const sx = 0.25;
    const sy = 0.5;
    const sz = 0.125;
    const sw = 0.75;

    const sum0 = blkSumCpu(a0);
    const sum1 = blkSumCpu(a1);
    const blkVal = blkDotCpu(a0, w0) * sx + blkDotCpu(a1, w1) * sz - sy * sum0 - sw * sum1;

    let ref = 0;
    for (let i = 0; i < 16; i++) {
      ref += a0Bytes[i] * (sx * w0Bytes[i] - sy);
      ref += a1Bytes[i] * (sz * w1Bytes[i] - sw);
    }
    expect(blkVal).toBeCloseTo(ref, 6);
  });
});
