import { describe, expect, it } from "vitest";
import {
  ROTATE_MOST,
  ROTATE_QUANTIZE,
  rotateGroups,
  rotateLikeCpu,
  UNROTATE,
  unrotateLikeCpu,
} from "../../src/runtime/shaders/rotate.ts";

describe("shaders/rotate WGSL naga/Dawn compatibility & invariants", () => {
  it("declares valid workgroup size, workgroup memory, and 16-byte aligned Shape uniform in ROTATE_QUANTIZE", () => {
    expect(ROTATE_MOST).toBe(1024);
    expect(ROTATE_QUANTIZE).toContain("struct Shape { n: u32, xStride: u32, block: u32, unused: u32 }");
    expect(ROTATE_QUANTIZE).toContain("@compute @workgroup_size(256)");
    expect(ROTATE_QUANTIZE).toContain(`var<workgroup> held: array<f32, ${ROTATE_MOST}>;`);
    expect(ROTATE_QUANTIZE).toContain("@group(0) @binding(0) var<storage, read> x: array<f32>;");
    expect(ROTATE_QUANTIZE).toContain("@group(0) @binding(1) var<storage, read_write> xq: array<u32>;");
    expect(ROTATE_QUANTIZE).toContain("@group(0) @binding(2) var<storage, read_write> xs: array<u32>;");
    expect(ROTATE_QUANTIZE).toContain("@group(0) @binding(3) var<storage, read> signs: array<f32>;");
    expect(ROTATE_QUANTIZE).toContain("@group(0) @binding(4) var<uniform> shape: Shape;");
    expect(ROTATE_QUANTIZE).toContain("fn packed(");
    expect(ROTATE_QUANTIZE).toContain("fn scale_word(");
  });

  it("keeps workgroupBarrier() strictly in uniform control flow (never inside lid-guarded quantize branch)", () => {
    const quantizeBranchIdx = ROTATE_QUANTIZE.indexOf("if (lid < shape.block / 32u)");
    expect(quantizeBranchIdx).toBeGreaterThan(0);
    const beforeBranch = ROTATE_QUANTIZE.slice(0, quantizeBranchIdx);
    const afterBranch = ROTATE_QUANTIZE.slice(quantizeBranchIdx);
    const barriersBefore = beforeBranch.match(/workgroupBarrier\(\)/g) ?? [];
    expect(barriersBefore.length).toBe(2);
    expect(afterBranch).not.toContain("workgroupBarrier()");
  });

  it("declares valid bindings, barriers, and sign-bit XOR in UNROTATE", () => {
    expect(UNROTATE).toContain("struct Shape { n: u32, xStride: u32, block: u32, unused: u32 }");
    expect(UNROTATE).toContain("@compute @workgroup_size(256)");
    expect(UNROTATE).toContain(`var<workgroup> held: array<f32, ${ROTATE_MOST}>;`);
    expect(UNROTATE).toContain("@group(0) @binding(0) var<storage, read_write> x: array<f32>;");
    expect(UNROTATE).toContain("@group(0) @binding(1) var<storage, read> signs: array<f32>;");
    expect(UNROTATE).toContain("@group(0) @binding(2) var<uniform> shape: Shape;");
    expect(UNROTATE).toContain("abs(signs[first + i])");
    expect(UNROTATE).toContain("0x80000000u");
    const barriers = UNROTATE.match(/workgroupBarrier\(\)/g) ?? [];
    expect(barriers.length).toBe(2);
  });
});

describe("rotateLikeCpu and unrotateLikeCpu", () => {
  it("round-trips normalized Walsh-Hadamard rotation across block sizes including 1, 2, 4, 32, and ROTATE_MOST", () => {
    for (const block of [1, 2, 4, 32, ROTATE_MOST]) {
      const n = block === ROTATE_MOST ? ROTATE_MOST : block * 2;
      const invSqrt = Math.fround(1 / Math.sqrt(block));
      const x = Float32Array.from({ length: n }, (_, i) => Math.fround(((i % 13) - 6) * 0.25));
      const signs = Float32Array.from({ length: n }, (_, i) => (i % 3 === 0 ? -invSqrt : invSqrt));

      const rotated = rotateLikeCpu(x, signs, block);
      const restored = unrotateLikeCpu(rotated, signs, block);

      expect(rotated.length).toBe(n);
      expect(restored.length).toBe(n);
      for (let i = 0; i < n; i++) {
        expect(restored[i]).toBeCloseTo(x[i], 4);
      }
    }
  });

  it("handles empty arrays cleanly without looping", () => {
    const empty = new Float32Array(0);
    expect(Array.from(rotateLikeCpu(empty, empty, 32))).toEqual([]);
    expect(Array.from(unrotateLikeCpu(empty, empty, 32))).toEqual([]);
  });

  it("preserves -0 sign flipping in unrotateLikeCpu", () => {
    const z = new Float32Array([1.5, -2.5]);
    const signs = new Float32Array([-0, 0]);
    const out = unrotateLikeCpu(z, signs, 2);
    expect(Object.is(out[0], -0)).toBe(true);
    expect(Object.is(out[1], 0)).toBe(true);
  });

  it("rejects invalid block sizes, mismatched lengths, and non-multiple input lengths", () => {
    const v4 = new Float32Array([1, 2, 3, 4]);
    const s4 = new Float32Array([0.5, -0.5, 0.5, -0.5]);

    for (const badBlock of [0, -2, 3, 6, 1.5, Number.NaN, Number.POSITIVE_INFINITY, ROTATE_MOST * 2]) {
      expect(() => rotateLikeCpu(v4, s4, badBlock)).toThrow(/power of 2/);
      expect(() => unrotateLikeCpu(v4, s4, badBlock)).toThrow(/power of 2/);
    }

    const s3 = new Float32Array([0.5, -0.5, 0.5]);
    expect(() => rotateLikeCpu(v4, s3, 4)).toThrow(/must match signs length/);
    expect(() => unrotateLikeCpu(v4, s3, 4)).toThrow(/must match signs length/);

    const v6 = new Float32Array(6);
    const s6 = new Float32Array(6);
    expect(() => rotateLikeCpu(v6, s6, 4)).toThrow(/must be a multiple of block/);
    expect(() => unrotateLikeCpu(v6, s6, 4)).toThrow(/must be a multiple of block/);
  });
});

describe("rotateGroups", () => {
  it("computes workgroup dispatch dimensions for valid inputs and zero boundaries", () => {
    expect(rotateGroups(1024, 32, 4)).toEqual([32, 4]);
    expect(rotateGroups(2048, ROTATE_MOST, 1)).toEqual([2, 1]);
    expect(rotateGroups(0, 32, 4)).toEqual([0, 4]);
    expect(rotateGroups(64, 64, 0)).toEqual([1, 0]);
  });

  it("rejects invalid n, block, count, and non-divisible widths", () => {
    expect(() => rotateGroups(-32, 32, 1)).toThrow(/non-negative safe integer/);
    expect(() => rotateGroups(32.5, 32, 1)).toThrow(/non-negative safe integer/);
    expect(() => rotateGroups(Number.NaN, 32, 1)).toThrow(/non-negative safe integer/);
    expect(() => rotateGroups(32, 32, -1)).toThrow(/non-negative safe integer/);
    expect(() => rotateGroups(32, 32, 1.2)).toThrow(/non-negative safe integer/);
    expect(() => rotateGroups(32, 0, 1)).toThrow(/power of 2/);
    expect(() => rotateGroups(32, 24, 1)).toThrow(/power of 2/);
    expect(() => rotateGroups(2048, ROTATE_MOST * 2, 1)).toThrow(/power of 2/);
    expect(() => rotateGroups(48, 32, 1)).toThrow(/must be a multiple of block/);
  });
});
