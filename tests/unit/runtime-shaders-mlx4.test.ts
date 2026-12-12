// tests/unit/runtime-shaders-mlx4.test.ts (T1840): Unit tests for src/runtime/shaders/mlx4.ts
import { describe, expect, it } from "vitest";
import {
  MAX_MLX4_GROUP,
  MLX4_GROUP,
  MLX4_PER_WORD,
  matvecMlx4,
  matvecMlx4LikeCpu,
} from "../../src/runtime/shaders/mlx4.ts";

function packNibbles(nibbles: readonly number[]): Uint32Array {
  const words = new Uint32Array(nibbles.length / MLX4_PER_WORD);
  for (let wi = 0; wi < words.length; wi++) {
    let word = 0;
    for (let k = 0; k < MLX4_PER_WORD; k++) {
      const q = (nibbles[wi * MLX4_PER_WORD + k] ?? 0) & 0xf;
      word = (word | (q << (k * 4))) >>> 0;
    }
    words[wi] = word;
  }
  return words;
}

describe("mlx4 constants", () => {
  it("exports expected default group, packing factor, and upper bound", () => {
    expect(MLX4_GROUP).toBe(64);
    expect(MLX4_PER_WORD).toBe(8);
    expect(MAX_MLX4_GROUP).toBe(65_536);
    expect(MLX4_GROUP % MLX4_PER_WORD).toBe(0);
    expect(MAX_MLX4_GROUP % MLX4_PER_WORD).toBe(0);
  });
});

describe("matvecMlx4 WGSL generation and naga/Dawn invariants", () => {
  it("emits valid WGSL with required bindings, entry point, and uniform-control-flow safety for default group=64", () => {
    const wgsl = matvecMlx4();
    expect(wgsl).toContain("struct Params { rows: u32, cols: u32, wordsPerRow: u32, groupsPerRow: u32 }");
    expect(wgsl).toContain("@group(0) @binding(0) var<uniform> p: Params;");
    expect(wgsl).toContain("@group(0) @binding(1) var<storage, read> w: array<u32>;");
    expect(wgsl).toContain("@group(0) @binding(2) var<storage, read> scales: array<f32>;");
    expect(wgsl).toContain("@group(0) @binding(3) var<storage, read> biases: array<f32>;");
    expect(wgsl).toContain("@group(0) @binding(4) var<storage, read> x: array<f32>;");
    expect(wgsl).toContain("@group(0) @binding(5) var<storage, read_write> y: array<f32>;");
    expect(wgsl).toContain("@compute @workgroup_size(64)");
    expect(wgsl).toContain("fn main(@builtin(global_invocation_id) gid: vec3<u32>)");
    expect(wgsl).toContain("if (row >= p.rows) { return; }");
    expect(wgsl).toContain("let colStart = g * 64u;");
    expect(wgsl).toContain("let wordStart = wBase + g * 8u;");
    expect(wgsl).toContain("for (var wi: u32 = 0u; wi < 8u; wi = wi + 1u)");
    expect(wgsl).toContain("let q = f32((word >> (k * 4u)) & 0xFu);");
    // No workgroupBarrier after early return (naga/Dawn uniform-control-flow safety)
    expect(wgsl).not.toContain("workgroupBarrier");
    expect(wgsl).not.toContain("storageBarrier");
  });

  it("supports custom valid group sizes from MLX4_PER_WORD up to MAX_MLX4_GROUP", () => {
    for (const group of [8, 16, 32, 128, MAX_MLX4_GROUP]) {
      const wgsl = matvecMlx4(group);
      const wordsPerGroup = group / MLX4_PER_WORD;
      expect(wgsl).toContain(`let colStart = g * ${group}u;`);
      expect(wgsl).toContain(`let wordStart = wBase + g * ${wordsPerGroup}u;`);
      expect(wgsl).toContain(`for (var wi: u32 = 0u; wi < ${wordsPerGroup}u; wi = wi + 1u)`);
    }
  });

  it("rejects invalid group sizes that would produce broken WGSL literals or bounds", () => {
    for (const badGroup of [0, -8, -1, 1, 4, 12, 63, 64.5, Number.NaN, Number.POSITIVE_INFINITY, MAX_MLX4_GROUP + 8]) {
      expect(() => matvecMlx4(badGroup)).toThrow(/mlx4: group/);
    }
  });
});

describe("matvecMlx4LikeCpu numerical parity and edge cases", () => {
  it("computes exact affine 4-bit matvec across all nibble values 0..15 with custom group=8", () => {
    // 2 rows x 16 cols (2 groups of 8 per row)
    // Row 0: group 0 nibbles [0..7], group 1 nibbles [8..15]
    // Row 1: group 0 nibbles [15..8], group 1 nibbles [7..0]
    const row0 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    const row1 = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
    const w = packNibbles([...row0, ...row1]);
    const scales = new Float32Array([0.5, -0.25, 1.5, 0.125]);
    const biases = new Float32Array([-1.0, 2.0, 0.5, -0.75]);
    const x = new Float32Array([1, -2, 3, -4, 5, -6, 7, -8, 0.5, 1.5, -0.5, -1.5, 2, -2, 0.25, -0.25]);

    const xSnapshot = new Float32Array(x);
    const wSnapshot = new Uint32Array(w);
    const y = matvecMlx4LikeCpu(w, scales, biases, x, 2, 16, 8);

    // Direct reference: y[r] = sum_c (q[r,c] * scale[r, g] + bias[r, g]) * x[c]
    const expected = new Float32Array(2);
    const rowsData = [row0, row1];
    for (let r = 0; r < 2; r++) {
      let acc = 0;
      const rNibbles = rowsData[r] ?? [];
      for (let c = 0; c < 16; c++) {
        const g = Math.floor(c / 8);
        const s = scales[r * 2 + g] ?? 0;
        const b = biases[r * 2 + g] ?? 0;
        const q = rNibbles[c] ?? 0;
        const xv = x[c] ?? 0;
        acc += (q * s + b) * xv;
      }
      expected[r] = acc;
    }

    expect(y.length).toBe(2);
    expect(y[0]).toBeCloseTo(expected[0] ?? 0, 5);
    expect(y[1]).toBeCloseTo(expected[1] ?? 0, 5);
    // Input buffers must not be mutated
    expect(x).toEqual(xSnapshot);
    expect(w).toEqual(wSnapshot);
  });

  it("works with default group=64 and handles oversized backing buffers without reading trailing elements", () => {
    const nibbles = new Array<number>(64).fill(0).map((_, i) => i & 0xf);
    const packed = packNibbles(nibbles);
    // Oversized buffers with non-finite sentinels past active region
    const w = new Uint32Array(packed.length + 4);
    w.set(packed, 0);
    w.fill(0xffffffff, packed.length);

    const scales = new Float32Array([0.25, Number.NaN]);
    const biases = new Float32Array([-0.5, Number.POSITIVE_INFINITY]);
    const x = new Float32Array(68);
    for (let i = 0; i < 64; i++) {
      x[i] = (i % 5) - 2;
    }
    x[64] = Number.NaN;
    x[65] = Number.NEGATIVE_INFINITY;

    const y = matvecMlx4LikeCpu(w, scales, biases, x, 1, 64);
    let expected = 0;
    for (let i = 0; i < 64; i++) {
      expected += ((nibbles[i] ?? 0) * 0.25 - 0.5) * (x[i] ?? 0);
    }
    expect(y.length).toBe(1);
    expect(y[0]).toBeCloseTo(expected, 5);
  });

  it("rejects invalid rows, cols, group, and cols not divisible by group", () => {
    const w = new Uint32Array(8);
    const scales = new Float32Array(1);
    const biases = new Float32Array(1);
    const x = new Float32Array(64);

    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, 0, 64)).toThrow(/rows/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, -2, 64)).toThrow(/rows/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, 1.5, 64)).toThrow(/rows/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, 1, 0)).toThrow(/cols/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, 1, 32, 64)).toThrow(/multiple of group/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, x, 1, 64, 12)).toThrow(/multiple of 8/);
  });

  it("rejects undersized weight, scale, bias, or input buffers", () => {
    const w = new Uint32Array(1);
    const scales = new Float32Array(1);
    const biases = new Float32Array(1);
    const x = new Float32Array(8);

    expect(() => matvecMlx4LikeCpu(new Uint32Array(0), scales, biases, x, 1, 8, 8)).toThrow(/w length/);
    expect(() => matvecMlx4LikeCpu(w, new Float32Array(0), biases, x, 1, 8, 8)).toThrow(/scales length/);
    expect(() => matvecMlx4LikeCpu(w, scales, new Float32Array(0), x, 1, 8, 8)).toThrow(/biases length/);
    expect(() => matvecMlx4LikeCpu(w, scales, biases, new Float32Array(7), 1, 8, 8)).toThrow(/x length/);
  });

  it("rejects non-finite values in active scales, biases, or x", () => {
    const w = new Uint32Array(1);
    const okScales = new Float32Array([1]);
    const okBiases = new Float32Array([0]);
    const okX = new Float32Array(8).fill(1);

    expect(() => matvecMlx4LikeCpu(w, new Float32Array([Number.NaN]), okBiases, okX, 1, 8, 8)).toThrow(
      /scales\[0\] is non-finite/,
    );
    expect(() => matvecMlx4LikeCpu(w, okScales, new Float32Array([Number.POSITIVE_INFINITY]), okX, 1, 8, 8)).toThrow(
      /biases\[0\] is non-finite/,
    );
    const badX = new Float32Array(8).fill(1);
    badX[5] = Number.NEGATIVE_INFINITY;
    expect(() => matvecMlx4LikeCpu(w, okScales, okBiases, badX, 1, 8, 8)).toThrow(/x\[5\] is non-finite/);
  });
});
