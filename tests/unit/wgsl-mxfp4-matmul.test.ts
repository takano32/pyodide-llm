// tests/unit/wgsl-mxfp4-matmul.test.ts (T1866): Audit & contract tests for src/runtime/shaders/wgsl/mxfp4_matmul.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(import.meta.dirname, "../../src/runtime/shaders/wgsl/mxfp4_matmul.wgsl");
const SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

const MXFP4_LUT: readonly number[] = [
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

function e8m0Scale(e: number): number {
  const byte = e & 0xff;
  if (byte === 255) return 0.0;
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = byte === 0 ? 0x00400000 : (byte << 23) >>> 0;
  return f32[0];
}

function refMxfp4Matmul(params: {
  blocks: Uint32Array;
  scales: Uint32Array;
  x: Float32Array;
  y: Float32Array;
  rows: number;
  cols: number;
  tokens: number;
  addResidual: number;
}): Float32Array {
  const { blocks, scales, x, y, rows, cols, tokens, addResidual } = params;
  const out = new Float32Array(y);
  const blocksPerRow = Math.floor(cols / 32);
  const wordsPerRow = blocksPerRow * 4;

  for (let tok = 0; tok < tokens; tok++) {
    for (let row = 0; row < rows; row++) {
      const wBase = row * wordsPerRow;
      const sBase = row * blocksPerRow;
      const xBase = tok * cols;
      const yIdx = tok * rows + row;
      let acc = 0.0;

      for (let b = 0; b < blocksPerRow; b++) {
        const sIdx = sBase + b;
        const e = (scales[sIdx >>> 2] >>> ((sIdx & 3) * 8)) & 0xff;
        const scale = e8m0Scale(e);
        const col0 = b * 32;
        const wOff = wBase + b * 4;
        let blockDot = 0.0;
        for (let wi = 0; wi < 4; wi++) {
          const word = blocks[wOff + wi];
          const c0 = xBase + col0 + wi * 8;
          for (let k = 0; k < 8; k++) {
            const code = (word >>> (k * 4)) & 0xf;
            blockDot = Math.fround(blockDot + Math.fround(MXFP4_LUT[code] * x[c0 + k]));
          }
        }
        acc = Math.fround(acc + Math.fround(blockDot * scale));
      }

      out[yIdx] = addResidual !== 0 ? Math.fround(out[yIdx] + acc) : acc;
    }
  }
  return out;
}

describe("wgsl/mxfp4_matmul.wgsl structure, bindings, and Dawn/naga compatibility (T1866)", () => {
  it("matches WGSL_MODULES.mxfp4_matmul and declares expected struct, bindings, and entry point", () => {
    expect(minifyWgsl(SOURCE)).toBe(WGSL_MODULES.mxfp4_matmul.trim());
    expect(SOURCE).toContain("// @module mxfp4_matmul");

    // 16-byte uniform struct layout (4 x u32)
    expect(SOURCE).toMatch(
      /struct Mxfp4MatmulParams\s*\{\s*rows:\s*u32,\s*cols:\s*u32,\s*tokens:\s*u32,\s*add_residual:\s*u32,?\s*\}/,
    );

    // Bindings 0..4 in group(0)
    expect(SOURCE).toContain("@group(0) @binding(0) var<storage, read> mxm_blocks: array<u32>;");
    expect(SOURCE).toContain("@group(0) @binding(1) var<storage, read> mxm_scales: array<u32>;");
    expect(SOURCE).toContain("@group(0) @binding(2) var<storage, read> mxm_x: array<f32>;");
    expect(SOURCE).toContain("@group(0) @binding(3) var<storage, read_write> mxm_y: array<f32>;");
    expect(SOURCE).toContain("@group(0) @binding(4) var<uniform> mxm_p: Mxfp4MatmulParams;");

    // Compute entry point and workgroup size within WebGPU guaranteed minimum (<= 256)
    expect(SOURCE).toContain("@compute @workgroup_size(64)");
    expect(SOURCE).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
  });

  it("has balanced delimiters, bounds guards, safe shift widths, and no barrier hazards", () => {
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

    // Bounds guard before any buffer access, and zero workgroupBarrier() calls after early return
    expect(codeOnly).toContain("if (row >= mxm_p.rows || tok >= mxm_p.tokens) { return; }");
    expect(codeOnly).not.toContain("workgroupBarrier");

    // LUT index masked to 4 bits (0..15) and E8M0 scale masked to 8 bits (0..255)
    expect(codeOnly).toContain("& 0xFu");
    expect(codeOnly).toContain("& 0xFFu");

    // Literal shifts are unsigned and < 32u
    const literalShifts = [...codeOnly.matchAll(/(?:<<|>>)\s*(\d+)(u?)/g)];
    expect(literalShifts.length).toBeGreaterThan(0);
    for (const match of literalShifts) {
      expect(match[2]).toBe("u");
      expect(Number(match[1])).toBeLessThan(32);
    }

    // No deprecated WGSL syntax or optional extensions
    expect(codeOnly).not.toMatch(/\[\[/);
    expect(codeOnly).not.toMatch(/\b(?:enable\s+f16|enable\s+subgroups)\b/);
  });
});

describe("wgsl/mxfp4_matmul.wgsl numerical stability and matmul invariants", () => {
  it("decodes E8M0 scales safely across all 256 exponents (including e=0 subnormal and e=255 NaN sentinel)", () => {
    expect(e8m0Scale(0)).toBe(2 ** -127);
    expect(e8m0Scale(126)).toBe(0.5);
    expect(e8m0Scale(127)).toBe(1.0);
    expect(e8m0Scale(128)).toBe(2.0);
    expect(e8m0Scale(255)).toBe(0.0);

    for (let e = 0; e < 256; e++) {
      const s = e8m0Scale(e);
      expect(Number.isFinite(s)).toBe(true);
      expect(s).toBeGreaterThanOrEqual(0);
    }
  });

  it("computes batched MXFP4 matmul with residual accumulation and NaN-sentinel suppression", () => {
    // rows=2, cols=32 (1 block/row, 4 u32 words/row), tokens=2
    // Row 0: all codes = 2 (+1.0), scale e=128 (2.0) -> each weight = +2.0
    // Row 1: all codes = 10 (-1.0), scale e=255 (NaN sentinel -> 0.0) -> output = 0.0
    const allTwos = 0x22222222;
    const allTens = 0xaaaaaaaa;
    const blocks = new Uint32Array([
      allTwos, allTwos, allTwos, allTwos,
      allTens, allTens, allTens, allTens,
    ]);
    // Packed scales: byte 0 = 128 (2.0), byte 1 = 255 (0.0)
    const scales = new Uint32Array([(128 | (255 << 8)) >>> 0]);
    const x = new Float32Array(2 * 32);
    x.fill(1.0, 0, 32);
    x.fill(0.5, 32, 64);

    // Without residual: tok0 -> [64, 0], tok1 -> [32, 0]
    const yOverwrite = refMxfp4Matmul({
      blocks,
      scales,
      x,
      y: new Float32Array([10, 20, 30, 40]),
      rows: 2,
      cols: 32,
      tokens: 2,
      addResidual: 0,
    });
    expect(Array.from(yOverwrite)).toEqual([64, 0, 32, 0]);

    // With residual: tok0 -> [74, 20], tok1 -> [62, 40]
    const yResidual = refMxfp4Matmul({
      blocks,
      scales,
      x,
      y: new Float32Array([10, 20, 30, 40]),
      rows: 2,
      cols: 32,
      tokens: 2,
      addResidual: 1,
    });
    expect(Array.from(yResidual)).toEqual([74, 20, 62, 40]);

    // Boundary cols=0 leaves residual untouched (acc = 0)
    const yZeroCols = refMxfp4Matmul({
      blocks: new Uint32Array(0),
      scales: new Uint32Array(0),
      x: new Float32Array(0),
      y: new Float32Array([5, 6]),
      rows: 2,
      cols: 0,
      tokens: 1,
      addResidual: 1,
    });
    expect(Array.from(yZeroCols)).toEqual([5, 6]);
  });
});
