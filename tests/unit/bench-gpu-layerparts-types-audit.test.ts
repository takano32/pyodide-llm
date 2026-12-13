// tests/unit/bench-gpu-layerparts-types-audit.test.ts (T2375):
// Contract & audit tests for src/runtime/benchmark/gpu/layerparts-types.ts:
// strict TS compliance, matrix helpers, RoPE angle/table precision, mobile-compact fp16
// layerState generation, JSON serialization round-trip, and consumer module contracts.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { fromHalf } from "../../src/runtime/benchmark/gpu/halves.ts";
import {
  type Attending,
  type Form,
  type LayerKind,
  type LayerShape,
  layerAngles,
  layerState,
  MATRIX_KEYS,
  MATRIX_NAMES,
  mapMatrices,
  matrixEntries,
  ropeTable,
  type Tried,
} from "../../src/runtime/benchmark/gpu/layerparts-types.ts";

const SRC_PATH = "src/runtime/benchmark/gpu/layerparts-types.ts";
const RAW_SRC = readFileSync(SRC_PATH, "utf-8");
const LAYERPARTS_SRC = readFileSync("src/runtime/benchmark/gpu/layerparts.ts", "utf-8");
const GENERATE_SRC = readFileSync("src/runtime/benchmark/gpu/generate.ts", "utf-8");
const LAYERCHECK_SRC = readFileSync("src/runtime/benchmark/gpu/layercheck.ts", "utf-8");
const TERNARY_SRC = readFileSync("src/runtime/benchmark/gpu/ternary.ts", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/gpu/layerparts-types.ts (T2375 static & consumer contract audit)", () => {
  it("complies with src/runtime/ strict TypeScript guardrails (zero any, ts-ignore, as casts, RangeError/TypeError)", () => {
    const code = stripComments(RAW_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(RAW_SRC).not.toContain("@ts-ignore");
    expect(RAW_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    expect(code).not.toMatch(/\b(RangeError|TypeError)\b/);
  });

  it("maintains import/re-export contracts with layerparts.ts, generate.ts, layercheck.ts, and ternary.ts", () => {
    expect(LAYERPARTS_SRC).toContain('from "./layerparts-types.ts"');
    for (const sym of ["MATRIX_KEYS", "MATRIX_NAMES", "layerAngles", "ropeTable", "layerState", "mapMatrices", "matrixEntries"]) {
      expect(LAYERPARTS_SRC, `layerparts.ts should import ${sym}`).toContain(sym);
    }
    expect(GENERATE_SRC).toContain('from "./layerparts-types.ts"');
    expect(LAYERCHECK_SRC).toContain('from "./layerparts-types.ts"');
    expect(TERNARY_SRC).toContain('from "./layerparts-types.ts"');
  });

  it("exposes all four MatrixKey entries in canonical order and maps without mutating input", () => {
    expect(MATRIX_KEYS).toEqual(["qkv", "o", "gateUp", "down"]);
    expect(Object.keys(MATRIX_NAMES)).toEqual(["qkv", "o", "gateUp", "down"]);
    for (const key of MATRIX_KEYS) {
      expect(MATRIX_NAMES[key].length).toBeGreaterThan(0);
    }

    const shapes: LayerShape["matrices"] = {
      qkv: [3072, 2048],
      o: [2048, 2048],
      gateUp: [16384, 2048],
      down: [2048, 8192],
    };

    const entries = matrixEntries(shapes);
    expect(entries.map(([k]) => k)).toEqual(["qkv", "o", "gateUp", "down"]);
    expect(entries[0][1]).toEqual([3072, 2048]);
    expect(entries[3][1]).toEqual([2048, 8192]);

    const params = mapMatrices(shapes, (_key, [rows, cols]) => rows * cols);
    expect(params).toEqual({
      qkv: 3072 * 2048,
      o: 2048 * 2048,
      gateUp: 16384 * 2048,
      down: 2048 * 8192,
    });
  });
});

describe("src/runtime/benchmark/gpu/layerparts-types.ts (T2375 RoPE precision, fp16 state, JSON schema)", () => {
  it("computes accurate unit-circle RoPE layerAngles and consistent multi-position ropeTable", () => {
    const headSize = 64;
    const half = headSize / 2;

    // Position 0: cos(0) = 1, sin(0) = 0
    const pos0 = layerAngles(headSize, 0);
    expect(pos0).toBeInstanceOf(Float32Array);
    expect(pos0.length).toBe(headSize);
    for (let i = 0; i < half; i++) {
      expect(pos0[i]).toBe(1);
      expect(pos0[half + i]).toBe(0);
    }

    // Non-zero position (including long-context pos = 4095): cos^2 + sin^2 == 1, all finite
    for (const pos of [1, 127, 4095]) {
      const ang = layerAngles(headSize, pos);
      expect(ang.length).toBe(headSize);
      for (let i = 0; i < half; i++) {
        const c = ang[i];
        const s = ang[half + i];
        expect(Number.isFinite(c)).toBe(true);
        expect(Number.isFinite(s)).toBe(true);
        expect(c * c + s * s).toBeCloseTo(1, 5);
      }
    }

    // ropeTable(headSize, count) matches row-by-row layerAngles and handles count === 0
    expect(ropeTable(headSize, 0).length).toBe(0);
    const count = 8;
    const table = ropeTable(headSize, count);
    expect(table.length).toBe(count * headSize);
    for (let p = 0; p < count; p++) {
      const expected = layerAngles(headSize, p);
      const row = table.subarray(p * headSize, (p + 1) * headSize);
      expect(Array.from(row)).toEqual(Array.from(expected));
    }
  });

  it("allocates compact mobile-friendly fp16 KV cache in layerState with finite values across boundaries", () => {
    // Compact mobile-sized shape at pos = 0 and pos = 15
    for (const pos of [0, 15]) {
      const dim = 128;
      const kvDim = 32;
      const state = layerState({ dim, kvDim }, pos);

      expect(state.h).toBeInstanceOf(Float32Array);
      expect(state.h.length).toBe(dim);
      expect(state.norms).toBeInstanceOf(Float32Array);
      expect(state.norms.length).toBe(2 * dim);
      expect(state.keys).toBeInstanceOf(Uint16Array);
      expect(state.values).toBeInstanceOf(Uint16Array);
      expect(state.keys.length).toBe((pos + 1) * kvDim);
      expect(state.values.length).toBe((pos + 1) * kvDim);
      // fp16 KV cache uses 2 bytes/element (50% savings vs fp32)
      expect(state.keys.byteLength).toBe((pos + 1) * kvDim * 2);
      expect(state.values.byteLength).toBe((pos + 1) * kvDim * 2);

      for (const v of state.h) {
        expect(Number.isFinite(v)).toBe(true);
        expect(Math.abs(v)).toBeLessThanOrEqual(2.001);
      }
      for (const n of state.norms) {
        expect(Number.isFinite(n)).toBe(true);
        expect(n).toBeGreaterThanOrEqual(0.5);
        expect(n).toBeLessThanOrEqual(1.5);
      }
      for (const bits of state.keys) {
        const decoded = fromHalf(bits);
        expect(Number.isFinite(decoded)).toBe(true);
        expect(Math.abs(decoded)).toBeLessThanOrEqual(2.01);
      }
      for (const bits of state.values) {
        const decoded = fromHalf(bits);
        expect(Number.isFinite(decoded)).toBe(true);
        expect(Math.abs(decoded)).toBeLessThanOrEqual(2.01);
      }
    }
  });

  it("preserves JSON serialization compatibility for LayerShape, LayerKind, Form, Attending, and Tried records", () => {
    const shape: LayerShape = {
      dim: 2048,
      hidden: 8192,
      heads: 32,
      kvHeads: 8,
      headSize: 64,
      kvDim: 512,
      matrices: { qkv: [3072, 2048], o: [2048, 2048], gateUp: [16384, 2048], down: [2048, 8192] },
    };
    const kind: LayerKind = { name: "DP4A, fused (T175)", base: "DP4A", fused: true, dp4a: true };
    const form: Form = { ...kind, subgroups: false, attention: "vec", vecSubgroups: true };
    const attending: Attending = { attention: form.attention, vecSubgroups: form.vecSubgroups };
    const tried: Tried = { ...attending, name: "flash_attn_vec (subgroups)", tiles: false, engine: true };

    const payload = { shape, kind, form, attending, tried };
    const roundTripped: unknown = JSON.parse(JSON.stringify(payload));
    expect(roundTripped).toEqual(payload);
  });
});
