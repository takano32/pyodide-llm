import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { type ModelMatrix, MODELS, type ModelShape, matrixOf } from "../../src/runtime/benchmark/gpu/models.ts";
import type { GpuModel } from "../../src/runtime/contracts/benchmark.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const MODELS_PATH = resolve(ROOT, "src/runtime/benchmark/gpu/models.ts");
const CONTRACT_PATH = resolve(ROOT, "src/runtime/contracts/benchmark.ts");

function readSource(filePath: string): string {
  return readFileSync(filePath, "utf8");
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

const EXPECTED_MODELS: readonly GpuModel[] = ["llm-jp-3 150M", "Llama 3.2 1B", "Llama 3.2 3B"];

describe("src/runtime/benchmark/gpu/models.ts audit (T2378)", () => {
  it("keeps zero runtime imports and complies with src/runtime strict TypeScript rules", () => {
    const src = readSource(MODELS_PATH);
    const code = stripComments(src);

    // Must import types only so page tables can load it without pulling in worker/GPU code.
    const imports = code.match(/^\s*import\s+[^\n]+/gm) ?? [];
    expect(imports).toHaveLength(1);
    expect(imports[0]).toMatch(/^\s*import\s+type\s+/);

    // Strict src/runtime TypeScript hygiene.
    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(code).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/[a-zA-Z0-9_)\]]!\./);
    expect(code).not.toMatch(/\b(?:RangeError|TypeError)\b/);
  });

  it("matches GpuModel contract union 1:1 and round-trips cleanly as JSON", () => {
    const contractSrc = readSource(CONTRACT_PATH);
    const unionMatch = /export\s+type\s+GpuModel\s*=\s*([^;]+);/.exec(contractSrc);
    expect(unionMatch).not.toBeNull();
    const contractModels = Array.from((unionMatch?.[1] ?? "").matchAll(/"([^"]+)"/g), (m) => m[1]);

    expect(Object.keys(MODELS)).toEqual(contractModels);
    expect(Object.keys(MODELS)).toEqual([...EXPECTED_MODELS]);

    // Pure JSON-serializable schema with finite positive integer fields.
    const roundTripped: unknown = JSON.parse(JSON.stringify(MODELS));
    expect(roundTripped).toEqual(MODELS);
  });

  it("enforces architectural, quantization-group, and GQA alignment invariants for every model", () => {
    for (const name of EXPECTED_MODELS) {
      const shape: ModelShape & { vocab: number } = MODELS[name];
      const fields = [shape.dim, shape.hidden, shape.layers, shape.heads, shape.kvHeads, shape.vocab];
      for (const value of fields) {
        expect(Number.isSafeInteger(value)).toBe(true);
        expect(value).toBeGreaterThan(0);
      }

      // Attention head and GQA divisibility invariants.
      expect(shape.dim % shape.heads).toBe(0);
      expect(shape.heads % shape.kvHeads).toBe(0);
      const headDim = shape.dim / shape.heads;
      expect(headDim % 4).toBe(0);

      // Quantization / WGSL workgroup alignment (64-element groups).
      expect(shape.dim % 64).toBe(0);
      expect(shape.hidden % 64).toBe(0);
      expect(shape.vocab % 64).toBe(0);
    }

    // Verify monotonic scaling of model dimensions from 150M -> 1B -> 3B.
    expect(MODELS["llm-jp-3 150M"].dim).toBeLessThan(MODELS["Llama 3.2 1B"].dim);
    expect(MODELS["Llama 3.2 1B"].dim).toBeLessThan(MODELS["Llama 3.2 3B"].dim);
    expect(MODELS["llm-jp-3 150M"].layers).toBeLessThan(MODELS["Llama 3.2 1B"].layers);
    expect(MODELS["Llama 3.2 1B"].layers).toBeLessThan(MODELS["Llama 3.2 3B"].layers);
  });

  it("computes matrixOf dimensions accurately and fits mobile WebGPU buffer budgets", () => {
    const MOBILE_MAX_STORAGE_BINDING = 128 * 1024 * 1024; // WebGPU baseline 128 MiB
    const MOBILE_MAX_BUFFER = 256 * 1024 * 1024; // WebGPU baseline 256 MiB

    const matrices: readonly ModelMatrix[] = ["w1", "classifier"];
    for (const model of EXPECTED_MODELS) {
      const shape = MODELS[model];
      for (const matrix of matrices) {
        const [rows, n] = matrixOf(model, matrix);
        expect(n).toBe(shape.dim);
        expect(rows).toBe(matrix === "w1" ? shape.hidden : shape.vocab);
        expect(rows % 64).toBe(0);
        expect(n % 64).toBe(0);
      }
    }

    // INT8 (1 byte/weight) single-matrix footprints fit mobile WebGPU baseline ceilings:
    // - w1 for all models fits well under 128 MiB maxStorageBufferBindingSize
    for (const model of EXPECTED_MODELS) {
      const [rows, n] = matrixOf(model, "w1");
      expect(rows * n).toBeLessThan(MOBILE_MAX_STORAGE_BINDING);
    }
    // - 150M classifier fits under 128 MiB binding limit; 1B classifier fits under 256 MiB buffer limit
    const [cls150Rows, cls150N] = matrixOf("llm-jp-3 150M", "classifier");
    expect(cls150Rows * cls150N).toBeLessThan(MOBILE_MAX_STORAGE_BINDING);
    const [cls1BRows, cls1BN] = matrixOf("Llama 3.2 1B", "classifier");
    expect(cls1BRows * cls1BN).toBeLessThan(MOBILE_MAX_BUFFER);
  });
});
