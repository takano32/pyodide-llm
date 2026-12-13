import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { SAMPLE } from "../../src/runtime/shaders/sample.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const BUILT_DIR = resolve(REPO_ROOT, "src/runtime/built");

type WasmFn = (...args: number[]) => unknown;

function getWasmFn(exports: WebAssembly.Exports, name: string): WasmFn {
  const value = exports[name];
  if (typeof value !== "function") {
    throw new Error(`Missing wasm export function: ${name}`);
  }
  return (...args: number[]) => Reflect.apply(value, undefined, args);
}

function getWasmNumber(fn: WasmFn, ...args: number[]): number {
  const result = fn(...args);
  if (typeof result !== "number") {
    throw new Error(`Expected number return from wasm export, got ${typeof result}`);
  }
  return result;
}

function instantiatePlainKernel(memory: WebAssembly.Memory): WebAssembly.Instance {
  const bytes = readFileSync(resolve(BUILT_DIR, "simdkernel_plain.wasm"));
  const mod = new WebAssembly.Module(bytes);
  return new WebAssembly.Instance(mod, { env: { memory } });
}

describe("Sampling safe fallback when all token logits are -Infinity (T1994)", () => {
  describe("WASM SIMD kernel runtime behavior (simdkernel_plain.wasm)", () => {
    it("returns sentinel -1 from sample() when all logits are -Infinity across vocab sizes and sampler modes", () => {
      const memory = new WebAssembly.Memory({ initial: 4 });
      const instance = instantiatePlainKernel(memory);
      const sample = getWasmFn(instance.exports, "sample");
      const argmax = getWasmFn(instance.exports, "argmax");

      const logitsOff = 0;
      const probsOff = 4096;
      const indexOff = 8192;

      for (const vocab of [1, 7, 16, 128]) {
        const logits = new Float32Array(memory.buffer, logitsOff, vocab);
        logits.fill(Number.NEGATIVE_INFINITY);

        // Temperature / top-p / top-k / min-p combinations must all return -1 immediately without NaN or hang
        expect(getWasmNumber(sample, logitsOff, vocab, 1.0, 1.0, 0.5, probsOff, indexOff, 0, 0.0)).toBe(-1);
        expect(getWasmNumber(sample, logitsOff, vocab, 0.8, 0.9, 0.25, probsOff, indexOff, 40, 0.05)).toBe(-1);
        expect(getWasmNumber(sample, logitsOff, vocab, 0.1, 0.5, 0.99, probsOff, indexOff, 1, 0.0)).toBe(-1);

        // argmax terminates deterministically at index 0 on all -Infinity
        expect(getWasmNumber(argmax, logitsOff, vocab)).toBe(0);
      }
    });

    it("returns sentinel -1 from sample() when logits contain NaN or +Infinity alongside -Infinity", () => {
      const memory = new WebAssembly.Memory({ initial: 4 });
      const instance = instantiatePlainKernel(memory);
      const sample = getWasmFn(instance.exports, "sample");

      const vocab = 64;
      const logitsOff = 0;
      const probsOff = 4096;
      const indexOff = 8192;
      const logits = new Float32Array(memory.buffer, logitsOff, vocab);

      logits.fill(Number.NEGATIVE_INFINITY);
      logits[19] = Number.NaN;
      expect(getWasmNumber(sample, logitsOff, vocab, 1.0, 0.9, 0.5, probsOff, indexOff, 0, 0.0)).toBe(-1);

      logits.fill(Number.NEGATIVE_INFINITY);
      logits[42] = Number.POSITIVE_INFINITY;
      expect(getWasmNumber(sample, logitsOff, vocab, 1.0, 0.9, 0.5, probsOff, indexOff, 0, 0.0)).toBe(-1);
    });

    it("deterministically selects the single surviving finite token (e.g. EOS fallback) when all other logits are -Infinity", () => {
      const memory = new WebAssembly.Memory({ initial: 4 });
      const instance = instantiatePlainKernel(memory);
      const sample = getWasmFn(instance.exports, "sample");
      const argmax = getWasmFn(instance.exports, "argmax");

      const vocab = 128;
      const eosId = 73;
      const logitsOff = 0;
      const probsOff = 4096;
      const indexOff = 8192;

      const logits = new Float32Array(memory.buffer, logitsOff, vocab);
      logits.fill(Number.NEGATIVE_INFINITY);
      logits[eosId] = -12.5;

      expect(getWasmNumber(argmax, logitsOff, vocab)).toBe(eosId);
      for (const r of [0.0, 0.1, 0.5, 0.9999]) {
        expect(getWasmNumber(sample, logitsOff, vocab, 0.7, 0.9, r, probsOff, indexOff, 50, 0.05)).toBe(eosId);
        expect(getWasmNumber(sample, logitsOff, vocab, 1.0, 1.0, r, probsOff, indexOff, 0, 0.0)).toBe(eosId);
      }
    });

    it("never draws a -Infinity masked token when a small grammar-allowed subset remains finite", () => {
      const memory = new WebAssembly.Memory({ initial: 4 });
      const instance = instantiatePlainKernel(memory);
      const sample = getWasmFn(instance.exports, "sample");

      const vocab = 128;
      const allowed = new Set([5, 61, 127]);
      const logitsOff = 0;
      const probsOff = 4096;
      const indexOff = 8192;

      const logits = new Float32Array(memory.buffer, logitsOff, vocab);
      logits.fill(Number.NEGATIVE_INFINITY);
      logits[5] = 1.25;
      logits[61] = 0.5;
      logits[127] = -0.25;

      for (let step = 0; step < 20; step++) {
        const r = step / 20;
        const tok = getWasmNumber(sample, logitsOff, vocab, 0.9, 0.95, r, probsOff, indexOff, 10, 0.01);
        expect(allowed.has(tok)).toBe(true);
      }
    });
  });

  describe("WebGPU WGSL & Python engine all--Infinity safety invariants", () => {
    it("guards all--Infinity logits in WGSL SAMPLE shader by flagging state.not_finite and stopping before softmax/pivot", () => {
      expect(SAMPLE).toContain("var value = -3.4e38;");
      expect(SAMPLE).toContain("var at = NONE;");
      expect(SAMPLE).toContain(
        "if (any_of(is_nan_magnitude(magnitude) || bitcast<u32>(best) == INFINITY_BITS || argmax == NONE, t))",
      );
      expect(SAMPLE).toContain("state.not_finite = 1u;");
      expect(SAMPLE).toContain("state.stopped = 1u;");
    });

    it("guards all--Infinity logits in chunked WGSL stages and propagates notFinite in tokenrun.ts", () => {
      const stagesSrc = readFileSync(resolve(REPO_ROOT, "src/runtime/shaders/stages.ts"), "utf8");
      const tokenrunSrc = readFileSync(resolve(REPO_ROOT, "src/runtime/gpu/tokenrun.ts"), "utf8");

      expect(stagesSrc).toContain("state.not_finite = 1u;");
      expect(stagesSrc).toContain("state.stopped = 1u;");
      expect(tokenrunSrc).toContain("notFinite: after[STATE_NOT_FINITE]");
    });

    it("rejects all-disallowed grammar masks and all--Infinity logits explicitly in Python engine samplers", () => {
      const processorsSrc = readFileSync(resolve(REPO_ROOT, "src/python/engine/sampler_processors.py"), "utf8");
      const samplerCpuSrc = readFileSync(resolve(REPO_ROOT, "src/python/engine/sampler_cpu.py"), "utf8");
      const samplerSrc = readFileSync(resolve(REPO_ROOT, "src/python/engine/sampler.py"), "utf8");

      // apply_logit_mask refuses boolean masks with no True entries and additive masks with no finite entries
      expect(processorsSrc).toContain('raise ValueError("logit mask disallowed all tokens")');
      expect(processorsSrc).toContain("allowed = np.isfinite(arr)");
      expect(processorsSrc).toContain("if not math.isfinite(best):\n        raise ValueError(NOT_FINITE)");

      // finite_like_cpu and main sampler reject all -inf / NaN / +inf via NOT_FINITE
      expect(samplerCpuSrc).toContain("if not math.isfinite(best):");
      expect(samplerSrc).toContain("NOT_FINITE =");
      expect(samplerSrc).toContain("raise ValueError(NOT_FINITE)");
    });
  });
});
