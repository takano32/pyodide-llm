import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { SAMPLE, softmaxTerms } from "../../src/runtime/shaders/sample.ts";

const ROOT = process.cwd();
const BUILT_SIMD_WASM = join(ROOT, "src/runtime/built/simdkernel_plain.wasm");

/**
 * Reference max-subtracted softmax matching sampler.py / sample.ts / kernel/sample.ts:
 * switches to greedy argmax at temperature === 0, otherwise subtracts max before dividing
 * by temperature so every exponent is <= 0 (avoiding exp() overflow to +Infinity / NaN).
 */
function referenceSample(logits: readonly number[], temperature: number, randomValue: number): {
  token: number;
  probs: number[];
  sum: number;
} {
  let best = -Infinity;
  let argmax = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    if (Number.isNaN(v)) {
      throw new Error("non-finite logit: NaN");
    }
    if (v > best) {
      best = v;
      argmax = i;
    }
  }
  if (!Number.isFinite(best)) {
    throw new Error("non-finite largest logit");
  }
  if (temperature === 0) {
    return { token: argmax, probs: logits.map((_, i) => (i === argmax ? 1 : 0)), sum: 1 };
  }

  const invTemp = 1 / temperature;
  const probs = logits.map((v) => Math.exp((v - best) * invTemp));
  const sum = probs.reduce((acc, p) => acc + p, 0);
  const goal = randomValue * sum;
  let running = 0;
  for (let i = 0; i < probs.length; i++) {
    running += probs[i];
    if (running > goal) {
      return { token: i, probs, sum };
    }
  }
  return { token: probs.length - 1, probs, sum };
}

describe("T1993: ultra-low temperature sampling overflow & greedy fallback contracts", () => {
  it("verifies WebGPU shader sampling contracts (greedy temperature==0, max-subtraction, non-finite guard)", () => {
    expect(SAMPLE).toContain("if (settings.temperature == 0.0)");
    expect(SAMPLE).toContain("finish(argmax);");
    expect(SAMPLE).toContain("let inverse = 1.0 / settings.temperature;");
    expect(SAMPLE).toContain("best - settings.temperature * NUCLEUS_FLOOR");
    expect(SAMPLE).toContain("exp((v - best) * inverse)");
    expect(SAMPLE).toContain("exp((logits[order[k]] - best) * inverse)");
    expect(SAMPLE).toContain("is_nan_magnitude(magnitude)");
    expect(SAMPLE).toContain("bitcast<u32>(best) == INFINITY_BITS");

    const termsSnippet = softmaxTerms("begin", "end");
    expect(termsSnippet).toContain("exp((v - best) * inverse)");

    const stagesSrc = readFileSync(join(ROOT, "src/runtime/shaders/stages.ts"), "utf8");
    expect(stagesSrc).toContain("if (settings.temperature == 0.0)");
    expect(stagesSrc).toContain("let inverse = 1.0 / settings.temperature;");
  });

  it("verifies Python and AssemblyScript kernel sampling contracts (greedy fallback & max-subtraction)", () => {
    const pySampler = readFileSync(join(ROOT, "src/python/engine/sampler.py"), "utf8");
    expect(pySampler).toContain("if temperature == 0.0:");
    expect(pySampler).toContain("return greedy(logits)");
    expect(pySampler).toContain("if not math.isfinite(best):");
    expect(pySampler).toContain("np.exp((logits[candidates] - best) / temperature)");
    expect(pySampler).toContain("np.exp((logits - best) / temperature)");

    const pyCpuSampler = readFileSync(join(ROOT, "src/python/engine/sampler_cpu.py"), "utf8");
    expect(pyCpuSampler).toContain("if temperature == 0.0:");
    expect(pyCpuSampler).toContain("return argmax_like_cpu(finite_like_cpu(logits))");
    expect(pyCpuSampler).toContain("np.float32(np.float32(v - best) * inverse)");

    const kernelSample = readFileSync(join(ROOT, "kernels/kernel/sample.ts"), "utf8");
    expect(kernelSample).toContain("if (!isFinite<f32>(best)) return -1;");
    expect(kernelSample).toContain("f32x4.sub(a, shift)");
    expect(kernelSample).toContain("best - temperature * <f32>16.118095");
    expect(kernelSample).toContain("vexp(f32x4.mul(v128.load(address), inverse))");
  });

  it("avoids exp overflow and NaN/Infinity for temperature = 0, 1e-6, 1e-12 with large logits", () => {
    const cases: Array<{ logits: number[]; expectedArgmax: number }> = [
      { logits: [-1000, 500, 500.001], expectedArgmax: 2 },
      { logits: [-1e4, 1e4, 1e4 + 1, 0], expectedArgmax: 2 },
      { logits: [500, 500, -1000], expectedArgmax: 0 },
    ];

    for (const { logits, expectedArgmax } of cases) {
      for (const temp of [0, 1e-6, 1e-12]) {
        for (const r of [0, 0.25, 0.5, 0.999999]) {
          const result = referenceSample(logits, temp, r);
          expect(Number.isFinite(result.sum)).toBe(true);
          expect(result.sum).toBeGreaterThanOrEqual(1);
          for (const p of result.probs) {
            expect(Number.isFinite(p)).toBe(true);
            expect(p).toBeGreaterThanOrEqual(0);
            expect(p).toBeLessThanOrEqual(1);
          }
          if (logits[0] !== logits[1]) {
            expect(result.token).toBe(expectedArgmax);
          } else {
            expect([0, 1]).toContain(result.token);
          }
        }
      }
    }
  });

  it("executes compiled simdkernel_plain.wasm argmax & sample cleanly at temperature = 1e-6 and 1e-12", async () => {
    const bytes = readFileSync(BUILT_SIMD_WASM);
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });

    const argmaxFn = instance.exports.argmax;
    const sampleFn = instance.exports.sample;
    expect(typeof argmaxFn).toBe("function");
    expect(typeof sampleFn).toBe("function");
    if (typeof argmaxFn !== "function" || typeof sampleFn !== "function") return;

    const f32 = new Float32Array(memory.buffer);
    const logitsOff = 0;
    const probsOff = 1024;
    const indexOff = 2048;

    const logitCases: Array<{ values: number[]; expectedArgmax: number }> = [
      { values: [-1000, 500, 500.001], expectedArgmax: 2 },
      { values: [-1000, 500, 500.001, -999, 100, 200, 300, 400], expectedArgmax: 2 },
      { values: [1e4, 1e4 + 1, -1e4, 0], expectedArgmax: 1 },
    ];

    for (const { values, expectedArgmax } of logitCases) {
      for (let i = 0; i < values.length; i++) {
        f32[i] = values[i];
      }
      // Greedy path (temperature = 0)
      expect(argmaxFn(logitsOff, values.length)).toBe(expectedArgmax);

      for (const temp of [1e-6, 1e-12]) {
        // Nucleus sampling (topp = 0.9): floor eliminates non-best tokens, always picks argmax for any r in [0, 1)
        for (const r of [0.0, 0.5, 0.999999]) {
          const tok = sampleFn(logitsOff, values.length, temp, 0.9, r, probsOff, indexOff, 0, 0);
          expect(tok).toBe(expectedArgmax);
          const p0 = f32[probsOff >> 2];
          expect(Number.isFinite(p0)).toBe(true);
          expect(p0).toBeGreaterThan(0);
        }

        // Full-vocab sampling (topp = 1.0): all probabilities stay finite (vexp clamps < -87 to exp(-87) > 0)
        for (const r of [1e-6, 0.5, 0.999999]) {
          const tok = sampleFn(logitsOff, values.length, temp, 1.0, r, probsOff, indexOff, 0, 0);
          expect(tok).toBe(expectedArgmax);
          for (let i = 0; i < values.length; i++) {
            const p = f32[(probsOff >> 2) + i];
            expect(Number.isFinite(p)).toBe(true);
            expect(p).toBeGreaterThanOrEqual(0);
            expect(p).toBeLessThanOrEqual(1.0001);
          }
        }
      }
    }

    // Non-finite logits must be rejected with -1 rather than producing NaN/garbage tokens
    for (const bad of [
      [Number.NaN, 1.0, 2.0, 3.0],
      [1.0, Number.POSITIVE_INFINITY, 2.0, 3.0],
      [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY],
    ]) {
      for (let i = 0; i < bad.length; i++) {
        f32[i] = bad[i];
      }
      expect(sampleFn(logitsOff, bad.length, 1e-6, 0.9, 0.5, probsOff, indexOff, 0, 0)).toBe(-1);
    }
  });
});
