// tests/unit/browser-compat-webgpu-pipeline-async.test.ts (T2781):
// Cross-browser compatibility tests for WebGPU createComputePipelineAsync parallel compile & error capture.

import { describe, expect, it } from "vitest";
import { compilePipelinesParallel, withGpuErrorScope } from "../../src/runtime/gpu/pipeline-cache.ts";

const WGSL_SIMPLE = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64) fn main() {}
`;

function makeMockDevice(opts: {
  failLabels?: Set<string>;
  validationErrorLabel?: string;
  withErrorScopes?: boolean;
}) {
  let inFlight = 0;
  let maxInFlight = 0;
  const scopeStack: string[] = [];
  let pendingValidation: string | null = null;

  const device = {
    createBindGroupLayout: () => ({}) as GPUBindGroupLayout,
    createPipelineLayout: () => ({}) as GPUPipelineLayout,
    createShaderModule: ({ label }: { label?: string; code: string }) => ({ label }) as unknown as GPUShaderModule,
    createComputePipelineAsync: async ({ label }: { label?: string }) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await new Promise((r) => setTimeout(r, 5));
      inFlight -= 1;
      if (label && opts.failLabels?.has(label)) {
        throw new Error(`WGSL compile error in ${label}`);
      }
      if (label && label === opts.validationErrorLabel) {
        pendingValidation = `invalid binding in ${label}`;
      }
      return { label } as unknown as GPUComputePipeline;
    },
    ...(opts.withErrorScopes !== false
      ? {
          pushErrorScope: (filter: string) => {
            scopeStack.push(filter);
          },
          popErrorScope: async () => {
            const filter = scopeStack.pop();
            if (filter === "validation" && pendingValidation) {
              const msg = pendingValidation;
              pendingValidation = null;
              return { message: msg } as GPUError;
            }
            return null;
          },
        }
      : {}),
  } as unknown as GPUDevice;

  return { device, getMaxInFlight: () => maxInFlight };
}

describe("Cross-browser WebGPU createComputePipelineAsync & error capture (T2781)", () => {
  it("bounds concurrency and preserves index alignment across parallel shader compilations", async () => {
    const { device, getMaxInFlight } = makeMockDevice({});
    const tasks = Array.from({ length: 6 }, (_, i) => ({ label: `shader_${i}`, code: WGSL_SIMPLE }));
    const progress: number[] = [];

    const result = await compilePipelinesParallel(device, tasks, {
      maxConcurrency: 2,
      onProgress: (done) => progress.push(done),
    });

    expect(getMaxInFlight()).toBeLessThanOrEqual(2);
    expect(result.failures).toHaveLength(0);
    expect(result.shouldFallbackToCpu).toBe(false);
    expect(result.pipelines).toHaveLength(6);
    expect(result.pipelines.every((p) => p !== null)).toBe(true);
    expect(progress).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it("captures async rejections and validation scope errors without unhandled rejections", async () => {
    const { device } = makeMockDevice({
      failLabels: new Set(["broken_shader"]),
      validationErrorLabel: "validation_shader",
    });
    const tasks = [
      { label: "ok_0", code: WGSL_SIMPLE },
      { label: "broken_shader", code: WGSL_SIMPLE },
      { label: "validation_shader", code: WGSL_SIMPLE },
      { label: "ok_1", code: WGSL_SIMPLE },
    ];

    const result = await compilePipelinesParallel(device, tasks, { maxConcurrency: 1 });
    expect(result.shouldFallbackToCpu).toBe(true);
    expect(result.pipelines[0]).not.toBeNull();
    expect(result.pipelines[1]).toBeNull();
    expect(result.pipelines[2]).toBeNull();
    expect(result.pipelines[3]).not.toBeNull();
    expect(result.failures.map((f) => f.label)).toEqual(["broken_shader", "validation_shader"]);
    expect(result.failures[1]?.message).toContain("WebGPU validation");
  });

  it("runs cleanly even if pushErrorScope/popErrorScope are absent", async () => {
    const { device } = makeMockDevice({ withErrorScopes: false });
    const value = await withGpuErrorScope(device, "test-op", async () => 42);
    expect(value).toBe(42);
  });
});
