// tests/bench/nextgen-check.ts (T895.1.2, T895.2): verify nextgen CPU + mock-WebGPU benchmarks and JSON export schema.
import assert from "node:assert/strict";
import { runNextgenBenchmarks } from "../../src/runtime/benchmark/nextgen.ts";
import { benchmarkJsonOf, deviceKeyOf, nextgenResult, nextgenSummary, reportOf } from "../../src/bench.ts";

let createdBuffers = 0;
let destroyedBuffers = 0;
let dispatchedPasses = 0;

function makeMockGpu(): GPU {
  const mockDevice = {
    createBuffer: ({ size, usage }: GPUBufferDescriptor) => {
      createdBuffers += 1;
      return {
        size,
        usage,
        destroy: () => {
          destroyedBuffers += 1;
        },
      } as unknown as GPUBuffer;
    },
    createShaderModule: ({ code }: GPUShaderModuleDescriptor) => {
      assert.ok(code.includes("@compute"), "shader module must contain @compute");
      return {} as GPUShaderModule;
    },
    createComputePipeline: () =>
      ({
        getBindGroupLayout: () => ({}) as GPUBindGroupLayout,
      }) as unknown as GPUComputePipeline,
    createBindGroup: () => ({}) as GPUBindGroup,
    createCommandEncoder: () =>
      ({
        beginComputePass: () => ({
          setPipeline: () => {},
          setBindGroup: () => {},
          dispatchWorkgroups: () => {
            dispatchedPasses += 1;
          },
          end: () => {},
        }),
        finish: () => ({}) as GPUCommandBuffer,
      }) as unknown as GPUCommandEncoder,
    queue: {
      writeBuffer: () => {},
      submit: () => {},
      onSubmittedWorkDone: async () => {},
    },
    destroy: () => {},
  } as unknown as GPUDevice;

  const mockAdapter = {
    info: {
      vendor: "apple",
      architecture: "m2",
      device: "Apple M2",
      description: "",
      isFallbackAdapter: false,
    },
    requestDevice: async () => mockDevice,
  } as unknown as GPUAdapter;

  return {
    requestAdapter: async () => mockAdapter,
  } as unknown as GPU;
}

// 1. CPU-only fallback when WebGPU is unavailable
const cpuOnly = await runNextgenBenchmarks({ rounds: 2 });
assert.equal(cpuOnly.webgpu, false);
assert.equal(cpuOnly.rows.length, 4);
for (const row of cpuOnly.rows) {
  assert.ok(typeof row.cpuMs === "number" && row.cpuMs > 0, `${row.kernel} cpuMs`);
  assert.ok(typeof row.cpuTokPerSec === "number" && row.cpuTokPerSec > 0, `${row.kernel} cpuTokPerSec`);
  assert.ok(typeof row.cpuGflops === "number" && row.cpuGflops > 0, `${row.kernel} cpuGflops`);
  assert.equal(row.gpuNone, "WebGPU unavailable");
}

// 2. Full mock-GPU completion
let tick = 100;
const stages: string[] = [];
const mockFound = await runNextgenBenchmarks({
  gpu: makeMockGpu(),
  rounds: 2,
  now: () => {
    tick += 1.5;
    return tick;
  },
  onStage: (s) => stages.push(s.stage),
});
assert.equal(mockFound.webgpu, true);
assert.equal(mockFound.adapter, "apple · m2 · Apple M2");
assert.equal(mockFound.fallback, false);
assert.equal(mockFound.rows.length, 4);
assert.deepEqual(stages, ["WebGPU adapter", "MXFP4 matvec", "Ergo Sparse MoE", "Sparse Attention", "ViT encoder"]);
assert.ok(dispatchedPasses >= 24, `expected >= 24 mock GPU dispatches, got ${dispatchedPasses}`);
assert.equal(createdBuffers, destroyedBuffers, "all mock GPU buffers must be destroyed");
for (const row of mockFound.rows) {
  assert.ok(typeof row.gpuMs === "number" && row.gpuMs > 0, `${row.kernel} gpuMs`);
  assert.ok(typeof row.gpuTokPerSec === "number" && row.gpuTokPerSec > 0, `${row.kernel} gpuTokPerSec`);
  assert.ok(typeof row.gpuGflops === "number" && row.gpuGflops > 0, `${row.kernel} gpuGflops`);
  assert.ok(typeof row.speedup === "number" && row.speedup > 0, `${row.kernel} speedup`);
}

// 3. Table formatting, summary, reportOf integration, and JSON export schema (T895.2)
const sectionResult = nextgenResult({ result: mockFound });
assert.equal(sectionResult.status, "ok");
assert.ok(sectionResult.markdown.includes("**Adapter**: apple · m2 · Apple M2"));
assert.ok(sectionResult.markdown.includes("| MXFP4 decode matvec |"));
assert.ok(sectionResult.markdown.includes("| Ergo Sparse MoE |"));
assert.ok(sectionResult.markdown.includes("| Sparse Attention |"));
assert.ok(sectionResult.markdown.includes("| ViT patch + attn |"));

const summary = nextgenSummary(mockFound);
assert.equal(summary.length, 1);
assert.ok(summary[0].includes("mxfp4") && summary[0].includes("vit"));

const env = {
  userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1",
  threads: 6,
  build: "test-build",
};
const key = deviceKeyOf(env, { adapter: mockFound.adapter });
assert.equal(key, "ios-safari-apple-m2-apple-m2-6c");

const exported = benchmarkJsonOf({
  results: { nextgen: sectionResult },
  environment: env,
  exportedAt: "2026-12-08T10:00:00.000Z",
});
assert.equal(exported.schemaVersion, 1);
assert.equal(exported.deviceKey, key);
assert.equal(exported.adapter?.adapter, "apple · m2 · Apple M2");
assert.equal(exported.nextgen?.rows.length, 4);

const whole = reportOf({ results: { nextgen: sectionResult }, environment: env, hidden: "" });
assert.ok(whole.markdown.includes("#### Next-gen kernels"));

// 4. Boundary rounds sanitization (0, negative, NaN, Infinity, fractional) (T2385)
for (const badRounds of [0, -5, Number.NaN, Number.POSITIVE_INFINITY, 1.8]) {
  const res = await runNextgenBenchmarks({ rounds: badRounds });
  assert.equal(res.rows.length, 4);
  for (const row of res.rows) {
    assert.ok(typeof row.cpuMs === "number" && Number.isFinite(row.cpuMs) && row.cpuMs > 0);
    assert.ok(typeof row.cpuTokPerSec === "number" && Number.isFinite(row.cpuTokPerSec));
    assert.ok(typeof row.cpuGflops === "number" && Number.isFinite(row.cpuGflops));
  }
}

// 5. Adapter request timeout degrades cleanly to CPU-only fallback (T2385)
const hangingAdapterGpu = {
  requestAdapter: () => new Promise<GPUAdapter | null>(() => {}),
} as unknown as GPU;
const adapterTimedOut = await runNextgenBenchmarks({ gpu: hangingAdapterGpu, rounds: 1, timeoutMs: 15 });
assert.equal(adapterTimedOut.webgpu, false);
assert.equal(adapterTimedOut.rows.length, 4);
for (const row of adapterTimedOut.rows) {
  assert.ok(row.gpuNone?.includes("timed out"), `expected timeout gpuNone, got ${row.gpuNone}`);
  assert.ok(typeof row.cpuMs === "number" && Number.isFinite(row.cpuMs) && row.cpuMs > 0);
}

// 6. GPU dispatch timeout records per-case gpuError, frees all buffers, and keeps JSON schema valid (T2385)
let leakCreated = 0;
let leakDestroyed = 0;
const hangingDispatchGpu = {
  requestAdapter: async () =>
    ({
      info: { vendor: "mock", architecture: "hang", device: "HangGPU", description: "", isFallbackAdapter: false },
      requestDevice: async () =>
        ({
          createBuffer: ({ size, usage }: GPUBufferDescriptor) => {
            leakCreated += 1;
            return {
              size,
              usage,
              destroy: () => {
                leakDestroyed += 1;
              },
            } as unknown as GPUBuffer;
          },
          createShaderModule: () => ({}) as GPUShaderModule,
          createComputePipeline: () => ({ getBindGroupLayout: () => ({}) as GPUBindGroupLayout }) as unknown as GPUComputePipeline,
          createBindGroup: () => ({}) as GPUBindGroup,
          createCommandEncoder: () =>
            ({
              beginComputePass: () => ({
                setPipeline: () => {},
                setBindGroup: () => {},
                dispatchWorkgroups: () => {},
                end: () => {},
              }),
              finish: () => ({}) as GPUCommandBuffer,
            }) as unknown as GPUCommandEncoder,
          queue: {
            writeBuffer: () => {},
            submit: () => {},
            onSubmittedWorkDone: () => new Promise<void>(() => {}),
          },
          destroy: () => {},
        }) as unknown as GPUDevice,
    }) as unknown as GPUAdapter,
} as unknown as GPU;

const dispatchTimedOut = await runNextgenBenchmarks({ gpu: hangingDispatchGpu, rounds: 1, timeoutMs: 15 });
assert.equal(dispatchTimedOut.webgpu, true);
assert.equal(dispatchTimedOut.rows.length, 4);
assert.ok(leakCreated > 0, "expected buffers to be created before dispatch timeout");
assert.equal(leakCreated, leakDestroyed, "all GPU buffers must be destroyed on dispatch timeout");
for (const row of dispatchTimedOut.rows) {
  assert.ok(row.gpuError?.includes("timed out"), `expected timeout gpuError, got ${row.gpuError}`);
  assert.equal(row.gpuMs, undefined);
  assert.ok(typeof row.cpuMs === "number" && Number.isFinite(row.cpuMs) && row.cpuMs > 0);
}
const timeoutExport = benchmarkJsonOf({
  results: { nextgen: nextgenResult({ result: dispatchTimedOut }) },
  environment: env,
  exportedAt: "2026-12-11T00:00:00.000Z",
});
const timeoutRoundTrip = JSON.parse(JSON.stringify(timeoutExport)) as typeof timeoutExport;
assert.equal(timeoutRoundTrip.schemaVersion, 1);
assert.equal(timeoutRoundTrip.nextgen?.rows.length, 4);

console.log("nextgen-check: ok");

