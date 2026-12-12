import { describe, expect, it } from "vitest";
import { benchmarkJsonOf } from "../../src/benchmark/tables/export.ts";
import { formatPipelineCompile, layerTable } from "../../src/benchmark/tables/gpu.ts";
import { gpuPlan, gpuResult } from "../../src/benchmark/tables/gpusection.ts";
import type { GpuFound } from "../../src/benchmark/tables/gpusection.ts";
import { gpuSummary } from "../../src/benchmark/tables/summary.ts";
import type { LayerFound } from "../../src/runtime/contracts/benchmark.ts";

function makeLayer(compileStats?: LayerFound["compileStats"]): LayerFound {
  return {
    model: "Llama 3.2 1B",
    pos: 127,
    layers: 16,
    copies: 4,
    GB: 0.068,
    rows: [
      {
        form: "DP4A, fused (T175)",
        check: "a layer, DP4A, fused (T175)",
        base: "dp4a",
        fused: true,
        subgroups: true,
        dispatches: 9,
        msPerLayer: 1.85,
        GBps: 36.8,
      },
    ],
    ...(compileStats ? { compileStats } : {}),
  };
}

describe("T1452 WebGPU pipeline compile stats in /benchmark/?run=quick summary", () => {
  it("quick plan always includes layer step so pipeline compile time is measured", () => {
    const plan = gpuPlan({ packed: true, fallback: false, maxBufferSize: 512 * 2 ** 20 }, ["Llama 3.2 1B"], "quick");
    expect(plan.map((p) => p.message.step)).toEqual(["check", "layer", "prompt"]);
  });

  it("formats pipeline compile stats with per-pipeline average and layout cache ratio", () => {
    expect(
      formatPipelineCompile({
        pipelineCount: 12,
        compileMs: 420.6,
        layoutHits: 9,
        layoutMisses: 3,
      }),
    ).toBe("420.6 ms (12 pipelines, 35.1 ms/pipeline, layout cache 9/12)");

    expect(formatPipelineCompile({ pipelineCount: 1, compileMs: 18.2 })).toBe("18.2 ms (1 pipeline, 18.2 ms/pipeline)");
    expect(formatPipelineCompile({ pipelineCount: 0, compileMs: 0 })).toBe("0.0 ms (0 pipelines)");
    expect(formatPipelineCompile(undefined)).toBeNull();
    expect(formatPipelineCompile({ pipelineCount: -1, compileMs: 10 })).toBeNull();
    expect(formatPipelineCompile({ pipelineCount: 2, compileMs: Number.NaN })).toBeNull();
  });

  it("surfaces pipeline compile line in gpuSummary, layerTable, and benchmarkJsonOf export", () => {
    const compileStats = {
      pipelineCount: 14,
      compileMs: 512.4,
      layoutHits: 10,
      layoutMisses: 4,
    };
    const found: GpuFound = {
      info: {
        name: "the adapter",
        result: {
          worker: true,
          adapter: "Apple GPU (mobile)",
          fallback: false,
          packed: true,
          features: ["shader-f16", "subgroups"],
          subgroupSizes: [32, 32],
        },
      },
      check: {
        name: "the shaders against JavaScript",
        result: {
          "a layer, DP4A, fused (T175)": { ok: true, worstRelative: 1e-4 },
        },
      },
      layer: {
        name: "a layer of a token",
        result: makeLayer(compileStats),
      },
      bandwidth: [],
      token: [],
    };

    const summaryLines = gpuSummary(found);
    expect(summaryLines.some((line) => line.startsWith("GPU, pipeline compile: 512.4 ms (14 pipelines, 36.6 ms/pipeline, layout cache 10/14)"))).toBe(true);

    const tableLines = layerTable(found.layer, found.check?.result, undefined);
    expect(tableLines.some((line) => line.includes("**Pipeline compile** (T951.2.3): 512.4 ms (14 pipelines, 36.6 ms/pipeline, layout cache 10/14)"))).toBe(true);

    const gpuRes = gpuResult(found, { microseconds: 25 }, undefined, undefined);
    const exported = benchmarkJsonOf({
      results: { gpu: gpuRes },
      environment: { userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Safari/604.1", threads: 6, memory: null },
      exportedAt: "2026-12-12T10:00:00.000Z",
    });
    expect(exported.pipelineCompile).toEqual(compileStats);
  });

  it("omits pipeline compile line cleanly when compileStats is absent", () => {
    const found: GpuFound = {
      info: { name: "the adapter", result: { worker: true, adapter: "Test GPU", fallback: false, packed: true } },
      layer: { name: "a layer of a token", result: makeLayer(undefined) },
      bandwidth: [],
      token: [],
    };
    expect(gpuSummary(found).some((line) => line.includes("pipeline compile"))).toBe(false);
    const exported = benchmarkJsonOf({
      results: {},
      environment: { userAgent: "Mozilla/5.0 Linux Chrome/130.0", threads: 8, memory: 16 },
      exportedAt: "2026-12-12T10:00:00.000Z",
    });
    expect(exported.pipelineCompile).toBeNull();
  });
});
