// tests/gpu/pipeline-cache-check.ts (T951.1.2, T951.2, T951.3.2):
// Unit tests for SharedPipelineLayoutCache, bounded-concurrency compilePipelinesParallel,
// partial failure reporting with CPU fallback flag, and cold-start timing metrics.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  SharedPipelineLayoutCache,
  compilePipelinesParallel,
  extractGroup0Bindings,
} from "../../src/runtime/gpu/pipeline-cache.ts";

const SHADER_A = `
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: vec4<u32>;
@compute @workgroup_size(64) fn main() {}
`;

const SHADER_A_ALT = `
// same layout signature as SHADER_A
@group(0) @binding(3) var<uniform> p: vec4<u32>;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@compute @workgroup_size(64) fn main() {}
`;

const SHADER_B = `
@group(0) @binding(0) var<storage, read_write> act: array<f32>;
@group(0) @binding(1) var<uniform> params: vec4<u32>;
@compute @workgroup_size(64) fn main() {}
`;

function makeMockDevice(opts: {
  supportsLayouts?: boolean;
  delayMs?: number;
  failLabels?: Set<string>;
  onStart?: () => void;
  onEnd?: () => void;
} = {}) {
  const supportsLayouts = opts.supportsLayouts ?? true;
  let bglCount = 0;
  let plCount = 0;
  const seenLayouts: unknown[] = [];

  const device: Record<string, unknown> = {
    createShaderModule: ({ code }: { code: string }) => ({ code }),
    createComputePipelineAsync: async ({
      layout,
      compute,
    }: {
      layout: unknown;
      compute: { module: { code: string } };
    }) => {
      opts.onStart?.();
      seenLayouts.push(layout);
      if (opts.delayMs) {
        await new Promise((r) => setTimeout(r, opts.delayMs));
      }
      try {
        if (opts.failLabels) {
          for (const bad of opts.failLabels) {
            if (compute.module.code.includes(bad)) {
              throw new Error(`compile failed for ${bad}`);
            }
          }
        }
        return { label: "mock-pipeline", getBindGroupLayout: () => ({}) };
      } finally {
        opts.onEnd?.();
      }
    },
  };

  if (supportsLayouts) {
    device.createBindGroupLayout = () => {
      bglCount += 1;
      return { id: `bgl-${bglCount}` };
    };
    device.createPipelineLayout = () => {
      plCount += 1;
      return { id: `pl-${plCount}` };
    };
  }

  return {
    device: device as unknown as GPUDevice,
    getCounts: () => ({ bglCount, plCount, seenLayouts }),
  };
}

describe("T951 SharedPipelineLayoutCache & compilePipelinesParallel", () => {
  it("extracts canonical group-0 binding signatures", () => {
    const a = extractGroup0Bindings(SHADER_A);
    const aAlt = extractGroup0Bindings(SHADER_A_ALT);
    const b = extractGroup0Bindings(SHADER_B);
    expect(a?.signature).toBe("0:r|1:r|2:rw|3:u");
    expect(aAlt?.signature).toBe("0:r|1:r|2:rw|3:u");
    expect(b?.signature).toBe("0:rw|1:u");
  });

  it("shares GPUPipelineLayout across shaders with identical bindings", async () => {
    const { device, getCounts } = makeMockDevice({ supportsLayouts: true });
    const cache = new SharedPipelineLayoutCache(device);

    await cache.createPipelineAsync(SHADER_A);
    await cache.createPipelineAsync(SHADER_A_ALT);
    await cache.createPipelineAsync(SHADER_B);

    const { bglCount, plCount, seenLayouts } = getCounts();
    expect(bglCount).toBe(2);
    expect(plCount).toBe(2);
    expect(seenLayouts[0]).toBe(seenLayouts[1]);
    expect(seenLayouts[0]).not.toBe(seenLayouts[2]);

    const stats = cache.getStats();
    expect(stats.pipelineCount).toBe(3);
    expect(stats.sharedLayoutHits).toBe(1);
    expect(stats.sharedLayoutMisses).toBe(2);
    expect(stats.autoFallbacks).toBe(0);
    expect(stats.compileMs).toBeGreaterThanOrEqual(0);
  });

  it("falls back cleanly to layout: 'auto' when device lacks createPipelineLayout", async () => {
    const { device, getCounts } = makeMockDevice({ supportsLayouts: false });
    const cache = new SharedPipelineLayoutCache(device);

    await cache.createPipelineAsync(SHADER_A);
    expect(getCounts().seenLayouts[0]).toBe("auto");
    expect(cache.getStats().autoFallbacks).toBe(1);
  });

  it("enforces maxConcurrency and reports partial failures for CPU fallback", async () => {
    let active = 0;
    let maxActive = 0;
    const { device } = makeMockDevice({
      supportsLayouts: true,
      delayMs: 10,
      failLabels: new Set(["BROKEN_SHADER"]),
      onStart: () => {
        active += 1;
        maxActive = Math.max(maxActive, active);
      },
      onEnd: () => {
        active -= 1;
      },
    });

    const tasks = [
      { label: "s0", code: SHADER_A },
      { label: "s1", code: SHADER_A_ALT },
      { label: "s2-bad", code: `${SHADER_B}\n// BROKEN_SHADER` },
      { label: "s3", code: SHADER_B },
      { label: "s4", code: SHADER_A },
      { label: "s5", code: SHADER_B },
    ];
    const progress: number[] = [];
    const res = await compilePipelinesParallel(device, tasks, {
      maxConcurrency: 2,
      onProgress: (done) => progress.push(done),
    });

    expect(maxActive).toBeLessThanOrEqual(2);
    expect(maxActive).toBe(2);
    expect(progress).toEqual([1, 2, 3, 4, 5, 6]);
    expect(res.shouldFallbackToCpu).toBe(true);
    expect(res.failures).toHaveLength(1);
    expect(res.failures[0].label).toBe("s2-bad");
    expect(res.failures[0].index).toBe(2);
    expect(res.pipelines[2]).toBeNull();
    expect(res.pipelines.filter(Boolean)).toHaveLength(5);
    expect(res.stats.compileMs).toBeGreaterThanOrEqual(0);
  });

  it("T1046: has zero remaining layout: 'auto' outside pipeline-cache.ts fallback", () => {
    const srcRoot = path.resolve(process.cwd(), "src");
    const hits: string[] = [];
    const walk = (dir: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(full);
        } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
          const rel = path.relative(process.cwd(), full).replace(/\\/g, "/");
          if (rel === "src/runtime/gpu/pipeline-cache.ts") continue;
          const body = fs.readFileSync(full, "utf8");
          if (/\blayout\s*:\s*["']auto["']/.test(body)) hits.push(rel);
        }
      }
    };
    walk(srcRoot);
    expect(hits).toEqual([]);
  });
});
