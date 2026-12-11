// tests/gpu/pipeline-cache-check.ts (T951.1.2, T951.2, T951.3.2):
// Unit tests for SharedPipelineLayoutCache, bounded-concurrency compilePipelinesParallel,
// partial failure reporting with CPU fallback flag, and cold-start timing metrics.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  GpuStagingBufferPool,
  SharedPipelineLayoutCache,
  attachUncapturedErrorLogger,
  compilePipelinesParallel,
  extractGroup0Bindings,
  formatGpuScopeError,
  stagingBucketSize,
  stagingPoolFor,
  withGpuErrorScope,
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

describe("T1053 WebGPU error scope capture & diagnostics", () => {
  it("formats validation, out-of-memory, and combined GPU scope errors", () => {
    expect(formatGpuScopeError("op", null, null)).toBeNull();
    expect(formatGpuScopeError("pipeline \"attn\"", { message: "bad binding" }, null)).toBe(
      "pipeline \"attn\": [WebGPU validation]: bad binding",
    );
    expect(formatGpuScopeError("block dispatch", null, { message: "OOM 2GB" })).toBe(
      "block dispatch: [WebGPU out-of-memory]: OOM 2GB",
    );
    expect(
      formatGpuScopeError("startup", { message: "invalid shader" }, { message: "alloc failed" }),
    ).toBe("startup: [WebGPU validation]: invalid shader; [WebGPU out-of-memory]: alloc failed");
  });

  it("pushes out-of-memory + validation scopes and pops LIFO on success, GPU error, and JS throw", async () => {
    const events: string[] = [];
    let popQueue: (GPUError | null)[] = [null, null];
    const mockDevice = {
      pushErrorScope: (filter: string) => {
        events.push(`push:${filter}`);
      },
      popErrorScope: async () => {
        events.push("pop");
        return popQueue.shift() ?? null;
      },
    } as unknown as GPUDevice;

    const ok = await withGpuErrorScope(mockDevice, "test-ok", async () => 42);
    expect(ok).toBe(42);
    expect(events).toEqual(["push:out-of-memory", "push:validation", "pop", "pop"]);

    events.length = 0;
    popQueue = [{ message: "binding mismatch" }, null];
    await expect(withGpuErrorScope(mockDevice, "pipeline \"q4k\"", async () => "x")).rejects.toThrow(
      "pipeline \"q4k\": [WebGPU validation]: binding mismatch",
    );
    expect(events).toEqual(["push:out-of-memory", "push:validation", "pop", "pop"]);

    events.length = 0;
    popQueue = [null, { message: "device memory exhausted" }];
    await expect(withGpuErrorScope(mockDevice, "vision ViT encode", async () => "y")).rejects.toThrow(
      "vision ViT encode: [WebGPU out-of-memory]: device memory exhausted",
    );

    events.length = 0;
    popQueue = [{ message: "invalid WGSL" }, null];
    await expect(
      withGpuErrorScope(mockDevice, "pipeline \"broken\"", async () => {
        throw new Error("driver reject");
      }),
    ).rejects.toThrow("driver reject (pipeline \"broken\": [WebGPU validation]: invalid WGSL)");
    expect(events).toEqual(["push:out-of-memory", "push:validation", "pop", "pop"]);
  });

  it("captures scope errors during compilePipelinesParallel and signals CPU fallback", async () => {
    let call = 0;
    const mockDevice = {
      createShaderModule: ({ code }: { code: string }) => ({ code }),
      createComputePipelineAsync: async () => ({ label: "p", getBindGroupLayout: () => ({}) }),
      pushErrorScope: () => {},
      popErrorScope: async () => {
        call += 1;
        // 1st task (2 pops): clean; 2nd task validation pop (#3): fails
        if (call === 3) return { message: "workgroup_size exceeds limit" };
        return null;
      },
    } as unknown as GPUDevice;

    const res = await compilePipelinesParallel(
      mockDevice,
      [
        { label: "ok-shader", code: SHADER_A },
        { label: "bad-shader", code: SHADER_B },
      ],
      { maxConcurrency: 1 },
    );
    expect(res.shouldFallbackToCpu).toBe(true);
    expect(res.failures).toHaveLength(1);
    expect(res.failures[0].label).toBe("bad-shader");
    expect(res.failures[0].message).toContain("[WebGPU validation]: workgroup_size exceeds limit");
  });

  it("attaches and detaches uncapturederror listener cleanly", () => {
    const seen: string[] = [];
    let registered: ((e: Event) => void) | null = null;
    const mockDevice = {
      addEventListener: (_type: string, fn: (e: Event) => void) => {
        registered = fn;
      },
      removeEventListener: (_type: string, fn: (e: Event) => void) => {
        if (registered === fn) registered = null;
      },
    } as unknown as GPUDevice;

    const detach = attachUncapturedErrorLogger(mockDevice, (msg) => seen.push(msg));
    expect(registered).not.toBeNull();
    registered?.({ error: { message: "stray validation error" } } as unknown as Event);
    expect(seen).toHaveLength(1);
    expect(seen[0]).toContain("stray validation error");
    detach();
    expect(registered).toBeNull();
  });

  it("verifies GPU runtime entrypoints wire both validation and out-of-memory error scopes", () => {
    const read = (rel: string) => fs.readFileSync(path.resolve(process.cwd(), rel), "utf8");
    const pc = read("src/runtime/gpu/pipeline-cache.ts");
    expect(pc).toContain("pushErrorScope(\"out-of-memory\")");
    expect(pc).toContain("pushErrorScope(\"validation\")");
    expect(read("src/runtime/gpu/device.ts")).toContain("withGpuErrorScope");
    expect(read("src/runtime/gpu/device.ts")).toContain("attachUncapturedErrorLogger");
    expect(read("src/runtime/gpu/vision.ts")).toContain("withGpuErrorScope");
    expect(read("src/runtime/gpu/block.ts")).toContain("formatGpuScopeError");
    expect(read("src/runtime/gpu/tokenrun.ts")).toContain("formatGpuScopeError");
    expect(read("src/runtime/gpu/start.ts")).toContain("formatGpuScopeError");
  });
});

describe("T1055 GpuStagingBufferPool reuse hit-rate & staging allocation reduction", () => {
  it("rounds requested sizes to 256B-aligned power-of-2 buckets", () => {
    expect(stagingBucketSize(1)).toBe(256);
    expect(stagingBucketSize(256)).toBe(256);
    expect(stagingBucketSize(257)).toBe(512);
    expect(stagingBucketSize(1024)).toBe(1024);
    expect(stagingBucketSize(1500)).toBe(2048);
  });

  it("reuses pooled staging buffers across repeated readbacks and tracks hit rate", () => {
    let created = 0;
    let destroyed = 0;
    const mockDevice = {
      createBuffer: ({ size }: { size: number }) => {
        created += 1;
        return {
          id: created,
          size,
          destroy: () => {
            destroyed += 1;
          },
        };
      },
    } as unknown as GPUDevice;

    const pool = new GpuStagingBufferPool(mockDevice, { maxPerBucket: 2, maxTotalBytes: 8192 });
    const a1 = pool.acquire(1000);
    expect(a1.hit).toBe(false);
    expect(a1.capacity).toBe(1024);
    pool.release(a1.buffer, a1.capacity);

    // Next 3 acquires in the same 1024B bucket should all be hits (0 new allocations)
    for (let i = 0; i < 3; i++) {
      const a = pool.acquire(900 + i * 20);
      expect(a.hit).toBe(true);
      expect(a.buffer).toBe(a1.buffer);
      pool.release(a.buffer, a.capacity);
    }

    const s = pool.stats();
    expect(created).toBe(1);
    expect(destroyed).toBe(0);
    expect(s.hits).toBe(3);
    expect(s.misses).toBe(1);
    expect(s.hitRate).toBeCloseTo(0.75, 5);
    expect(s.allocations).toBe(1);
    expect(s.bytesReused).toBe(3072);
    expect(s.pooledCount).toBe(1);
    expect(s.pooledBytes).toBe(1024);

    // Failed/non-reusable release destroys buffer immediately instead of pooling
    const aFail = pool.acquire(1000);
    pool.release(aFail.buffer, aFail.capacity, false);
    expect(destroyed).toBe(1);
    expect(pool.stats().evictions).toBe(1);
    expect(pool.stats().pooledCount).toBe(0);

    // Oversized buffer beyond maxTotalBytes is destroyed on release
    const big = pool.acquire(16384);
    pool.release(big.buffer, big.capacity);
    expect(destroyed).toBe(2);

    // destroyAll releases all remaining pooled buffers cleanly
    const b1 = pool.acquire(512);
    const b2 = pool.acquire(512);
    pool.release(b1.buffer, b1.capacity);
    pool.release(b2.buffer, b2.capacity);
    expect(pool.stats().pooledCount).toBe(2);
    pool.destroyAll();
    expect(destroyed).toBe(4);
    expect(pool.stats().pooledCount).toBe(0);
    expect(pool.stats().pooledBytes).toBe(0);
  });

  it("caches per-device staging pool via stagingPoolFor and wires device.ts & tokenforms.ts", () => {
    const dev = { createBuffer: () => ({ destroy: () => {} }) } as unknown as GPUDevice;
    expect(stagingPoolFor(dev)).toBe(stagingPoolFor(dev));
    const deviceSrc = fs.readFileSync(path.resolve(process.cwd(), "src/runtime/gpu/device.ts"), "utf8");
    const tokenformsSrc = fs.readFileSync(path.resolve(process.cwd(), "src/runtime/gpu/tokenforms.ts"), "utf8");
    expect(deviceSrc).toContain("stagingPoolFor(m.device)");
    expect(deviceSrc).toContain("stagingPoolFor(model.device).destroyAll()");
    expect(tokenformsSrc).toContain("stagingPoolFor(m.device)");
  });
});
