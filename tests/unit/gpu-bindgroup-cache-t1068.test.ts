import { describe, expect, it, vi } from "vitest";
import { GpuBindGroupCache, bindGroupCacheFor } from "../../src/runtime/gpu/pipeline-cache.ts";

function makeFakeDevice() {
  const createBindGroup = vi.fn((desc: GPUBindGroupDescriptor) => ({ label: `bg-${createBindGroup.mock.calls.length}`, desc }));
  const device = { createBindGroup } as unknown as GPUDevice;
  return { device, createBindGroup };
}

function makeFakePipeline(id: string) {
  return {
    getBindGroupLayout: vi.fn((idx: number) => ({ layoutId: `${id}:${idx}` })),
  } as unknown as GPUComputePipeline;
}

function makeFakeBuffer(name: string) {
  return { label: name } as unknown as GPUBuffer;
}

describe("T1068 GpuBindGroupCache key design & zero re-creation in inference loops", () => {
  it("eliminates redundant createBindGroup calls across repeated decode steps", () => {
    const { device, createBindGroup } = makeFakeDevice();
    const cache = bindGroupCacheFor(device);
    const pipe = makeFakePipeline("matvec");
    const bufA = makeFakeBuffer("weights");
    const bufB = makeFakeBuffer("input");
    const bufC = makeFakeBuffer("output");

    const first = cache.getOrCreate(pipe, [
      { binding: 0, buffer: bufA },
      { binding: 1, buffer: bufB },
      { binding: 2, buffer: bufC },
    ]);

    for (let step = 0; step < 63; step += 1) {
      const reused = cache.getOrCreate(pipe, [
        { binding: 0, buffer: bufA },
        { binding: 1, buffer: bufB },
        { binding: 2, buffer: bufC },
      ]);
      expect(reused).toBe(first);
    }

    expect(createBindGroup).toHaveBeenCalledTimes(1);
    expect(cache.stats()).toEqual({ hits: 63, misses: 1, evictions: 0, size: 1 });
  });

  it("distinguishes distinct buffer offsets, sizes, bindings, and pipelines without key collisions", () => {
    const { device, createBindGroup } = makeFakeDevice();
    const cache = new GpuBindGroupCache(device, 8);
    const pipe1 = makeFakePipeline("p1");
    const pipe2 = makeFakePipeline("p2");
    const buf = makeFakeBuffer("shared");

    const bg1 = cache.getOrCreate(pipe1, [{ binding: 0, buffer: buf, offset: 0, size: 256 }]);
    const bg2 = cache.getOrCreate(pipe1, [{ binding: 0, buffer: buf, offset: 256, size: 256 }]);
    const bg3 = cache.getOrCreate(pipe1, [{ binding: 0, buffer: buf, offset: 0, size: 512 }]);
    const bg4 = cache.getOrCreate(pipe2, [{ binding: 0, buffer: buf, offset: 0, size: 256 }]);

    expect(new Set([bg1, bg2, bg3, bg4]).size).toBe(4);
    expect(createBindGroup).toHaveBeenCalledTimes(4);
  });

  it("evicts oldest entry when exceeding maxEntries and supports clear()", () => {
    const { device } = makeFakeDevice();
    const cache = new GpuBindGroupCache(device, 2);
    const pipe = makeFakePipeline("p");
    const b1 = makeFakeBuffer("b1");
    const b2 = makeFakeBuffer("b2");
    const b3 = makeFakeBuffer("b3");

    cache.getOrCreate(pipe, [{ binding: 0, buffer: b1 }]);
    cache.getOrCreate(pipe, [{ binding: 0, buffer: b2 }]);
    cache.getOrCreate(pipe, [{ binding: 0, buffer: b3 }]);

    expect(cache.stats().evictions).toBe(1);
    expect(cache.stats().size).toBe(2);
    cache.clear();
    expect(cache.stats().size).toBe(0);
  });
});
