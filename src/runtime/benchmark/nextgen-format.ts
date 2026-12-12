// T1436: Next-gen benchmark runner helpers & result formatting split from src/runtime/benchmark/nextgen.ts.
import { layoutCacheFor } from "../gpu/pipeline-cache.ts";
import type { NextgenKernel, NextgenRow } from "../contracts/benchmark.ts";
export const DEFAULT_ROUNDS = 5;
export const MAX_ROUNDS = 50;
export const DEFAULT_GPU_TIMEOUT_MS = 15_000;

export function normalizeRounds(rounds: number | undefined): number {
  if (typeof rounds !== "number" || !Number.isFinite(rounds)) return DEFAULT_ROUNDS;
  return Math.min(MAX_ROUNDS, Math.max(1, Math.floor(rounds)));
}

export async function withTimeout<T>(promise: Promise<T>, timeoutMs: number | undefined, label: string): Promise<T> {
  if (typeof timeoutMs !== "number" || !Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return promise;
  }
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`${label} timed out after ${Math.round(timeoutMs)} ms`)), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

export const STORAGE_BIT = 0x0080; // GPUBufferUsage.STORAGE
export const UNIFORM_BIT = 0x0040; // GPUBufferUsage.UNIFORM
export const COPY_DST_BIT = 0x0008; // GPUBufferUsage.COPY_DST

export function median(values: number[]): number {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return Number.NaN;
  const sorted = finite.sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function measureCpu(fn: () => unknown, rounds: number, now: () => number): number {
  fn(); // warmup
  const times: number[] = [];
  for (let i = 0; i < rounds; i++) {
    const t0 = now();
    fn();
    times.push(Math.max(1e-3, now() - t0));
  }
  return median(times);
}

export function fillPattern(len: number, scale = 0.01): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = ((i % 29) - 14) * scale;
  return out;
}

export type GpuHandle = {
  device: GPUDevice;
  adapterName: string;
  fallback: boolean | null;
};

export type BufferSpec = { data: ArrayBufferView; usage: number };

export function makeBuffer(device: GPUDevice, spec: BufferSpec): GPUBuffer {
  const byteLength = Math.max(4, Math.ceil(spec.data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size: byteLength, usage: spec.usage | COPY_DST_BIT });
  device.queue.writeBuffer(buf, 0, spec.data.buffer, spec.data.byteOffset, spec.data.byteLength);
  return buf;
}

export async function runGpuDispatches(
  device: GPUDevice,
  steps: { code: string; buffers: BufferSpec[]; workgroups: [number, number, number] }[],
  rounds: number,
  now: () => number,
  timeoutMs: number = DEFAULT_GPU_TIMEOUT_MS,
): Promise<number> {
  const created: GPUBuffer[] = [];
  const passes: { pipeline: GPUComputePipeline; bindGroup: GPUBindGroup; workgroups: [number, number, number] }[] = [];
  try {
    for (const step of steps) {
      const module = device.createShaderModule({ code: step.code });
      const pipeline = device.createComputePipeline({
        layout: layoutCacheFor(device).resolveLayout(step.code),
        compute: { module, entryPoint: "main" },
      });
      const entries: GPUBindGroupEntry[] = step.buffers.map((spec, binding) => {
        const buf = makeBuffer(device, spec);
        created.push(buf);
        return { binding, resource: { buffer: buf } };
      });
      const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      passes.push({ pipeline, bindGroup, workgroups: step.workgroups });
    }
    const submitOnce = async () => {
      const encoder = device.createCommandEncoder();
      for (const p of passes) {
        const pass = encoder.beginComputePass();
        pass.setPipeline(p.pipeline);
        pass.setBindGroup(0, p.bindGroup);
        pass.dispatchWorkgroups(p.workgroups[0], p.workgroups[1], p.workgroups[2]);
        pass.end();
      }
      device.queue.submit([encoder.finish()]);
      await withTimeout(device.queue.onSubmittedWorkDone(), timeoutMs, "WebGPU dispatch");
    };
    await submitOnce(); // warmup
    const times: number[] = [];
    for (let i = 0; i < rounds; i++) {
      const t0 = now();
      await submitOnce();
      times.push(Math.max(1e-3, now() - t0));
    }
    return median(times);
  } finally {
    for (const buf of created) buf.destroy();
  }
}

export function makeRow(
  kernel: NextgenKernel,
  label: string,
  shape: string,
  flops: number,
  cpuMs: number | undefined,
  cpuError: string | undefined,
  gpuMs: number | undefined,
  gpuNone: string | undefined,
  gpuError: string | undefined,
): NextgenRow {
  const row: NextgenRow = { kernel, label, shape };
  const validCpu = cpuMs !== undefined && Number.isFinite(cpuMs) && cpuMs > 0;
  const validGpu = gpuMs !== undefined && Number.isFinite(gpuMs) && gpuMs > 0;
  if (validCpu) {
    row.cpuMs = cpuMs;
    row.cpuTokPerSec = 1000 / cpuMs;
    row.cpuGflops = flops / (cpuMs * 1e6);
  } else if (cpuError) {
    row.cpuError = cpuError;
  }
  if (validGpu) {
    row.gpuMs = gpuMs;
    row.gpuTokPerSec = 1000 / gpuMs;
    row.gpuGflops = flops / (gpuMs * 1e6);
    if (validCpu) row.speedup = cpuMs / gpuMs;
  } else if (gpuNone) {
    row.gpuNone = gpuNone;
  } else if (gpuError) {
    row.gpuError = gpuError;
  }
  return row;
}

export function adapterLabel(adapter: GPUAdapter): string {
  const info = adapter.info;
  if (!info) return "WebGPU adapter";
  const parts = [info.vendor, info.architecture, info.device, info.description].filter(
    (part): part is string => typeof part === "string" && part.length > 0,
  );
  return parts.length ? parts.join(" · ") : "WebGPU adapter";
}

export async function openGpu(
  gpuApi: GPU | undefined,
  timeoutMs: number = DEFAULT_GPU_TIMEOUT_MS,
): Promise<{ handle?: GpuHandle; none?: string }> {
  if (!gpuApi) return { none: "WebGPU unavailable" };
  const adapter = await withTimeout(gpuApi.requestAdapter(), timeoutMs, "WebGPU requestAdapter");
  if (!adapter) return { none: "navigator.gpu gave no adapter" };
  const fallback = typeof adapter.info?.isFallbackAdapter === "boolean" ? adapter.info.isFallbackAdapter : null;
  const label = adapterLabel(adapter);
  if (fallback) return { none: `fallback adapter (${label}): not timed` };
  const device = await withTimeout(adapter.requestDevice(), timeoutMs, "WebGPU requestDevice");
  return { handle: { device, adapterName: label, fallback } };
}

