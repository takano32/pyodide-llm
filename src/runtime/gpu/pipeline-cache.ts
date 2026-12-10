// src/runtime/gpu/pipeline-cache.ts (T951.1.2, T951.1.3, T951.2.1, T951.2.2, T951.2.3):
// Shared GPUBindGroupLayout / GPUPipelineLayout cache matching src/python/engine/gpu_layouts.py,
// bounded-concurrency createComputePipelineAsync compilation queue with partial error reporting,
// and cold-start shader compilation timing metrics.

export type BufferBindingKind = "uniform" | "read-only-storage" | "storage";

export interface Group0Binding {
  binding: number;
  bufferType: BufferBindingKind;
}

export interface PipelineCompileStats {
  pipelineCount: number;
  compileMs: number;
  sharedLayoutHits: number;
  sharedLayoutMisses: number;
  autoFallbacks: number;
  failedCount: number;
}

export interface PipelineCompileTask {
  label: string;
  code: string;
  constants?: Record<string, number>;
}

export interface PipelineCompileFailure {
  label: string;
  index: number;
  message: string;
  cause: unknown;
}

export interface PipelineBatchResult {
  pipelines: (GPUComputePipeline | null)[];
  failures: PipelineCompileFailure[];
  stats: PipelineCompileStats;
  /** True when at least one shader failed and caller should fall back to CPU. */
  shouldFallbackToCpu: boolean;
}

const WGSL_BINDING_RE =
  /@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)\s*var\s*<\s*(uniform|storage)(?:\s*,\s*(read|read_write))?\s*>/g;

const COMPUTE_VISIBILITY = 4; // GPUShaderStage.COMPUTE

/** Strip WGSL line and block comments before scanning bindings. */
export function stripWgslComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

/**
 * Parse `@group(0) @binding(N) var<uniform|storage, ...>` declarations from WGSL.
 * Returns null if the shader uses non-zero groups or has no buffer bindings.
 */
export function extractGroup0Bindings(code: string): { signature: string; bindings: Group0Binding[] } | null {
  const cleaned = stripWgslComments(code);
  const byBinding = new Map<number, BufferBindingKind>();
  let hasNonZeroGroup = false;

  WGSL_BINDING_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = WGSL_BINDING_RE.exec(cleaned)) !== null) {
    const group = Number(match[1]);
    if (group !== 0) {
      hasNonZeroGroup = true;
      break;
    }
    const binding = Number(match[2]);
    const space = match[3];
    const access = match[4];
    const bufferType: BufferBindingKind =
      space === "uniform" ? "uniform" : access === "read_write" ? "storage" : "read-only-storage";
    byBinding.set(binding, bufferType);
  }

  if (hasNonZeroGroup || byBinding.size === 0) return null;
  const bindings = [...byBinding.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([binding, bufferType]) => ({ binding, bufferType }));
  const signature = bindings
    .map((b) => `${b.binding}:${b.bufferType === "uniform" ? "u" : b.bufferType === "read-only-storage" ? "r" : "rw"}`)
    .join("|");
  return { signature, bindings };
}

function nowMs(): number {
  return typeof performance !== "undefined" && typeof performance.now === "function" ? performance.now() : Date.now();
}

/**
 * Per-device cache sharing GPUBindGroupLayout and GPUPipelineLayout objects
 * across compute shaders with identical group-0 buffer binding signatures (T951.1.2).
 */
export class SharedPipelineLayoutCache {
  private readonly device: GPUDevice;
  private readonly layouts = new Map<string, GPUPipelineLayout>();
  private readonly bindGroupLayouts = new Map<string, GPUBindGroupLayout>();
  private readonly supportsExplicitLayout: boolean;
  private stats: PipelineCompileStats = {
    pipelineCount: 0,
    compileMs: 0,
    sharedLayoutHits: 0,
    sharedLayoutMisses: 0,
    autoFallbacks: 0,
    failedCount: 0,
  };

  constructor(device: GPUDevice) {
    this.device = device;
    this.supportsExplicitLayout =
      typeof device.createBindGroupLayout === "function" && typeof device.createPipelineLayout === "function";
  }

  /** Return a shared GPUPipelineLayout for `code`, or `"auto"` if unsupported or non-group-0. */
  resolveLayout(code: string): GPUPipelineLayout | "auto" {
    if (!this.supportsExplicitLayout) {
      this.stats.autoFallbacks += 1;
      return "auto";
    }
    const parsed = extractGroup0Bindings(code);
    if (!parsed) {
      this.stats.autoFallbacks += 1;
      return "auto";
    }
    const cached = this.layouts.get(parsed.signature);
    if (cached) {
      this.stats.sharedLayoutHits += 1;
      return cached;
    }
    try {
      const bgl = this.device.createBindGroupLayout({
        entries: parsed.bindings.map((b) => ({
          binding: b.binding,
          visibility: COMPUTE_VISIBILITY,
          buffer: { type: b.bufferType },
        })),
      });
      const pl = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      this.bindGroupLayouts.set(parsed.signature, bgl);
      this.layouts.set(parsed.signature, pl);
      this.stats.sharedLayoutMisses += 1;
      return pl;
    } catch {
      this.stats.autoFallbacks += 1;
      return "auto";
    }
  }

  /** Compile a single compute pipeline with shared layout & timing instrumentation. */
  async createPipelineAsync(code: string, constants?: Record<string, number>): Promise<GPUComputePipeline> {
    const t0 = nowMs();
    const layout = this.resolveLayout(code);
    try {
      const pipeline = await this.device.createComputePipelineAsync({
        layout,
        compute: {
          module: this.device.createShaderModule({ code }),
          entryPoint: "main",
          constants,
        },
      });
      this.stats.pipelineCount += 1;
      this.stats.compileMs += nowMs() - t0;
      return pipeline;
    } catch (err) {
      this.stats.failedCount += 1;
      this.stats.compileMs += nowMs() - t0;
      throw err;
    }
  }

  getStats(): PipelineCompileStats {
    return { ...this.stats };
  }

  get size(): number {
    return this.layouts.size;
  }
}

const deviceCaches = new WeakMap<GPUDevice, SharedPipelineLayoutCache>();

/** Return the shared layout cache associated with a GPUDevice. */
export function layoutCacheFor(device: GPUDevice): SharedPipelineLayoutCache {
  let cache = deviceCaches.get(device);
  if (!cache) {
    cache = new SharedPipelineLayoutCache(device);
    deviceCaches.set(device, cache);
  }
  return cache;
}

/**
 * Bounded-concurrency `createComputePipelineAsync` compilation queue (T951.2.1, T951.2.2, T951.2.3).
 * Limits in-flight shader compilations to protect mobile GPU drivers, collects partial failures
 * cleanly without unhandled rejections, and records total cold-start compilation time (ms).
 */
export async function compilePipelinesParallel(
  device: GPUDevice,
  tasks: readonly PipelineCompileTask[],
  options: { maxConcurrency?: number; onProgress?: (done: number, total: number) => void } = {},
): Promise<PipelineBatchResult> {
  const maxConcurrency = Math.max(1, Math.min(options.maxConcurrency ?? 4, Math.max(1, tasks.length)));
  const cache = layoutCacheFor(device);
  const pipelines: (GPUComputePipeline | null)[] = new Array(tasks.length).fill(null);
  const failures: PipelineCompileFailure[] = [];
  const t0 = nowMs();
  let nextIdx = 0;
  let completed = 0;

  async function worker(): Promise<void> {
    while (true) {
      const idx = nextIdx;
      if (idx >= tasks.length) return;
      nextIdx += 1;
      const task = tasks[idx];
      try {
        pipelines[idx] = await cache.createPipelineAsync(task.code, task.constants);
      } catch (err) {
        failures.push({
          label: task.label,
          index: idx,
          message: err instanceof Error ? err.message : String(err),
          cause: err,
        });
      } finally {
        completed += 1;
        options.onProgress?.(completed, tasks.length);
      }
    }
  }

  await Promise.all(Array.from({ length: maxConcurrency }, () => worker()));
  const wallMs = nowMs() - t0;
  const baseStats = cache.getStats();
  return {
    pipelines,
    failures,
    stats: {
      ...baseStats,
      compileMs: wallMs,
    },
    shouldFallbackToCpu: failures.length > 0,
  };
}
