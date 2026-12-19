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

export interface WorkgroupSize {
  x: number;
  y: number;
  z: number;
  invocations: number;
}

export type WorkgroupLimits = Partial<
  Pick<
    GPUSupportedLimits,
    | "maxComputeWorkgroupSizeX"
    | "maxComputeWorkgroupSizeY"
    | "maxComputeWorkgroupSizeZ"
    | "maxComputeInvocationsPerWorkgroup"
  >
>;

const WGSL_CONST_INT_RE = /\b(?:const|override)\s+([A-Za-z_]\w*)(?:\s*:\s*[ui]32)?\s*=\s*(\d+)[ui]?\s*;/g;
const WGSL_WORKGROUP_SIZE_RE = /@workgroup_size\(\s*([^)]+)\s*\)/;

/**
 * Parse `@workgroup_size(x[, y[, z]])` from WGSL source, resolving literal integers,
 * `const` / `override` declarations, and pipeline `constants` overrides (T1074).
 */
export function parseWorkgroupSize(code: string, constants?: Record<string, number>): WorkgroupSize | null {
  const cleaned = stripWgslComments(code);
  const wgMatch = WGSL_WORKGROUP_SIZE_RE.exec(cleaned);
  if (!wgMatch) return null;

  const symbols = new Map<string, number>();
  WGSL_CONST_INT_RE.lastIndex = 0;
  let cMatch: RegExpExecArray | null;
  while ((cMatch = WGSL_CONST_INT_RE.exec(cleaned)) !== null) {
    symbols.set(cMatch[1], Number(cMatch[2]));
  }
  if (constants) {
    for (const [k, v] of Object.entries(constants)) {
      if (Number.isInteger(v) && v > 0) symbols.set(k, v);
    }
  }

  const resolveDim = (token: string): number | null => {
    const trimmed = token.trim();
    if (/^\d+[ui]?$/.test(trimmed)) return Number(trimmed.replace(/[ui]$/, ""));
    const val = symbols.get(trimmed);
    return typeof val === "number" && Number.isInteger(val) && val > 0 ? val : null;
  };

  const parts = wgMatch[1].split(",").map((s) => s.trim()).filter((s) => s.length > 0);
  if (parts.length < 1 || parts.length > 3) return null;
  const x = resolveDim(parts[0]);
  const y = parts.length >= 2 ? resolveDim(parts[1]) : 1;
  const z = parts.length >= 3 ? resolveDim(parts[2]) : 1;
  if (x === null || y === null || z === null || x < 1 || y < 1 || z < 1) return null;
  return { x, y, z, invocations: x * y * z };
}

/**
 * Validate a WGSL shader's `@workgroup_size` against device compute limits before
 * calling `createComputePipelineAsync` (T1074).
 */
export function validateWorkgroupSizeLimits(
  code: string,
  limits?: WorkgroupLimits | null,
  constants?: Record<string, number>,
  label?: string,
): WorkgroupSize | null {
  const size = parseWorkgroupSize(code, constants);
  if (!size || !limits) return size;
  const prefix = label ? `WGSL "${label}"` : "WGSL shader";
  const dimChecks: readonly (readonly ["x" | "y" | "z", number, number | undefined, string])[] = [
    ["x", size.x, limits.maxComputeWorkgroupSizeX, "maxComputeWorkgroupSizeX"],
    ["y", size.y, limits.maxComputeWorkgroupSizeY, "maxComputeWorkgroupSizeY"],
    ["z", size.z, limits.maxComputeWorkgroupSizeZ, "maxComputeWorkgroupSizeZ"],
  ];
  for (const [axis, actual, limit, key] of dimChecks) {
    if (typeof limit === "number" && actual > limit) {
      throw new Error(`${prefix}: workgroup_size.${axis} (${actual}) exceeds device ${key} (${limit})`);
    }
  }
  if (
    typeof limits.maxComputeInvocationsPerWorkgroup === "number" &&
    size.invocations > limits.maxComputeInvocationsPerWorkgroup
  ) {
    throw new Error(
      `${prefix}: workgroup_size total invocations (${size.x}x${size.y}x${size.z}=${size.invocations}) exceeds device maxComputeInvocationsPerWorkgroup (${limits.maxComputeInvocationsPerWorkgroup})`,
    );
  }
  return size;
}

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


/**
 * Format WebGPU validation / out-of-memory error scope results into a diagnostic message (T1053).
 * Returns null when both scopes are clean.
 */
export function formatGpuScopeError(
  operation: string,
  validation: GPUError | null,
  outOfMemory: GPUError | null,
): string | null {
  const parts: string[] = [];
  if (validation) parts.push(`[WebGPU validation]: ${validation.message}`);
  if (outOfMemory) parts.push(`[WebGPU out-of-memory]: ${outOfMemory.message}`);
  if (parts.length === 0) return null;
  return `${operation}: ${parts.join("; ")}`;
}

/**
 * Run `fn` inside paired `out-of-memory` + `validation` WebGPU error scopes (T1053).
 * Guarantees LIFO scope popping even when `fn` throws, and throws a structured diagnostic
 * Error when either scope captures a GPU error.
 */
export async function withGpuErrorScope<T>(
  device: GPUDevice,
  operation: string,
  fn: () => T,
): Promise<Awaited<T>> {
  const hasScopes =
    typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
  if (!hasScopes) return await fn();
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let outcome: { ok: true; value: Awaited<T> } | { ok: false; error: unknown };
  try {
    outcome = { ok: true, value: await fn() };
  } catch (error) {
    outcome = { ok: false, error };
  }
  const validation = await device.popErrorScope();
  const outOfMemory = await device.popErrorScope();
  const diagnostic = formatGpuScopeError(operation, validation, outOfMemory);
  if (!outcome.ok) {
    if (diagnostic) {
      const base = outcome.error instanceof Error ? outcome.error.message : String(outcome.error);
      throw new Error(`${base} (${diagnostic})`, { cause: outcome.error });
    }
    throw outcome.error;
  }
  if (diagnostic) throw new Error(diagnostic);
  return outcome.value;
}

/**
 * Attach a diagnostic `uncapturederror` listener when supported by the GPUDevice (T1053).
 */
function isWebKitEngine(): boolean {
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
  return /AppleWebKit\//.test(ua) && !/(Chrome|Chromium|Edg|CriOS|FxiOS|OPR|Android)\b/.test(ua);
}

export function attachUncapturedErrorLogger(
  device: GPUDevice,
  onError?: (detail: string) => void,
): () => void {
  if (typeof device.addEventListener !== "function") return () => {};
  // WebKit's WebGPU worker teardown crashes WebContent when an uncapturederror listener was attached to GPUDevice.
  if (!onError && isWebKitEngine()) return () => {};
  const listener = (event: Event) => {
    const errDesc = Object.getOwnPropertyDescriptor(event, "error");
    const raw: unknown = errDesc ? errDesc.value : undefined;
    const isObj = typeof raw === "object" && raw !== null;
    const msgDesc = isObj ? Object.getOwnPropertyDescriptor(raw, "message") : undefined;
    const kind = isObj && raw.constructor?.name ? raw.constructor.name : "GPUError";
    const text = typeof msgDesc?.value === "string" ? msgDesc.value : "unknown error";
    const msg = `[WebGPU uncaptured ${kind}]: ${text}`;
    if (onError) onError(msg);
    else console.warn(msg);
  };
  device.addEventListener("uncapturederror", listener);
  return () => {
    if (typeof device.removeEventListener === "function") {
      device.removeEventListener("uncapturederror", listener);
    }
  };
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
    } catch (error) {
      console.warn(`gpu: explicit bind group layout failed (${String(error)}): falling back to auto layout`);
      this.stats.autoFallbacks += 1;
      return "auto";
    }
  }

  /** Compile a single compute pipeline with shared layout, error scopes & timing instrumentation (T1053). */
  async createPipelineAsync(
    code: string,
    constants?: Record<string, number>,
    label?: string,
  ): Promise<GPUComputePipeline> {
    const t0 = nowMs();
    const layout = this.resolveLayout(code);
    const op = label ? `pipeline "${label}"` : "compute pipeline";
    try {
      validateWorkgroupSizeLimits(code, this.device.limits, constants, label);
      const create = () =>
        this.device.createComputePipelineAsync({
          label,
          layout,
          compute: {
            module: this.device.createShaderModule({ label, code }),
            entryPoint: "main",
            constants,
          },
        });
      const pipeline = isWebKitEngine() ? await create() : await withGpuErrorScope(this.device, op, create);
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
        pipelines[idx] = await cache.createPipelineAsync(task.code, task.constants, task.label);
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

export interface GpuBufferPoolStats {
  hits: number;
  misses: number;
  hitRate: number;
  allocations: number;
  evictions: number;
  pooledCount: number;
  pooledBytes: number;
  bytesAllocated: number;
  bytesReused: number;
}

const STAGING_USAGE = 0x01 | 0x08; // GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST

/** Compute a 256-byte-aligned power-of-2 bucket size (min 256 B) for staging buffer reuse (T1055). */
export function stagingBucketSize(bytes: number): number {
  const minBytes = Math.max(256, Math.ceil(bytes / 256) * 256);
  let cap = 256;
  while (cap < minBytes && cap < 0x40000000) cap *= 2;
  return cap >= minBytes ? cap : minBytes;
}

/**
 * Reusable power-of-2 bucketed WebGPU MAP_READ staging buffer pool with hit-rate telemetry (T1055).
 * Eliminates repeated createBuffer/destroy churn across readBack and startup verification passes.
 */
export class GpuStagingBufferPool {
  private readonly device: GPUDevice;
  private readonly maxPerBucket: number;
  private readonly maxTotalBytes: number;
  private readonly buckets = new Map<number, GPUBuffer[]>();
  private hits = 0;
  private misses = 0;
  private allocations = 0;
  private evictions = 0;
  private pooledCount = 0;
  private pooledBytes = 0;
  private bytesAllocated = 0;
  private bytesReused = 0;

  constructor(device: GPUDevice, options: { maxPerBucket?: number; maxTotalBytes?: number } = {}) {
    this.device = device;
    this.maxPerBucket = Math.max(1, options.maxPerBucket ?? 2);
    this.maxTotalBytes = Math.max(256, options.maxTotalBytes ?? 32 * 1024 * 1024);
  }

  acquire(bytes: number): { buffer: GPUBuffer; capacity: number; hit: boolean } {
    const capacity = stagingBucketSize(bytes);
    const list = this.buckets.get(capacity);
    const reused = list && list.length > 0 ? list.pop() : undefined;
    if (reused) {
      this.hits += 1;
      this.pooledCount -= 1;
      this.pooledBytes -= capacity;
      this.bytesReused += capacity;
      return { buffer: reused, capacity, hit: true };
    }
    this.misses += 1;
    this.allocations += 1;
    this.bytesAllocated += capacity;
    const buffer = this.device.createBuffer({ size: capacity, usage: STAGING_USAGE });
    return { buffer, capacity, hit: false };
  }

  release(buffer: GPUBuffer, capacity: number, reusable = true): void {
    if (!reusable || capacity > this.maxTotalBytes) {
      buffer.destroy();
      this.evictions += 1;
      return;
    }
    const list = this.buckets.get(capacity) ?? [];
    if (list.length >= this.maxPerBucket || this.pooledBytes + capacity > this.maxTotalBytes) {
      buffer.destroy();
      this.evictions += 1;
      return;
    }
    list.push(buffer);
    this.buckets.set(capacity, list);
    this.pooledCount += 1;
    this.pooledBytes += capacity;
  }

  destroyAll(): void {
    for (const list of this.buckets.values()) {
      for (const buf of list) buf.destroy();
    }
    this.buckets.clear();
    this.pooledCount = 0;
    this.pooledBytes = 0;
  }

  stats(): GpuBufferPoolStats {
    const total = this.hits + this.misses;
    return {
      hits: this.hits,
      misses: this.misses,
      hitRate: total > 0 ? this.hits / total : 0,
      allocations: this.allocations,
      evictions: this.evictions,
      pooledCount: this.pooledCount,
      pooledBytes: this.pooledBytes,
      bytesAllocated: this.bytesAllocated,
      bytesReused: this.bytesReused,
    };
  }
}

const deviceStagingPools = new WeakMap<GPUDevice, GpuStagingBufferPool>();

/** Return the per-device reusable MAP_READ staging buffer pool (T1055). */
export function stagingPoolFor(device: GPUDevice): GpuStagingBufferPool {
  let pool = deviceStagingPools.get(device);
  if (!pool) {
    pool = new GpuStagingBufferPool(device);
    deviceStagingPools.set(device, pool);
  }
  return pool;
}

export type BindGroupCacheStats = {
  hits: number;
  misses: number;
  evictions: number;
  size: number;
};

export type BindGroupEntrySpec = {
  readonly binding: number;
  readonly buffer: GPUBuffer;
  readonly offset?: number;
  readonly size?: number;
};

/**
 * T1068: Per-device GPUBindGroup cache keyed by WeakMap object identity of
 * (pipeline, binding, buffer, offset, size) so inference loops perform zero
 * redundant createBindGroup() allocations.
 */
export class GpuBindGroupCache {
  private readonly device: GPUDevice;
  private readonly maxEntries: number;
  private readonly ids = new WeakMap<object, number>();
  private readonly cache = new Map<string, GPUBindGroup>();
  private nextId = 1;
  private hits = 0;
  private misses = 0;
  private evictions = 0;

  constructor(device: GPUDevice, maxEntries = 4096) {
    this.device = device;
    this.maxEntries = Math.max(1, maxEntries);
  }

  private idOf(obj: object): number {
    let id = this.ids.get(obj);
    if (id === undefined) {
      id = this.nextId++;
      this.ids.set(obj, id);
    }
    return id;
  }

  keyFor(pipeline: GPUComputePipeline, entries: readonly BindGroupEntrySpec[], groupIndex = 0): string {
    const parts: string[] = [`p${this.idOf(pipeline)}@g${groupIndex}`];
    for (const e of entries) {
      const off = e.offset ?? 0;
      const sz = e.size ?? -1;
      parts.push(`${e.binding}:${this.idOf(e.buffer)}@${off}:${sz}`);
    }
    return parts.join("|");
  }

  getOrCreate(pipeline: GPUComputePipeline, entries: readonly BindGroupEntrySpec[], groupIndex = 0): GPUBindGroup {
    const key = this.keyFor(pipeline, entries, groupIndex);
    const existing = this.cache.get(key);
    if (existing) {
      this.hits += 1;
      return existing;
    }
    this.misses += 1;
    const bg = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(groupIndex),
      entries: entries.map((e) => ({
        binding: e.binding,
        resource:
          e.offset !== undefined || e.size !== undefined
            ? { buffer: e.buffer, ...(e.offset !== undefined ? { offset: e.offset } : {}), ...(e.size !== undefined ? { size: e.size } : {}) }
            : { buffer: e.buffer },
      })),
    });
    if (this.cache.size >= this.maxEntries) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) {
        this.cache.delete(oldest);
        this.evictions += 1;
      }
    }
    this.cache.set(key, bg);
    return bg;
  }

  clear(): void {
    this.cache.clear();
  }

  stats(): BindGroupCacheStats {
    return {
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      size: this.cache.size,
    };
  }
}

const deviceBindGroupCaches = new WeakMap<GPUDevice, GpuBindGroupCache>();

/** Return the per-device GPUBindGroup cache (T1068). */
export function bindGroupCacheFor(device: GPUDevice): GpuBindGroupCache {
  let cache = deviceBindGroupCaches.get(device);
  if (!cache) {
    cache = new GpuBindGroupCache(device);
    deviceBindGroupCaches.set(device, cache);
  }
  return cache;
}

// T969.3 / T3162.2.2: shared minimal local GPU-head sanity check helpers (Python SSOT is src/python/engine/sampler.py)
export function gpuCheckArgmax(logits: ArrayLike<number>): number {
  let best = -Infinity, first = 0;
  for (let i = 0; i < logits.length; i++) if (logits[i] > best) [best, first] = [logits[i], i];
  return first;
}

export function gpuCheckFinite<L extends ArrayLike<number>>(logits: L): L {
  let best = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (Number.isNaN(logits[i])) best = NaN;
    else if (logits[i] > best) best = logits[i];
  }
  if (!Number.isFinite(best)) throw new Error(`the largest logit is ${best}: non-finite logits (T195)`);
  return logits;
}

export function gpuCheckPenalize(logits: Float32Array, history: readonly number[], penalty: number, presence = 0, written = Infinity): void {
  if (penalty === 1 && !(presence > 0)) return;
  const f = Math.fround, p = f(penalty), less = presence > 0 ? f(presence) : 0;
  const win = history.slice(-64), sampled = new Set(written > 0 ? win.slice(-Math.min(written, 64)) : []);
  for (const token of new Set(win)) {
    if (!Number.isInteger(token) || token < 0 || token >= logits.length) continue;
    const v = logits[token];
    logits[token] = f((penalty === 1 ? v : v > 0 ? f(v / p) : f(v * p)) - (sampled.has(token) ? less : 0));
  }
}

export function gpuCheckWalk(logits: ArrayLike<number>, temperature: number, topp: number, topk = 0, minp = 0) {
  if (!Number.isFinite(temperature) || temperature <= 0) throw new Error(`gpuCheckWalk: invalid temperature (${temperature})`);
  const f = Math.fround, best = logits[gpuCheckArgmax(gpuCheckFinite(logits))];
  const nucleus = topp > 0 && topp < 1, lowest = nucleus ? f(best - f(f(temperature) * f(16.118095))) : -3.4028234663852886e38, inv = f(1 / f(temperature));
  const probs: number[] = [], index: number[] = [];
  for (let i = 0; i < logits.length; i++) if (logits[i] >= lowest) { probs.push(f(f(logits[i] - best) * inv)); index.push(i); }
  const simd = probs.length - (probs.length % 4);
  for (let k = 0; k < probs.length; k++) probs[k] = probs[k] < -87 ? (k < simd ? f(Math.exp(-87)) : 0) : f(Math.exp(probs[k]));
  let total = 0, top = 0;
  for (const p of probs) { total += p; top = Math.max(top, p); }
  const cmp = (a: number, b: number) => probs[b] - probs[a] || index[a] - index[b];
  let order = probs.map((_, k) => k);
  const narrowed = topk > 0 && topk < probs.length;
  if (narrowed) { order = order.sort(cmp).slice(0, topk); total = order.reduce((s, k) => s + probs[k], 0); }
  const least = minp > 0 ? f(Math.min(f(minp), 1) * top) : 0;
  let last = order.length - 1;
  if (nucleus || narrowed) {
    const cutoff = nucleus ? Math.min(((1 - f(topp)) / (order.length > 1 ? order.length - 1 : 1)) * total, top) : 0;
    order = order.filter((k) => probs[k] >= cutoff && probs[k] >= least).sort(cmp);
    const limit = nucleus ? f(topp) * total : Infinity;
    let s = 0;
    last = order.length - 1;
    for (let k = 0; k < order.length; k++) { s += probs[order[k]]; if (s >= limit) { last = k; break; } }
  } else if (minp > 0) {
    order = order.filter((k) => probs[k] >= least);
    last = order.length - 1;
  }
  const tokens: number[] = [], cumulative: number[] = [];
  let s = 0;
  for (let k = 0; k <= last; k++) { s += probs[order[k]]; tokens.push(index[order[k]]); cumulative.push(s); }
  return { tokens, cumulative, mass: s };
}

export function gpuCheckSample(logits: ArrayLike<number>, temperature: number, topp: number, random: number, topk = 0, minp = 0): number {
  if (temperature === 0) return gpuCheckArgmax(gpuCheckFinite(logits));
  const { tokens, cumulative, mass } = gpuCheckWalk(logits, temperature, topp, topk, minp);
  const goal = random * mass;
  for (let k = 0; k < tokens.length; k++) if (cumulative[k] > goal) return tokens[k];
  return tokens[tokens.length - 1];
}
