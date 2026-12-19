// forward/memory-policy.ts (T3160.2.1): pure memory budget, KV-Q8 policy, WASM32/64 fit/pressure,
// grow-fallback planning, and leak-tracking helpers mirrored by src/python/engine/memory_opfs_plan.py.
// Re-exported verbatim by src/runtime/forward/memory.ts.

import { CONTROL_BYTES } from "../jobs.ts";

export const PAGE = 65536;
export const PAGES_32 = 65536;
export const PAGES_64 = 262144;

export const align = (n: number, to = 64) => Math.ceil(n / to) * to;

/** Whether a checkpoint of size bytes and the forward pass after it (footprint) pass the 4 GiB of a 32-bit memory. */
export const needsWide = (size: number, after: number) =>
  !Number.isFinite(size) || !Number.isFinite(after) || size < 0 || after < 0 || CONTROL_BYTES + size + after > PAGES_32 * PAGE;

/** T129 (7): whether they pass even a 64-bit memory (16 GiB here, Chrome's): no memory holds such a model. */
export const pastWide = (size: number, after: number) =>
  !Number.isFinite(size) || !Number.isFinite(after) || size < 0 || after < 0 || CONTROL_BYTES + size + after > PAGES_64 * PAGE;

/** T133: the dtype of a model converted with none asked for, from its int8 size and what the forward pass puts after it. */
export const automaticDtype = (int8: number, after: number, wide: boolean) => (wide || !needsWide(int8, after) ? "int8" : "int6");

/** T840.2: resident Wasm RAM bytes when inactive MoE experts stay on OPFS and active experts use an LRU cache. */
export function moeOffloadResidentBytes(totalBytes: number, expertBytes: number, cacheBudgetBytes: number): number {
  const clampedExpert = Math.max(0, Math.min(expertBytes, totalBytes));
  return Math.max(0, totalBytes - clampedExpert) + Math.max(0, cacheBudgetBytes);
}

export type MemoryGrowFallbackPlan = {
  readonly currentThreads: number;
  readonly nextThreads: number;
  readonly canReduceThreads: boolean;
  readonly currentMiB: number;
  readonly requestedMiB: number;
  readonly exceedsMaximum: boolean;
  readonly notice: string;
};

/** T1103: Compute safe thread-count reduction and diagnostic message when WebAssembly.Memory.grow fails with OOM. */
export function planMemoryGrowFallback(input: {
  currentThreads: number;
  currentPages: number;
  requestedPages: number;
  maxPages?: number;
  wide?: boolean;
}): MemoryGrowFallbackPlan {
  const curThreads = Math.max(1, Math.floor(input.currentThreads));
  const nextThreads = curThreads > 1 ? Math.max(1, Math.floor(curThreads / 2)) : 1;
  const canReduceThreads = curThreads > 1;
  const currentMiB = Math.round(((input.currentPages * PAGE) / (1024 * 1024)) * 10) / 10;
  const requestedMiB = Math.round(((input.requestedPages * PAGE) / (1024 * 1024)) * 10) / 10;
  const exceedsMaximum = input.maxPages !== undefined && input.currentPages + input.requestedPages > input.maxPages;
  const mode = input.wide ? "wasm64" : "wasm32";
  const action = canReduceThreads
    ? `reducing helper threads ${curThreads} -> ${nextThreads}`
    : "running single-threaded; close other tabs or choose a smaller model/context";
  const notice = `WebAssembly memory.grow (${mode}) failed at ${currentMiB} MiB (+${requestedMiB} MiB requested): ${action}.`;
  return {
    currentThreads: curThreads,
    nextThreads,
    canReduceThreads,
    currentMiB,
    requestedMiB,
    exceedsMaximum,
    notice,
  };
}

export type KvCacheMode = "fp32" | "fp16" | "q8_0";

export type KvQ8Thresholds = {
  /** WebGPU maxBufferSize below this (1024 MiB) triggers low-memory Q8_0 KV preference. */
  readonly lowMaxBufferBytes: number;
  /** navigator.deviceMemory (GiB) at or below this triggers low-memory Q8_0 KV preference. */
  readonly lowDeviceMemoryGiB: number;
  /** Context length at or above this triggers long-context Q8_0 KV preference. */
  readonly longContextSeqLen: number;
  /** Projected FP16 KV cache bytes at or above this (128 MiB) triggers Q8_0 KV preference. */
  readonly highFp16KvBytes: number;
};

export const KV_Q8_THRESHOLDS: KvQ8Thresholds = {
  lowMaxBufferBytes: 1024 * 1024 * 1024,
  lowDeviceMemoryGiB: 4,
  longContextSeqLen: 4096,
  highFp16KvBytes: 128 * 1024 * 1024,
};

export type KvQ8PolicyInput = {
  nLayers: number;
  nKvHeads: number;
  headSize: number;
  seqLen: number;
  maxBufferSize?: number | null;
  deviceMemoryGiB?: number | null;
  forceKvMode?: KvCacheMode;
  thresholds?: Partial<KvQ8Thresholds>;
};

export type KvQ8Decision = {
  useQ8: boolean;
  mode: KvCacheMode;
  reason: string;
  fp16Bytes: number;
  q8Bytes: number;
  savedBytes: number;
};

/** Exact K+V bytes for a model configuration under FP32, FP16, or block-32 Q8_0. */
export function kvBytesForMode(
  nLayers: number,
  nKvHeads: number,
  headSize: number,
  seqLen: number,
  mode: KvCacheMode,
): number {
  for (const [name, v] of [["nLayers", nLayers], ["nKvHeads", nKvHeads], ["headSize", headSize], ["seqLen", seqLen]] as const) {
    if (!Number.isFinite(v) || v < 0) throw new Error(`kvBytesForMode: invalid ${name} (${v})`);
  }
  const perVec = mode === "fp32" ? headSize * 4 : mode === "fp16" ? headSize * 2 : Math.ceil(headSize / 32) * 34;
  return 2 * nLayers * nKvHeads * seqLen * perVec;
}

export type HybridKvMemorySpec = {
  layerKinds: readonly string[];
  nKvHeads: number;
  headSize: number;
  seqLen: number;
  mode: KvCacheMode;
  layerWindows?: readonly number[];
  recurrentStateBytes?: number;
};

export type HybridKvMemoryBreakdown = {
  totalLayers: number;
  attendingLayers: number;
  constantMemoryLayers: number;
  kvBytes: number;
  kvBytesPerToken: number;
  recurrentStateBytes: number;
  totalBytes: number;
};

/** Exact KV cache + O(1) recurrent state bytes for hybrid Attention + RNN/SSM/Conv models (T1190). */
export function hybridKvMemoryBytes(spec: HybridKvMemorySpec): HybridKvMemoryBreakdown {
  const recurrentStateBytes = spec.recurrentStateBytes ?? 0;
  for (const [name, v] of [
    ["nKvHeads", spec.nKvHeads],
    ["headSize", spec.headSize],
    ["seqLen", spec.seqLen],
    ["recurrentStateBytes", recurrentStateBytes],
  ] as const) {
    if (!Number.isFinite(v) || v < 0) throw new Error(`hybridKvMemoryBytes: invalid ${name} (${v})`);
  }
  if (spec.layerWindows && spec.layerWindows.length !== spec.layerKinds.length) {
    throw new Error("hybridKvMemoryBytes: layerWindows length must match layerKinds");
  }
  const perVec =
    spec.mode === "fp32"
      ? spec.headSize * 4
      : spec.mode === "fp16"
        ? spec.headSize * 2
        : spec.headSize > 0
          ? Math.ceil(spec.headSize / 32) * 34
          : 0;
  const bytesPerLayerToken = 2 * spec.nKvHeads * perVec;
  let attendingLayers = 0;
  let constantMemoryLayers = 0;
  let kvBytes = 0;
  let unboundedAttendingLayers = 0;

  for (let i = 0; i < spec.layerKinds.length; i++) {
    if (spec.layerKinds[i] === "attention") {
      attendingLayers++;
      const win = spec.layerWindows ? spec.layerWindows[i] : 0;
      if (!Number.isFinite(win) || win < 0) {
        throw new Error(`hybridKvMemoryBytes: invalid window (${win}) at layer ${i}`);
      }
      const effectiveLen = win > 0 ? Math.min(spec.seqLen, win) : spec.seqLen;
      if (win === 0) unboundedAttendingLayers++;
      kvBytes += bytesPerLayerToken * effectiveLen;
    } else {
      constantMemoryLayers++;
    }
  }

  return {
    totalLayers: spec.layerKinds.length,
    attendingLayers,
    constantMemoryLayers,
    kvBytes,
    kvBytesPerToken: unboundedAttendingLayers * bytesPerLayerToken,
    recurrentStateBytes,
    totalBytes: kvBytes + recurrentStateBytes,
  };
}

/** Decide whether to automatically enable Q8_0 KV cache for low-memory devices or long contexts. */
export function shouldUseKvQ8_0(opts: KvQ8PolicyInput): KvQ8Decision {
  const fp16Bytes = kvBytesForMode(opts.nLayers, opts.nKvHeads, opts.headSize, opts.seqLen, "fp16");
  const q8Bytes = kvBytesForMode(opts.nLayers, opts.nKvHeads, opts.headSize, opts.seqLen, "q8_0");
  const savedBytes = Math.max(0, fp16Bytes - q8Bytes);

  if (opts.forceKvMode === "q8_0") {
    return { useQ8: true, mode: "q8_0", reason: "forced-q8_0", fp16Bytes, q8Bytes, savedBytes };
  }
  if (opts.forceKvMode === "fp16" || opts.forceKvMode === "fp32") {
    return { useQ8: false, mode: opts.forceKvMode, reason: `forced-${opts.forceKvMode}`, fp16Bytes, q8Bytes, savedBytes };
  }

  const lowMaxBufferBytes = opts.thresholds?.lowMaxBufferBytes ?? KV_Q8_THRESHOLDS.lowMaxBufferBytes;
  const lowDeviceMemoryGiB = opts.thresholds?.lowDeviceMemoryGiB ?? KV_Q8_THRESHOLDS.lowDeviceMemoryGiB;
  const longContextSeqLen = opts.thresholds?.longContextSeqLen ?? KV_Q8_THRESHOLDS.longContextSeqLen;
  const highFp16KvBytes = opts.thresholds?.highFp16KvBytes ?? KV_Q8_THRESHOLDS.highFp16KvBytes;

  if (opts.headSize < 32 || opts.headSize % 32 !== 0) {
    return { useQ8: false, mode: "fp16", reason: `head-size-not-block32 (${opts.headSize})`, fp16Bytes, q8Bytes, savedBytes };
  }
  if (typeof opts.maxBufferSize === "number" && Number.isFinite(opts.maxBufferSize) && opts.maxBufferSize > 0 && opts.maxBufferSize < lowMaxBufferBytes) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `low-max-buffer (${Math.round(opts.maxBufferSize / (1024 * 1024))} MiB < ${Math.round(lowMaxBufferBytes / (1024 * 1024))} MiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (typeof opts.deviceMemoryGiB === "number" && Number.isFinite(opts.deviceMemoryGiB) && opts.deviceMemoryGiB > 0 && opts.deviceMemoryGiB <= lowDeviceMemoryGiB) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `low-device-memory (${opts.deviceMemoryGiB} GiB <= ${lowDeviceMemoryGiB} GiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (opts.seqLen >= longContextSeqLen) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `long-context (${opts.seqLen} >= ${longContextSeqLen})`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (fp16Bytes >= highFp16KvBytes) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `high-kv-footprint (${Math.round(fp16Bytes / (1024 * 1024))} MiB >= ${Math.round(highFp16KvBytes / (1024 * 1024))} MiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  return { useQ8: false, mode: "fp16", reason: "within-fp16-budget", fp16Bytes, q8Bytes, savedBytes };
}

/** T1325: Resource kind tracked during model-switch allocation/release leak checks. */
export type MemoryResourceKind = "wasm" | "sab" | "gpu";

export type ResourceLeakSnapshot = {
  liveCount: number;
  liveBytes: number;
  peakBytes: number;
  peakLiveCount: number;
  releasedBeforeReallocViolations: number;
  byKind: Record<MemoryResourceKind, number>;
};

/**
 * T1325: Deterministic allocation & release sequence tracker for verifying zero resource leaks
 * and bounded peak memory across repeated model switches.
 */
export function createMemoryLeakTracker() {
  const live = new Map<string, { kind: MemoryResourceKind; bytes: number }>();
  let liveBytes = 0;
  let peakBytes = 0;
  let peakLiveCount = 0;
  let releasedBeforeReallocViolations = 0;

  return {
    allocate(id: string, kind: MemoryResourceKind, bytes: number) {
      if (!Number.isFinite(bytes) || bytes < 0) throw new Error(`allocate: invalid bytes (${bytes})`);
      if (live.has(id)) releasedBeforeReallocViolations += 1;
      live.set(id, { kind, bytes });
      liveBytes = 0;
      for (const entry of live.values()) liveBytes += entry.bytes;
      if (liveBytes > peakBytes) peakBytes = liveBytes;
      if (live.size > peakLiveCount) peakLiveCount = live.size;
    },
    release(id: string): boolean {
      const existing = live.get(id);
      if (!existing) return false;
      live.delete(id);
      liveBytes -= existing.bytes;
      return true;
    },
    snapshot(): ResourceLeakSnapshot {
      const byKind: Record<MemoryResourceKind, number> = { wasm: 0, sab: 0, gpu: 0 };
      for (const entry of live.values()) byKind[entry.kind] += 1;
      return {
        liveCount: live.size,
        liveBytes,
        peakBytes,
        peakLiveCount,
        releasedBeforeReallocViolations,
        byKind,
      };
    },
  };
}

/** T1782: Common 32-bit WASM heap ceilings (2 GiB mobile/restricted tabs, 4 GiB spec max) and safety headroom. */
export const WASM32_HEAP_LIMIT_2G = 2 * 1024 * 1024 * 1024;
export const WASM32_HEAP_LIMIT_4G = PAGES_32 * PAGE;
export const WASM32_SAFETY_HEADROOM = 128 * 1024 * 1024;

export type Wasm32FitStatus = "ok" | "near_limit" | "exceeds_limit";

export type Wasm32FitOptions = {
  limitBytes?: number;
  headroomBytes?: number;
  hasMemory64?: boolean;
  shared?: boolean;
};

export type Wasm32FitResult = {
  status: Wasm32FitStatus;
  fits: boolean;
  requiredBytes: number;
  limitBytes: number;
  remainingBytes: number;
  headroomBytes: number;
  message: string | null;
};

/** T1782: Pre-flight 32-bit WASM heap accommodation check near 2 GiB / 4 GiB ceilings. */
export function checkWasm32HeapFit(size: number, after: number, opts: Wasm32FitOptions = {}): Wasm32FitResult {
  if (!Number.isFinite(size) || size < 0) throw new Error(`checkWasm32HeapFit: invalid checkpoint size (${size})`);
  if (!Number.isFinite(after) || after < 0) throw new Error(`checkWasm32HeapFit: invalid forward footprint (${after})`);
  const limitBytes = opts.limitBytes ?? WASM32_HEAP_LIMIT_4G;
  const headroomBytes = opts.headroomBytes ?? WASM32_SAFETY_HEADROOM;
  if (!Number.isFinite(limitBytes) || limitBytes <= 0) throw new Error(`checkWasm32HeapFit: invalid limitBytes (${limitBytes})`);
  if (!Number.isFinite(headroomBytes) || headroomBytes < 0) throw new Error(`checkWasm32HeapFit: invalid headroomBytes (${headroomBytes})`);
  const baseBytes = opts.shared ? CONTROL_BYTES : 64;
  const requiredBytes = baseBytes + size + after;
  const remainingBytes = limitBytes - requiredBytes;
  const gib = (bytes: number) => (bytes / (1024 ** 3)).toFixed(2);
  const mib = (bytes: number) => Math.max(0, Math.round(bytes / (1024 ** 2)));

  if (requiredBytes > limitBytes) {
    const hint = opts.hasMemory64
      ? "Use a 64-bit WebAssembly memory or choose a smaller / more quantized model."
      : "Choose a smaller or more quantized model (such as int6/Q4_K), or switch to a browser with 64-bit WebAssembly memory (Chrome or Firefox).";
    return {
      status: "exceeds_limit",
      fits: false,
      requiredBytes,
      limitBytes,
      remainingBytes,
      headroomBytes,
      message: `This model needs ${gib(requiredBytes)} GiB, which exceeds the ${gib(limitBytes)} GiB 32-bit WebAssembly heap limit. ${hint}`,
    };
  }
  if (remainingBytes < headroomBytes) {
    return {
      status: "near_limit",
      fits: true,
      requiredBytes,
      limitBytes,
      remainingBytes,
      headroomBytes,
      message: `memory: ${gib(requiredBytes)} GiB is within ${mib(remainingBytes)} MiB of the ${gib(limitBytes)} GiB 32-bit WebAssembly heap limit (recommended safety margin: ${mib(headroomBytes)} MiB); tab instability or OOM may occur.`,
    };
  }
  return {
    status: "ok",
    fits: true,
    requiredBytes,
    limitBytes,
    remainingBytes,
    headroomBytes,
    message: null,
  };
}

/** T1783: 64-bit WASM (memory64) OS physical RAM pressure thresholds and safety warnings. */
export const WASM64_HEAP_LIMIT = PAGES_64 * PAGE;
export const WASM64_RAM_WARN_RATIO = 0.65;
export const WASM64_RAM_CRITICAL_RATIO = 0.85;
export const WASM64_MIN_OS_RESERVE = 1536 * 1024 * 1024;

export type Wasm64PressureLevel = "safe" | "warn" | "critical" | "exceeds_limit";

export type Wasm64PressureOptions = {
  deviceMemoryGiB?: number | null;
  shared?: boolean;
  warnRatio?: number;
  criticalRatio?: number;
  minOsReserveBytes?: number;
};

export type Wasm64PressureResult = {
  level: Wasm64PressureLevel;
  requiredBytes: number;
  deviceMemoryBytes: number | null;
  ratio: number | null;
  headroomBytes: number | null;
  message: string | null;
};

/** T1783: Evaluate OS physical memory pressure when loading a model on 64-bit WASM (memory64). */
export function checkWasm64MemoryPressure(size: number, after: number, opts: Wasm64PressureOptions = {}): Wasm64PressureResult {
  if (!Number.isFinite(size) || size < 0) throw new Error(`checkWasm64MemoryPressure: invalid checkpoint size (${size})`);
  if (!Number.isFinite(after) || after < 0) throw new Error(`checkWasm64MemoryPressure: invalid forward footprint (${after})`);
  const warnRatio = opts.warnRatio ?? WASM64_RAM_WARN_RATIO;
  const criticalRatio = opts.criticalRatio ?? WASM64_RAM_CRITICAL_RATIO;
  const minOsReserveBytes = opts.minOsReserveBytes ?? WASM64_MIN_OS_RESERVE;
  if (!Number.isFinite(warnRatio) || warnRatio <= 0 || warnRatio > 1) {
    throw new Error(`checkWasm64MemoryPressure: invalid warnRatio (${warnRatio})`);
  }
  if (!Number.isFinite(criticalRatio) || criticalRatio < warnRatio || criticalRatio > 1) {
    throw new Error(`checkWasm64MemoryPressure: invalid criticalRatio (${criticalRatio})`);
  }
  if (!Number.isFinite(minOsReserveBytes) || minOsReserveBytes < 0) {
    throw new Error(`checkWasm64MemoryPressure: invalid minOsReserveBytes (${minOsReserveBytes})`);
  }

  const baseBytes = opts.shared ? CONTROL_BYTES : 64;
  const requiredBytes = baseBytes + size + after;
  const gib = (bytes: number) => (bytes / (1024 ** 3)).toFixed(2);
  const rawDev = opts.deviceMemoryGiB;
  const hasDev = typeof rawDev === "number" && Number.isFinite(rawDev) && rawDev > 0;
  const deviceMemoryBytes = hasDev ? rawDev * (1024 ** 3) : null;
  const ratio = deviceMemoryBytes !== null ? requiredBytes / deviceMemoryBytes : null;
  const headroomBytes = deviceMemoryBytes !== null ? deviceMemoryBytes - requiredBytes : null;

  if (requiredBytes > WASM64_HEAP_LIMIT) {
    return {
      level: "exceeds_limit",
      requiredBytes,
      deviceMemoryBytes,
      ratio,
      headroomBytes,
      message: `memory64: ${gib(requiredBytes)} GiB exceeds the ${gib(WASM64_HEAP_LIMIT)} GiB 64-bit WebAssembly page limit.`,
    };
  }
  if (deviceMemoryBytes !== null && ratio !== null && headroomBytes !== null) {
    const pct = Math.round(ratio * 100);
    if (ratio >= criticalRatio || headroomBytes < minOsReserveBytes) {
      return {
        level: "critical",
        requiredBytes,
        deviceMemoryBytes,
        ratio,
        headroomBytes,
        message: `memory64: critical OS RAM pressure — model needs ${gib(requiredBytes)} GiB (${pct}% of reported ${gib(deviceMemoryBytes)} GiB RAM, leaving ${gib(Math.max(0, headroomBytes))} GiB); high risk of OS swap thrashing or tab OOM kill.`,
      };
    }
    if (ratio >= warnRatio) {
      return {
        level: "warn",
        requiredBytes,
        deviceMemoryBytes,
        ratio,
        headroomBytes,
        message: `memory64: model needs ${gib(requiredBytes)} GiB (${pct}% of reported ${gib(deviceMemoryBytes)} GiB RAM); close other tabs or use a smaller quantized model if the device slows down.`,
      };
    }
    return { level: "safe", requiredBytes, deviceMemoryBytes, ratio, headroomBytes, message: null };
  }
  if (requiredBytes > WASM32_HEAP_LIMIT_4G) {
    return {
      level: "warn",
      requiredBytes,
      deviceMemoryBytes: null,
      ratio: null,
      headroomBytes: null,
      message: `memory64: model needs ${gib(requiredBytes)} GiB (>4 GiB) and device RAM is unreported; at least 8 GiB physical RAM is recommended.`,
    };
  }
  return { level: "safe", requiredBytes, deviceMemoryBytes: null, ratio: null, headroomBytes: null, message: null };
}
