// src/runtime/worker/reuse.ts (T1341): Model-switch reuse planner and bounded tokenizer
// byte cache for skipping redundant Pyodide, WASM kernel, WASM memory, and tokenizer reloads.

export interface ModelSwitchState {
  pyodideLoaded: boolean;
  kernelsCompiled: boolean;
  backend: "cpu" | "webgpu";
  shared: boolean;
  wide: boolean;
  memoryMaxBytes: number;
  requiredBytes: number;
  tokenizerKey?: string;
}

export interface ModelSwitchReusePlan {
  skipPyodideInit: boolean;
  skipWasmKernelCompile: boolean;
  skipWasmMemoryAlloc: boolean;
  skipTokenizerReload: boolean;
  reasons: string[];
}

/**
 * Determine which runtime subsystems can be reused without re-initialization
 * when switching from `prev` to `next` model configuration.
 */
export function planModelSwitchReuse(
  prev: ModelSwitchState | null,
  next: ModelSwitchState,
): ModelSwitchReusePlan {
  const reasons: string[] = [];
  if (!prev) {
    return {
      skipPyodideInit: false,
      skipWasmKernelCompile: false,
      skipWasmMemoryAlloc: false,
      skipTokenizerReload: false,
      reasons: ["cold-start"],
    };
  }

  const skipPyodideInit = prev.pyodideLoaded;
  if (skipPyodideInit) reasons.push("pyodide-singleton-reused");

  const skipWasmKernelCompile = prev.kernelsCompiled && prev.backend === next.backend;
  if (skipWasmKernelCompile) reasons.push("wasm-kernels-reused");

  const skipWasmMemoryAlloc =
    prev.shared === next.shared &&
    prev.wide === next.wide &&
    next.requiredBytes > 0 &&
    next.requiredBytes <= prev.memoryMaxBytes;
  if (skipWasmMemoryAlloc) reasons.push("wasm-memory-reused");

  const skipTokenizerReload =
    Boolean(prev.tokenizerKey) &&
    Boolean(next.tokenizerKey) &&
    prev.tokenizerKey === next.tokenizerKey;
  if (skipTokenizerReload) reasons.push("tokenizer-reused");

  return {
    skipPyodideInit,
    skipWasmKernelCompile,
    skipWasmMemoryAlloc,
    skipTokenizerReload,
    reasons,
  };
}

/** Bounded LRU cache for converted tokenizer binary blobs shared across same-family switches. */
export class TokenizerBytesCache {
  private readonly entries = new Map<string, Uint8Array>();
  private totalBytes = 0;
  private readonly maxEntries: number;
  private readonly maxBytes: number;

  constructor(maxEntries = 4, maxBytes = 32 * 1024 * 1024) {
    this.maxEntries = Math.max(1, maxEntries);
    this.maxBytes = Math.max(1024, maxBytes);
  }

  get(key: string): Uint8Array | undefined {
    const hit = this.entries.get(key);
    if (!hit) return undefined;
    // Refresh LRU order
    this.entries.delete(key);
    this.entries.set(key, hit);
    return hit;
  }

  set(key: string, bytes: Uint8Array): boolean {
    if (bytes.byteLength > this.maxBytes) return false;
    const prev = this.entries.get(key);
    if (prev) {
      this.totalBytes -= prev.byteLength;
      this.entries.delete(key);
    }
    while (
      this.entries.size >= this.maxEntries ||
      this.totalBytes + bytes.byteLength > this.maxBytes
    ) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) break;
      const oldest = this.entries.get(oldestKey);
      if (oldest) this.totalBytes -= oldest.byteLength;
      this.entries.delete(oldestKey);
    }
    this.entries.set(key, bytes);
    this.totalBytes += bytes.byteLength;
    return true;
  }

  size(): number {
    return this.entries.size;
  }

  bytes(): number {
    return this.totalBytes;
  }

  clear(): void {
    this.entries.clear();
    this.totalBytes = 0;
  }
}
