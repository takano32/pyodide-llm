// tests/unit/runtime-test-fixtures.ts (T3157.4.2)
// Shared typed mock/stub/fixture builders and test helpers extracted from:
//   - tests/runtime/kept-check.ts (fake OPFS handles, browser environment, sparse sync handle)
//   - tests/worker/worker-check.ts (buffer writers, range/stream helpers, watchdog, check reporter)
//   - tests/runtime/extensions-dispatch-check.ts (deterministic PRNG, synthetic plan, forward runner,
//     fake GPUDevice/buffer/pipeline/encoder builders, in-memory ExpertLruCache room)
//
// Strictly typed: 0 `any`, 0 non-null assertions (`!`), 0 `as` casts.
import { createForward } from "../../src/runtime/forward.ts";
import { cacheStorage } from "../fakes/cache.ts";
import type { Plan, Tensor } from "../../src/runtime/contracts/plan.ts";

// ---------------------------------------------------------------------------
// 1. Common test helpers
// ---------------------------------------------------------------------------

/** Simple check counter and logger compatible with node check scripts. */
export function createCheckReporter(prefix: string) {
  let passed = 0;
  return {
    ok(line: string) {
      passed += 1;
      console.log(`ok: ${line}`);
    },
    count() {
      return passed;
    },
    done() {
      console.log(`${prefix}: ${passed} checks passed`);
    },
  };
}

/** Deterministic LCG PRNG returning values centered around 0 in [-0.2, 0.2). */
export function detRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0x100000000 - 0.5) * 0.4;
  };
}

/** Maximum absolute elementwise difference between two numeric arrays. */
export function maxDiff(a: readonly number[], b: readonly number[]): number {
  let d = 0;
  for (let i = 0; i < a.length; i += 1) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

/** Unref'd watchdog timer that exits if an async check hangs. */
export function installHangWatchdog(label: string, timeoutMs = 180_000): void {
  const timer = setTimeout(() => {
    console.error(`${label}: still waiting after ${timeoutMs / 1000} s`);
    process.exit(1);
  }, timeoutMs);
  timer.unref();
}

/** Build a slice reader function `(a, b) => bytes.slice(a, b)`. */
export function byteSlicer(bytes: Uint8Array): (a: number, b: number) => Uint8Array {
  return (a: number, b: number) => bytes.slice(a, b);
}

// ---------------------------------------------------------------------------
// 2. Fake OPFS handles & browser storage environment (for kept-check.ts)
// ---------------------------------------------------------------------------

export class OpfsFile {
  bytes: Uint8Array;
  open: boolean;
  constructor() {
    this.bytes = new Uint8Array(0);
    this.open = false;
  }
}

export interface OpfsSyncHandle {
  read(data: Uint8Array, opts: { at: number }): number;
  getSize(): number;
  truncate(n: number): void;
  write(data: Uint8Array, opts: { at: number }): number;
  flush(): void;
  close(): void;
}

export class OpfsFileHandle {
  file: OpfsFile;
  limit: { bytes: number };
  constructor(file: OpfsFile, limit: { bytes: number }) {
    this.file = file;
    this.limit = limit;
  }
  async getFile() {
    const bytes = this.file.bytes;
    return {
      size: bytes.length,
      slice: (a?: number, b?: number) => ({
        arrayBuffer: async () => bytes.slice(a, b).buffer,
      }),
      text: async () => new TextDecoder().decode(bytes),
      arrayBuffer: async () => bytes.slice().buffer,
    };
  }
  async createSyncAccessHandle(): Promise<OpfsSyncHandle> {
    const file = this.file;
    const limit = this.limit;
    if (file.open) {
      throw new Error("NoModificationAllowedError: the file has a sync access handle open");
    }
    file.open = true;
    return {
      read(data: Uint8Array, { at }: { at: number }) {
        if (!file.open) throw new Error("InvalidStateError: closed");
        const got = file.bytes.subarray(at, at + data.length);
        data.set(got);
        return got.length;
      },
      getSize() {
        return file.bytes.length;
      },
      truncate(n: number) {
        file.bytes = file.bytes.slice(0, n);
      },
      write(data: Uint8Array, { at }: { at: number }) {
        const end = at + data.length;
        if (end > limit.bytes) throw new Error("QuotaExceededError");
        if (end > file.bytes.length) {
          const grown = new Uint8Array(end);
          grown.set(file.bytes);
          file.bytes = grown;
        }
        file.bytes.set(data, at);
        return data.length;
      },
      flush() {},
      close() {
        file.open = false;
      },
    };
  }
}

export class OpfsDirectoryHandle {
  children: Map<string, OpfsFile | OpfsDirectoryHandle>;
  limit: { bytes: number };
  constructor(limit: { bytes: number }) {
    this.children = new Map();
    this.limit = limit;
  }
  async getDirectoryHandle(name: string, { create = false } = {}): Promise<OpfsDirectoryHandle> {
    let entry = this.children.get(name);
    if (!entry) {
      if (!create) throw new Error("NotFoundError");
      entry = new OpfsDirectoryHandle(this.limit);
      this.children.set(name, entry);
    }
    if (!(entry instanceof OpfsDirectoryHandle)) throw new Error("TypeMismatchError");
    return entry;
  }
  async getFileHandle(name: string, { create = false } = {}): Promise<OpfsFileHandle> {
    let entry = this.children.get(name);
    if (!entry) {
      if (!create) throw new Error("NotFoundError");
      entry = new OpfsFile();
      this.children.set(name, entry);
    }
    if (!(entry instanceof OpfsFile)) throw new Error("TypeMismatchError");
    return new OpfsFileHandle(entry, this.limit);
  }
  async removeEntry(name: string): Promise<void> {
    const child = this.children.get(name);
    const busy = (entry: OpfsFile | OpfsDirectoryHandle | undefined): boolean =>
      entry instanceof OpfsDirectoryHandle
        ? [...entry.children.values()].some(busy)
        : Boolean(entry?.open);
    if (busy(child)) throw new Error("NoModificationAllowedError: a file in it is open");
    if (!this.children.delete(name)) throw new Error("NotFoundError");
  }
  async *entries(): AsyncGenerator<[string, OpfsDirectoryHandle]> {
    for (const [name, child] of this.children) {
      if (child instanceof OpfsDirectoryHandle) yield [name, child];
    }
  }
}

/** Set globalThis.navigator.storage.getDirectory to a custom implementation. */
export function setNavigatorGetDirectory(getDirectory: () => Promise<unknown>): void {
  Object.defineProperty(globalThis, "navigator", {
    value: { storage: { getDirectory } },
    configurable: true,
  });
}

/** Install fake OPFS + Cache API globals for Node tests of src/runtime/kept.ts. */
export function installOpfsBrowser({ opfs = true, room = Infinity } = {}) {
  const limit = { bytes: room };
  const root = new OpfsDirectoryHandle(limit);
  const { caches, map } = cacheStorage();
  Object.defineProperty(globalThis, "self", {
    value: { location: { origin: "https://example.test" } },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "caches", {
    value: caches,
    configurable: true,
    writable: true,
  });
  setNavigatorGetDirectory(
    opfs ? async () => root : async () => { throw new Error("no OPFS"); },
  );
  Object.defineProperty(globalThis, "FileSystemFileHandle", {
    value: opfs ? OpfsFileHandle : undefined,
    configurable: true,
    writable: true,
  });
  return { root, cache: { map } };
}

/** Reassemble all streamed parts from an openKept() result into one Uint8Array. */
export async function readKeptBytes(found: {
  manifest: { bytes: number };
  parts(): AsyncIterable<Uint8Array>;
}): Promise<Uint8Array> {
  const out = new Uint8Array(found.manifest.bytes);
  let at = 0;
  for await (const part of found.parts()) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** In-memory sparse sync access handle supporting 64-bit offsets past 4 GiB. */
export function createSparseSyncHandle(sizeAfterWrite: number) {
  const pages = new Map<number, Uint8Array>();
  const handle: OpfsSyncHandle = {
    write(data: Uint8Array, opts: { at: number }) {
      pages.set(opts.at, data.slice());
      return data.length;
    },
    read(out: Uint8Array, opts: { at: number }) {
      const saved = pages.get(opts.at);
      if (!saved) return 0;
      out.set(saved.subarray(0, out.length));
      return Math.min(out.length, saved.length);
    },
    truncate() {},
    flush() {},
    close() {},
    getSize() {
      return sizeAfterWrite;
    },
  };
  return { pages, handle };
}

// ---------------------------------------------------------------------------
// 3. Worker / stream / Range fetch helpers (for worker-check.ts)
// ---------------------------------------------------------------------------

/** Random-access byte sink used with context.download().into(write). */
export function createBufferWriter(totalBytes: number) {
  const into = new Uint8Array(totalBytes);
  return {
    into,
    write: (offset: number, chunk: Uint8Array) => into.set(chunk, offset),
  };
}

/** Sequential byte sink used with context.inOrder(). */
export function createSequentialWriter(totalBytes: number) {
  const into = new Uint8Array(totalBytes);
  let cursor = 0;
  return {
    into,
    feed: (bytes: Uint8Array) => {
      into.set(bytes, cursor);
      cursor += bytes.length;
    },
    at: () => cursor,
  };
}

/** Wrap a ReadableStream<Uint8Array> to count bytes actually pulled by a consumer. */
export function createCountedBodyStream(whole: ReadableStream<Uint8Array>) {
  let read = 0;
  const reader = whole.getReader();
  const stream = new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        const { done, value } = await reader.read();
        if (done) return controller.close();
        read += value.length;
        controller.enqueue(value);
      },
      cancel: (reason) => reader.cancel(reason),
    },
    { highWaterMark: 0 },
  );
  return { stream, bytesRead: () => read };
}

/** Create a 206 Partial Content Range response handler over a virtual byte stream. */
export function createRangeResponder(
  getSize: () => number,
  bodyFn: (from: number, end: number, opts: { signal?: AbortSignal; delay?: number }) => ReadableStream<Uint8Array>,
) {
  return (init: { headers: { Range?: string }; signal?: AbortSignal }, { delay = 0 } = {}) => {
    const size = getSize();
    const match = /bytes=(\d+)-(\d+)/.exec(init.headers.Range ?? "");
    if (!match) throw new Error("no Range");
    const from = Number(match[1]);
    const to = Number(match[2]);
    const end = Math.min(size, to + 1);
    return new Response(bodyFn(from, end, { signal: init.signal, delay }), {
      status: 206,
      headers: { "Content-Range": `bytes ${from}-${end - 1}/${size}` },
    });
  };
}

// ---------------------------------------------------------------------------
// 4. Synthetic Plan, Forward runner & fake GPUDevice/buffers (extensions-dispatch-check.ts)
// ---------------------------------------------------------------------------

/** Build a tiny deterministic llama Plan + weight buffer with optional extensions. */
export function buildSyntheticPlan(
  opts: {
    moe?: Plan["moe"];
    sparse_attn?: Plan["sparse_attn"];
    gated_residual?: Plan["gated_residual"];
    ngram_ple?: Plan["ngram_ple"];
  } = {},
) {
  const dim = 32;
  const hidden = 64;
  const nLayers = 2;
  const nHeads = 4;
  const nKvHeads = 2;
  const headSize = dim / nHeads;
  const kvDim = nKvHeads * headSize;
  const vocab = 64;
  const seqLen = 16;
  const rand = detRand(12345);

  const chunks: Float32Array[] = [];
  const tensors: Record<string, Tensor> = {};
  let offset = 0;

  const addF32 = (name: string, shape: number[], fill?: (i: number) => number) => {
    const count = shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i += 1) arr[i] = fill ? fill(i) : rand();
    tensors[name] = { kind: "f32", offset, shape, group: 0, scales: 0 };
    chunks.push(arr);
    offset += arr.byteLength;
  };

  addF32("token_embedding_table", [vocab, dim]);
  addF32("rms_att_weight", [nLayers, dim], () => 1.0);
  addF32("wq", [nLayers, dim, dim]);
  addF32("wk", [nLayers, kvDim, dim]);
  addF32("wv", [nLayers, kvDim, dim]);
  addF32("wo", [nLayers, dim, dim]);
  addF32("rms_ffn_weight", [nLayers, dim], () => 1.0);
  addF32("w1", [nLayers, hidden, dim]);
  addF32("w2", [nLayers, dim, hidden]);
  addF32("w3", [nLayers, hidden, dim]);
  addF32("rms_final_weight", [dim], () => 1.0);
  addF32("freq_cis_real", [seqLen, headSize / 2], () => 1.0);
  addF32("freq_cis_imag", [seqLen, headSize / 2], () => 0.0);
  tensors["wcls"] = { ...tensors["token_embedding_table"] };

  if (opts.moe) {
    const { experts, expert_dim } = opts.moe;
    addF32("moe_router", [nLayers, experts, dim]);
    addF32("moe_w1", [nLayers * experts, expert_dim, dim]);
    addF32("moe_w2", [nLayers * experts, dim, expert_dim]);
    addF32("moe_w3", [nLayers * experts, expert_dim, dim]);
  }

  const ckpt = new Uint8Array(offset);
  let pos = 0;
  for (const c of chunks) {
    ckpt.set(new Uint8Array(c.buffer), pos);
    pos += c.byteLength;
  }

  const layerKind: "attention" = "attention";
  const plan: Plan = {
    arch: "llama",
    dim,
    hidden_dim: hidden,
    n_layers: nLayers,
    n_heads: nHeads,
    n_kv_heads: nKvHeads,
    head_size: headSize,
    vocab_size: vocab,
    seq_len: seqLen,
    rotary: headSize,
    rms_norm_eps: 1e-5,
    layer_norm: false,
    gated_ffn: true,
    activation: "silu",
    parallel_residual: false,
    half_kv: false,
    int8: false,
    relaxed: false,
    kv_start: 16,
    shared_classifier: true,
    outliers: [],
    rotated: 0,
    unturned: [],
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    logit_scale: 1,
    clip_qkv: 0,
    own_kinds: false,
    linear: null,
    convolution: null,
    tiled: false,
    moe: opts.moe ?? null,
    sparse_attn: opts.sparse_attn ?? null,
    gated_residual: opts.gated_residual ?? null,
    ngram_ple: opts.ngram_ple ?? null,
    widths: { q: dim, kv: kvDim, rotated: [], linear: null },
    layers: [0, 1].map((l) => ({
      kind: layerKind,
      place: l,
      rope: true,
      window: 0,
      local: false,
      head: headSize,
      kv_heads: nKvHeads,
      rotary: headSize,
      wide: false,
      stack: l,
      kept: l,
      reads: l,
      double: false,
      ffn: l,
    })),
    tensors,
    derived: {},
  };

  return { ckpt, plan, dim, vocab, nLayers };
}

/** Run CPU forward pass over tokens in either sequential or batched mode. */
export function runForwardTokens(
  ckpt: Uint8Array,
  plan: Plan,
  tokens: readonly number[],
  batched: boolean,
  kernels: { plain: WebAssembly.Module; relaxed: WebAssembly.Module },
  extensions?: Parameters<typeof createForward>[0]["extensions"],
): number[] {
  const base = 16384;
  const pages = Math.ceil((base + ckpt.length + 2 * 1024 * 1024) / 65536);
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages + 32 });
  new Uint8Array(memory.buffer).set(ckpt, base);
  const engine = createForward({
    memory,
    base,
    size: ckpt.length,
    kernels,
    plan,
    oneThread: true,
    extensions,
  });
  const out = new Float32Array(plan.vocab_size);
  engine.bind(out);
  if (batched) {
    engine.forwardMany(tokens.slice(0, -1), 0);
    engine.forward(tokens[tokens.length - 1], tokens.length - 1, true);
    return Array.from(out);
  }
  for (let i = 0; i < tokens.length; i += 1) {
    engine.forward(tokens[i], i, i === tokens.length - 1);
  }
  return Array.from(out);
}

/** In-memory aligned allocator room backed by a WebAssembly.Memory for ExpertLruCache. */
export function createFakeCacheRoom(initialPages = 4, startAddr = 1024) {
  const memory = new WebAssembly.Memory({ initial: initialPages });
  let nextAddr = startAddr;
  return {
    memory,
    room: {
      alloc: (bytes: number) => {
        const a = nextAddr;
        nextAddr += Math.ceil(bytes / 64) * 64;
        return a;
      },
      get F() {
        return new Float32Array(memory.buffer);
      },
      get U() {
        return new Uint8Array(memory.buffer);
      },
      get H() {
        return new Uint16Array(memory.buffer);
      },
    },
  };
}

export interface MockGpuBuffer {
  destroy(): void;
}

export interface MockGpuPipeline {
  getBindGroupLayout(): Record<string, never>;
}

/** Create a minimal no-op mock GPUBuffer-compatible object. */
export function createMockGpuBuffer(): MockGpuBuffer {
  return { destroy() {} };
}

/** Create a minimal no-op mock GPUComputePipeline-compatible object. */
export function createMockGpuPipeline(): MockGpuPipeline {
  return { getBindGroupLayout: () => ({}) };
}

/** Create a lightweight recording mock GPUDevice for pass-builder and submit tests. */
export function createMockGpuDevice() {
  const createdShaders: string[] = [];
  const createdBuffers: number[] = [];
  let encoderCount = 0;
  let computePassCount = 0;
  let submitCount = 0;

  const device = {
    createBuffer: ({ size }: { size: number }) => {
      createdBuffers.push(size);
      return createMockGpuBuffer();
    },
    createShaderModule: ({ code }: { code: string }) => {
      createdShaders.push(code);
      return {};
    },
    createComputePipelineAsync: async () => createMockGpuPipeline(),
    createBindGroup: () => ({}),
    createCommandEncoder: () => {
      encoderCount += 1;
      return {
        beginComputePass: () => {
          computePassCount += 1;
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: {
      writeBuffer() {},
      submit() {
        submitCount += 1;
      },
    },
  };

  return {
    device,
    createdShaders,
    createdBuffers,
    stats: () => ({ encoderCount, computePassCount, submitCount }),
  };
}
