// worker/vision.ts (T284, T887.2): lazy fetch + Cache API caching of a model's mmproj GGUF vision tower (e.g. Bonsai 2 27B's
// 0.63 GB Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf), WebGPU ViT encoding via gpu/vision.ts when available,
// and automatic fallback to CPU engine/mmproj.py on unsupported devices or WebGPU device loss.
import { hasWebGpu, pyodide } from "./runtime.ts";
import { pythonBuffer } from "./weights.ts";
import type { VitConfig, VitLayerWeights, VitRunOptions, VitWeights } from "../gpu/vision.ts";
import type { ImageInput, Mmproj, Sampled, Status, VideoInput } from "../contracts/messages.ts";
import type { Answering, Bytes, Proxy } from "../contracts/python.ts";

const MMPROJ_CACHE = "pyodide-llm-mmproj";
let cachedMmprojUrl = "";
let cachedMmprojBytes: Uint8Array<ArrayBuffer> | null = null;

export function clearMmprojCache() {
  cachedMmprojUrl = "";
  cachedMmprojBytes = null;
}

export type PreparedVision = {
  patches: Float32Array;
  weights: VitWeights;
  gh: number;
  gw: number;
};

export type VisionGpuDevice = GPUDevice & {
  lost?: Promise<{ reason?: string; message?: string }>;
  destroy?: () => void;
};

export type VisionRunnerLike = {
  encodePatches(patches: Float32Array, opts: VitRunOptions): Promise<Float32Array>;
  destroy(): void;
};

export type WebGpuVisionProvider = {
  requestDevice: () => Promise<VisionGpuDevice | null>;
  createRunner?: (device: VisionGpuDevice, weights: VitWeights) => Promise<VisionRunnerLike> | VisionRunnerLike;
};

export type WebGpuVisionOutcome = {
  embeddings: Float32Array;
  numTokens: number;
  projectionDim: number;
  backend: "webgpu";
};

/**
 * T908.1.3: Policy-9 CPU/GPU auto-routing thresholds for ViT vision encoding.
 * Grounded in real iPhone Safari measurement (T876 / 2026-12-10-iphone-safari.md):
 * ViT patch + attn measured 0.50x (GPU ÷ CPU) at 64 patches · 256d because WebGPU
 * setup and buffer transfer overhead outweigh compute on small patch counts.
 */
export type VitGpuThresholds = {
  /** Minimum patch count (`gh * gw`) required before routing ViT encoding to WebGPU. */
  readonly minPatches: number;
  /** Minimum patch-embedding elements (`numPatches * embedDim`) required before routing to WebGPU. */
  readonly minPatchElements: number;
  /** Minimum measured GPU/CPU speedup ratio required to keep WebGPU routing enabled. */
  readonly minGpuSpeedupRatio: number;
};

export const VIT_GPU_THRESHOLDS: VitGpuThresholds = {
  minPatches: 128,
  minPatchElements: 65536,
  minGpuSpeedupRatio: 1.0,
};

export type VitRouteOptions = {
  numPatches: number;
  embedDim: number;
  measuredGpuToCpuRatio?: number | null;
  forceBackend?: "cpu" | "gpu";
  thresholds?: Partial<VitGpuThresholds>;
};

export type VitRouteDecision = {
  useGpu: boolean;
  reason: string;
};

/** Decide whether ViT encoding should run on WebGPU or stay on CPU mmproj.py (Policy 9). */
export function shouldUseVisionWebGpu(opts: VitRouteOptions): VitRouteDecision {
  if (opts.forceBackend === "gpu") return { useGpu: true, reason: "forced-gpu" };
  if (opts.forceBackend === "cpu") return { useGpu: false, reason: "forced-cpu" };

  const minPatches = opts.thresholds?.minPatches ?? VIT_GPU_THRESHOLDS.minPatches;
  const minPatchElements = opts.thresholds?.minPatchElements ?? VIT_GPU_THRESHOLDS.minPatchElements;
  const minGpuSpeedupRatio = opts.thresholds?.minGpuSpeedupRatio ?? VIT_GPU_THRESHOLDS.minGpuSpeedupRatio;

  const ratio = opts.measuredGpuToCpuRatio;
  if (typeof ratio === "number" && Number.isFinite(ratio) && ratio < minGpuSpeedupRatio) {
    return {
      useGpu: false,
      reason: `measured-ratio-below-threshold (${ratio.toFixed(2)}x < ${minGpuSpeedupRatio.toFixed(2)}x)`,
    };
  }

  const numPatches = Math.max(0, opts.numPatches);
  if (numPatches < minPatches) {
    return {
      useGpu: false,
      reason: `patches-below-threshold (${numPatches} < ${minPatches})`,
    };
  }

  const elements = numPatches * Math.max(0, opts.embedDim);
  if (elements < minPatchElements) {
    return {
      useGpu: false,
      reason: `patch-elements-below-threshold (${elements} < ${minPatchElements})`,
    };
  }

  return { useGpu: true, reason: "above-gpu-threshold" };
}

function isVisionRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readNum(obj: Record<string, unknown>, key: string): number {
  const v = obj[key];
  if (typeof v !== "number") throw new Error(`vision: missing numeric field ${key}`);
  return v;
}

function toFloat32(value: unknown, key: string): Float32Array {
  if (value instanceof Float32Array) return value;
  if (value instanceof Uint8Array) {
    if (value.byteOffset % 4 === 0) {
      return new Float32Array(value.buffer, value.byteOffset, value.byteLength >>> 2);
    }
    const copy = value.slice();
    return new Float32Array(copy.buffer, 0, copy.byteLength >>> 2);
  }
  if (value instanceof ArrayBuffer) {
    return new Float32Array(value);
  }
  throw new Error(`vision: expected float32 bytes for ${key}`);
}

/** Decode the plain JS object produced by engine.mmproj.prepare_vision_inputs().toJs(). */
export function decodePreparedVision(raw: Record<string, unknown>): PreparedVision {
  const cfgObj = raw.config;
  if (!isVisionRecord(cfgObj)) throw new Error("vision: missing prepared config");
  const config: VitConfig = {
    nLayers: readNum(cfgObj, "nLayers"),
    embedDim: readNum(cfgObj, "embedDim"),
    nHeads: readNum(cfgObj, "nHeads"),
    headDim: readNum(cfgObj, "headDim"),
    ffnDim: readNum(cfgObj, "ffnDim"),
    eps: readNum(cfgObj, "eps"),
    mergeSize: readNum(cfgObj, "mergeSize"),
    projectionDim: readNum(cfgObj, "projectionDim"),
    patchDim: readNum(cfgObj, "patchDim"),
    mergerHiddenDim: readNum(cfgObj, "mergerHiddenDim"),
  };
  const rawLayers = raw.layers;
  if (!Array.isArray(rawLayers)) throw new Error("vision: missing prepared layers");
  const layers: VitLayerWeights[] = [];
  for (let i = 0; i < rawLayers.length; i++) {
    const item = rawLayers[i];
    if (!isVisionRecord(item)) throw new Error(`vision: invalid layer ${i}`);
    layers.push({
      ln1W: toFloat32(item.ln1W, `layers[${i}].ln1W`),
      ln1B: toFloat32(item.ln1B, `layers[${i}].ln1B`),
      qkvW: toFloat32(item.qkvW, `layers[${i}].qkvW`),
      qkvB: toFloat32(item.qkvB, `layers[${i}].qkvB`),
      outW: toFloat32(item.outW, `layers[${i}].outW`),
      outB: toFloat32(item.outB, `layers[${i}].outB`),
      ln2W: toFloat32(item.ln2W, `layers[${i}].ln2W`),
      ln2B: toFloat32(item.ln2B, `layers[${i}].ln2B`),
      ffnUpW: toFloat32(item.ffnUpW, `layers[${i}].ffnUpW`),
      ffnUpB: toFloat32(item.ffnUpB, `layers[${i}].ffnUpB`),
      ffnDownW: toFloat32(item.ffnDownW, `layers[${i}].ffnDownW`),
      ffnDownB: toFloat32(item.ffnDownB, `layers[${i}].ffnDownB`),
    });
  }
  const weights: VitWeights = {
    config,
    patchW: toFloat32(raw.patchW, "patchW"),
    patchB: toFloat32(raw.patchB, "patchB"),
    posEmbed: raw.posEmbed != null ? toFloat32(raw.posEmbed, "posEmbed") : null,
    layers,
    postLnW: toFloat32(raw.postLnW, "postLnW"),
    postLnB: toFloat32(raw.postLnB, "postLnB"),
    mm0W: toFloat32(raw.mm0W, "mm0W"),
    mm0B: toFloat32(raw.mm0B, "mm0B"),
    mm2W: toFloat32(raw.mm2W, "mm2W"),
    mm2B: toFloat32(raw.mm2B, "mm2B"),
  };
  return {
    patches: toFloat32(raw.patches, "patches"),
    weights,
    gh: readNum(raw, "gh"),
    gw: readNum(raw, "gw"),
  };
}

function isAbortError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  return error instanceof Error && error.name === "AbortError";
}

async function createDefaultRunner(device: VisionGpuDevice, weights: VitWeights): Promise<VisionRunnerLike> {
  const { WebGpuVisionRunner } = await import("../gpu/vision.ts");
  return new WebGpuVisionRunner(device, weights);
}

const defaultWebGpuVisionProvider: WebGpuVisionProvider = {
  async requestDevice(): Promise<VisionGpuDevice | null> {
    if (!hasWebGpu || !self.navigator?.gpu) return null;
    try {
      const adapter = await self.navigator.gpu.requestAdapter();
      if (!adapter) return null;
      return await adapter.requestDevice();
    } catch (error) {
      console.warn(`vision: WebGPU device unavailable (${String(error)}), falling back to CPU mmproj.py`);
      return null;
    }
  },
  createRunner: createDefaultRunner,
};

/**
 * T887.2.1: Run ViT encoding on WebGPU when available, watching for device loss.
 * Returns null (after warning) when WebGPU is unavailable or fails so the caller falls back to engine/mmproj.py.
 * Rethrows AbortError when cancelled via AbortSignal.
 */
export async function encodeVisionPreferWebGpu(
  prepared: PreparedVision,
  opts: {
    onProgress?: (done: number, total: number) => void;
    signal?: AbortSignal;
    provider?: WebGpuVisionProvider;
    autoRoute?: boolean;
    measuredGpuToCpuRatio?: number | null;
    forceBackend?: "cpu" | "gpu";
    thresholds?: Partial<VitGpuThresholds>;
    singleSubmit?: boolean;
  } = {},
): Promise<WebGpuVisionOutcome | null> {
  opts.signal?.throwIfAborted();
  const routingActive =
    opts.autoRoute ?? (opts.provider === undefined || opts.measuredGpuToCpuRatio !== undefined || opts.forceBackend !== undefined);
  if (routingActive) {
    const decision = shouldUseVisionWebGpu({
      numPatches: prepared.gh * prepared.gw,
      embedDim: prepared.weights.config.embedDim,
      measuredGpuToCpuRatio: opts.measuredGpuToCpuRatio,
      forceBackend: opts.forceBackend,
      thresholds: opts.thresholds,
    });
    if (!decision.useGpu) return null;
  }
  const provider = opts.provider ?? defaultWebGpuVisionProvider;
  const device = await provider.requestDevice();
  if (!device) return null;

  let runner: VisionRunnerLike | null = null;
  let encodeSettled = false;
  try {
    const activeRunner = await (provider.createRunner ?? createDefaultRunner)(device, prepared.weights);
    runner = activeRunner;
    const encodePromise = activeRunner.encodePatches(prepared.patches, {
      gh: prepared.gh,
      gw: prepared.gw,
      onProgress: opts.onProgress,
      signal: opts.signal,
      singleSubmit: opts.singleSubmit,
    });
    const embeddings = device.lost
      ? await Promise.race([
          encodePromise,
          device.lost.then((info) => {
            if (encodeSettled) return new Float32Array(0);
            const reason = info?.reason ?? "unknown";
            const msg = info?.message ?? "";
            throw new Error(`WebGPU device lost (${reason}${msg ? `: ${msg}` : ""})`);
          }),
        ])
      : await encodePromise;
    encodeSettled = true;
    const mergeFactor = prepared.weights.config.mergeSize * prepared.weights.config.mergeSize;
    const numTokens = Math.floor((prepared.gh * prepared.gw) / mergeFactor);
    return {
      embeddings,
      numTokens,
      projectionDim: prepared.weights.config.projectionDim,
      backend: "webgpu",
    };
  } catch (error) {
    encodeSettled = true;
    if (isAbortError(error, opts.signal)) throw error;
    console.warn(`vision: WebGPU ViT failed (${String(error)}), falling back to CPU mmproj.py`);
    return null;
  } finally {
    encodeSettled = true;
    runner?.destroy();
    device.destroy?.();
  }
}

async function fetchMmproj(spec: Mmproj, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
  const url = `https://huggingface.co/${spec.repo}/resolve/${spec.revision}/${spec.file}`;
  if (cachedMmprojUrl === url && cachedMmprojBytes) return cachedMmprojBytes;

  const storage = typeof self.caches !== "undefined" ? await self.caches.open(MMPROJ_CACHE).catch((error) => { console.warn(`vision: cache open failed (${String(error)})`); return null; }) : null;
  const hit = storage ? await storage.match(url).catch((error) => { console.warn(`vision: cache match failed (${String(error)})`); return undefined; }) : undefined;
  if (hit) {
    postMessage({ type: "status", text: "Loading vision encoder from browser cache..." } satisfies Status);
    const bytes = new Uint8Array(await hit.arrayBuffer());
    cachedMmprojUrl = url;
    cachedMmprojBytes = bytes;
    return bytes;
  }

  const gb = (spec.bytes / 1e9).toFixed(2);
  postMessage({ type: "status", text: `Downloading vision encoder (${gb} GB)...` } satisfies Status);
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Could not fetch vision encoder (${response.status}): ${spec.file}`);
  }
  const total = Number(response.headers.get("content-length")) || spec.bytes;
  const reader = response.body?.getReader();
  let bytes: Uint8Array<ArrayBuffer>;
  if (reader) {
    bytes = new Uint8Array(new ArrayBuffer(total));
    let received = 0;
    let lastReport = performance.now();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        signal?.throwIfAborted();
        if (received + value.byteLength > bytes.byteLength) {
          const grown = new Uint8Array(new ArrayBuffer(Math.max(bytes.byteLength * 2, received + value.byteLength)));
          grown.set(bytes.subarray(0, received));
          bytes = grown;
        }
        bytes.set(value, received);
        received += value.byteLength;
        const now = performance.now();
        if (now - lastReport > 250) {
          const pct = Math.min(100, Math.round((received / Math.max(total, received)) * 100));
          postMessage({ type: "status", text: `Downloading vision encoder (${pct}% of ${gb} GB)...` } satisfies Status);
          lastReport = now;
        }
      }
    } catch (error) {
      Promise.resolve(reader.cancel?.()).catch(() => {});
      throw error;
    }
    if (received < bytes.byteLength) bytes = bytes.slice(0, received);
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  if (storage) {
    await storage.put(url, new Response(bytes)).catch((error) => { console.warn(`vision: cache put failed (${String(error)})`); });
  }
  cachedMmprojUrl = url;
  cachedMmprojBytes = bytes;
  return bytes;
}

/** T284/T887.2: encode an attached image (preferring WebGPU ViT, falling back to CPU mmproj.py) and stream the answer. */
export async function visionGenerate(model: Answering, prompt: string, image: ImageInput, settings: Sampled & { echo?: boolean }, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const mmprojRaw = await fetchMmproj(image.mmproj, signal);
  signal?.throwIfAborted();
  postMessage({ type: "status", text: "Encoding image..." } satisfies Status);
  const proxies: Proxy[] = [];
  try {
    const mmprojBuf = pythonBuffer(mmprojRaw.byteLength);
    mmprojBuf.write(0, mmprojRaw);
    proxies.push(mmprojBuf.buffer);

    const rgbaCopy = new Uint8Array(new ArrayBuffer(image.rgba.byteLength));
    rgbaCopy.set(image.rgba);
    const rgbaBuf = pythonBuffer(rgbaCopy.byteLength);
    rgbaBuf.write(0, rgbaCopy);
    proxies.push(rgbaBuf.buffer);

    const mod = pyodide.pyimport("engine.mmproj");
    proxies.push(mod);
    const onProgress = (done: number, total: number) => {
      postMessage({ type: "status", text: `Encoding image (layer ${done}/${total})...` } satisfies Status);
    };

    if (hasWebGpu) {
      let prepared: PreparedVision | null = null;
      try {
        const rawProxy = mod.prepare_vision_inputs(rgbaBuf.buffer, image.width, image.height, mmprojBuf.buffer);
        try {
          prepared = decodePreparedVision(rawProxy.toJs({ dict_converter: Object.fromEntries }));
        } finally {
          rawProxy.destroy();
        }
      } catch (error) {
        console.warn(`vision: prepare_vision_inputs failed (${String(error)}), falling back to CPU mmproj.py`);
      }
      if (prepared) {
        const route = shouldUseVisionWebGpu({
          numPatches: prepared.gh * prepared.gw,
          embedDim: prepared.weights.config.embedDim,
        });
        const gpuOut = route.useGpu
          ? (postMessage({ type: "status", text: "Encoding image on WebGPU..." } satisfies Status),
            await encodeVisionPreferWebGpu(prepared, { onProgress, signal, autoRoute: true }))
          : null;
        if (gpuOut) {
          const embCopy = new Uint8Array(new ArrayBuffer(gpuOut.embeddings.byteLength));
          embCopy.set(new Uint8Array(gpuOut.embeddings.buffer, gpuOut.embeddings.byteOffset, gpuOut.embeddings.byteLength));
          const embBuf = pythonBuffer(embCopy.byteLength);
          embBuf.write(0, embCopy);
          proxies.push(embBuf.buffer);
          return mod.generate_with_embeddings.callKwargs(
            model,
            prompt,
            embBuf.buffer,
            gpuOut.numTokens,
            gpuOut.projectionDim,
            settings,
          );
        }
        postMessage({ type: "status", text: "Encoding image..." } satisfies Status);
      }
    }

    const shouldCancel = () => Boolean(signal?.aborted);
    return mod.generate_with_image.callKwargs(model, prompt, rgbaBuf.buffer, image.width, image.height, mmprojBuf.buffer, {
      ...settings,
      on_progress: onProgress,
      should_cancel: shouldCancel,
    });
  } finally {
    for (const proxy of proxies) proxy.destroy();
  }
}


/** T887.3.2: encode sampled RGBA video frames via engine.mmproj.generate_with_video with per-pair progress & cancel. */
export async function videoGenerate(
  model: Answering,
  prompt: string,
  video: VideoInput,
  settings: Sampled & { echo?: boolean },
  signal?: AbortSignal,
) {
  signal?.throwIfAborted();
  if (video.frames.length === 0) {
    throw new Error("Expected at least one video frame.");
  }
  const mmprojRaw = await fetchMmproj(video.mmproj, signal);
  signal?.throwIfAborted();
  postMessage({ type: "status", text: `Encoding video (${video.frames.length} frames)...` } satisfies Status);
  const proxies: Proxy[] = [];
  try {
    const mmprojBuf = pythonBuffer(mmprojRaw.byteLength);
    mmprojBuf.write(0, mmprojRaw);
    proxies.push(mmprojBuf.buffer);

    const frameBuffers: Bytes[] = [];
    for (const frame of video.frames) {
      signal?.throwIfAborted();
      const copy = new Uint8Array(new ArrayBuffer(frame.byteLength));
      copy.set(frame);
      const buf = pythonBuffer(copy.byteLength);
      buf.write(0, copy);
      proxies.push(buf.buffer);
      frameBuffers.push(buf.buffer);
    }

    const mod = pyodide.pyimport("engine.mmproj");
    proxies.push(mod);
    const onProgress = (done: number, total: number) => {
      postMessage({ type: "status", text: `Encoding video (pair ${done}/${total})...` } satisfies Status);
    };
    const shouldCancel = () => Boolean(signal?.aborted);
    return mod.generate_with_video.callKwargs(
      model,
      prompt,
      frameBuffers,
      video.width,
      video.height,
      mmprojBuf.buffer,
      {
        ...settings,
        max_frames: video.maxFrames ?? 8,
        on_progress: onProgress,
        should_cancel: shouldCancel,
      },
    );
  } finally {
    for (const proxy of proxies) proxy.destroy();
  }
}
