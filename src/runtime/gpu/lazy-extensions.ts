// src/runtime/gpu/lazy-extensions.ts (T912.2.2, T912.2.3, T1811): On-demand dynamic loader for optional
// GPU extension chunks (Vision, MoE, MXFP4, Sparse Attention) with safe error reporting and CPU fallback.

export const EXTENSION_CHUNK_NAMES = [
  "extension-shaders",
  "vision",
  "moe",
  "mxfp4",
  "sparse",
  "stateful",
  "extensions",
] as const;

export type ExtensionChunkName = (typeof EXTENSION_CHUNK_NAMES)[number];

const VALID_CHUNK_SET: ReadonlySet<string> = new Set(EXTENSION_CHUNK_NAMES);

export function isExtensionChunkName(value: unknown): value is ExtensionChunkName {
  return typeof value === "string" && VALID_CHUNK_SET.has(value);
}

export type ChunkLoadResult<T> =
  | { ok: true; chunk: ExtensionChunkName; module: T }
  | { ok: false; chunk: ExtensionChunkName; reason: string; userMessage: string; fallback: "cpu" };

export interface ChunkLoadOptions {
  readonly timeoutMs?: number;
}

export interface DestroyableResource {
  destroy?: () => void;
}

const errorText = (error: unknown): string => {
  if (error instanceof Error) {
    const trimmed = error.message.trim();
    return trimmed.length > 0 ? trimmed : error.name || "unknown error";
  }
  if (typeof error === "string") {
    const trimmed = error.trim();
    return trimmed.length > 0 ? trimmed : "unknown error";
  }
  try {
    const text = String(error).trim();
    return text.length > 0 ? text : "unknown error";
  } catch (nested: unknown) {
    void nested;
    return "unknown error";
  }
};

function makeFallback<T>(chunk: ExtensionChunkName, reason: string): ChunkLoadResult<T> {
  return {
    ok: false,
    chunk,
    reason,
    userMessage: `WebGPU extension chunk "${chunk}" could not be loaded (${reason}); continuing on CPU fallback.`,
    fallback: "cpu",
  };
}

/** T912.2.3 / T1811: load a dynamic extension chunk safely, returning a structured CPU fallback result on failure. */
export async function loadExtensionChunk<T>(
  chunk: ExtensionChunkName,
  loader: () => Promise<T>,
  options?: ChunkLoadOptions,
): Promise<ChunkLoadResult<T>> {
  if (!isExtensionChunkName(chunk)) {
    throw new Error(`lazy-extensions: unknown extension chunk "${String(chunk)}"`);
  }
  const timeoutMs = options?.timeoutMs;
  if (timeoutMs !== undefined && (!Number.isFinite(timeoutMs) || timeoutMs <= 0)) {
    throw new Error(`lazy-extensions: timeoutMs must be a positive finite number, got ${String(timeoutMs)}`);
  }
  if (typeof loader !== "function") {
    return makeFallback(chunk, "invalid loader");
  }

  let timerId: ReturnType<typeof setTimeout> | undefined;
  try {
    const loadPromise = Promise.resolve().then(() => loader());
    const module =
      timeoutMs === undefined
        ? await loadPromise
        : await Promise.race([
            loadPromise,
            new Promise<never>((_, reject) => {
              timerId = setTimeout(() => {
                reject(new Error(`timed out after ${timeoutMs} ms`));
              }, timeoutMs);
            }),
          ]);
    if (module === null || module === undefined) {
      return makeFallback(chunk, "empty extension module");
    }
    return { ok: true, chunk, module };
  } catch (error: unknown) {
    return makeFallback(chunk, errorText(error));
  } finally {
    if (timerId !== undefined) {
      clearTimeout(timerId);
    }
  }
}

/** Safely destroy a list of optional GPU buffers/resources without letting one failure leak subsequent resources. */
export function releaseExtensionResources(resources: readonly (DestroyableResource | null | undefined)[]): number {
  let released = 0;
  for (let i = 0; i < resources.length; i++) {
    const res = resources[i];
    if (!res || typeof res.destroy !== "function") continue;
    try {
      res.destroy();
      released += 1;
    } catch (err: unknown) {
      void err;
    }
  }
  return released;
}

export const loadExtensionShaders = () =>
  loadExtensionChunk("extension-shaders", () => import("./extensions-chunk.ts"));

export const loadVisionExtension = () =>
  loadExtensionChunk("vision", () => import("./vision.ts"));

import {
  SHADER_FAMILIES,
  capabilitiesFromPlan,
  selectRequiredShaderFamilies,
} from "./extension-capabilities.ts";
import type {
  ModelShaderCapabilities,
  PlanExtensionHints,
  ShaderFamily,
} from "./extension-capabilities.ts";

export { SHADER_FAMILIES, capabilitiesFromPlan, selectRequiredShaderFamilies };
export type { ModelShaderCapabilities, PlanExtensionHints, ShaderFamily };

export const loadVisionShaders = () =>
  loadExtensionChunk("vision", () => import("../shaders/vit.ts"));

export const loadMoeShaders = () =>
  loadExtensionChunk("moe", () => import("../shaders/moe.ts"));

export const loadSparseShaders = () =>
  loadExtensionChunk("sparse", () => import("../shaders/sparse-attn.ts"));

export const loadStatefulShaders = () =>
  loadExtensionChunk("stateful", () => import("../shaders/stateful.ts"));

export const loadMxfp4Shaders = () =>
  loadExtensionChunk("mxfp4", () => import("../shaders/mxfp4.ts"));

export const loadExtendedShaders = () =>
  loadExtensionChunk("extensions", () => import("./extended-shaders.ts"));

export const loadMlx4Shaders = () =>
  loadExtensionChunk("extension-shaders", () => import("../shaders/mlx4.ts"));
