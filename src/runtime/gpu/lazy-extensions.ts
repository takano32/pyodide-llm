// src/runtime/gpu/lazy-extensions.ts (T912.2.2, T912.2.3): On-demand dynamic loader for optional
// GPU extension chunks (Vision, MoE, MXFP4, Sparse Attention) with safe error reporting and CPU fallback.

export type ExtensionChunkName = "extension-shaders" | "vision" | "moe" | "mxfp4" | "extensions";

export type ChunkLoadResult<T> =
  | { ok: true; chunk: ExtensionChunkName; module: T }
  | { ok: false; chunk: ExtensionChunkName; reason: string; userMessage: string; fallback: "cpu" };

const errorText = (error: unknown): string =>
  error instanceof Error ? error.message : typeof error === "string" ? error : String(error);

/** T912.2.3: load a dynamic extension chunk safely, returning a structured CPU fallback result on failure. */
export async function loadExtensionChunk<T>(
  chunk: ExtensionChunkName,
  loader: () => Promise<T>,
): Promise<ChunkLoadResult<T>> {
  try {
    const module = await loader();
    return { ok: true, chunk, module };
  } catch (error) {
    const reason = errorText(error);
    return {
      ok: false,
      chunk,
      reason,
      userMessage: `WebGPU extension chunk "${chunk}" could not be loaded (${reason}); continuing on CPU fallback.`,
      fallback: "cpu",
    };
  }
}

export const loadExtensionShaders = () =>
  loadExtensionChunk("extension-shaders", () => import("../shaders/extensions-chunk.ts"));

export const loadVisionExtension = () =>
  loadExtensionChunk("vision", () => import("./vision.ts"));
