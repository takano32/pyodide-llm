// src/runtime/gpu/lazy-extensions.ts (T912.2.2, T912.2.3): On-demand dynamic loader for optional
// GPU extension chunks (Vision, MoE, MXFP4, Sparse Attention) with safe error reporting and CPU fallback.

export type ExtensionChunkName = "extension-shaders" | "vision" | "moe" | "mxfp4" | "sparse" | "stateful" | "extensions";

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
  loadExtensionChunk("extension-shaders", () => import("./extensions-chunk.ts"));

export const loadVisionExtension = () =>
  loadExtensionChunk("vision", () => import("./vision.ts"));

export type ShaderFamily = "core" | "vision" | "moe" | "sparse" | "stateful" | "mxfp4";

export interface ModelShaderCapabilities {
  readonly hasVision?: boolean;
  readonly hasMoe?: boolean;
  readonly hasMla?: boolean;
  readonly hasSparseAttn?: boolean;
  readonly hasStateful?: boolean;
  readonly hasMxfp4?: boolean;
}

/**
 * T1025: Determine which optional WGSL shader families a model architecture needs.
 * Standard dense Llama/Qwen models return only `["core"]`, avoiding Vision/MoE/MLA/RWKV/MXFP4 shader loads.
 */
export function selectRequiredShaderFamilies(caps: ModelShaderCapabilities): ShaderFamily[] {
  const families: ShaderFamily[] = ["core"];
  if (caps.hasVision) families.push("vision");
  if (caps.hasMoe) families.push("moe");
  if (caps.hasMla || caps.hasSparseAttn) families.push("sparse");
  if (caps.hasStateful) families.push("stateful");
  if (caps.hasMxfp4) families.push("mxfp4");
  return families;
}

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
