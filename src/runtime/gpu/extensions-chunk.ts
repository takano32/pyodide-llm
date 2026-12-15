// src/runtime/gpu/extensions-chunk.ts (T912.2.1, T1807): Lazy-loadable next-gen WGSL extension shaders
// (ViT, MXFP4, Sparse MoE, Sparse Attention, Gated Residuals, Q8_0 KV) split out of the initial path.

import { ERGO_PER_DIM_RESIDUAL, GATED_RESIDUAL_MIX } from "../shaders/gated-residual.ts";
import { KV_Q8_0_ATTN } from "../shaders/kv-q8-0.ts";
import { ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, MOE_ROUTER_TOPK, moeExpertGateUpShader } from "../shaders/moe.ts";
import { MXFP4_INTERLEAVED_MATVEC, MXFP4_MATMUL, MXFP4_MATVEC } from "../shaders/mxfp4.ts";
import { SPARSE_BLOCK_INDEXER, SPARSE_FLASH_ATTN } from "../shaders/sparse-attn.ts";
import { VIT_ATTN, VIT_PATCH_EMBED } from "../shaders/vit.ts";

export {
  VIT_PATCH_EMBED,
  VIT_ATTN,
  MXFP4_MATVEC,
  MXFP4_MATMUL,
  MXFP4_INTERLEAVED_MATVEC,
  MOE_ROUTER_TOPK,
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  moeExpertGateUpShader,
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  GATED_RESIDUAL_MIX,
  ERGO_PER_DIM_RESIDUAL,
  KV_Q8_0_ATTN,
};

export const EXTENSION_SHADER_NAMES = [
  "VIT_PATCH_EMBED",
  "VIT_ATTN",
  "MXFP4_MATVEC",
  "MXFP4_MATMUL",
  "MXFP4_INTERLEAVED_MATVEC",
  "MOE_ROUTER_TOPK",
  "ERGO_MOE_ROUTER_TOPK",
  "MOE_EXPERT_DOWN_ACCUM",
  "moeExpertGateUpShader",
  "SPARSE_BLOCK_INDEXER",
  "SPARSE_FLASH_ATTN",
  "GATED_RESIDUAL_MIX",
  "ERGO_PER_DIM_RESIDUAL",
  "KV_Q8_0_ATTN",
] as const;

export type ExtensionShaderName = (typeof EXTENSION_SHADER_NAMES)[number];
export type MoeGateUpActivation = "silu" | "gelu" | "relu2" | "gpt_oss_swiglu";

export type ShaderValidationResult =
  | { ok: true; name: string; entryPointCount: number }
  | { ok: false; name: string; issues: string[] };

export type DestroyableGpuResource = {
  destroy(): void;
};

/** WebGPU baseline minimum limit for maxComputeInvocationsPerWorkgroup across Dawn and naga/wgpu. */
const DEFAULT_MAX_WORKGROUP_INVOCATIONS = 256;

const STATIC_EXTENSION_SHADERS: Record<Exclude<ExtensionShaderName, "moeExpertGateUpShader">, string> = {
  VIT_PATCH_EMBED,
  VIT_ATTN,
  MXFP4_MATVEC,
  MXFP4_MATMUL,
  MXFP4_INTERLEAVED_MATVEC,
  MOE_ROUTER_TOPK,
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  GATED_RESIDUAL_MIX,
  ERGO_PER_DIM_RESIDUAL,
  KV_Q8_0_ATTN,
};

/** Resolves a named WGSL extension shader with explicit validation of dynamic shader options. */
export function resolveExtensionShader(
  name: ExtensionShaderName,
  opts: { activation?: MoeGateUpActivation } = {},
): string {
  if (name === "moeExpertGateUpShader") {
    const activation = opts.activation ?? "silu";
    if (activation !== "silu" && activation !== "gelu" && activation !== "relu2" && activation !== "gpt_oss_swiglu") {
      throw new Error(`Unsupported moeExpertGateUpShader activation: ${String(activation)}.`);
    }
    return moeExpertGateUpShader({ activation });
  }
  const shader = STATIC_EXTENSION_SHADERS[name];
  if (typeof shader !== "string") {
    throw new Error(`Unknown extension shader name: ${String(name)}.`);
  }
  return shader;
}

/**
 * Audits a WGSL compute shader string for Dawn/naga structural compatibility:
 * non-empty source, balanced braces/parens, valid @compute entry points, and workgroup_size within baseline limits.
 */
export function validateExtensionWgsl(
  name: string,
  source: string,
  maxInvocations = DEFAULT_MAX_WORKGROUP_INVOCATIONS,
): ShaderValidationResult {
  if (!Number.isInteger(maxInvocations) || maxInvocations <= 0) {
    throw new Error(`maxInvocations must be a positive integer, got ${maxInvocations}.`);
  }
  const issues: string[] = [];
  if (typeof source !== "string" || source.trim().length === 0) {
    return { ok: false, name, issues: ["WGSL source is empty."] };
  }

  let braces = 0;
  let parens = 0;
  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    if (ch === "{") braces++;
    else if (ch === "}") {
      braces--;
      if (braces < 0) issues.push("Unmatched closing brace '}'.");
    } else if (ch === "(") parens++;
    else if (ch === ")") {
      parens--;
      if (parens < 0) issues.push("Unmatched closing parenthesis ')'.");
    }
  }
  if (braces !== 0) issues.push(`Unbalanced braces (delta=${braces}).`);
  if (parens !== 0) issues.push(`Unbalanced parentheses (delta=${parens}).`);

  const computeMatches = source.match(/@compute\b/g) ?? [];
  if (computeMatches.length === 0) {
    issues.push("Missing @compute entry point attribute.");
  }

  const wgRegex = /@workgroup_size\s*\(([^)]+)\)/g;
  const wgMatches = [...source.matchAll(wgRegex)];
  if (wgMatches.length === 0) {
    issues.push("Missing @workgroup_size attribute.");
  }
  for (const match of wgMatches) {
    const rawDims = match[1]
      .split(",")
      .map((part) => part.trim())
      .filter((part) => part.length > 0);
    if (rawDims.length === 0 || rawDims.length > 3) {
      issues.push(`Invalid @workgroup_size dimension count (${rawDims.length}).`);
      continue;
    }
    let product = 1;
    for (const token of rawDims) {
      if (!/^\d+u?$/.test(token)) {
        // Allow named override/const identifiers; only range-check numeric literals.
        continue;
      }
      const value = Number.parseInt(token, 10);
      if (!Number.isInteger(value) || value <= 0) {
        issues.push(`Invalid @workgroup_size dimension value: ${token}.`);
        product = 0;
        break;
      }
      product *= value;
    }
    if (product > maxInvocations) {
      issues.push(`@workgroup_size invocations (${product}) exceed maxInvocations (${maxInvocations}).`);
    }
  }

  if (/\b(?:NaN|Infinity)\b/.test(source)) {
    issues.push("WGSL source contains non-finite literal (NaN or Infinity).");
  }

  if (issues.length > 0) return { ok: false, name, issues };
  return { ok: true, name, entryPointCount: computeMatches.length };
}

/**
 * Safely destroys a batch of GPU buffers or resources, isolating individual destroy() errors
 * so every remaining resource is still released without leaking GPU memory.
 */
export function destroyExtensionResources(resources: readonly (DestroyableGpuResource | null | undefined)[]): {
  destroyed: number;
  errors: Error[];
} {
  let destroyed = 0;
  const errors: Error[] = [];
  for (const resource of resources) {
    if (!resource) continue;
    try {
      resource.destroy();
      destroyed++;
    } catch (err) {
      errors.push(err instanceof Error ? err : new Error(String(err)));
    }
  }
  return { destroyed, errors };
}
