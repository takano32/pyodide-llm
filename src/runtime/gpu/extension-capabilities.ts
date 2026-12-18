// src/runtime/gpu/extension-capabilities.ts: Pure shader family selection helpers shared by
// GPU runtime extensions and lazy extension loaders without pulling dynamic chunk loaders into gpu.js.

export const SHADER_FAMILIES = ["core", "vision", "moe", "sparse", "stateful", "mxfp4"] as const;
export type ShaderFamily = (typeof SHADER_FAMILIES)[number];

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
  if (!caps || typeof caps !== "object") return families;
  if (caps.hasVision) families.push("vision");
  if (caps.hasMoe) families.push("moe");
  if (caps.hasMla || caps.hasSparseAttn) families.push("sparse");
  if (caps.hasStateful) families.push("stateful");
  if (caps.hasMxfp4) families.push("mxfp4");
  return families;
}

export interface PlanExtensionHints {
  readonly moe?: { readonly router?: string; readonly expert_norm?: boolean } | null;
  readonly sparseAttn?: unknown;
  readonly gatedResidual?: unknown;
  readonly linear?: unknown;
  readonly convolution?: unknown;
}

/** T3139.1.1: Derive `ModelShaderCapabilities` from a GPU worker `Started` plan. */
export function capabilitiesFromPlan(plan: PlanExtensionHints | null | undefined): ModelShaderCapabilities {
  if (!plan || typeof plan !== "object") return {};
  const hasMoe = Boolean(plan.moe);
  const wantMxfp4 = Boolean(plan.moe && (plan.moe.router === "sigmoid" || plan.moe.expert_norm));
  return {
    hasMoe,
    hasSparseAttn: Boolean(plan.sparseAttn),
    hasStateful: Boolean(plan.linear || plan.convolution),
    hasMxfp4: wantMxfp4,
  };
}
