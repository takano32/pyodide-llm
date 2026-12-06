// shaders/gated-residual.ts (T838.2.2): WGSL shader exports and uniform packers for Gated Residuals.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const GATED_RESIDUAL_MIX = WGSL_MODULES.gated_residual;
export const ERGO_PER_DIM_RESIDUAL = WGSL_MODULES.ergo_residual;

export function gatedResidualParams(dim: number, streams: number) {
  return new Uint32Array([dim, streams, 0, 0]);
}

export function ergoResidualParams(dim: number, eps: number, useSigmoid: boolean) {
  const out = new ArrayBuffer(16);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = useSigmoid ? 1 : 0;
  f32[2] = eps;
  return new Uint8Array(out);
}
