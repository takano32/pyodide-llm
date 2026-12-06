// shaders/gated-residual.ts (T838.2.2): WGSL shader exports and uniform packers for Gated Residuals.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const GATED_RESIDUAL_MIX = WGSL_MODULES.gated_residual;

export function gatedResidualParams(dim: number, streams: number) {
  return new Uint32Array([dim, streams, 0, 0]);
}
