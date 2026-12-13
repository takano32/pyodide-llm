// shaders/gated-residual.ts (T838.2.2): WGSL shader exports and uniform packers for Gated Residuals.
import { WGSL_MODULES } from "./wgsl-bundle.ts";

const GATED_RESIDUAL_MAX_U32 = 0xffff_ffff;

function assertPositiveU32(value: number, name: string): void {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > GATED_RESIDUAL_MAX_U32) {
    throw new Error(`gated-residual: ${name} must be a positive u32 integer, got ${value}`);
  }
}

export const GATED_RESIDUAL_MIX = WGSL_MODULES.gated_residual;
export const ERGO_PER_DIM_RESIDUAL = WGSL_MODULES.ergo_residual;

export function gatedResidualParams(dim: number, streams: number): Uint32Array<ArrayBuffer> {
  assertPositiveU32(dim, "dim");
  assertPositiveU32(streams, "streams");
  if (dim * streams > GATED_RESIDUAL_MAX_U32) {
    throw new Error(`gated-residual: dim * streams (${dim * streams}) exceeds u32 index limit`);
  }
  return new Uint32Array([dim, streams, 0, 0]);
}

export function ergoResidualParams(dim: number, eps: number, useSigmoid: boolean): Uint8Array<ArrayBuffer> {
  assertPositiveU32(dim, "dim");
  if (typeof eps !== "number" || !Number.isFinite(eps) || eps <= 0) {
    throw new Error(`gated-residual: eps must be a positive finite number, got ${eps}`);
  }
  if (typeof useSigmoid !== "boolean") {
    throw new Error(`gated-residual: useSigmoid must be a boolean, got ${typeof useSigmoid}`);
  }
  const out = new ArrayBuffer(16);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = dim;
  u32[1] = useSigmoid ? 1 : 0;
  f32[2] = eps;
  u32[3] = 0;
  return new Uint8Array(out);
}
