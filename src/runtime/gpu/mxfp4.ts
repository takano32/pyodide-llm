// gpu/mxfp4.ts (T877.2): WebGPU MXFP4 (FP4 E2M1 + E8M0) pipeline compilation and pass builders.
import { ENGINE } from "../shaders/engine.ts";
import { mxfp4Params } from "../shaders/mxfp4.ts";
import { bind, pipelineOf, uniform } from "./device.ts";
import type { Bound, Model, Pass } from "./device.ts";

export type Mxfp4GpuState = {
  matvecPipe: GPUComputePipeline;
  matmulPipe: GPUComputePipeline;
};

/** Compile MXFP4 decode (matvec) and prefill (matmul) WGSL pipelines. */
export async function prepareMxfp4(m: Model): Promise<Mxfp4GpuState> {
  const [matvecPipe, matmulPipe] = await Promise.all([
    pipelineOf(m, ENGINE.MXFP4_MATVEC),
    pipelineOf(m, ENGINE.MXFP4_MATMUL),
  ]);
  return { matvecPipe, matmulPipe };
}

/** Build a WebGPU compute pass for MXFP4 decode row-vector multiply. */
export function mxfp4MatvecPass(
  m: Model,
  state: Mxfp4GpuState,
  opts: {
    blocksBuf: Bound;
    scalesBuf: Bound;
    xBuf: Bound;
    yBuf: GPUBuffer;
    rows: number;
    cols: number;
    addResidual?: boolean;
  },
): Pass {
  const params = uniform(m, mxfp4Params(opts.rows, opts.cols, 1, opts.addResidual ?? false));
  return [
    state.matvecPipe,
    bind(m, state.matvecPipe, [opts.blocksBuf, opts.scalesBuf, opts.xBuf, opts.yBuf, params]),
    Math.ceil(opts.rows / 64),
    1,
  ];
}

/** Build a WebGPU compute pass for MXFP4 prefill batched matrix multiply. */
export function mxfp4MatmulPass(
  m: Model,
  state: Mxfp4GpuState,
  opts: {
    blocksBuf: Bound;
    scalesBuf: Bound;
    xBuf: Bound;
    yBuf: GPUBuffer;
    rows: number;
    cols: number;
    tokens: number;
    addResidual?: boolean;
  },
): Pass {
  const params = uniform(m, mxfp4Params(opts.rows, opts.cols, opts.tokens, opts.addResidual ?? false));
  return [
    state.matmulPipe,
    bind(m, state.matmulPipe, [opts.blocksBuf, opts.scalesBuf, opts.xBuf, opts.yBuf, params]),
    Math.ceil(opts.rows / 64),
    opts.tokens,
  ];
}
