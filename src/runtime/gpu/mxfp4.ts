// gpu/mxfp4.ts (T877.2, hardened in T1814): WebGPU MXFP4 (FP4 E2M1 + E8M0) pipeline compilation and pass builders.
import { ENGINE } from "../shaders/engine.ts";
import { mxfp4Params } from "../shaders/mxfp4.ts";
import { bind, pipelineOf, uniform } from "./device.ts";
import type { Bound, Model, Pass } from "./device.ts";

export const MXFP4_WORKGROUP_SIZE = 64;
export const MXFP4_BLOCK_SIZE = 32;
export const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65535;
const MAX_U32 = 0xffffffff;

export type Mxfp4GpuState = {
  matvecPipe: GPUComputePipeline;
  matmulPipe: GPUComputePipeline;
};

export type Mxfp4DimensionPlan = {
  dispatchX: number;
  dispatchY: number;
  blocksPerRow: number;
  wordsPerRow: number;
  minBlocksBytes: number;
  minScalesBytes: number;
  minXBytes: number;
  minYBytes: number;
};

function requirePositiveU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1 || value > MAX_U32) {
    throw new Error(`mxfp4: invalid ${name} (${value}); expected positive integer <= ${MAX_U32}`);
  }
  return value;
}

/**
 * Validate MXFP4 matrix/batch dimensions against OCP MXFP4 block alignment (32),
 * WGSL u32 indexing bounds, and WebGPU maxComputeWorkgroupsPerDimension limits.
 */
export function validateMxfp4Dimensions(
  rows: number,
  cols: number,
  tokens = 1,
  maxWorkgroupsPerDim = DEFAULT_MAX_WORKGROUPS_PER_DIM,
): Mxfp4DimensionPlan {
  requirePositiveU32(rows, "rows");
  requirePositiveU32(cols, "cols");
  requirePositiveU32(tokens, "tokens");
  requirePositiveU32(maxWorkgroupsPerDim, "maxWorkgroupsPerDim");

  if (cols % MXFP4_BLOCK_SIZE !== 0) {
    throw new Error(`mxfp4: cols (${cols}) must be a multiple of ${MXFP4_BLOCK_SIZE}`);
  }

  const blocksPerRow = cols / MXFP4_BLOCK_SIZE;
  const wordsPerRow = blocksPerRow * 4;

  if (rows * wordsPerRow > MAX_U32) {
    throw new Error(`mxfp4: weight word count (${rows * wordsPerRow}) exceeds WGSL u32 range`);
  }
  if (tokens * cols > MAX_U32) {
    throw new Error(`mxfp4: input element count (${tokens * cols}) exceeds WGSL u32 range`);
  }
  if (tokens * rows > MAX_U32) {
    throw new Error(`mxfp4: output element count (${tokens * rows}) exceeds WGSL u32 range`);
  }

  const dispatchX = Math.ceil(rows / MXFP4_WORKGROUP_SIZE);
  const dispatchY = tokens;
  if (dispatchX > maxWorkgroupsPerDim) {
    throw new Error(`mxfp4: dispatchX (${dispatchX}) exceeds maxComputeWorkgroupsPerDimension (${maxWorkgroupsPerDim})`);
  }
  if (dispatchY > maxWorkgroupsPerDim) {
    throw new Error(`mxfp4: dispatchY (${dispatchY}) exceeds maxComputeWorkgroupsPerDimension (${maxWorkgroupsPerDim})`);
  }

  const totalBlocks = rows * blocksPerRow;
  return {
    dispatchX,
    dispatchY,
    blocksPerRow,
    wordsPerRow,
    minBlocksBytes: rows * wordsPerRow * 4,
    minScalesBytes: Math.ceil(totalBlocks / 4) * 4,
    minXBytes: tokens * cols * 4,
    minYBytes: tokens * rows * 4,
  };
}

function boundByteSize(entry: Bound): number | undefined {
  if ("buffer" in entry && entry.buffer !== undefined) {
    if (typeof entry.size === "number") return entry.size;
    if (typeof entry.buffer.size === "number") {
      const offset = typeof entry.offset === "number" ? entry.offset : 0;
      return Math.max(0, entry.buffer.size - offset);
    }
    return undefined;
  }
  return typeof entry.size === "number" ? entry.size : undefined;
}

function assertBufferFits(entry: Bound | undefined, minBytes: number, name: string): void {
  if (!entry) {
    throw new Error(`mxfp4: missing required buffer binding (${name})`);
  }
  const actual = boundByteSize(entry);
  if (actual !== undefined && (!Number.isFinite(actual) || actual < minBytes)) {
    throw new Error(`mxfp4: ${name} too small (${actual} bytes < required ${minBytes} bytes)`);
  }
}

function maxWorkgroupsOf(m: Model): number {
  const limit = m.device?.limits?.maxComputeWorkgroupsPerDimension;
  return typeof limit === "number" && Number.isInteger(limit) && limit >= 1 ? limit : DEFAULT_MAX_WORKGROUPS_PER_DIM;
}

function releaseUniformBuffer(m: Model, buf: GPUBuffer): void {
  const idx = m.owned.lastIndexOf(buf);
  if (idx >= 0) m.owned.splice(idx, 1);
  try {
    buf.destroy();
  } catch (destroyError) {
    const msg = destroyError instanceof Error ? destroyError.message : String(destroyError);
    console.warn(`mxfp4: failed to destroy uniform buffer on rollback (${msg})`);
  }
}

/** Compile MXFP4 decode (matvec) and prefill (matmul) WGSL pipelines. */
export async function prepareMxfp4(m: Model): Promise<Mxfp4GpuState> {
  if (!m || !m.device) {
    throw new Error("prepareMxfp4: model device is not initialized");
  }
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
  if (!state?.matvecPipe) {
    throw new Error("mxfp4MatvecPass: matvecPipe is not initialized");
  }
  const dispatchPlan = validateMxfp4Dimensions(opts.rows, opts.cols, 1, maxWorkgroupsOf(m));
  assertBufferFits(opts.blocksBuf, dispatchPlan.minBlocksBytes, "blocksBuf");
  assertBufferFits(opts.scalesBuf, dispatchPlan.minScalesBytes, "scalesBuf");
  assertBufferFits(opts.xBuf, dispatchPlan.minXBytes, "xBuf");
  assertBufferFits(opts.yBuf, dispatchPlan.minYBytes, "yBuf");

  const params = uniform(m, mxfp4Params(opts.rows, opts.cols, 1, opts.addResidual ?? false));
  try {
    const group = bind(m, state.matvecPipe, [opts.blocksBuf, opts.scalesBuf, opts.xBuf, opts.yBuf, params]);
    return [state.matvecPipe, group, dispatchPlan.dispatchX, 1];
  } catch (error) {
    releaseUniformBuffer(m, params);
    throw error;
  }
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
  if (!state?.matmulPipe) {
    throw new Error("mxfp4MatmulPass: matmulPipe is not initialized");
  }
  const dispatchPlan = validateMxfp4Dimensions(opts.rows, opts.cols, opts.tokens, maxWorkgroupsOf(m));
  assertBufferFits(opts.blocksBuf, dispatchPlan.minBlocksBytes, "blocksBuf");
  assertBufferFits(opts.scalesBuf, dispatchPlan.minScalesBytes, "scalesBuf");
  assertBufferFits(opts.xBuf, dispatchPlan.minXBytes, "xBuf");
  assertBufferFits(opts.yBuf, dispatchPlan.minYBytes, "yBuf");

  const params = uniform(m, mxfp4Params(opts.rows, opts.cols, opts.tokens, opts.addResidual ?? false));
  try {
    const group = bind(m, state.matmulPipe, [opts.blocksBuf, opts.scalesBuf, opts.xBuf, opts.yBuf, params]);
    return [state.matmulPipe, group, dispatchPlan.dispatchX, dispatchPlan.dispatchY];
  } catch (error) {
    releaseUniformBuffer(m, params);
    throw error;
  }
}
