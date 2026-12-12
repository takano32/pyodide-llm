// T1814: Unit tests for src/runtime/gpu/mxfp4.ts — WebGPU (naga/Dawn) WGSL compatibility,
// boundary dimensions, numerical stability, buffer size checks, and uniform buffer cleanup.

import { describe, expect, it } from "vitest";
import type { Model } from "../../src/runtime/gpu/device.ts";
import {
  DEFAULT_MAX_WORKGROUPS_PER_DIM,
  MXFP4_BLOCK_SIZE,
  MXFP4_WORKGROUP_SIZE,
  mxfp4MatmulPass,
  mxfp4MatvecPass,
  prepareMxfp4,
  validateMxfp4Dimensions,
} from "../../src/runtime/gpu/mxfp4.ts";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";
import { e8m0ToFloat32, matmulMxfp4LikeCpu, matvecMxfp4LikeCpu } from "../../src/runtime/shaders/mxfp4.ts";

function makeFakeBuffer(label: string, size: number, onDestroy?: () => void): GPUBuffer {
  return {
    label,
    size,
    usage: 0x80,
    mapState: "unmapped",
    destroy() {
      if (onDestroy) onDestroy();
    },
    getMappedRange() {
      return new ArrayBuffer(0);
    },
    async mapAsync() {},
    unmap() {},
  };
}

function makeFakePipeline(label: string): GPUComputePipeline {
  return {
    label,
    getBindGroupLayout(): GPUBindGroupLayout {
      return { label: `${label}:layout` };
    },
  };
}

interface MockGpuHarness {
  model: Model;
  compiledCodes: string[];
  writtenUniforms: Uint32Array[];
  createdBuffers: GPUBuffer[];
  destroyedLabels: string[];
}

function isModelLike(value: unknown): value is Model {
  return typeof value === "object" && value !== null;
}

function createMockModel(opts: {
  maxWorkgroupsPerDim?: number;
  failCreateBindGroup?: boolean;
  failDestroyUniform?: boolean;
} = {}): MockGpuHarness {
  const compiledCodes: string[] = [];
  const writtenUniforms: Uint32Array[] = [];
  const createdBuffers: GPUBuffer[] = [];
  const destroyedLabels: string[] = [];
  const owned: GPUBuffer[] = [];

  const device = {
    limits: {
      maxComputeWorkgroupsPerDimension: opts.maxWorkgroupsPerDim ?? DEFAULT_MAX_WORKGROUPS_PER_DIM,
    },
    createShaderModule(desc: { code: string }) {
      compiledCodes.push(desc.code);
      return { label: "mxfp4-module" };
    },
    async createComputePipelineAsync(desc: { compute?: { module?: { label?: string } } }) {
      return makeFakePipeline(desc.compute?.module?.label ?? "mxfp4-pipe");
    },
    createBuffer(desc: { size: number; usage: number }) {
      const label = `u:${createdBuffers.length}:${desc.size}`;
      const buf = makeFakeBuffer(label, desc.size, () => {
        destroyedLabels.push(label);
        if (opts.failDestroyUniform) {
          throw new Error("simulated destroy failure");
        }
      });
      createdBuffers.push(buf);
      return buf;
    },
    createBindGroup(desc: { layout: GPUBindGroupLayout; entries: GPUBindGroupEntry[] }): GPUBindGroup {
      if (opts.failCreateBindGroup) {
        throw new Error("simulated bind group validation error");
      }
      return { label: `bg:${desc.entries.length}` };
    },
    queue: {
      writeBuffer(_target: GPUBuffer, _offset: number, data: ArrayBufferView | ArrayBuffer) {
        if (ArrayBuffer.isView(data)) {
          const copy = new Uint32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
          writtenUniforms.push(copy);
        }
      },
    },
  };

  const stub: unknown = { device, owned };
  if (!isModelLike(stub)) {
    throw new Error("unreachable");
  }
  return { model: stub, compiledCodes, writtenUniforms, createdBuffers, destroyedLabels };
}

describe("MXFP4 WGSL naga/Dawn compatibility (T1814)", () => {
  it("declares valid workgroup_size(64), 16-byte uniform struct, 5 bindings, and bounds/E8M0 guards", () => {
    for (const [name, wgsl] of [
      ["MXFP4_MATVEC", ENGINE.MXFP4_MATVEC],
      ["MXFP4_MATMUL", ENGINE.MXFP4_MATMUL],
    ] as const) {
      expect(wgsl, `${name} workgroup size`).toContain("@compute @workgroup_size(64)");
      expect(wgsl, `${name} binding 0`).toContain("@group(0) @binding(0) var<storage, read>");
      expect(wgsl, `${name} binding 1`).toContain("@group(0) @binding(1) var<storage, read>");
      expect(wgsl, `${name} binding 2`).toContain("@group(0) @binding(2) var<storage, read>");
      expect(wgsl, `${name} binding 3`).toContain("@group(0) @binding(3) var<storage, read_write>");
      expect(wgsl, `${name} binding 4`).toContain("@group(0) @binding(4) var<uniform>");
      expect(wgsl, `${name} E8M0 NaN sentinel`).toContain("if (e == 255u) { return 0.0; }");
      expect(wgsl, `${name} E8M0 subnormal`).toContain("if (e == 0u) { return bitcast<f32>(0x00400000u); }");
      expect(wgsl, `${name} no f16 extension required`).not.toContain("enable f16");
    }
    expect(ENGINE.MXFP4_MATVEC).toContain("if (row >= mx_p.rows) { return; }");
    expect(ENGINE.MXFP4_MATMUL).toContain("if (row >= mxm_p.rows || tok >= mxm_p.tokens) { return; }");
  });
});

describe("validateMxfp4Dimensions (T1814)", () => {
  it("computes exact dispatch counts and minimum buffer bytes for normal and boundary shapes", () => {
    const tiny = validateMxfp4Dimensions(1, MXFP4_BLOCK_SIZE, 1);
    expect(tiny).toEqual({
      dispatchX: 1,
      dispatchY: 1,
      blocksPerRow: 1,
      wordsPerRow: 4,
      minBlocksBytes: 16,
      minScalesBytes: 4,
      minXBytes: 128,
      minYBytes: 4,
    });

    const nonMultipleRows = validateMxfp4Dimensions(MXFP4_WORKGROUP_SIZE + 1, 128, 7);
    expect(nonMultipleRows.dispatchX).toBe(2);
    expect(nonMultipleRows.dispatchY).toBe(7);
    expect(nonMultipleRows.blocksPerRow).toBe(4);
    expect(nonMultipleRows.wordsPerRow).toBe(16);
    expect(nonMultipleRows.minBlocksBytes).toBe(65 * 16 * 4);
    expect(nonMultipleRows.minScalesBytes).toBe(65 * 4);
    expect(nonMultipleRows.minXBytes).toBe(7 * 128 * 4);
    expect(nonMultipleRows.minYBytes).toBe(7 * 65 * 4);
  });

  it("rejects non-multiple-of-32 cols and non-positive/non-finite dimensions", () => {
    expect(() => validateMxfp4Dimensions(64, 16)).toThrow(/multiple of 32/);
    expect(() => validateMxfp4Dimensions(64, 33)).toThrow(/multiple of 32/);
    expect(() => validateMxfp4Dimensions(0, 32)).toThrow(/invalid rows/);
    expect(() => validateMxfp4Dimensions(-1, 32)).toThrow(/invalid rows/);
    expect(() => validateMxfp4Dimensions(1.5, 32)).toThrow(/invalid rows/);
    expect(() => validateMxfp4Dimensions(Number.NaN, 32)).toThrow(/invalid rows/);
    expect(() => validateMxfp4Dimensions(64, 0)).toThrow(/invalid cols/);
    expect(() => validateMxfp4Dimensions(64, Number.POSITIVE_INFINITY)).toThrow(/invalid cols/);
    expect(() => validateMxfp4Dimensions(64, 32, 0)).toThrow(/invalid tokens/);
    expect(() => validateMxfp4Dimensions(64, 32, -3)).toThrow(/invalid tokens/);
  });

  it("enforces maxComputeWorkgroupsPerDimension and WGSL u32 index limits", () => {
    expect(() => validateMxfp4Dimensions(64 * 10 + 1, 32, 1, 10)).toThrow(/dispatchX.*exceeds/);
    expect(() => validateMxfp4Dimensions(64, 32, 11, 10)).toThrow(/dispatchY.*exceeds/);
    expect(() => validateMxfp4Dimensions(1_000_000, 64 * 1024, 1, 1_000_000)).toThrow(/u32 range/);
  });
});

describe("prepareMxfp4, mxfp4MatvecPass, and mxfp4MatmulPass (T1814)", () => {
  it("compiles both matvec and matmul pipelines and rejects uninitialized model", async () => {
    const harness = createMockModel();
    const state = await prepareMxfp4(harness.model);
    expect(state.matvecPipe).toBeDefined();
    expect(state.matmulPipe).toBeDefined();
    expect(harness.compiledCodes).toEqual([ENGINE.MXFP4_MATVEC, ENGINE.MXFP4_MATMUL]);

    const badStub: unknown = {};
    if (!isModelLike(badStub)) throw new Error("unreachable");
    await expect(prepareMxfp4(badStub)).rejects.toThrow(/device is not initialized/);
  });

  it("builds valid matvec and matmul passes with exact uniforms and supports buffer slices", async () => {
    const harness = createMockModel();
    const state = await prepareMxfp4(harness.model);
    const planVec = validateMxfp4Dimensions(65, 64, 1);

    const blocks = makeFakeBuffer("blocks", planVec.minBlocksBytes + 64);
    const scales = makeFakeBuffer("scales", planVec.minScalesBytes);
    const x = makeFakeBuffer("x", planVec.minXBytes);
    const y = makeFakeBuffer("y", planVec.minYBytes);

    const [vecPipe, vecGroup, vecX, vecY] = mxfp4MatvecPass(harness.model, state, {
      blocksBuf: { buffer: blocks, offset: 32, size: planVec.minBlocksBytes },
      scalesBuf: scales,
      xBuf: x,
      yBuf: y,
      rows: 65,
      cols: 64,
      addResidual: true,
    });
    expect(vecPipe).toBe(state.matvecPipe);
    expect(vecGroup.label).toBe("bg:5");
    expect(vecX).toBe(2);
    expect(vecY).toBe(1);
    expect(Array.from(harness.writtenUniforms[0])).toEqual([65, 64, 1, 1]);
    expect(harness.model.owned).toHaveLength(1);

    const planMat = validateMxfp4Dimensions(65, 64, 4);
    const xMat = makeFakeBuffer("xMat", planMat.minXBytes);
    const yMat = makeFakeBuffer("yMat", planMat.minYBytes);
    const [matPipe, matGroup, matX, matY] = mxfp4MatmulPass(harness.model, state, {
      blocksBuf: blocks,
      scalesBuf: scales,
      xBuf: xMat,
      yBuf: yMat,
      rows: 65,
      cols: 64,
      tokens: 4,
      addResidual: false,
    });
    expect(matPipe).toBe(state.matmulPipe);
    expect(matGroup.label).toBe("bg:5");
    expect(matX).toBe(2);
    expect(matY).toBe(4);
    expect(Array.from(harness.writtenUniforms[1])).toEqual([65, 64, 4, 0]);
    expect(harness.model.owned).toHaveLength(2);
  });

  it("rejects undersized buffers before allocating any uniform buffer", async () => {
    const harness = createMockModel();
    const state = await prepareMxfp4(harness.model);
    const plan = validateMxfp4Dimensions(64, 64, 1);

    expect(() =>
      mxfp4MatvecPass(harness.model, state, {
        blocksBuf: makeFakeBuffer("small-blocks", plan.minBlocksBytes - 4),
        scalesBuf: makeFakeBuffer("scales", plan.minScalesBytes),
        xBuf: makeFakeBuffer("x", plan.minXBytes),
        yBuf: makeFakeBuffer("y", plan.minYBytes),
        rows: 64,
        cols: 64,
      }),
    ).toThrow(/blocksBuf too small/);
    expect(harness.createdBuffers).toHaveLength(0);
    expect(harness.model.owned).toHaveLength(0);
  });

  it("destroys and removes the uniform buffer if bind() fails (no GPU buffer leak)", async () => {
    const harness = createMockModel({ failCreateBindGroup: true });
    const state = await prepareMxfp4(harness.model);
    const plan = validateMxfp4Dimensions(64, 64, 2);

    const opts = {
      blocksBuf: makeFakeBuffer("blocks", plan.minBlocksBytes),
      scalesBuf: makeFakeBuffer("scales", plan.minScalesBytes),
      xBuf: makeFakeBuffer("x", plan.minXBytes),
      yBuf: makeFakeBuffer("y", plan.minYBytes),
      rows: 64,
      cols: 64,
      tokens: 2,
    };

    expect(() => mxfp4MatvecPass(harness.model, state, opts)).toThrow(/simulated bind group validation error/);
    expect(harness.destroyedLabels).toHaveLength(1);
    expect(harness.model.owned).toHaveLength(0);

    expect(() => mxfp4MatmulPass(harness.model, state, opts)).toThrow(/simulated bind group validation error/);
    expect(harness.destroyedLabels).toHaveLength(2);
    expect(harness.model.owned).toHaveLength(0);
  });

  it("preserves the original bind error even if uniform destroy() throws during rollback", async () => {
    const harness = createMockModel({ failCreateBindGroup: true, failDestroyUniform: true });
    const state = await prepareMxfp4(harness.model);
    const plan = validateMxfp4Dimensions(32, 32, 1);

    expect(() =>
      mxfp4MatvecPass(harness.model, state, {
        blocksBuf: makeFakeBuffer("blocks", plan.minBlocksBytes),
        scalesBuf: makeFakeBuffer("scales", plan.minScalesBytes),
        xBuf: makeFakeBuffer("x", plan.minXBytes),
        yBuf: makeFakeBuffer("y", plan.minYBytes),
        rows: 32,
        cols: 32,
      }),
    ).toThrow(/simulated bind group validation error/);
    expect(harness.destroyedLabels).toHaveLength(1);
    expect(harness.model.owned).toHaveLength(0);
  });
});

describe("MXFP4 numerical stability and E8M0 edge exponents (T1814)", () => {
  it("decodes E8M0 subnormal (0), unit (127), max normal (254), and sentinel (255 -> 0) cleanly", () => {
    expect(e8m0ToFloat32(0)).toBe(2 ** -127);
    expect(e8m0ToFloat32(127)).toBe(1);
    expect(e8m0ToFloat32(254)).toBe(2 ** 127);
    expect(e8m0ToFloat32(255)).toBe(0);
    expect(Number.isFinite(e8m0ToFloat32(255))).toBe(true);
  });

  it("matches matvec and single-token matmul with residual accumulation and E8M0=255 zeroing", () => {
    const rows = 2;
    const cols = 32;
    // Row 0: all codes 0x2 (+1.0), scale 127 (1.0). Row 1: all codes 0x7 (+6.0), scale 255 (sentinel -> 0.0).
    const blocks = new Uint32Array([
      0x22222222, 0x22222222, 0x22222222, 0x22222222,
      0x77777777, 0x77777777, 0x77777777, 0x77777777,
    ]);
    const scales = new Uint32Array([127 | (255 << 8)]);
    const x = new Float32Array(cols).fill(0.5);
    const initOut = new Float32Array([1.25, -2.5]);

    const vec = matvecMxfp4LikeCpu(blocks, scales, x, rows, cols, initOut);
    const mat = matmulMxfp4LikeCpu(blocks, scales, x, rows, cols, 1, initOut);

    expect(vec[0]).toBeCloseTo(1.25 + 32 * 0.5, 5);
    expect(vec[1]).toBeCloseTo(-2.5, 5);
    expect(Array.from(mat)).toEqual(Array.from(vec));
  });
});
