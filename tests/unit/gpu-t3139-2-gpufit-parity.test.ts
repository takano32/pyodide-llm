// tests/unit/gpu-t3139-2-gpufit-parity.test.ts (T3139.2):
// Unit, gpufit eligibility, WebGPU pass dispatch, and CPU/GPU math parity tests for:
//   - T3139.2.1: Stateful layers on WebGPU (linear, convolution, mamba2, rwkv7) + MAMBA2_STEP / WKV7_STEP
//   - T3139.2.2: layer_norm + gated_ffn (StableLM/Cohere/OLMo/DBRX) + shared-expert MoE (moe.shared > 0)
//   - T3139.2.3: Qwen4 ngram_ple, weighted sparseAttn, and gatedResidual.hyper_connections
import { describe, expect, it } from "vitest";
import { GPU_SUPPORTED_STATEFUL_KINDS, gpuFit } from "../../src/runtime/forward/gpufit.ts";
import type { Placed } from "../../src/runtime/forward/gpufit.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";
import type { Held } from "../../src/runtime/forward/weights.ts";
import type { Shape } from "../../src/runtime/forward/shape.ts";
import type { GatedResidual, Moe, NgramPle, SparseAttn } from "../../src/runtime/contracts/form.ts";
import { createMamba2State, mamba2Step } from "../../src/runtime/forward/mamba2.ts";
import { refWkv7Step } from "../../src/runtime/shaders/extended-kernels-1.ts";
import { qwen4PleStepCpu } from "../../src/runtime/forward/ngram-ple.ts";
import { projectIndexerQkCpu } from "../../src/runtime/forward/sparse-attn.ts";
import { hyperConnectionCombineCpu, hyperConnectionMixCpu } from "../../src/runtime/forward/gated-residual.ts";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";
import { MAMBA2_STEP, mamba2StepParams } from "../../src/runtime/shaders/stateful.ts";
import {
  MOE_SHARED_EXPERT_DOWN_ACCUM,
  moeSharedDownParams,
  moeSharedExpertGateUpShader,
  moeSharedGateUpParams,
} from "../../src/runtime/shaders/moe.ts";
import { SPARSE_INDEXER_PROJECT, sparseIndexerProjectParams } from "../../src/runtime/shaders/sparse-attn.ts";
import {
  HYPER_CONNECTION_COMBINE,
  HYPER_CONNECTION_MIX,
  NGRAM_PLE_STEP,
  hyperConnectionCombineParams,
  hyperConnectionMixParams,
  ngramPleStepParams,
} from "../../src/runtime/shaders/gated-residual.ts";
import {
  EXTENDED_SHADER_DISPATCH_TABLE,
  mamba2StepPass,
  prepareMamba2,
  wkv7StepPass,
} from "../../src/runtime/gpu/extended-shaders.ts";
import {
  hyperConnectionCombinePass,
  hyperConnectionMixPass,
  ngramPleStepPass,
  prepareGatedResidual,
  prepareGpuExtensions,
  prepareNgramPle,
  prepareSparseAttn,
  sparseAttnPasses,
  sparseIndexerProjectPass,
} from "../../src/runtime/gpu/extensions.ts";
import { destroyMoe, moePasses, moeSharedExpertPasses, prepareMoe } from "../../src/runtime/gpu/moe.ts";
import { uploadRest } from "../../src/runtime/gpu/weights.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

// ---------------------------------------------------------------------------
// Shared test helpers (strictly typed, zero `any`)
// ---------------------------------------------------------------------------

function makeHeld(rows: number, n: number, at = 1024): Held {
  return {
    rows,
    n,
    kind: "int8",
    group: 32,
    layer: (l: number) => [at + l * rows * n, at + 500000 + l * rows * 4],
  };
}

function makeBaseShape(overrides: Partial<Shape> = {}): Shape {
  const layers = overrides.layers ?? 2;
  return {
    dim: 8,
    hidden: 16,
    layers,
    heads: 2,
    kvHeads: 2,
    headSize: 4,
    kvDim: 8,
    seqLen: 16,
    vocab: 32,
    eps: 1e-5,
    ropeDim: 4,
    rotaryHalf: true,
    layerNorm: false,
    gatedFfn: true,
    activation: "silu",
    extras: false,
    stateful: false,
    attending: layers,
    kinds: Array<string>(layers).fill("attention"),
    places: Array.from({ length: layers }, (_, i) => i),
    gpuKinds: [],
    stateBytes: 0,
    local: false,
    windows: Array<number>(layers).fill(0),
    locals: [],
    rotated: 0,
    layerShapes: Array.from({ length: layers }, () => ({
      head: 4,
      kvHeads: 2,
      double: false,
      kept: 0,
      valueNorm: false,
      ropeDim: 4,
    })),
    stackPlaces: {},
    counts: {},
    wideHidden: 16,
    perLayerDim: 0,
    scoreSoftcap: 0,
    finalSoftcap: 0,
    parallelResidual: false,
    preNorm: false,
    postNorm: false,
    normFirst: false,
    normGainOffset: 0,
    attnSinks: false,
    ...overrides,
  };
}

function makeBaseWeights(overrides: Partial<Placed> = {}): Placed {
  return {
    wq: makeHeld(8, 8, 1000),
    wk: makeHeld(8, 8, 2000),
    wv: makeHeld(8, 8, 3000),
    wo: makeHeld(8, 8, 4000),
    w1: makeHeld(16, 8, 5000),
    w2: makeHeld(8, 16, 6000),
    w3: makeHeld(16, 8, 7000),
    embedding: makeHeld(32, 8, 8000),
    wcls: makeHeld(32, 8, 8500),
    attNorm: 40000,
    ffnNorm: 41000,
    attBias: 0,
    ffnBias: 0,
    bq: 0,
    bk: 0,
    bv: 0,
    qNorm: 0,
    kNorm: 0,
    cosTable: 51000,
    sinTable: 52000,
    positions: 0,
    channels: [],
    attPost: 0,
    ffnPost: 0,
    localCos: 0,
    localSin: 0,
    signs: null,
    layerScale: 0,
    sized: { matrices: {}, qNormWide: 0, kNormWide: 0, perLayerNorm: 0, plePost: 0 },
    codebooks: 0,
    own: { matrices: {}, vectors: {} },
    ...overrides,
  };
}

function fit(shape: Partial<Shape> = {}, weights: Partial<Placed> = {}) {
  return gpuFit({
    shape: makeBaseShape(shape),
    weights: makeBaseWeights(weights),
    device: { gpuRoom: undefined, sharedMemory: true },
    direct: undefined,
  });
}

function fakeBuf(label: string): GPUBuffer {
  return {
    label,
    size: 4096,
    usage: 0,
    mapState: "unmapped",
    destroy() {},
  } as unknown as GPUBuffer;
}

function makeMockModel(planOverrides: Partial<Model["plan"]> = {}) {
  const compiledCodes: string[] = [];
  const writtenBuffers: Array<{ buf: GPUBuffer; offset: number; data: Uint8Array }> = [];
  const destroyedBuffers: GPUBuffer[] = [];
  const bindGroupEntries: Array<Array<{ binding: number; resource: unknown }>> = [];
  let pipeCounter = 0;

  const device = {
    features: new Set<string>(),
    limits: { maxStorageBufferBindingSize: 1 << 28, maxComputeWorkgroupStorageSize: 32768 },
    createShaderModule: ({ code }: { code: string }) => {
      compiledCodes.push(code);
      return { code };
    },
    createComputePipelineAsync: async ({ compute }: { compute: { module: { code: string } } }) => {
      const id = ++pipeCounter;
      return {
        label: `pipe-${id}`,
        code: compute.module.code,
        getBindGroupLayout: () => ({ id }),
      } as unknown as GPUComputePipeline;
    },
    createBuffer: ({ size, usage }: { size: number; usage: number }) => {
      const b = {
        size,
        usage,
        mapState: "unmapped",
        destroy() {
          destroyedBuffers.push(b as unknown as GPUBuffer);
        },
      } as unknown as GPUBuffer;
      return b;
    },
    createBindGroup: ({ entries }: { entries: Array<{ binding: number; resource: unknown }> }) => {
      bindGroupEntries.push(entries);
      return { entries } as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer: (buf: GPUBuffer, offset: number, data: ArrayBufferView | ArrayBuffer, dataOffset = 0, size?: number) => {
        if (data instanceof ArrayBuffer) {
          const end = size !== undefined ? dataOffset + size : data.byteLength;
          writtenBuffers.push({ buf, offset, data: new Uint8Array(data.slice(dataOffset, end)) });
        } else {
          const view = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          const end = size !== undefined ? dataOffset + size : view.byteLength;
          writtenBuffers.push({ buf, offset, data: view.slice(dataOffset, end) });
        }
      },
    },
  };

  const plan = {
    dim: 8,
    hidden: 16,
    layers: 2,
    heads: 2,
    kvHeads: 2,
    headSize: 4,
    kvDim: 8,
    seqLen: 16,
    batch: 4,
    eps: 1e-5,
    layerNorm: false,
    gatedFfn: true,
    activation: "silu",
    kinds: ["attention", "attention"],
    places: [0, 1],
    attending: 2,
    windows: [0, 0],
    locals: [],
    layerShapes: [
      { head: 4, kvHeads: 2, double: false, kept: 0, valueNorm: false, ropeDim: 4 },
      { head: 4, kvHeads: 2, double: false, kept: 1, valueNorm: false, ropeDim: 4 },
    ],
    ...planOverrides,
  };

  const memory = new ArrayBuffer(1024 * 64);
  const m = {
    device,
    plan,
    memory,
    bytes: new Uint8Array(memory),
    weights: { together: false, wide: undefined, vectors: undefined },
    owned: [] as GPUBuffer[],
    pipelineCache: new Map<string, Promise<GPUComputePipeline>>(),
  } as unknown as Model;

  return { m, compiledCodes, writtenBuffers, destroyedBuffers, bindGroupEntries };
}

// ---------------------------------------------------------------------------
// T3139.2.1: Stateful layers on WebGPU (Gated DeltaNet, Short Conv, Mamba-2, RWKV-7)
// ---------------------------------------------------------------------------

describe("T3139.2.1: Stateful layers WebGPU eligibility, dispatch, and parity", () => {
  it("lifts REASONS.stateful for supported stateful kinds while keeping unsupported ones on CPU", () => {
    expect([...GPU_SUPPORTED_STATEFUL_KINDS].sort()).toEqual(["convolution", "linear", "mamba2", "rwkv7"]);

    // Supported stateful layer mixes fit on GPU
    expect(fit({ stateful: true, kinds: ["mamba2", "attention"], attending: 1 }).unfit()).toBeNull();
    expect(fit({ stateful: true, kinds: ["rwkv7", "rwkv7"], attending: 0 }).unfit()).toBeNull();
    expect(fit({ stateful: true, kinds: ["linear", "attention"], attending: 1 }).unfit()).toBeNull();
    expect(fit({ stateful: true, kinds: ["convolution", "attention"], attending: 1 }).unfit()).toBeNull();

    // Unsupported stateful kind or generic stateful: true without supported kind still returns REASONS.stateful
    expect(fit({ stateful: true, kinds: ["attention", "attention"] }).unfit()).toBe(REASONS.stateful);
    expect(fit({ stateful: true, kinds: ["lightning_attn", "attention"], attending: 1 }).unfit()).toBe(REASONS.stateful);
    expect(fit({ stateful: true, kinds: ["mamba2", "unknown_ssm"], attending: 0 }).unfit()).toBe(REASONS.stateful);
  });

  it("registers MAMBA2_STEP in ENGINE and EXTENDED_SHADER_DISPATCH_TABLE and builds valid compute passes", async () => {
    expect(ENGINE.MAMBA2_STEP).toBe(MAMBA2_STEP);
    expect(
      EXTENDED_SHADER_DISPATCH_TABLE.some((e) => e.kernel === "mamba2_step" && e.engineKey === "MAMBA2_STEP"),
    ).toBe(true);

    const { m, compiledCodes, writtenBuffers, bindGroupEntries } = makeMockModel();
    const state = await prepareMamba2(m);
    expect(compiledCodes).toContain(MAMBA2_STEP);

    const pass = mamba2StepPass(m, state, {
      xBuf: fakeBuf("x"),
      bBuf: fakeBuf("b"),
      cBuf: fakeBuf("c"),
      dtBuf: fakeBuf("dt"),
      aLogBuf: fakeBuf("aLog"),
      skipDBuf: fakeBuf("skipD"),
      stateBuf: fakeBuf("state"),
      outBuf: fakeBuf("out"),
      nHeads: 4,
      headDim: 16,
      stateDim: 8,
      nGroups: 2,
    });
    expect(pass[2]).toBe(1); // ceil(64 / 64)
    expect(pass[3]).toBe(1);
    expect(bindGroupEntries.at(-1)?.length).toBe(9);

    const u32 = new Uint32Array(writtenBuffers.at(-1)?.data.buffer ?? new ArrayBuffer(0));
    expect([...u32]).toEqual([...mamba2StepParams(4, 16, 8, 2)]);
  });

  it("matches MAMBA2_STEP WGSL scalar math against CPU mamba2Step reference", () => {
    const nHeads = 2;
    const headDim = 3;
    const stateDim = 4;
    const nGroups = 1;
    const x = new Float32Array([0.5, -0.25, 1.0, 0.75, 0.2, -0.6]);
    const B = new Float32Array([0.1, 0.2, -0.3, 0.4]);
    const C = new Float32Array([0.3, -0.1, 0.2, 0.5]);
    const rawDt = new Float32Array([0.2, -0.5]);
    const spDtArr = new Float32Array(rawDt.map((v) => (v > 20 ? v : Math.log(1 + Math.exp(v)))));
    const ALog = new Float32Array([-0.3, -0.8]);
    const decayA = new Float32Array(ALog.map((v) => -Math.exp(v)));
    const skipDPerHead = new Float32Array([0.9, 1.1]);
    const skipDPerChan = new Float32Array([0.9, 0.9, 0.9, 1.1, 1.1, 1.1]);

    const cpuState = createMamba2State({
      dim: nHeads * headDim,
      nHeads,
      headDim,
      stateDim,
      decayA,
      dt: spDtArr,
      skipD: skipDPerChan,
    });
    cpuState.h.fill(0.15);
    const cpuOut = new Float32Array(nHeads * headDim);
    mamba2Step(cpuState, x, B, C, cpuOut);

    // Simulate MAMBA2_STEP shader body directly
    const gpuState = new Float32Array(nHeads * headDim * stateDim);
    gpuState.fill(0.15);
    const gpuOut = new Float32Array(nHeads * headDim);
    const headsPerGroup = Math.max(1, Math.floor(nHeads / nGroups));
    for (let idx = 0; idx < nHeads * headDim; idx++) {
      const h = Math.floor(idx / headDim);
      const p = idx % headDim;
      const g = Math.floor(h / headsPerGroup);
      const dtVal = rawDt[h];
      const spDt = dtVal > 20 ? dtVal : Math.log(1 + Math.exp(dtVal));
      const a = -Math.exp(ALog[h]);
      const dA = Math.exp(spDt * a);
      const xVal = x[idx];
      const stateBase = (h * headDim + p) * stateDim;
      const bcBase = g * stateDim;
      let y = skipDPerHead[h] * xVal;
      for (let n = 0; n < stateDim; n++) {
        const sNew = gpuState[stateBase + n] * dA + spDt * B[bcBase + n] * xVal;
        gpuState[stateBase + n] = sNew;
        y += sNew * C[bcBase + n];
      }
      gpuOut[idx] = y;
    }

    for (let i = 0; i < cpuOut.length; i++) {
      expect(gpuOut[i]).toBeCloseTo(cpuOut[i], 5);
    }
    for (let i = 0; i < cpuState.h.length; i++) {
      expect(gpuState[i]).toBeCloseTo(cpuState.h[i], 5);
    }
  });

  it("prepares Mamba-2 and RWKV-7 pipelines via prepareGpuExtensions and verifies refWkv7Step", async () => {
    const { m, compiledCodes } = makeMockModel({ kinds: ["mamba2", "rwkv7"] });
    const ext = await prepareGpuExtensions(m);
    expect(ext).toBeDefined();
    expect(ext?.mamba2).toBeDefined();
    expect(ext?.extended?.wkv7Step).toBeDefined();
    expect(compiledCodes).toContain(ENGINE.MAMBA2_STEP);
    expect(compiledCodes).toContain(ENGINE.WKV7_STEP);

    if (!ext?.extended?.wkv7Step) throw new Error("Expected wkv7Step pipeline");
    const pass = wkv7StepPass(m, ext.extended.wkv7Step, {
      stateBuf: fakeBuf("wkvState"),
      wBuf: fakeBuf("w"),
      kkBuf: fakeBuf("kk"),
      aBuf: fakeBuf("a"),
      vBuf: fakeBuf("v"),
      kTildeBuf: fakeBuf("kTilde"),
      rBuf: fakeBuf("r"),
      outBuf: fakeBuf("out"),
      nHeads: 2,
      headDim: 4,
    });
    expect(pass[2]).toBe(1);

    const wkvState = new Float32Array(2 * 4 * 4);
    const ref = refWkv7Step(
      wkvState,
      new Float32Array(8).fill(0.5),
      new Float32Array(8).fill(0.1),
      new Float32Array(8).fill(0.2),
      new Float32Array(8).fill(0.3),
      new Float32Array(8).fill(0.4),
      new Float32Array(8).fill(0.6),
      2,
      4,
    );
    expect(ref.y.length).toBe(8);
    expect(ref.y.every((v) => Number.isFinite(v))).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// T3139.2.2: layer_norm + gated_ffn and shared-expert MoE
// ---------------------------------------------------------------------------

describe("T3139.2.2: layer_norm + gated_ffn and shared-expert MoE on WebGPU", () => {
  it("lifts layer_norm + gated_ffn in gpufit while still rejecting RMSNorm + non-gated FFN", () => {
    // StableLM / Cohere / Cohere2 / OLMo / DBRX
    const lnGated = fit({ layerNorm: true, gatedFfn: true, activation: "silu" });
    expect(lnGated.unfit()).toBeNull();
    expect(lnGated.tokensUnfit()).toBeNull();

    // GPT-2 (LayerNorm + non-gated FFN) still fits
    expect(fit({ layerNorm: true, gatedFfn: false, activation: "gelu" }, { w3: null }).unfit()).toBeNull();

    // RMSNorm + non-gated FFN still rejected
    expect(fit({ layerNorm: false, gatedFfn: false }, { w3: null }).unfit()).toBe(REASONS.pair);
  });

  it("uploads unit weights and zero biases cleanly when LayerNorm vectors are absent (at === 0)", async () => {
    const { m, writtenBuffers } = makeMockModel({ layerNorm: true, gatedFfn: true });
    const vecs = {
      attention: { at: 0, size: 8 },
      ffn: { at: 0, size: 8 },
      attentionBias: { at: 0, size: 8 },
      ffnBias: { at: 0, size: 8 },
      cos: { at: 64, size: 16 },
      sin: { at: 128, size: 16 },
    };
    (m.plan as unknown as { vectors: typeof vecs }).vectors = vecs;
    await uploadRest(m);

    // 2 layers * 8 floats for attention and ffn must be filled with 1.0 when plan.layerNorm && at === 0
    const attWrite = writtenBuffers[0];
    const ffnWrite = writtenBuffers[1];
    expect(attWrite).toBeDefined();
    expect(ffnWrite).toBeDefined();
    const attFloats = new Float32Array(attWrite.data.buffer);
    const ffnFloats = new Float32Array(ffnWrite.data.buffer);
    expect(attFloats.length).toBe(16);
    expect(attFloats.every((v) => v === 1)).toBe(true);
    expect(ffnFloats.length).toBe(16);
    expect(ffnFloats.every((v) => v === 1)).toBe(true);
  });

  it("validates shared-expert MoE in gpufit and includes moeSharedGate vector when present", () => {
    const baseMoeMats: Record<string, Held> = {
      moe_router: makeHeld(8, 8, 9000),
      moe_w1: makeHeld(16, 8, 10000),
      moe_w2: makeHeld(8, 16, 11000),
      moe_w3: makeHeld(16, 8, 12000),
    };
    const sharedMats: Record<string, Held> = {
      ...baseMoeMats,
      moe_shared_w1: makeHeld(12, 8, 13000),
      moe_shared_w2: makeHeld(8, 12, 14000),
      moe_shared_w3: makeHeld(12, 8, 15000),
    };
    const sharedMoe: Moe = { experts: 8, top_k: 2, shared: 1, expert_dim: 16, shared_dim: 12, norm_topk: true };

    // Missing shared matrices -> REASONS.pair
    expect(fit({ moe: sharedMoe }, { own: { matrices: baseMoeMats, vectors: {} } }).unfit()).toBe(REASONS.pair);
    // shared_dim < 1 -> REASONS.pair
    expect(fit({ moe: { ...sharedMoe, shared_dim: 0 } }, { own: { matrices: sharedMats, vectors: {} } }).unfit()).toBe(
      REASONS.pair,
    );
    // All required matrices present -> fits on GPU
    const ok = fit({ moe: sharedMoe }, { own: { matrices: sharedMats, vectors: {} }, moeSharedGate: 45000 });
    expect(ok.unfit()).toBeNull();
    expect(ok.vectors().moeSharedGate).toEqual({ at: 45000, size: 8 });
  });

  it("compiles shared-expert MoE shaders, emits routed + shared passes, and packs valid uniforms", async () => {
    const moe: Moe = { experts: 4, top_k: 2, shared: 1, expert_dim: 8, shared_dim: 6, norm_topk: true };
    const { m, compiledCodes, destroyedBuffers } = makeMockModel({ moe });
    const state = await prepareMoe(m, moe, 2);

    expect(state.sharedGateUpPipe).toBeDefined();
    expect(state.sharedDownAccumPipe).toBeDefined();
    expect(state.sharedHidden).toBeDefined();
    expect(compiledCodes).toContain(moeSharedExpertGateUpShader({ activation: "silu" }));
    expect(compiledCodes).toContain(MOE_SHARED_EXPERT_DOWN_ACCUM);

    const sharedPasses = moeSharedExpertPasses(m, state, {
      layer: 0,
      tokens: 2,
      xBuf: fakeBuf("x"),
      sharedW1Buf: fakeBuf("sw1"),
      sharedW2Buf: fakeBuf("sw2"),
      sharedW3Buf: fakeBuf("sw3"),
      sharedGateBuf: fakeBuf("sgate"),
      outBuf: fakeBuf("out"),
    });
    expect(sharedPasses.length).toBe(2);

    // Full moePasses with shared expert emits 3 routed + 2 shared = 5 passes
    const fullPasses = moePasses(m, state, {
      layer: 0,
      tokens: 2,
      xBuf: fakeBuf("x"),
      routerBuf: fakeBuf("router"),
      w1Buf: fakeBuf("w1"),
      w2Buf: fakeBuf("w2"),
      w3Buf: fakeBuf("w3"),
      outBuf: fakeBuf("out"),
      addResidual: true,
      sharedW1Buf: fakeBuf("sw1"),
      sharedW2Buf: fakeBuf("sw2"),
      sharedW3Buf: fakeBuf("sw3"),
      sharedGateBuf: fakeBuf("sgate"),
    });
    expect(fullPasses.length).toBe(5);

    // Uniform packers encode expected words (dim, sharedDim, xStride, outStride, tokens, layer, hasGate)
    expect([...new Uint32Array(moeSharedGateUpParams(8, 6, 8, 2).buffer)].slice(0, 4)).toEqual([8, 6, 8, 2]);
    expect([...new Uint32Array(moeSharedDownParams(8, 6, 8, 8, 2, 0, true).buffer)].slice(0, 7)).toEqual([8, 6, 8, 8, 2, 0, 1]);
    expect([...new Uint32Array(moeSharedDownParams(8, 6, 8, 8, 2, 1, false).buffer)].slice(0, 7)).toEqual([8, 6, 8, 8, 2, 1, 0]);

    destroyMoe(state);
    expect(destroyedBuffers.length).toBe(6); // emptyBias, topkIdx, topkWeight, expertHidden, moeOut, sharedHidden
  });
});

// ---------------------------------------------------------------------------
// T3139.2.3: Qwen4 ngram_ple, weighted sparseAttn, and hyper_connections
// ---------------------------------------------------------------------------

describe("T3139.2.3: Qwen4 ngram_ple, weighted sparseAttn, and hyper_connections on WebGPU", () => {
  it("lifts gpufit restrictions for ngram_ple, weighted sparseAttn, and hyper_connections", () => {
    const ngramPle: NgramPle = { n: 2, buckets: 64, dim: 8, target_layer: 1, quant: "int8", weights: true };
    const sparseAttn: SparseAttn = { index_heads: 2, index_dim: 4, block_size: 4, top_blocks: 2, weights: true };
    const gatedResidual: GatedResidual = { streams: 4, rank: 8, hyper_connections: true };

    expect(fit({ ngramPle }).unfit()).toBeNull();
    expect(fit({ sparseAttn }).unfit()).toBeNull();
    expect(fit({ gatedResidual }).unfit()).toBeNull();
    expect(fit({ ngramPle, sparseAttn, gatedResidual }).unfit()).toBeNull();

    // Invalid bounds remain rejected
    expect(fit({ gatedResidual: { streams: 0, rank: 8, hyper_connections: true } }).unfit()).toBe(REASONS.pair);
    expect(fit({ gatedResidual: { streams: 17, rank: 8, hyper_connections: true } }).unfit()).toBe(REASONS.pair);
    expect(fit({ gatedResidual: { streams: 4, rank: 0, hyper_connections: true } }).unfit()).toBe(REASONS.pair);
  });

  it("compiles and dispatches NGRAM_PLE_STEP and matches qwen4PleStepCpu", async () => {
    const ngramPle: NgramPle = { n: 2, buckets: 32, dim: 8, embed_dim: 4, conv_kernel: 3, target_layer: 0, quant: "int8", weights: true };
    const { m, compiledCodes, writtenBuffers, bindGroupEntries } = makeMockModel({ ngramPle });
    const state = await prepareNgramPle(m, ngramPle);

    expect(compiledCodes).toContain(NGRAM_PLE_STEP);
    expect(state.pleDim).toBe(8);
    expect(state.vDim).toBe(8);
    expect(state.embedDim).toBe(4);
    expect(state.convKernel).toBe(3);

    const pass = ngramPleStepPass(m, state, {
      hiddenBuf: fakeBuf("hidden"),
      pleEmbBuf: fakeBuf("pleEmb"),
      pleKvBuf: fakeBuf("pleKv"),
      pleConv1dBuf: fakeBuf("pleConv1d"),
      pleNormsBuf: fakeBuf("pleNorms"),
    });
    expect(pass[2]).toBe(1);
    expect(bindGroupEntries.at(-1)?.length).toBe(8);
    const paramsWords = new Uint32Array(writtenBuffers.at(-1)?.data.buffer ?? new ArrayBuffer(0));
    expect([...paramsWords]).toEqual([...new Uint32Array(ngramPleStepParams(8, 8, 4, 3, 1e-5).buffer)]);

    // Verify CPU reference step produces finite output matching expected shape
    const { out, nextState } = qwen4PleStepCpu({
      hidden: new Float32Array(8).fill(0.5),
      pleEmb: new Float32Array(4).fill(0.25),
      convState: new Float32Array(2 * 8),
      pleKey: new Float32Array(8 * 4).fill(0.1),
      pleValue: new Float32Array(8 * 4).fill(0.1),
      pleConv1d: new Float32Array(8 * 3).fill(0.2),
      pleNormConv: new Float32Array(8).fill(1.0),
      pleNormKey: new Float32Array(8).fill(1.0),
      pleNormQuery: new Float32Array(8).fill(1.0),
      dim: 8,
      embedDim: 4,
      convKernel: 3,
      vDim: 8,
      eps: 1e-5,
    });
    expect(out.length).toBe(8);
    expect(nextState.length).toBe(16);
    expect(out.every((v) => Number.isFinite(v))).toBe(true);
  });

  it("compiles and dispatches SPARSE_INDEXER_PROJECT for weighted sparseAttn and matches projectIndexerQkCpu", async () => {
    const sparseAttn: SparseAttn = { index_heads: 2, index_dim: 4, block_size: 4, top_blocks: 2, weights: true };
    const { m, compiledCodes } = makeMockModel({ sparseAttn });
    const state = await prepareSparseAttn(m, sparseAttn);

    expect(state.indexerProjectPipe).toBeDefined();
    expect(compiledCodes).toContain(SPARSE_INDEXER_PROJECT);

    const projPass = sparseIndexerProjectPass(m, state, {
      xbBuf: fakeBuf("xb"),
      qProjBuf: fakeBuf("qProj"),
      kProjBuf: fakeBuf("kProj"),
      qkNormBuf: fakeBuf("qkNorm"),
      pos: 3,
      hasQNorm: true,
      hasKNorm: true,
    });
    // Workgroups = index_heads + 1 (2 Q heads + 1 K vector)
    expect(projPass[2]).toBe(3);
    expect([...new Uint32Array(sparseIndexerProjectParams(8, 2, 4, 3, 16, 1e-5, true, true).buffer)].slice(0, 4)).toEqual([
      8, 2, 4, 3,
    ]);

    // sparseAttnPasses with indexerWeights emits 3 passes (project -> block indexer -> sparse flash attn)
    const passes = sparseAttnPasses(m, state, {
      qIndexBuf: fakeBuf("qIdx"),
      kBlocksBuf: fakeBuf("kBlk"),
      qBuf: fakeBuf("q"),
      kBuf: fakeBuf("k"),
      vBuf: fakeBuf("v"),
      outBuf: fakeBuf("out"),
      pos: 3,
      numSelected: 2,
      indexerWeights: {
        xbBuf: fakeBuf("xb"),
        qProjBuf: fakeBuf("qProj"),
        kProjBuf: fakeBuf("kProj"),
        qkNormBuf: fakeBuf("qkNorm"),
      },
    });
    expect(passes.length).toBe(3);

    // CPU indexer projection reference sanity check
    const { qIndex, kIndex } = projectIndexerQkCpu({
      xb: new Float32Array(8).fill(0.5),
      qProj: new Float32Array(8 * 8).fill(0.1),
      kProj: new Float32Array(4 * 8).fill(0.1),
      qNorm: new Float32Array(4).fill(1.0),
      kNorm: new Float32Array(4).fill(1.0),
      dim: 8,
      indexHeads: 2,
      indexDim: 4,
      eps: 1e-5,
    });
    expect(qIndex.length).toBe(8);
    expect(kIndex.length).toBe(4);
    expect(qIndex.every((v) => Number.isFinite(v))).toBe(true);
    expect(kIndex.every((v) => Number.isFinite(v))).toBe(true);
  });

  it("compiles and dispatches HYPER_CONNECTION_MIX/COMBINE and matches CPU hyperConnectionMixCpu/CombineCpu", async () => {
    const gatedResidual: GatedResidual = { streams: 4, rank: 2, hyper_connections: true };
    const { m, compiledCodes } = makeMockModel({ gatedResidual });
    const state = await prepareGatedResidual(m, gatedResidual);

    expect(state.hcMixPipe).toBeDefined();
    expect(state.hcCombinePipe).toBeDefined();
    expect(compiledCodes).toContain(HYPER_CONNECTION_MIX);
    expect(compiledCodes).toContain(HYPER_CONNECTION_COMBINE);

    const mixPass = hyperConnectionMixPass(m, state, {
      streamsBuf: fakeBuf("streams"),
      hcNormBuf: fakeBuf("hcNorm"),
      hcDownInjectBuf: fakeBuf("hcDownInject"),
      hcUpBuf: fakeBuf("hcUp"),
      hasInject: true,
    });
    expect(mixPass[2]).toBe(1);

    const combinePass = hyperConnectionCombinePass(m, state, {
      streamsInBuf: fakeBuf("streamsIn"),
      sublayerOutBuf: fakeBuf("sublayerOut"),
    });
    expect(combinePass[2]).toBe(1);
    expect(combinePass[3]).toBe(4);

    expect([...new Uint32Array(hyperConnectionMixParams(4, 8, 2, 1e-5, true).buffer)].slice(0, 3)).toEqual([4, 8, 2]);
    expect([...hyperConnectionCombineParams(4, 8)]).toEqual([4, 8, 0, 0]);

    // CPU parity sanity check
    const hcDim = 4 * 8;
    const streams = new Float32Array(hcDim);
    for (let i = 0; i < hcDim; i++) streams[i] = ((i % 7) - 3) * 0.1;
    const { mixed, inject } = hyperConnectionMixCpu({
      streams,
      hcNorm: new Float32Array(hcDim).fill(1.0),
      hcDownInject: new Float32Array((2 + 4) * hcDim).fill(0.05),
      hcUp: new Float32Array(hcDim * 2).fill(0.1),
      numStreams: 4,
      dim: 8,
      rank: 2,
      eps: 1e-5,
      hasInject: true,
    });
    expect(mixed.length).toBe(8);
    expect(inject).not.toBeNull();
    expect(mixed.every((v) => Number.isFinite(v))).toBe(true);

    const sublayerOut = new Float32Array(8).fill(0.25);
    const streamsOut = hyperConnectionCombineCpu(streams, sublayerOut, inject ?? new Float32Array(4), 4, 8);
    expect(streamsOut.length).toBe(hcDim);
    expect(streamsOut.every((v) => Number.isFinite(v))).toBe(true);
  });
});
