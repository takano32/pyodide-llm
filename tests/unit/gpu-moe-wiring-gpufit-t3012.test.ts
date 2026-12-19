// tests/unit/gpu-moe-wiring-gpufit-t3012.test.ts (T3012):
// Unit tests for WebGPU MoE wiring fixes (ergo_moe bias layer offset, real moe_router binding,
// block.ts post-FFN execution after MoE) and gpufit.ts CPU fallback guards.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { Moe, NgramPle, SparseAttn } from "../../src/runtime/contracts/form.ts";
import { gpuFit } from "../../src/runtime/forward/gpufit.ts";
import type { Placed, Shape } from "../../src/runtime/forward/gpufit.ts";
import type { Held } from "../../src/runtime/forward/kinds.ts";
import { linear } from "../../src/runtime/forward/linear.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";
import { block } from "../../src/runtime/gpu/block.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";
import { tokenPass } from "../../src/runtime/gpu/tokenrun.ts";
import type { TokenForm } from "../../src/runtime/gpu/tokens.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

function makeHeld(rows: number, n: number, offset = 0): Held {
  return {
    rows,
    n,
    kind: "int8",
    group: 32,
    layer: (l: number) => [offset + l * rows * n, offset + 10000 + l * rows * (n / 32) * 4],
  };
}

function makeBaseShape(overrides: Partial<Shape> = {}): Shape {
  return {
    dim: 8,
    hidden: 24,
    layers: 2,
    heads: 2,
    kvHeads: 1,
    headSize: 4,
    kvDim: 4,
    qDim: 8,
    vocab: 32,
    seqLen: 16,
    D: 32,
    halfKV: true,
    eps: 1e-5,
    rotary: 4,
    kvStart: 0,
    turning: true,
    layerNorm: false,
    gatedFfn: true,
    parallel: false,
    activation: "silu",
    local: false,
    windows: [0, 0],
    locals: [],
    extras: false,
    layerShapes: [
      { head: 4, kvHeads: 1, wide: false, stack: 0, kept: 0, reads: -1, double: false, turned: 4 },
      { head: 4, kvHeads: 1, wide: false, stack: 1, kept: 1, reads: -1, double: false, turned: 4 },
    ],
    valueNorm: false,
    softcap: 0,
    perLayer: null,
    counts: {},
    stackPlaces: {},
    scoreSoftcap: 0,
    gpuKinds: [{ kind: "attention", names: ["wq", "wk", "wv", "wo"], unfit: null, plan: {} }],
    stateful: false,
    rotated: 0,
    sharedClassifier: true,
    kinds: ["attention", "attention"],
    places: [0, 1],
    attending: 2,
    stateBytes: 0,
    ...overrides,
  };
}

function makeBaseWeights(overrides: Partial<Placed> = {}): Placed {
  return {
    base: 0,
    embedding: { kind: "int8", offset: 0, scales: 500, group: 32, shape: [32, 8] },
    wq: makeHeld(8, 8, 1000),
    wk: makeHeld(4, 8, 2000),
    wv: makeHeld(4, 8, 3000),
    wo: makeHeld(8, 8, 4000),
    w1: makeHeld(24, 8, 5000),
    w2: makeHeld(8, 24, 6000),
    w3: makeHeld(24, 8, 7000),
    wcls: makeHeld(32, 8, 8000),
    attW: 50000,
    ffnW: 50100,
    attB: 0,
    ffnB: 0,
    finalW: 50200,
    finalB: 0,
    bo: 0,
    b1: 0,
    b2: 0,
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

describe("T3012: gpufit.ts CPU fallback guards", () => {
  it("accepts valid ngram_ple on GPU (T3139.2.3) and rejects invalid ngram_ple parameters", () => {
    const pleBase: NgramPle = { n: 2, buckets: 64, dim: 8, target_layer: 0, quant: "int8" };
    expect(fit({ ngramPle: pleBase }).unfit()).toBeNull();
    expect(fit({ ngramPle: { ...pleBase, weights: true } }).unfit()).toBeNull();
    expect(fit({ ngramPle: { ...pleBase, buckets: 0 } }).unfit()).toBe(REASONS.pair);
    expect(fit({ ngramPle: { ...pleBase, target_layer: 99 } }).unfit()).toBe(REASONS.pair);
  });

  it("accepts both unlearned and learned sparse_attn (weights: true) on GPU (T3139.2.3)", () => {
    const baseSparse: SparseAttn = { index_heads: 2, index_dim: 4, block_size: 4, top_blocks: 2 };
    expect(fit({ sparseAttn: baseSparse }).unfit()).toBeNull();
    expect(fit({ sparseAttn: { ...baseSparse, weights: false } }).unfit()).toBeNull();
    expect(fit({ sparseAttn: { ...baseSparse, weights: true } }).unfit()).toBeNull();
    expect(fit({ sparseAttn: { ...baseSparse, index_heads: 0 } }).unfit()).toBe(REASONS.pair);
  });

  it("rejects moe.experts > 256 and MoE models missing uploaded MoE matrices", () => {
    const moeMatrices: Record<string, Held> = {
      moe_router: makeHeld(8, 8, 9000),
      moe_w1: makeHeld(16, 8, 10000),
      moe_w2: makeHeld(8, 16, 11000),
      moe_w3: makeHeld(16, 8, 12000),
    };
    const validMoe: Moe = { experts: 8, top_k: 2, shared: 0, expert_dim: 16, shared_dim: 0, norm_topk: true };

    // Missing all MoE matrices -> falls back to CPU
    expect(fit({ moe: validMoe }).unfit()).toBe(REASONS.pair);

    // Missing any single MoE matrix -> falls back to CPU
    for (const missingKey of ["moe_router", "moe_w1", "moe_w2", "moe_w3"] as const) {
      const partial = Object.fromEntries(Object.entries(moeMatrices).filter(([k]) => k !== missingKey));
      expect(fit({ moe: validMoe }, { own: { matrices: partial, vectors: {} } }).unfit()).toBe(REASONS.pair);
    }

    // experts > 256 -> falls back to CPU even when all MoE matrices are present
    expect(
      fit({ moe: { ...validMoe, experts: 257 } }, { own: { matrices: moeMatrices, vectors: {} } }).unfit(),
    ).toBe(REASONS.pair);

    // experts <= 256 with all 4 MoE matrices present -> fits on GPU
    expect(
      fit({ moe: { ...validMoe, experts: 256 } }, { own: { matrices: moeMatrices, vectors: {} } }).unfit(),
    ).toBeNull();
  });

  it("keeps Qwen4 norm_gate: sigmoid linear-attention and standard attention (attn_sinks compatible) on WebGPU", () => {
    const linearGpu = linear.gpu;
    expect(linearGpu).toBeDefined();
    const linearSizes = {
      dim: 8,
      hidden: 24,
      heads: 2,
      kvHeads: 1,
      headSize: 4,
      kvDim: 4,
      qDim: 8,
      widths: { linear: { read: 4, value: 8, mixed: 16 } },
      numbers: {
        linear: { every: 2, key_heads: 1, value_heads: 2, key_dim: 4, value_dim: 4, conv: 4, norm_gate: "sigmoid" as const },
      },
    };
    const linearPlan = linearGpu?.plan?.(linearSizes);
    expect(linearPlan?.linear?.normGate).toBe("sigmoid");
    const linearUnfit = linearGpu?.unfit?.(linearSizes);
    expect(linearUnfit).toBeNull();
    expect(
      fit({
        gpuKinds: [
          { kind: "attention", names: ["wq", "wk", "wv", "wo"], unfit: null, plan: {} },
          { kind: "linear", names: ["wqkv", "wz", "wout"], unfit: linearUnfit ?? null, plan: linearPlan ?? {} },
        ],
        kinds: ["linear", "attention"],
        places: [0, 0],
        attending: 1,
      }).unfit(),
    ).toBeNull();
  });
});

describe("T3012: ergo_moe.wgsl layer bias offset", () => {
  it("computes bias_base = r_base / em_p.dim and indexes em_bias[bias_base + e] in both source and bundle", () => {
    const wgslPath = resolve(process.cwd(), "src/runtime/shaders/wgsl/ergo_moe.wgsl");
    const src = readFileSync(wgslPath, "utf8");
    expect(src).toContain("let bias_base = r_base / em_p.dim;");
    expect(src).toContain("em_bias[bias_base + e]");
    expect(src).not.toContain("em_bias[e]");
    expect(WGSL_MODULES.ergo_moe.trim()).toBe(minifyWgsl(src));
  });
});

describe("T3012: block.ts and tokenrun.ts MoE wiring", () => {
  type RecordedDispatch = { pipeline: string; entries: Array<{ binding: number; resource: unknown }> };

  function fakeBuf(label: string): GPUBuffer {
    return { label, size: 256, destroy() {} } as unknown as GPUBuffer;
  }

  function fakePipe(label: string): GPUComputePipeline {
    return {
      label,
      getBindGroupLayout() {
        return { label: `${label}:layout` } as unknown as GPUBindGroupLayout;
      },
    } as unknown as GPUComputePipeline;
  }

  function fakeGroup(label: string): GPUBindGroup {
    return { label, entries: [] } as unknown as GPUBindGroup;
  }

  it("block.ts passes real moe_router (not vecs.ffn) and still executes all post-FFN steps after MoE", async () => {
    const dispatched: RecordedDispatch[] = [];
    const bufFfnVec = fakeBuf("v_ffn");
    const bufMoeRouter = fakeBuf("real_moe_router");

    const device = {
      limits: { maxComputeWorkgroupsPerDimension: 65535 },
      pushErrorScope() {},
      popErrorScope: async () => null,
      createBuffer(desc: { size: number }) {
        return fakeBuf(`u:${desc.size}`);
      },
      createBindGroup(desc: { layout: unknown; entries: Array<{ binding: number; resource: unknown }> }) {
        return { layout: desc.layout, entries: desc.entries } as unknown as GPUBindGroup;
      },
      createCommandEncoder() {
        let curPipe = "";
        let curEntries: Array<{ binding: number; resource: unknown }> = [];
        return {
          beginComputePass() {
            return {
              setPipeline(p: { label?: string }) {
                curPipe = p.label ?? "unknown";
              },
              setBindGroup(_idx: number, g: { label?: string; entries?: Array<{ binding: number; resource: unknown }> }) {
                curEntries = g.entries ?? [{ binding: 0, resource: { label: g.label ?? "" } }];
              },
              dispatchWorkgroups() {
                dispatched.push({ pipeline: curPipe, entries: curEntries });
              },
              end() {},
            };
          },
          finish() {
            return {};
          },
        };
      },
      queue: {
        writeBuffer() {},
        submit() {},
        async onSubmittedWorkDone() {},
      },
    } as unknown as GPUDevice;

    const pNorm = fakePipe("norm");
    const pNormAdd = fakePipe("normAdd");
    const pAdd = fakePipe("add");
    const pAct = fakePipe("dense_activation");
    const pScale = fakePipe("layer_scale");
    const pRouter = fakePipe("moe_router_pipe");
    const pGateUp = fakePipe("moe_gate_up_pipe");
    const pDown = fakePipe("moe_down_accum_pipe");
    const pGatedRes = fakePipe("gated_residual_pipe");
    const pErgoRes = fakePipe("ergo_residual_pipe");
    const pMat = fakePipe("mat_pipe");

    const mockModel = {
      device,
      owned: [],
      held: [],
      plan: {
        batch: 4,
        dim: 64,
        hidden: 128,
        layers: 1,
        blockLayers: 1,
        heads: 4,
        kvHeads: 2,
        headSize: 16,
        seqLen: 16,
        eps: 1e-5,
        parallel: false,
        layerNorm: false,
        direct: true,
        local: false,
        places: [0],
        kinds: ["attention"],
        shapes: [{ head: 16, kvHeads: 2, wide: false, stack: 0, kept: 0, reads: -1, double: false, turned: 16 }],
        perLayer: { width: 16, inputs: 0 },
        vectors: {},
        matrices: {},
      },
      forms: {
        form: { packed: false, tile: { rows: 4, tokens: 4 }, pipeline: pMat },
      },
      weights: {
        vectors: {
          attention: fakeBuf("v_att"),
          ffn: bufFfnVec,
        },
        matrices: {
          moe_router: { pieces: [{ layers: [[bufMoeRouter, null]] }] },
          moe_w1: { pieces: [{ layers: [[fakeBuf("moe_w1"), null]] }] },
          moe_w2: { pieces: [{ layers: [[fakeBuf("moe_w2"), null]] }] },
          moe_w3: { pieces: [{ layers: [[fakeBuf("moe_w3"), null]] }] },
        },
      },
      block: {
        norm: pNorm,
        normAdd: pNormAdd,
        add: pAdd,
        activation: pAct,
        scale: pScale,
        x: fakeBuf("x"),
        xb: fakeBuf("xb"),
        q: fakeBuf("q"),
        angles: fakeBuf("angles"),
        anglesLocal: null,
        angleHeads: [16, 0],
        states: [],
        step: fakeBuf("step"),
        rows: new Float32Array(4 * 64),
        turns: new Float32Array(4 * 16),
        turnsLocal: null,
        activationGroup: fakeGroup("dense_act_group"),
        quantizeXb: { pipeline: fakePipe("q_xb"), group: fakeGroup("q_xb_g"), x: 1 },
        quantizeFfn: { pipeline: fakePipe("q_ffn"), group: fakeGroup("q_ffn_g"), x: 1 },
        quantizeGate: { pipeline: fakePipe("q_gate"), group: fakeGroup("q_gate_g"), x: 1 },
        unrotateRows: null,
        embedRows: null,
        embedGroups: null,
        positionsBias: undefined,
        cache: { capacity: 16, keys: [fakeBuf("k0")], values: [fakeBuf("v0")], owned: [] },
        perLayer: {
          rows: fakeBuf("ple_rows"),
          quantizeStream: { pipeline: fakePipe("q_ple_s"), group: fakeGroup("q_ple_s_g"), x: 1 },
          quantizeGate: { pipeline: fakePipe("q_ple_g"), group: fakeGroup("q_ple_g_g"), x: 1 },
        },
        moe: {
          moe: { experts: 4, top_k: 2, shared: 0, expert_dim: 64, shared_dim: 0, norm_topk: true },
          dim: 64,
          batch: 4,
          routerPipe: pRouter,
          ergoRouter: false,
          emptyBias: fakeBuf("empty_bias"),
          gateUpPipe: pGateUp,
          downAccumPipe: pDown,
          topkIdx: fakeBuf("topk_idx"),
          topkWeight: fakeBuf("topk_w"),
          expertHidden: fakeBuf("exp_h"),
          moeOut: fakeBuf("moe_out"),
        },
        extensions: {
          gatedResidual: { spec: { streams: 4, rank: 2 }, mixPipe: pGatedRes, streamsOut: fakeBuf("streams_out") },
          ergoResidual: { residualPipe: pErgoRes },
          bindings: {
            gatedResidual: { streamsIn: fakeBuf("s_in"), betaBuf: fakeBuf("beta"), mixBuf: fakeBuf("mix") },
            ergoResidual: { normOutBuf: fakeBuf("ergo_norm"), gateBuf: fakeBuf("ergo_gate"), useSigmoid: true },
          },
        },
        layers: [
          {
            attentionNorm: fakeGroup("att_norm"),
            ffnNorm: fakeGroup("ffn_norm"),
            ffnPost: fakeGroup("ffn_post_group"),
            scale: fakeGroup("layer_scale_group"),
            gate: [],
            up: null,
            down: [],
            perLayer: {
              gate: [],
              activation: fakeGroup("ple_act_group"),
              projection: [],
              post: fakeGroup("ple_post_group"),
            },
            step() {
              return false;
            },
          },
        ],
      },
    } as unknown as Model;

    await block(mockModel, 2, 0, () => false, true);

    const pipes = dispatched.map((d) => d.pipeline);
    // MoE passes ran; dense FFN activation did NOT run for FFN (only perLayer activation ran after)
    expect(pipes).toContain("moe_router_pipe");
    expect(pipes).toContain("moe_gate_up_pipe");
    expect(pipes).toContain("moe_down_accum_pipe");

    // Verify routerBuf binding 1 is the real moe_router buffer, NOT v_ffn
    const routerDispatch = dispatched.find((d) => d.pipeline === "moe_router_pipe");
    expect(routerDispatch).toBeDefined();
    const binding1 = routerDispatch?.entries.find((e) => e.binding === 1)?.resource as { buffer?: { label?: string } } | undefined;
    expect(binding1?.buffer?.label).toBe("real_moe_router");
    expect(binding1?.buffer?.label).not.toBe("v_ffn");

    // Verify ALL post-FFN steps ran after moe_down_accum_pipe
    const moeDownIdx = pipes.indexOf("moe_down_accum_pipe");
    const afterMoe = dispatched.slice(moeDownIdx + 1);
    const afterPipes = afterMoe.map((d) => d.pipeline);
    expect(afterPipes).toContain("normAdd"); // layer.ffnPost + perLayer.post
    expect(afterPipes).toContain("dense_activation"); // perLayer.activation
    expect(afterPipes).toContain("gated_residual_pipe"); // extensions.gatedResidual
    expect(afterPipes).toContain("ergo_residual_pipe"); // extensions.ergoResidual
    expect(afterPipes).toContain("layer_scale"); // layer.scale
  });

  it("tokenrun.ts binds real moe_router (not V.ffn) and falls back cleanly when moe_router is absent", () => {
    const bufFfnVec = fakeBuf("v_ffn");
    const bufMoeRouter = fakeBuf("real_moe_router");

    const makeTokenModel = (includeRouter: boolean) => {
      const device = {
        limits: { maxComputeWorkgroupsPerDimension: 65535 },
        createBuffer(desc: { size: number }) {
          return fakeBuf(`u:${desc.size}`);
        },
        createBindGroup(desc: { layout: unknown; entries: Array<{ binding: number; resource: unknown }> }) {
          return { layout: desc.layout, entries: desc.entries } as unknown as GPUBindGroup;
        },
        queue: { writeBuffer() {} },
      } as unknown as GPUDevice;

      const pRouter = fakePipe("moe_router_pipe");
      const m = {
        device,
        owned: [],
        plan: {
          layers: 1,
          dim: 64,
          hidden: 128,
          heads: 4,
          kvHeads: 2,
          headSize: 16,
          seqLen: 64,
          eps: 1e-5,
          parallel: false,
          layerNorm: false,
          places: [0],
          kinds: ["attention"],
          shapes: [{ double: false }],
          matrices: { w1: { rows: 128 }, w2: { rows: 64 }, w3: { rows: 128 } },
          vectors: {},
        },
        weights: {
          tables: {
            embedding: [{ values: fakeBuf("emb_v"), scales: null, first: 0, rows: 16 }],
            classifier: [{ values: fakeBuf("cls_v"), scales: null, first: 0, rows: 16 }],
          },
          vectors: { attention: fakeBuf("v_att"), ffn: bufFfnVec },
          matrices: {
            w1: { pieces: [{ layers: [[fakeBuf("w1_0"), null]] }] },
            w2: { pieces: [{ layers: [[fakeBuf("w2_0"), null]] }] },
            w3: { pieces: [{ layers: [[fakeBuf("w3_0"), null]] }] },
            ...(includeRouter ? { moe_router: { pieces: [{ layers: [[bufMoeRouter, null]] }] } } : {}),
            moe_w1: { pieces: [{ layers: [[fakeBuf("moe_w1"), null]] }] },
            moe_w2: { pieces: [{ layers: [[fakeBuf("moe_w2"), null]] }] },
            moe_w3: { pieces: [{ layers: [[fakeBuf("moe_w3"), null]] }] },
          },
          joined: [{ gateUp: [fakeBuf("gu_0"), null] }],
        },
        block: {
          norm: fakePipe("norm"),
          add: fakePipe("add"),
          quantize: fakePipe("quantize"),
          activation: fakePipe("activation"),
          moe: {
            moe: { experts: 4, top_k: 2, shared: 0, expert_dim: 64, shared_dim: 0, norm_topk: true },
            dim: 64,
            batch: 4,
            routerPipe: pRouter,
            ergoRouter: false,
            emptyBias: fakeBuf("empty_bias"),
            gateUpPipe: fakePipe("moe_gate_up_pipe"),
            downAccumPipe: fakePipe("moe_down_accum_pipe"),
            topkIdx: fakeBuf("topk_idx"),
            topkWeight: fakeBuf("topk_w"),
            expertHidden: fakeBuf("exp_h"),
            moeOut: fakeBuf("moe_out"),
          },
        },
        tokens: {
          h: fakeBuf("h"),
          xb: fakeBuf("xb"),
          q: fakeBuf("q"),
          att: fakeBuf("att"),
          gate: fakeBuf("gate"),
          up: null,
          xq: fakeBuf("xq"),
          xs: fakeBuf("xs"),
          step: fakeBuf("step"),
          u: {
            norm: [fakeBuf("u_n0")],
            gateUp: [fakeBuf("u_gu0")],
            down: { 128: fakeBuf("u_down") },
            quantizeGate: { 128: fakeBuf("u_qg") },
            quantizeNormed: fakeBuf("u_qn"),
            hidden: { 128: fakeBuf("u_hid") },
          },
          kinds: { attention: { step: () => [] } },
        },
      } as unknown as Model;

      const form = {
        name: "mock-float",
        dp4a: false,
        subgroups: false,
        pipes: { glu: fakePipe("glu"), add: fakePipe("addMat") },
      } as unknown as TokenForm;

      return { m, form };
    };

    // With moe_router present -> router pass binds real_moe_router, not v_ffn
    const withRouter = makeTokenModel(true);
    const passes = tokenPass(withRouter.m, withRouter.form, { head: false, embed: false, positions: 4 });
    const routerPass = passes.find(([pipe]) => (pipe as unknown as { label: string }).label === "moe_router_pipe");
    expect(routerPass).toBeDefined();
    const routerEntries = (routerPass?.[1] as unknown as { entries: Array<{ binding: number; resource: { buffer?: { label?: string } } }> }).entries;
    const binding1 = routerEntries.find((e) => e.binding === 1);
    expect(binding1?.resource?.buffer?.label).toBe("real_moe_router");
    expect(binding1?.resource?.buffer?.label).not.toBe("v_ffn");

    // Without moe_router -> cleanly falls back to dense FFN (glu + addMat), no moe_router_pipe
    const withoutRouter = makeTokenModel(false);
    const fallbackPasses = tokenPass(withoutRouter.m, withoutRouter.form, { head: false, embed: false, positions: 4 });
    const fallbackLabels = fallbackPasses.map(([pipe]) => (pipe as unknown as { label: string }).label);
    expect(fallbackLabels).toEqual(["glu", "addMat"]);
  });
});
