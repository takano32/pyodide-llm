// tests/unit/gpu-t3139-wiring-parity.test.ts (T3139.1.1, T3139.1.2):
// Unit and contract tests verifying full wiring and CPU reference parity for:
// - T3139.1.1: 7 extended kernels (gpu/extended-shaders.ts), gpu/lazy-extensions.ts, shaders/mlx4.ts, and gpu/moe.ts group router
// - T3139.1.2: 6 WGSL shaders (mla_attn, mla_attn_subgroup, llama4_attn, kv_q8_0_attn, subgroup_fallback, mxfp4_matmul/mxfp4_interleaved)
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Model } from "../../src/runtime/gpu/device.ts";
import {
  EXTENDED_SHADER_DISPATCH_TABLE,
  bidirectionalAttnMaskPass,
  bitnetTernaryDequantDotPass,
  depthwiseCausalConv1dPass,
  llama4AttnPass,
  mlaAttnPass,
  mlaCompressedKvProjPass,
  mlx4MatvecPass,
  moeSigmoidGroupTopkPass,
  prepareExtendedShaders,
  prepareLlama4Attn,
  prepareMlaAttn,
  prepareMlx4,
  vitPatchEmbedProjPass,
  wkv7StepPass,
} from "../../src/runtime/gpu/extended-shaders.ts";
import {
  ensureExtendedShaders,
  isExtendedShadersLoaded,
  llama4AttnPass as extLlama4AttnPass,
  mamba2StepPass as extMamba2StepPass,
  mlaAttnPass as extMlaAttnPass,
  mlx4MatvecPass as extMlx4MatvecPass,
  prepareGpuExtensions,
  releaseGpuExtensions,
  resetLazyExtensionCache,
  wkv7StepPass as extWkv7StepPass,
} from "../../src/runtime/gpu/extensions.ts";
import { capabilitiesFromPlan, loadExtensionChunk, selectRequiredShaderFamilies } from "../../src/runtime/gpu/lazy-extensions.ts";
import { moeGroupRouterPass, prepareMoe } from "../../src/runtime/gpu/moe.ts";
import { tokenPass } from "../../src/runtime/gpu/tokenrun.ts";
import type { TokenForm } from "../../src/runtime/gpu/tokens.ts";
import { SUBGROUP_FALLBACK, flashVec, flashVecReduce } from "../../src/runtime/shaders/attentionvec.ts";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";
import {
  BITNET_TERNARY_DEQUANT_DOT,
  DEPTHWISE_CAUSAL_CONV1D,
  WKV7_STEP,
} from "../../src/runtime/shaders/extended-kernels-1.ts";
import {
  BIDIRECTIONAL_ATTN_MASK,
  MLA_COMPRESSED_KV_PROJ,
  MOE_SIGMOID_GROUP_TOPK,
  VIT_PATCH_EMBED_PROJ,
} from "../../src/runtime/shaders/extended-kernels-2.ts";
import { KV_Q8_0_ATTN, kvQ8_0AttnLikeCpu, packKvQ8_0ForWgsl } from "../../src/runtime/shaders/kv-q8-0.ts";
import { LLAMA4_ATTN, llama4AttnLikeCpu, llama4AttnParams } from "../../src/runtime/shaders/llama4.ts";
import { MLA_ATTN, MLA_ATTN_SUBGROUP, mlaAttnLikeCpu, mlaAttnParams } from "../../src/runtime/shaders/mla.ts";
import { MLX4_GROUP, MLX4_MATVEC, matvecMlx4, matvecMlx4LikeCpu, mlx4MatvecParams } from "../../src/runtime/shaders/mlx4.ts";
import { MXFP4_INTERLEAVED_MATVEC, MXFP4_MATMUL, matvecMxfp4InterleavedLikeCpu } from "../../src/runtime/shaders/mxfp4.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function fakeBuf(label: string, size = 65536): GPUBuffer {
  return { label, size, destroy() {} } as unknown as GPUBuffer;
}

function fakePipe(label: string): GPUComputePipeline {
  return {
    label,
    getBindGroupLayout() {
      return { label: `${label}:layout` } as unknown as GPUBindGroupLayout;
    },
  } as unknown as GPUComputePipeline;
}

function makeMockGpuModel(opts: { subgroups?: boolean } = {}) {
  const compiledCodes: string[] = [];
  const writtenUniforms: Array<{ buf: GPUBuffer; bytes: number }> = [];
  const bindGroups: Array<{ pipeLabel: string; count: number }> = [];

  const device = {
    limits: { maxComputeWorkgroupsPerDimension: 65535 },
    createShaderModule({ code }: { code: string }) {
      compiledCodes.push(code);
      return { code } as unknown as GPUShaderModule;
    },
    async createComputePipelineAsync({ compute }: { compute: { module: { code: string } } }) {
      const code = compute.module.code;
      const matched = Object.entries(ENGINE).find(([, val]) => val === code)?.[0] ?? "custom";
      return fakePipe(matched);
    },
    createBuffer(desc: { size: number }) {
      return fakeBuf(`buf:${desc.size}`, desc.size);
    },
    createBindGroup(desc: { layout: { label?: string }; entries: unknown[] }) {
      const label = (desc.layout.label ?? "unknown").replace(/:layout$/, "");
      bindGroups.push({ pipeLabel: label, count: desc.entries.length });
      return { layout: desc.layout, entries: desc.entries } as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer(buf: GPUBuffer, _off: number, data: ArrayBufferView) {
        writtenUniforms.push({ buf, bytes: data.byteLength });
      },
    },
  } as unknown as GPUDevice;

  const m = {
    device,
    owned: [] as GPUBuffer[],
    features: {
      half: false,
      shuffles: Boolean(opts.subgroups),
      subgroups: Boolean(opts.subgroups),
      packed: false,
    },
    plan: {
      layers: 1,
      dim: 64,
      hidden: 128,
      heads: 4,
      kvHeads: 2,
      headSize: 32,
      seqLen: 64,
      batch: 4,
      eps: 1e-5,
      activation: "silu",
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
      vectors: { attention: fakeBuf("v_att"), ffn: fakeBuf("v_ffn") },
      matrices: {
        w1: { pieces: [{ layers: [[fakeBuf("w1"), null]] }] },
        w2: { pieces: [{ layers: [[fakeBuf("w2"), null]] }] },
        w3: { pieces: [{ layers: [[fakeBuf("w3"), null]] }] },
      },
      joined: [{ gateUp: [fakeBuf("gu"), null] }],
    },
    block: {
      norm: fakePipe("norm"),
      add: fakePipe("add"),
      quantize: fakePipe("quantize"),
      activation: fakePipe("activation"),
      cache: { capacity: 16, keys: [fakeBuf("k0")], values: [fakeBuf("v0")] },
    },
    tokens: {
      embed: fakePipe("embed"),
      sample: fakePipe("sample"),
      h: fakeBuf("h"),
      xb: fakeBuf("xb"),
      q: fakeBuf("q"),
      att: fakeBuf("att"),
      gate: fakeBuf("gate"),
      up: null,
      xq: fakeBuf("xq"),
      xs: fakeBuf("xs"),
      step: fakeBuf("step"),
      state: fakeBuf("state"),
      logits: fakeBuf("logits"),
      probs: fakeBuf("probs"),
      order: fakeBuf("order"),
      chosen: fakeBuf("chosen"),
      randoms: fakeBuf("randoms"),
      settings: fakeBuf("settings"),
      u: {
        embed: [fakeBuf("u_emb")],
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
    subgroups: Boolean(opts.subgroups),
    pipes: { glu: fakePipe("glu"), add: fakePipe("addMat") },
  } as unknown as TokenForm;

  return { m, form, compiledCodes, writtenUniforms, bindGroups };
}

describe("T3139.1.1: Extended kernels (7), lazy-extensions, MLX4, and MoE group router wiring", () => {
  it("registers all 7 extended kernels and MLX4_MATVEC in ENGINE and EXTENDED_SHADER_DISPATCH_TABLE", () => {
    expect(ENGINE.DEPTHWISE_CAUSAL_CONV1D).toBe(DEPTHWISE_CAUSAL_CONV1D);
    expect(ENGINE.WKV7_STEP).toBe(WKV7_STEP);
    expect(ENGINE.BITNET_TERNARY_DEQUANT_DOT).toBe(BITNET_TERNARY_DEQUANT_DOT);
    expect(ENGINE.MLA_COMPRESSED_KV_PROJ).toBe(MLA_COMPRESSED_KV_PROJ);
    expect(ENGINE.MOE_SIGMOID_GROUP_TOPK).toBe(MOE_SIGMOID_GROUP_TOPK);
    expect(ENGINE.BIDIRECTIONAL_ATTN_MASK).toBe(BIDIRECTIONAL_ATTN_MASK);
    expect(ENGINE.VIT_PATCH_EMBED_PROJ).toBe(VIT_PATCH_EMBED_PROJ);
    expect(ENGINE.MLX4_MATVEC).toBe(MLX4_MATVEC);
    expect(MLX4_MATVEC).toBe(matvecMlx4(MLX4_GROUP));
    expect(EXTENDED_SHADER_DISPATCH_TABLE.length).toBe(15);
    for (const entry of EXTENDED_SHADER_DISPATCH_TABLE) {
      expect(typeof ENGINE[entry.engineKey]).toBe("string");
    }
  });

  it("compiles all 7 extended kernels via prepareExtendedShaders and builds valid compute passes", async () => {
    const { m, bindGroups } = makeMockGpuModel();
    const state = await prepareExtendedShaders(m);
    expect(state.depthwiseCausalConv1d).toBeDefined();
    expect(state.wkv7Step).toBeDefined();
    expect(state.bitnetTernaryDequantDot).toBeDefined();
    expect(state.mlaCompressedKvProj).toBeDefined();
    expect(state.moeSigmoidGroupTopk).toBeDefined();
    expect(state.bidirectionalAttnMask).toBeDefined();
    expect(state.vitPatchEmbedProj).toBeDefined();

    if (
      !state.depthwiseCausalConv1d ||
      !state.wkv7Step ||
      !state.bitnetTernaryDequantDot ||
      !state.mlaCompressedKvProj ||
      !state.moeSigmoidGroupTopk ||
      !state.bidirectionalAttnMask ||
      !state.vitPatchEmbedProj
    ) {
      throw new Error("Expected all 7 extended pipelines");
    }

    const p1 = depthwiseCausalConv1dPass(m, state.depthwiseCausalConv1d, {
      xBuf: fakeBuf("x"),
      weightBuf: fakeBuf("w"),
      biasBuf: fakeBuf("b"),
      outBuf: fakeBuf("out"),
      seqLen: 4,
      channels: 32,
      kernelSize: 3,
    });
    expect([p1[2], p1[3]]).toEqual([2, 1]);

    const p2 = wkv7StepPass(m, state.wkv7Step, {
      stateBuf: fakeBuf("st"),
      wBuf: fakeBuf("w"),
      kkBuf: fakeBuf("kk"),
      aBuf: fakeBuf("a"),
      vBuf: fakeBuf("v"),
      kTildeBuf: fakeBuf("kt"),
      rBuf: fakeBuf("r"),
      yBuf: fakeBuf("y"),
      nHeads: 4,
      headDim: 32,
    });
    expect([p2[2], p2[3]]).toEqual([2, 1]);

    const p3 = bitnetTernaryDequantDotPass(m, state.bitnetTernaryDequantDot, {
      packedCodesBuf: fakeBuf("codes"),
      xBuf: fakeBuf("x"),
      outBuf: fakeBuf("out"),
      numElems: 128,
      scale: 0.5,
    });
    expect([p3[2], p3[3]]).toEqual([1, 1]);

    const p4 = mlaCompressedKvProjPass(m, state.mlaCompressedKvProj, {
      xBuf: fakeBuf("x"),
      wDkvBuf: fakeBuf("w_dkv"),
      wKrBuf: fakeBuf("w_kr"),
      cKvBuf: fakeBuf("c_kv"),
      kRopeBuf: fakeBuf("k_rope"),
      dim: 64,
      kvLoraRank: 96,
      qkRopeHeadDim: 32,
    });
    expect([p4[2], p4[3]]).toEqual([2, 1]);

    const p5 = moeSigmoidGroupTopkPass(m, state.moeSigmoidGroupTopk, {
      logitsBuf: fakeBuf("logits"),
      biasBuf: fakeBuf("bias"),
      outIndicesBuf: fakeBuf("idx"),
      outWeightsBuf: fakeBuf("w"),
      nExperts: 16,
      nGroups: 4,
      topkGroups: 2,
      topK: 4,
    });
    expect([p5[2], p5[3]]).toEqual([1, 1]);

    const p6 = bidirectionalAttnMaskPass(m, state.bidirectionalAttnMask, {
      scoresBuf: fakeBuf("scores"),
      paddingMaskBuf: fakeBuf("mask"),
      nHeads: 4,
      seqLen: 8,
    });
    expect([p6[2], p6[3]]).toEqual([4, 1]);

    const p7 = vitPatchEmbedProjPass(m, state.vitPatchEmbedProj, {
      patchesBuf: fakeBuf("patches"),
      weightBuf: fakeBuf("w"),
      biasBuf: fakeBuf("b"),
      outBuf: fakeBuf("out"),
      numPatches: 16,
      patchDim: 48,
      hiddenDim: 32,
    });
    expect([p7[2], p7[3]]).toEqual([8, 1]);

    expect(bindGroups.map((bg) => bg.count)).toEqual([5, 9, 4, 6, 5, 3, 5]);
  });

  it("wires lazy-extensions capabilitiesFromPlan into prepareGpuExtensions", async () => {
    const { m } = makeMockGpuModel();
    expect(selectRequiredShaderFamilies(capabilitiesFromPlan(m.plan))).toEqual(["core"]);

    const ext = await prepareGpuExtensions(m, {
      mlx4: true,
      kvQ8Attn: true,
      mlaAttn: true,
      llama4Attn: true,
      extended: true,
    });
    expect(ext).toBeDefined();
    expect(ext?.families).toEqual(["core", "sparse"]);
    expect(ext?.mlx4?.group).toBe(MLX4_GROUP);
    expect(ext?.kvQ8Attn).toBeDefined();
    expect(ext?.mlaAttn?.subgroups).toBe(false);
    expect(ext?.llama4Attn).toBeDefined();
    expect(ext?.extended?.wkv7Step).toBeDefined();
  });

  it("wires MLX4_MATVEC through prepareMlx4, mlx4MatvecPass, tokenPass, and CPU reference parity", async () => {
    const { m, form } = makeMockGpuModel();
    const mlx4 = await prepareMlx4(m);
    const params = mlx4MatvecParams(64, 64, 64);
    expect(Array.from(params)).toEqual([64, 64, 8, 1]);

    const pass = mlx4MatvecPass(m, mlx4, {
      wBuf: fakeBuf("w"),
      scalesBuf: fakeBuf("s"),
      biasesBuf: fakeBuf("b"),
      xBuf: fakeBuf("x"),
      yBuf: fakeBuf("y"),
      rows: 64,
      cols: 64,
    });
    expect([pass[2], pass[3]]).toEqual([1, 1]);

    m.block.extensions = {
      mlx4,
      bindings: {
        mlx4: { wBuf: fakeBuf("w"), scalesBuf: fakeBuf("s"), biasesBuf: fakeBuf("b"), rows: 64, cols: 64 },
      },
    };
    const passes = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 4 });
    const labels = passes.map(([pipe]) => (pipe as unknown as { label: string }).label);
    expect(labels).toEqual(["norm", "MLX4_MATVEC"]);

    // CPU reference check for 1 row x 64 cols (all nibbles = 2, scale = 0.5, bias = -0.25 => w = 0.75)
    const w = new Uint32Array(8).fill(0x22222222);
    const scales = new Float32Array([0.5]);
    const biases = new Float32Array([-0.25]);
    const x = new Float32Array(64).fill(1.0);
    const y = matvecMlx4LikeCpu(w, scales, biases, x, 1, 64, 64);
    expect(y[0]).toBeCloseTo(48.0, 4);
  });

  it("wires MOE_SIGMOID_GROUP_TOPK into gpu/moe.ts prepareMoe and moeGroupRouterPass", async () => {
    const { m } = makeMockGpuModel();
    const state = await prepareMoe(
      m,
      {
        experts: 16,
        top_k: 4,
        shared: 0,
        expert_dim: 64,
        shared_dim: 0,
        norm_topk: true,
        router: "sigmoid",
        n_group: 4,
        topk_group: 2,
        routed_scaling_factor: 2.5,
      },
      2,
    );
    expect(state.groupRouterPipe).toBeDefined();
    expect((state.groupRouterPipe as unknown as { label: string }).label).toBe("MOE_SIGMOID_GROUP_TOPK");
    const groupPass = moeGroupRouterPass(m, state, { logitsBuf: fakeBuf("router_logits") });
    expect([groupPass[2], groupPass[3]]).toEqual([1, 1]);
  });
});

describe("T3139.1.2: Wiring and parity for the 6 WGSL shaders", () => {
  it("wires mla_attn.wgsl & mla_attn_subgroup.wgsl with subgroup selection and CPU parity", async () => {
    expect(ENGINE.MLA_ATTN).toBe(MLA_ATTN);
    expect(ENGINE.MLA_ATTN_SUBGROUP).toBe(MLA_ATTN_SUBGROUP);
    expect(MLA_ATTN).toBe(WGSL_MODULES.mla_attn);
    expect(MLA_ATTN_SUBGROUP).toBe(WGSL_MODULES.mla_attn_subgroup);

    const noSg = makeMockGpuModel({ subgroups: false });
    const sg = makeMockGpuModel({ subgroups: true });
    const mlaBase = await prepareMlaAttn(noSg.m);
    const mlaSg = await prepareMlaAttn(sg.m);
    expect(mlaBase.subgroups).toBe(false);
    expect((mlaBase.attnPipe as unknown as { label: string }).label).toBe("MLA_ATTN");
    expect(mlaSg.subgroups).toBe(true);
    expect((mlaSg.attnPipe as unknown as { label: string }).label).toBe("MLA_ATTN_SUBGROUP");

    const params = mlaAttnParams(4, 32, 16, 48, 3);
    expect(Array.from(params)).toEqual([4, 32, 16, 48, 3, 48, 0, 0]);

    const pass = mlaAttnPass(noSg.m, mlaBase, {
      qAbsBuf: fakeBuf("q_abs"),
      qRopeBuf: fakeBuf("q_rope"),
      kvCacheBuf: fakeBuf("kv_cache"),
      latentOutBuf: fakeBuf("latent_out"),
      nHeads: 4,
      kvLoraRank: 96,
      qkRopeHeadDim: 16,
      qkHeadDim: 48,
      pos: 3,
    });
    expect([pass[2], pass[3]]).toEqual([2, 4]);

    // CPU reference parity at pos=0 (attention weight is 1.0, output equals c_kv[0])
    const qAbs = new Float32Array([0.5, -0.25, 0.75, 0.1]);
    const qRope = new Float32Array([0.2, -0.3]);
    const kvCache = new Float32Array([1.0, 2.0, 3.0, 4.0, 0.5, -0.5]);
    const out0 = mlaAttnLikeCpu(qAbs, qRope, kvCache, 1, 4, 2, 6, 0);
    expect(Array.from(out0)).toEqual([1.0, 2.0, 3.0, 4.0]);
  });

  it("wires llama4_attn.wgsl with NoPE temperature scaling & chunked local attention parity", async () => {
    expect(ENGINE.LLAMA4_ATTN).toBe(LLAMA4_ATTN);
    expect(LLAMA4_ATTN).toBe(WGSL_MODULES.llama4_attn);

    const { m, form } = makeMockGpuModel();
    const l4 = await prepareLlama4Attn(m);
    const pBytes = llama4AttnParams(4, 2, 32, 10, 4, false, 8192, 0.1);
    expect(pBytes.byteLength).toBe(32);

    const pass = llama4AttnPass(m, l4, {
      qBuf: fakeBuf("q"),
      kCacheBuf: fakeBuf("k"),
      vCacheBuf: fakeBuf("v"),
      outBuf: fakeBuf("out"),
      pos: 5,
      chunkSize: 4,
      isNope: false,
    });
    expect([pass[2], pass[3]]).toEqual([1, 1]);

    m.block.extensions = {
      llama4Attn: l4,
      bindings: {
        llama4Attn: { kCacheBuf: fakeBuf("k"), vCacheBuf: fakeBuf("v"), chunkSize: 4, isNope: true },
      },
    };
    const tokPasses = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 6 });
    expect((tokPasses[0][0] as unknown as { label: string }).label).toBe("LLAMA4_ATTN");

    // Chunked local attention parity: pos=4 with chunkSize=4 attends ONLY to [4..4]
    const q = new Float32Array([1, 0, 0, 0]);
    const kCache = new Float32Array(5 * 4).fill(0);
    const vCache = new Float32Array(5 * 4).fill(0);
    for (let t = 0; t < 4; t++) {
      vCache[t * 4] = 99.0; // earlier chunk must be ignored
    }
    vCache[4 * 4] = 7.5;
    const chunkedOut = llama4AttnLikeCpu(q, kCache, vCache, 1, 1, 4, 4, 4, false);
    expect(chunkedOut[0]).toBeCloseTo(7.5, 5);

    // NoPE global attention at pos=4 attends across [0..4]
    const nopeOut = llama4AttnLikeCpu(q, kCache, vCache, 1, 1, 4, 4, 4, true, 8192, 0.1);
    expect(nopeOut[0]).toBeCloseTo((99.0 * 4 + 7.5) / 5, 4);
  });

  it("wires kv_q8_0_attn.wgsl into tokenPass and matches Q8_0 CPU parity", async () => {
    expect(ENGINE.KV_Q8_0_ATTN).toBe(KV_Q8_0_ATTN);
    expect(KV_Q8_0_ATTN).toBe(WGSL_MODULES.kv_q8_0_attn);

    const { m, form } = makeMockGpuModel();
    const ext = await prepareGpuExtensions(m, { kvQ8Attn: true });
    expect(ext?.kvQ8Attn).toBeDefined();
    m.block.extensions = {
      ...ext,
      bindings: {
        kvQ8Attn: {
          kQuantsBuf: fakeBuf("kq"),
          kScalesBuf: fakeBuf("ks"),
          vQuantsBuf: fakeBuf("vq"),
          vScalesBuf: fakeBuf("vs"),
        },
      },
    };
    const tokPasses = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 4 });
    expect((tokPasses[0][0] as unknown as { label: string }).label).toBe("KV_Q8_0_ATTN");

    // Q8_0 pack + CPU reference parity at pos=0
    const q = new Float32Array(32).fill(0.5);
    const kv = new Float32Array(32);
    for (let i = 0; i < 32; i++) kv[i] = (i - 16) * 0.1;
    const packed = packKvQ8_0ForWgsl(kv);
    const out = kvQ8_0AttnLikeCpu({
      q,
      kQuants: packed.quants,
      kScales: packed.scales,
      vQuants: packed.quants,
      vScales: packed.scales,
      nHeads: 1,
      nKvHeads: 1,
      headSize: 32,
      pos: 0,
    });
    for (let i = 0; i < 32; i++) {
      expect(out[i]).toBeCloseTo(kv[i], 1);
    }
  });

  it("wires subgroup_fallback.wgsl into attentionvec flashVec / flashVecReduce fallback shaders", () => {
    expect(SUBGROUP_FALLBACK).toBe(WGSL_MODULES.subgroup_fallback);
    const vecFallback = flashVec({ headSize: 64, subgroups: false, wgSize: 32, kvTile: 32, dSplit: 16 });
    const redFallback = flashVecReduce({ headSize: 64, subgroups: false, reduceSize: 32 });
    expect(vecFallback).toContain("fn exchange(value: vec4<f32>, source: u32)");
    expect(vecFallback).toContain("fn lanes_max(value: f32) -> f32");
    expect(redFallback).toContain("fn lanes_add(value: f32) -> f32");
  });

  it("wires mxfp4_matmul.wgsl and mxfp4_interleaved.wgsl into tokenPass, block.ts, and CPU parity", async () => {
    expect(ENGINE.MXFP4_MATMUL).toBe(MXFP4_MATMUL);
    expect(ENGINE.MXFP4_INTERLEAVED_MATVEC).toBe(MXFP4_INTERLEAVED_MATVEC);
    expect(MXFP4_MATMUL).toBe(WGSL_MODULES.mxfp4_matmul);
    expect(MXFP4_INTERLEAVED_MATVEC).toBe(WGSL_MODULES.mxfp4_interleaved);

    const { m, form } = makeMockGpuModel();
    m.block.extensions = {
      mxfp4: {
        matvecPipe: fakePipe("MXFP4_MATVEC"),
        matmulPipe: fakePipe("MXFP4_MATMUL"),
        interleavedPipe: fakePipe("MXFP4_INTERLEAVED_MATVEC"),
      },
      bindings: {
        mxfp4Interleaved: { rawBuf: fakeBuf("mx_raw"), rows: 64, cols: 64, expert: 0, addResidual: true },
      },
    };
    const tokPasses = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 4 });
    const labels = tokPasses.map(([pipe]) => (pipe as unknown as { label: string }).label);
    expect(labels).toEqual(["norm", "MXFP4_INTERLEAVED_MATVEC"]);

    const blockSrc = fs.readFileSync(path.resolve("src/runtime/gpu/block.ts"), "utf8");
    expect(blockSrc).toContain("mxfp4InterleavedPass(");
    expect(blockSrc).toContain("mlaAttnPass(");
    expect(blockSrc).toContain("llama4AttnPass(");
    expect(blockSrc).toContain("mlx4MatvecPass(");

    // MXFP4 interleaved 17-byte block CPU reference parity (1 row x 32 cols, scale=2^0=1.0 [e=127], code=2 => 1.0)
    const rawBytes = new Uint8Array(20);
    rawBytes[0] = 127; // E8M0 exponent 127 -> 1.0
    for (let bi = 0; bi < 16; bi++) rawBytes[1 + bi] = 0x22; // lo=2 (1.0), hi=2 (1.0)
    const x = new Float32Array(32).fill(1.0);
    const out = matvecMxfp4InterleavedLikeCpu(rawBytes, x, 1, 32);
    expect(out[0]).toBeCloseTo(32.0, 4);
  });
});

describe("T3158.2.1: Lazy wiring of lazy-extensions.ts into extensions.ts", () => {
  it("keeps extended-shaders.ts unloaded for base-only extension requests and throws clearly if pass builders run before load", async () => {
    resetLazyExtensionCache();
    expect(isExtendedShadersLoaded()).toBe(false);

    const { m } = makeMockGpuModel();
    const baseExt = await prepareGpuExtensions(m, { kvQ8Attn: true });
    expect(baseExt?.kvQ8Attn).toBeDefined();
    expect(baseExt?.mlx4).toBeUndefined();
    expect(baseExt?.mlaAttn).toBeUndefined();
    expect(baseExt?.llama4Attn).toBeUndefined();
    expect(baseExt?.mamba2).toBeUndefined();
    expect(baseExt?.extended).toBeUndefined();
    expect(isExtendedShadersLoaded()).toBe(false);

    expect(() =>
      extMlx4MatvecPass(
        m,
        { matvecPipe: fakePipe("MLX4_MATVEC"), group: MLX4_GROUP },
        {
          wBuf: fakeBuf("w"),
          scalesBuf: fakeBuf("s"),
          biasesBuf: fakeBuf("b"),
          xBuf: fakeBuf("x"),
          yBuf: fakeBuf("y"),
          rows: 64,
          cols: 64,
        },
      ),
    ).toThrow(/extended shaders chunk is not loaded/i);
  });

  it("loads extended-shaders.ts lazily on demand, caches the chunk, and delegates all synchronous pass builders", async () => {
    resetLazyExtensionCache();
    expect(isExtendedShadersLoaded()).toBe(false);

    const { m } = makeMockGpuModel();
    const ext = await prepareGpuExtensions(m, {
      mlx4: true,
      mlaAttn: true,
      llama4Attn: true,
      mamba2: true,
      rwkv7: true,
    });
    expect(isExtendedShadersLoaded()).toBe(true);
    expect(ext?.lazyFallbacks).toBeUndefined();
    expect(ext?.mlx4).toBeDefined();
    expect(ext?.mlaAttn).toBeDefined();
    expect(ext?.llama4Attn).toBeDefined();
    expect(ext?.mamba2).toBeDefined();
    expect(ext?.extended?.wkv7Step).toBeDefined();

    // Cached chunk returns immediately on subsequent ensureExtendedShaders() calls
    const cached = await ensureExtendedShaders();
    expect(cached.ok).toBe(true);

    if (ext?.mlx4 && ext.mlaAttn && ext.llama4Attn && ext.mamba2 && ext.extended?.wkv7Step) {
      const pMlx4 = extMlx4MatvecPass(m, ext.mlx4, {
        wBuf: fakeBuf("w"),
        scalesBuf: fakeBuf("s"),
        biasesBuf: fakeBuf("b"),
        xBuf: fakeBuf("x"),
        yBuf: fakeBuf("y"),
        rows: 64,
        cols: 64,
      });
      const pMla = extMlaAttnPass(m, ext.mlaAttn, {
        qAbsBuf: fakeBuf("qa"),
        qRopeBuf: fakeBuf("qr"),
        kvCacheBuf: fakeBuf("kv"),
        latentOutBuf: fakeBuf("out"),
        nHeads: 4,
        kvLoraRank: 64,
        qkRopeHeadDim: 16,
        qkHeadDim: 32,
        pos: 2,
      });
      const pLlama4 = extLlama4AttnPass(m, ext.llama4Attn, {
        qBuf: fakeBuf("q"),
        kCacheBuf: fakeBuf("k"),
        vCacheBuf: fakeBuf("v"),
        outBuf: fakeBuf("out"),
        pos: 4,
        chunkSize: 8,
        isNope: false,
      });
      const pMamba2 = extMamba2StepPass(m, ext.mamba2, {
        xBuf: fakeBuf("x"),
        bBuf: fakeBuf("b"),
        cBuf: fakeBuf("c"),
        dtBuf: fakeBuf("dt"),
        aLogBuf: fakeBuf("alog"),
        skipDBuf: fakeBuf("d"),
        stateBuf: fakeBuf("st"),
        outBuf: fakeBuf("out"),
        nHeads: 2,
        headDim: 16,
        stateDim: 8,
      });
      const pWkv7 = extWkv7StepPass(m, ext.extended.wkv7Step, {
        stateBuf: fakeBuf("st"),
        wBuf: fakeBuf("w"),
        kkBuf: fakeBuf("kk"),
        aBuf: fakeBuf("a"),
        vBuf: fakeBuf("v"),
        kTildeBuf: fakeBuf("kt"),
        rBuf: fakeBuf("r"),
        yBuf: fakeBuf("y"),
        nHeads: 2,
        headDim: 16,
      });
      expect(pMlx4[2]).toBe(1);
      expect(pMla[3]).toBe(4);
      expect(pLlama4[2]).toBe(1);
      expect(pMamba2[2]).toBe(1);
      expect(pWkv7[2]).toBe(1);
    }

    // releaseGpuExtensions releases all owned uniform/scratch buffers safely via releaseExtensionResources
    const released = releaseGpuExtensions(ext);
    expect(released).toBeGreaterThanOrEqual(3);
  });

  it("falls back to CPU gracefully without throwing when lazy extended chunk load fails", async () => {
    resetLazyExtensionCache();
    const { m } = makeMockGpuModel();
    const ext = await prepareGpuExtensions(m, {
      kvQ8Attn: true,
      mlx4: true,
      mlaAttn: true,
      loadExtended: () =>
        loadExtensionChunk("extensions", async () => {
          throw new Error("HTTP 404 Not Found: extended-shaders.chunk.js");
        }),
    });
    expect(isExtendedShadersLoaded()).toBe(false);
    expect(ext?.kvQ8Attn).toBeDefined();
    expect(ext?.mlx4).toBeUndefined();
    expect(ext?.mlaAttn).toBeUndefined();
    expect(ext?.lazyFallbacks).toHaveLength(1);
    expect(ext?.lazyFallbacks?.[0]?.chunk).toBe("extensions");
    expect(ext?.lazyFallbacks?.[0]?.fallback).toBe("cpu");
    expect(ext?.lazyFallbacks?.[0]?.reason).toContain("404");
  });
});
