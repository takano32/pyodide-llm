// tests/runtime/extensions-dispatch-check.ts (T873.3.1, T873.3.2):
// E2E verification of CPU forward loop dispatch (N-gram PLE, Sparse Attention, Gated Residuals,
// Ergo per-dim residual, Ergo MoE + dense_layers + ExpertLruCache) and WebGPU extension pass builders.
import assert from "node:assert/strict";
import fs from "node:fs";
import {
  createForward,
  ExpertLruCache,
  NgramPleReader,
  pleRowStride,
  shouldUseSparseAttnGpu,
  SPARSE_ATTN_GPU_THRESHOLDS,
} from "../../src/runtime/forward.ts";
import { prepareMoe, moePasses } from "../../src/runtime/gpu/moe.ts";
import {
  dispatchSparseAttnAuto,
  encodeSparseAttnSingleSubmit,
  ergoResidualPass,
  gatedResidualPass,
  prepareGpuExtensions,
  sparseAttnPasses,
} from "../../src/runtime/gpu/extensions.ts";
import { built } from "../tree.ts";
import type { Plan, Tensor } from "../../src/runtime/contracts/plan.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

const plainMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm")));
const relaxedMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm")));

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s / 0x100000000) - 0.5) * 0.4;
  };
}

function buildSyntheticPlan(opts: {
  moe?: Plan["moe"];
  sparse_attn?: Plan["sparse_attn"];
  gated_residual?: Plan["gated_residual"];
  ngram_ple?: Plan["ngram_ple"];
} = {}) {
  const dim = 32;
  const hidden = 64;
  const nLayers = 2;
  const nHeads = 4;
  const nKvHeads = 2;
  const headSize = dim / nHeads;
  const kvDim = nKvHeads * headSize;
  const vocab = 64;
  const seqLen = 16;
  const rand = detRand(12345);

  const chunks: Float32Array[] = [];
  const tensors: Record<string, Tensor> = {};
  let offset = 0;

  const addF32 = (name: string, shape: number[], fill?: (i: number) => number) => {
    const count = shape.reduce((a, b) => a * b, 1);
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) arr[i] = fill ? fill(i) : rand();
    tensors[name] = { kind: "f32", offset, shape, group: 0, scales: 0 };
    chunks.push(arr);
    offset += arr.byteLength;
  };

  addF32("token_embedding_table", [vocab, dim]);
  addF32("rms_att_weight", [nLayers, dim], () => 1.0);
  addF32("wq", [nLayers, dim, dim]);
  addF32("wk", [nLayers, kvDim, dim]);
  addF32("wv", [nLayers, kvDim, dim]);
  addF32("wo", [nLayers, dim, dim]);
  addF32("rms_ffn_weight", [nLayers, dim], () => 1.0);
  addF32("w1", [nLayers, hidden, dim]);
  addF32("w2", [nLayers, dim, hidden]);
  addF32("w3", [nLayers, hidden, dim]);
  addF32("rms_final_weight", [dim], () => 1.0);
  addF32("freq_cis_real", [seqLen, headSize / 2], () => 1.0);
  addF32("freq_cis_imag", [seqLen, headSize / 2], () => 0.0);
  tensors["wcls"] = { ...tensors["token_embedding_table"] };

  if (opts.moe) {
    const { experts, expert_dim } = opts.moe;
    addF32("moe_router", [nLayers, experts, dim]);
    addF32("moe_w1", [nLayers * experts, expert_dim, dim]);
    addF32("moe_w2", [nLayers * experts, dim, expert_dim]);
    addF32("moe_w3", [nLayers * experts, expert_dim, dim]);
  }

  const ckpt = new Uint8Array(offset);
  let pos = 0;
  for (const c of chunks) {
    ckpt.set(new Uint8Array(c.buffer), pos);
    pos += c.byteLength;
  }

  const plan: Plan = {
    arch: "llama",
    dim,
    hidden_dim: hidden,
    n_layers: nLayers,
    n_heads: nHeads,
    n_kv_heads: nKvHeads,
    head_size: headSize,
    vocab_size: vocab,
    seq_len: seqLen,
    rotary: headSize,
    rms_norm_eps: 1e-5,
    layer_norm: false,
    gated_ffn: true,
    activation: "silu",
    parallel: false,
    half_kv: false,
    int8: false,
    relaxed: false,
    kv_start: 16,
    shared_classifier: true,
    outliers: [],
    rotated: 0,
    unturned: [],
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    per_layer: 0,
    own_kinds: false,
    linear: null,
    convolution: null,
    tiled: null,
    moe: opts.moe ?? null,
    sparse_attn: opts.sparse_attn ?? null,
    gated_residual: opts.gated_residual ?? null,
    ngram_ple: opts.ngram_ple ?? null,
    widths: { q: dim, kv: kvDim, rotated: [], linear: null },
    layers: [0, 1].map((l) => ({
      kind: "attention" as const,
      place: l,
      rope: true,
      window: 0,
      local: false,
      head: headSize,
      kv_heads: nKvHeads,
      rotary: headSize,
      wide: false,
      stack: l,
      kept: l,
      reads: l,
      double: false,
      ffn: l,
    })),
    tensors: tensors as Plan["tensors"],
    derived: {},
  };

  return { ckpt, plan, dim, vocab, nLayers };
}

function runTokens(
  ckpt: Uint8Array,
  plan: Plan,
  tokens: number[],
  batched: boolean,
  extensions?: Parameters<typeof createForward>[0]["extensions"],
) {
  const base = 16384;
  const pages = Math.ceil((base + ckpt.length + 2 * 1024 * 1024) / 65536);
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages + 32 });
  new Uint8Array(memory.buffer).set(ckpt, base);
  const engine = createForward({
    memory,
    base,
    size: ckpt.length,
    kernels: { plain: plainMod, relaxed: relaxedMod },
    plan,
    oneThread: true,
    extensions,
  });
  const out = new Float32Array(plan.vocab_size);
  engine.bind(out);
  if (batched) {
    engine.forwardMany(tokens.slice(0, -1), 0);
    engine.forward(tokens[tokens.length - 1], tokens.length - 1, true);
    return Array.from(out);
  }
  for (let i = 0; i < tokens.length; i++) {
    engine.forward(tokens[i], i, i === tokens.length - 1);
  }
  return Array.from(out);
}

const maxDiff = (a: number[], b: number[]) => {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
};

const TOKENS = [1, 4, 7, 4, 7];

// 1. N-gram PLE wired into CPU forward loop (single-token + batched parity)
{
  const ngram_ple = { n: 2, buckets: 16, dim: 32, target_layer: 1, quant: "int8" as const };
  const { ckpt, plan } = buildSyntheticPlan({ ngram_ple });
  const stride = pleRowStride(32, "int8");
  const table = new Uint8Array(16 * stride);
  const f32 = new Float32Array(1);
  const f32Bytes = new Uint8Array(f32.buffer);
  for (let b = 0; b < 16; b++) {
    f32[0] = 0.05;
    table.set(f32Bytes, b * stride);
    for (let d = 0; d < 32; d++) table[b * stride + 4 + d] = ((b + d) % 7) + 1;
  }
  const makePle = () => new NgramPleReader({
    n: ngram_ple.n,
    buckets: ngram_ple.buckets,
    dim: ngram_ple.dim,
    targetLayer: ngram_ple.target_layer,
    quant: ngram_ple.quant,
    readRow: (off, bytes, dst) => dst.set(table.subarray(off, off + bytes)),
  });

  const baseline = runTokens(ckpt, plan, TOKENS, false);
  const ple1 = makePle();
  const single = runTokens(ckpt, plan, TOKENS, false, { ngramPle: ple1 });
  const ple2 = makePle();
  const batched = runTokens(ckpt, plan, TOKENS, true, { ngramPle: ple2 });

  assert.ok(maxDiff(single, baseline) > 1e-3, "N-gram PLE should affect logits");
  assert.ok(maxDiff(single, batched) < 1e-5, `N-gram PLE single vs batched diff=${maxDiff(single, batched)}`);
  assert.ok(ple1.misses > 0 && ple1.hits > 0, "N-gram PLE cache should record hits and misses");
}

// 2. Sparse Attention wired into CPU attention.ts
{
  const sparse_attn = { index_heads: 2, index_dim: 8, block_size: 2, top_blocks: 1 };
  const { ckpt, plan } = buildSyntheticPlan({ sparse_attn });
  let qCalls = 0;
  let kCalls = 0;
  const sparseHook = {
    qIndex: (_layer: number, _xb: Float32Array) => {
      qCalls++;
      return new Float32Array(sparse_attn.index_heads * sparse_attn.index_dim).fill(0.5);
    },
    kIndex: (_layer: number, pos: number) => {
      kCalls++;
      const out = new Float32Array((pos + 1) * sparse_attn.index_dim);
      for (let t = 0; t <= pos; t++) out.fill((t + 1) * 0.1, t * sparse_attn.index_dim, (t + 1) * sparse_attn.index_dim);
      return out;
    },
  };
  const baseline = runTokens(ckpt, plan, TOKENS, false);
  const single = runTokens(ckpt, plan, TOKENS, false, { sparseAttn: sparseHook });
  const batched = runTokens(ckpt, plan, TOKENS, true, { sparseAttn: sparseHook });

  assert.ok(qCalls > 0 && kCalls > 0, "Sparse Attention hooks must be invoked");
  assert.ok(maxDiff(single, baseline) > 1e-4, "Sparse Attention with top_blocks=1 should differ from dense attention");
  assert.ok(maxDiff(single, batched) < 1e-5, `Sparse Attention single vs batched diff=${maxDiff(single, batched)}`);
}

// 3. Gated Residuals wired into CPU engineloop.ts
{
  const gated_residual = { streams: 2, rank: 4 };
  const { ckpt, plan, dim, nLayers } = buildSyntheticPlan({ gated_residual });
  const rand = detRand(777);
  const mk = (len: number) => Float32Array.from({ length: len }, () => rand());
  const grWeights = {
    wDown: Array.from({ length: nLayers }, () => mk(gated_residual.rank * dim)),
    wRead: Array.from({ length: nLayers }, () => mk(gated_residual.streams * gated_residual.rank)),
    wWrite: Array.from({ length: nLayers }, () => mk(gated_residual.streams * gated_residual.rank)),
    wMix: Array.from({ length: nLayers }, () => mk(gated_residual.streams * gated_residual.streams * gated_residual.rank)),
  };
  const baseline = runTokens(ckpt, plan, TOKENS, false);
  const single = runTokens(ckpt, plan, TOKENS, false, { gatedResidual: grWeights });
  const batched = runTokens(ckpt, plan, TOKENS, true, { gatedResidual: grWeights });

  assert.ok(single.every(Number.isFinite), "Gated Residuals logits must be finite");
  assert.ok(maxDiff(single, baseline) > 1e-3, "Gated Residuals should differ from single-stream baseline");
  assert.ok(maxDiff(single, batched) < 1e-5, `Gated Residuals single vs batched diff=${maxDiff(single, batched)}`);
}

// 4. Ergo Per-Dim Residual + Ergo MoE (dense_layers + sigmoid router + routerBias + expertNorm + ExpertLruCache)
{
  const moe = {
    experts: 4,
    top_k: 2,
    shared: 0,
    expert_dim: 32,
    shared_dim: 0,
    norm_topk: true,
    router: "sigmoid" as const,
    routed_scaling_factor: 1.5,
    expert_norm: true,
    dense_layers: [0],
  };
  const { ckpt, plan, dim, nLayers } = buildSyntheticPlan({ moe });

  // Build an in-memory ExpertLruCache for layer 1 experts
  const cacheMem = new WebAssembly.Memory({ initial: 4 });
  let nextAddr = 1024;
  const cacheRoom = {
    alloc: (bytes: number) => {
      const a = nextAddr;
      nextAddr += Math.ceil(bytes / 64) * 64;
      return a;
    },
    get F() { return new Float32Array(cacheMem.buffer); },
    get U() { return new Uint8Array(cacheMem.buffer); },
    get H() { return new Uint16Array(cacheMem.buffer); },
  };
  const entries = [0, 1, 2, 3].map((eid) => ({
    layer: 1,
    expert: eid,
    w1: { offset: eid * 256, bytes: 64 },
    w2: { offset: eid * 256 + 64, bytes: 64 },
    w3: { offset: eid * 256 + 128, bytes: 64 },
  }));
  const expertCache = new ExpertLruCache({
    room: cacheRoom,
    reader: (_off, bytes, to) => { new Uint8Array(cacheMem.buffer, to, bytes).fill(1); },
    experts: 4,
    entries,
    maxSlots: 2,
  });

  const ergoWeights = {
    routerBias: [null, new Float32Array([0.2, -0.1, 0.3, -0.2])],
    expertNorms: [null, new Float32Array(4 * dim).fill(1.0)],
    residualNorms: Array.from({ length: nLayers }, () => new Float32Array(dim).fill(1.0)),
    residualGates: Array.from({ length: nLayers }, () => new Float32Array(dim).fill(0.5)),
    useSigmoid: true,
  };

  const single = runTokens(ckpt, plan, TOKENS, false, { expertCache, ergo: ergoWeights });
  const batched = runTokens(ckpt, plan, TOKENS, true, { ergo: ergoWeights });

  assert.ok(single.every(Number.isFinite), "Ergo MoE + per-dim residual logits must be finite");
  assert.ok(maxDiff(single, batched) < 1e-5, `Ergo MoE single vs batched diff=${maxDiff(single, batched)}`);
  const stats = expertCache.stats();
  assert.ok(stats.misses > 0 && stats.hits > 0, `ExpertLruCache should record hits & misses (got ${JSON.stringify(stats)})`);
}

// 5. WebGPU extension pipelines & pass builders (T873.3.2)
{
  const createdShaders: string[] = [];
  const createdBuffers: number[] = [];
  const mockBuf = () => ({ destroy() {} }) as unknown as GPUBuffer;
  const mockPipe = () => ({ getBindGroupLayout: () => ({}) }) as unknown as GPUComputePipeline;
  const mockModel = {
    device: {
      createBuffer: ({ size }: { size: number }) => {
        createdBuffers.push(size);
        return mockBuf();
      },
      createShaderModule: ({ code }: { code: string }) => {
        createdShaders.push(code);
        return {};
      },
      createComputePipelineAsync: async () => mockPipe(),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline() {},
          setBindGroup() {},
          dispatchWorkgroups() {},
          end() {},
        }),
        finish: () => ({}),
      }),
      queue: { writeBuffer() {}, submit() {} },
    },
    owned: [] as GPUBuffer[],
    plan: {
      dim: 64,
      batch: 4,
      seqLen: 32,
      heads: 4,
      kvHeads: 2,
      headSize: 16,
      eps: 1e-6,
      activation: "relu2" as const,
      moe: {
        experts: 8,
        top_k: 2,
        shared: 0,
        expert_dim: 128,
        shared_dim: 0,
        norm_topk: true,
        router: "sigmoid" as const,
        routed_scaling_factor: 1.5,
        expert_norm: true,
        dense_layers: [0],
      },
      sparseAttn: { index_heads: 2, index_dim: 16, block_size: 4, top_blocks: 4 },
      gatedResidual: { streams: 4, rank: 8 },
    },
  } as unknown as Model;

  const ergoMoe = await prepareMoe(mockModel, mockModel.plan.moe!, 4);
  assert.equal(ergoMoe.ergoRouter, true);
  assert.ok(ergoMoe.emptyBias !== null, "Ergo MoE allocates fallback bias buffer");
  const moeP = moePasses(mockModel, ergoMoe, {
    layer: 1,
    tokens: 2,
    xBuf: mockBuf(),
    routerBuf: mockBuf(),
    w1Buf: mockBuf(),
    w2Buf: mockBuf(),
    w3Buf: mockBuf(),
    outBuf: mockBuf(),
    addResidual: true,
  });
  assert.equal(moeP.length, 3);

  const ext = await prepareGpuExtensions(mockModel);
  assert.ok(ext?.sparseAttn && ext.gatedResidual && ext.ergoResidual, "prepareGpuExtensions initializes all 3 GPU extension states");
  const spPasses = sparseAttnPasses(mockModel, ext.sparseAttn, {
    qIndexBuf: mockBuf(),
    kBlocksBuf: mockBuf(),
    qBuf: mockBuf(),
    kBuf: mockBuf(),
    vBuf: mockBuf(),
    outBuf: mockBuf(),
    pos: 10,
    numSelected: 3,
  });
  assert.equal(spPasses.length, 2);
  assert.equal(spPasses[1][3], 4); // heads

  const grPass = gatedResidualPass(mockModel, ext.gatedResidual, {
    streamsIn: mockBuf(),
    sublayerOut: mockBuf(),
    betaBuf: mockBuf(),
    mixBuf: mockBuf(),
  });
  assert.equal(grPass[3], 4); // streams

  const erPass = ergoResidualPass(mockModel, ext.ergoResidual, {
    residualBuf: mockBuf(),
    sublayerBuf: mockBuf(),
    normOutBuf: mockBuf(),
    gateBuf: mockBuf(),
  });
  assert.equal(erPass[2], 1);
  assert.ok(createdShaders.length === 10, `expected 10 compiled WGSL shaders (3 Ergo MoE + 2 Sparse Attn + 1 Gated Residual + 1 Ergo Residual + 3 MXFP4), got ${createdShaders.length}`);
}

// 6. T908.3.2: Sparse Attention Policy-9 threshold routing & single-encoder submit
{
  assert.equal(SPARSE_ATTN_GPU_THRESHOLDS.minContextLen, 1024);
  assert.equal(SPARSE_ATTN_GPU_THRESHOLDS.minSelectedBlocks, 16);
  assert.equal(SPARSE_ATTN_GPU_THRESHOLDS.minGpuSpeedupRatio, 1.0);

  // iPhone Safari baseline (256 ctx · top-8×4 -> 0.10x) must route to CPU
  const baseline = shouldUseSparseAttnGpu({ pos: 255, numSelected: 8, blockSize: 4 });
  assert.equal(baseline.useGpu, false, "256 ctx · top-8x4 must route to CPU");
  assert.ok(baseline.reason.includes("context-below-threshold"));

  const smallBlocks = shouldUseSparseAttnGpu({ pos: 2047, numSelected: 8, blockSize: 4 });
  assert.equal(smallBlocks.useGpu, false, "large ctx with too few selected blocks must route to CPU");
  assert.ok(smallBlocks.reason.includes("selected-blocks-below-threshold"));

  const slowRatio = shouldUseSparseAttnGpu({ pos: 2047, numSelected: 32, blockSize: 4, measuredGpuToCpuRatio: 0.10 });
  assert.equal(slowRatio.useGpu, false, "measured GPU/CPU ratio 0.10x must route to CPU");
  assert.ok(slowRatio.reason.includes("measured-ratio-below-threshold"));

  const aboveThreshold = shouldUseSparseAttnGpu({ pos: 2047, numSelected: 32, blockSize: 4, measuredGpuToCpuRatio: 1.5 });
  assert.equal(aboveThreshold.useGpu, true, "large ctx + blocks + >=1.0x ratio must route to GPU");

  let encoderCount = 0;
  let computePassCount = 0;
  let submitCount = 0;
  const mockBuf2 = () => ({ destroy() {} }) as unknown as GPUBuffer;
  const mockPipe2 = () => ({ getBindGroupLayout: () => ({}) }) as unknown as GPUComputePipeline;
  const routeModel = {
    device: {
      createBuffer: () => mockBuf2(),
      createShaderModule: () => ({}),
      createComputePipelineAsync: async () => mockPipe2(),
      createBindGroup: () => ({}),
      createCommandEncoder: () => {
        encoderCount += 1;
        return {
          beginComputePass: () => {
            computePassCount += 1;
            return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
          },
          finish: () => ({}),
        };
      },
      queue: {
        writeBuffer() {},
        submit() {
          submitCount += 1;
        },
      },
    },
    owned: [] as GPUBuffer[],
    plan: {
      dim: 64,
      batch: 4,
      seqLen: 2048,
      heads: 4,
      kvHeads: 2,
      headSize: 16,
      eps: 1e-6,
      activation: "relu2" as const,
      sparseAttn: { index_heads: 2, index_dim: 16, block_size: 4, top_blocks: 32 },
    },
  } as unknown as Model;

  const spExt = await prepareGpuExtensions(routeModel);
  assert.ok(spExt?.sparseAttn);
  const spState = spExt.sparseAttn;

  // Below threshold with autoRoute=true -> CPU fallback (0 GPU passes, valid CPU output)
  const cpuAuto = dispatchSparseAttnAuto(routeModel, spState, {
    qIndexBuf: mockBuf2(),
    kBlocksBuf: mockBuf2(),
    qBuf: mockBuf2(),
    kBuf: mockBuf2(),
    vBuf: mockBuf2(),
    outBuf: mockBuf2(),
    pos: 255,
    numSelected: 8,
    autoRoute: true,
    cpuInput: {
      qIndex: new Float32Array(2 * 16).fill(0.1),
      kIndex: new Float32Array(256 * 16).fill(0.05),
      q: new Float32Array(4 * 16).fill(0.2),
      keys: new Float32Array(2 * 2048 * 16).fill(0.05),
      values: new Float32Array(2 * 2048 * 16).fill(0.1),
    },
  });
  assert.equal(cpuAuto.backend, "cpu");
  assert.equal(cpuAuto.passes.length, 0);
  assert.ok(cpuAuto.output && cpuAuto.output.length === 4 * 16 && cpuAuto.output.every(Number.isFinite));

  // sparseAttnPasses with autoRoute=true below threshold returns []
  const skippedPasses = sparseAttnPasses(routeModel, spState, {
    qIndexBuf: mockBuf2(),
    kBlocksBuf: mockBuf2(),
    qBuf: mockBuf2(),
    kBuf: mockBuf2(),
    vBuf: mockBuf2(),
    outBuf: mockBuf2(),
    pos: 255,
    numSelected: 8,
    autoRoute: true,
  });
  assert.equal(skippedPasses.length, 0);

  // Above threshold -> single-encoder submit (1 encoder, 2 compute passes, 1 queue.submit)
  const gpuSubmitted = encodeSparseAttnSingleSubmit(routeModel, spState, {
    qIndexBuf: mockBuf2(),
    kBlocksBuf: mockBuf2(),
    qBuf: mockBuf2(),
    kBuf: mockBuf2(),
    vBuf: mockBuf2(),
    outBuf: mockBuf2(),
    pos: 2047,
    numSelected: 32,
    autoRoute: true,
  });
  assert.equal(gpuSubmitted.submitted, true);
  assert.equal(gpuSubmitted.passes, 2);
  assert.equal(encoderCount, 1, "Sparse Attention indexer + flash attn must share 1 command encoder");
  assert.equal(computePassCount, 2, "each dependent step must run in its own compute pass for barrier safety");
  assert.equal(submitCount, 1, "Sparse Attention must submit in 1 queue.submit()");

  // Slow ratio with autoRoute=true -> skipped (0 extra submits)
  const slowSkip = encodeSparseAttnSingleSubmit(routeModel, spState, {
    qIndexBuf: mockBuf2(),
    kBlocksBuf: mockBuf2(),
    qBuf: mockBuf2(),
    kBuf: mockBuf2(),
    vBuf: mockBuf2(),
    outBuf: mockBuf2(),
    pos: 2047,
    numSelected: 32,
    autoRoute: true,
    measuredGpuToCpuRatio: 0.10,
  });
  assert.equal(slowSkip.submitted, false);
  assert.equal(submitCount, 1);
}

console.log("extensions-dispatch-check: ok (CPU N-gram PLE, Sparse Attn + Policy-9 routing & 1-submit, Gated Residuals, Ergo MoE+LRU, and WebGPU extension passes verified)");
