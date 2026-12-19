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
import {
  buildSyntheticPlan,
  createFakeCacheRoom,
  createMockGpuBuffer,
  createMockGpuDevice,
  detRand,
  maxDiff,
  runForwardTokens,
} from "../unit/runtime-test-fixtures.ts";
import type { Plan } from "../../src/runtime/contracts/plan.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

const plainMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm")));
const relaxedMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm")));
const kernels = { plain: plainMod, relaxed: relaxedMod };
const runTokens = (
  ckpt: Uint8Array,
  plan: Plan,
  tokens: number[],
  batched: boolean,
  extensions?: Parameters<typeof createForward>[0]["extensions"],
) => runForwardTokens(ckpt, plan, tokens, batched, kernels, extensions);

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
  const { memory: cacheMem, room: cacheRoom } = createFakeCacheRoom(4, 1024);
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
  const { device: mockDevice, createdShaders } = createMockGpuDevice();
  const mockBuf = () => createMockGpuBuffer() as unknown as GPUBuffer;
  const mockModel = {
    device: mockDevice,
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

  const { device: routeDevice, stats: routeStats } = createMockGpuDevice();
  const mockBuf2 = () => createMockGpuBuffer() as unknown as GPUBuffer;
  const routeModel = {
    device: routeDevice,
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
  assert.equal(routeStats().encoderCount, 1, "Sparse Attention indexer + flash attn must share 1 command encoder");
  assert.equal(routeStats().computePassCount, 2, "each dependent step must run in its own compute pass for barrier safety");
  assert.equal(routeStats().submitCount, 1, "Sparse Attention must submit in 1 queue.submit()");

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
  assert.equal(routeStats().submitCount, 1);
}

console.log("extensions-dispatch-check: ok (CPU N-gram PLE, Sparse Attn + Policy-9 routing & 1-submit, Gated Residuals, Ergo MoE+LRU, and WebGPU extension passes verified)");
