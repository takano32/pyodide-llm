// T874.2: Dawn (lavapipe) GPU parity check for next-gen architecture WGSL shaders
// (Sparse MoE router + gate/up + down/accum, Ergo Sigmoid MoE router, Qwen Sparse Attention
// block indexer + selected-block flash attention, Gated Residuals 4-stream mix, and Ergo per-dim residual).
//   node tests/kernels/nextgen-gpu-check.ts <the webgpu package's directory>
//   node tests/kernels/nextgen-gpu-check.ts --numpy-only
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { NEXTGEN_MODELS } from "../gpu-check/models.ts";
import {
  ergoMoeRouterParams,
  matmulMxfp4LikeCpu,
  matvecMxfp4LikeCpu,
  mxfp4Params,
  ergoResidualParams,
  gatedResidualParams,
  moeDownParams,
  moeExpertParams,
  moeRouteLikeCpu,
  moeRouterParams,
  sparseAttnParams,
  sparseIndexerParams,
} from "../../src/runtime/shaders.ts";
import {
  VIT_ATTN,
  VIT_PATCH_EMBED,
  vitAttnLikeCpu,
  vitAttnParams,
  vitPatchEmbedLikeCpu,
  vitPatchParams,
} from "../../src/runtime/shaders/vit.ts";
import {
  ergoPerDimResidualAddCpu,
  ergoRouteCpu,
  gatedResidualWriteCpu,
  sparseAttentionCpu,
} from "../../src/runtime/forward.ts";
import { runtimeUrl } from "../tree.ts";

const [arg] = process.argv.slice(2);
if (!arg) {
  console.error("node tests/kernels/nextgen-gpu-check.ts <the webgpu package's directory | --numpy-only>");
  process.exit(2);
}

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0x100000000 - 0.5) * 2.0;
  };
}

const mkF32 = (len: number, seed: number, scale = 0.5) => {
  const r = detRand(seed);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = Math.fround(r() * scale);
  return out;
};

const apart = (got: Float32Array, want: Float32Array) => {
  let most = 0;
  for (let i = 0; i < got.length; i++) {
    most = Math.max(most, Math.abs(got[i] - want[i]) / Math.max(1, Math.abs(want[i])));
  }
  return most;
};

// Shared deterministic test vectors derived from NEXTGEN_MODELS (T874.1.1)
const moeSpec = NEXTGEN_MODELS["sparse-moe"];
const ergoSpec = NEXTGEN_MODELS["ergo-moe"];
const spSpec = NEXTGEN_MODELS["sparse-attn"];
const grSpec = NEXTGEN_MODELS["gated-residual"];

const moeX = mkF32(moeSpec.tokens * moeSpec.dim, 101, 0.5);
const moeRouterW = mkF32(moeSpec.experts * moeSpec.dim, 102, 0.5);
const ergoBias = mkF32(ergoSpec.experts, 103, 0.3);
const moeW1 = mkF32(moeSpec.experts * moeSpec.expert_dim * moeSpec.dim, 104, 0.25);
const moeW3 = mkF32(moeSpec.experts * moeSpec.expert_dim * moeSpec.dim, 105, 0.25);
const moeW2 = mkF32(moeSpec.experts * moeSpec.dim * moeSpec.expert_dim, 106, 0.25);
const moeInitOut = mkF32(moeSpec.tokens * moeSpec.dim, 107, 0.5);

const spNumBlocks = Math.ceil((spSpec.pos + 1) / spSpec.block_size);
const spQIndex = mkF32(spSpec.index_heads * spSpec.index_dim, 201, 0.5);
const spKBlocks = mkF32(spNumBlocks * spSpec.index_dim, 202, 0.5);
const spSelected = Uint32Array.from([0, 2, spNumBlocks - 1]);
const spQ = mkF32(spSpec.n_heads * spSpec.head_size, 203, 0.5);
const spK = mkF32(spSpec.n_kv_heads * spSpec.seq_len * spSpec.head_size, 204, 0.5);
const spV = mkF32(spSpec.n_kv_heads * spSpec.seq_len * spSpec.head_size, 205, 0.5);

const grStreamsIn = mkF32(grSpec.streams * grSpec.dim, 301, 0.5);
const grSubOut = mkF32(grSpec.dim, 302, 0.5);
const grBeta = Float32Array.from([0.4, 0.6, 0.25, 0.8]);
const grMix = Float32Array.from([
  0.5, 0.2, 0.2, 0.1,
  0.1, 0.6, 0.2, 0.1,
  0.2, 0.1, 0.5, 0.2,
  0.1, 0.1, 0.2, 0.6,
]);

const erResidual = mkF32(ergoSpec.dim, 401, 0.5);
const erSublayer = mkF32(ergoSpec.dim, 402, 0.5);
const erNormOut = mkF32(ergoSpec.dim, 403, 0.5).map((v) => 1.0 + v * 0.2);
const erGate = mkF32(ergoSpec.dim, 404, 1.0);

// MXFP4 (T877.3): 64x64 quantized matrix (rows=64, cols=64, 2 blocks/row = 128 blocks total)
const mxRows = 64;
const mxCols = 64;
const mxTokens = 3;
const mxBlocksU32 = new Uint32Array((mxRows * mxCols) / 8);
const mxScalesU32 = new Uint32Array(Math.ceil((mxRows * (mxCols / 32)) / 4));
{
  const r = detRand(501);
  for (let i = 0; i < mxBlocksU32.length; i++) {
    let w = 0;
    for (let k = 0; k < 8; k++) {
      const code = Math.floor((r() + 1) * 8) & 0xf;
      w |= code << (k * 4);
    }
    mxBlocksU32[i] = w >>> 0;
  }
  const sBytes = new Uint8Array(mxScalesU32.buffer);
  for (let i = 0; i < mxRows * (mxCols / 32); i++) {
    // Mix normal E8M0 exponents (124..130) + edge cases 0 (2^-127) and 255 (0.0)
    sBytes[i] = i === 1 ? 255 : i === 2 ? 0 : 124 + (i % 7);
  }
}
const mxX = mkF32(mxTokens * mxCols, 502, 0.5);
const mxInitY = mkF32(mxTokens * mxRows, 503, 0.5);
const mxVecRef = matvecMxfp4LikeCpu(mxBlocksU32, mxScalesU32, mxX.subarray(0, mxCols), mxRows, mxCols, mxInitY.subarray(0, mxRows));
const mxMatRef = matmulMxfp4LikeCpu(mxBlocksU32, mxScalesU32, mxX, mxRows, mxCols, mxTokens, mxInitY);
const uMxVec = mxfp4Params(mxRows, mxCols, 1, true);
const uMxMat = mxfp4Params(mxRows, mxCols, mxTokens, true);

// CPU references (TS)
const moeRefIdx = new Uint32Array(moeSpec.tokens * moeSpec.top_k);
const moeRefW = new Float32Array(moeSpec.tokens * moeSpec.top_k);
for (let t = 0; t < moeSpec.tokens; t++) {
  const logits = new Float32Array(moeSpec.experts);
  for (let e = 0; e < moeSpec.experts; e++) {
    let acc = 0;
    for (let i = 0; i < moeSpec.dim; i++) acc += moeRouterW[e * moeSpec.dim + i] * moeX[t * moeSpec.dim + i];
    logits[e] = acc;
  }
  const r = moeRouteLikeCpu(logits, moeSpec.top_k, moeSpec.norm_topk);
  for (let k = 0; k < moeSpec.top_k; k++) {
    moeRefIdx[t * moeSpec.top_k + k] = r.indices[k];
    moeRefW[t * moeSpec.top_k + k] = r.weights[k];
  }
}

const ergoRefIdx = new Uint32Array(ergoSpec.tokens * ergoSpec.top_k);
const ergoRefW = new Float32Array(ergoSpec.tokens * ergoSpec.top_k);
for (let t = 0; t < ergoSpec.tokens; t++) {
  const logits = new Float32Array(ergoSpec.experts);
  for (let e = 0; e < ergoSpec.experts; e++) {
    let acc = 0;
    for (let i = 0; i < ergoSpec.dim; i++) acc += moeRouterW[e * ergoSpec.dim + i] * moeX[t * ergoSpec.dim + i];
    logits[e] = acc;
  }
  const r = ergoRouteCpu(logits, ergoSpec.top_k, {
    router: "sigmoid",
    bias: ergoBias,
    normTopK: ergoSpec.norm_topk,
    scalingFactor: ergoSpec.routed_scaling_factor,
  });
  for (let k = 0; k < ergoSpec.top_k; k++) {
    ergoRefIdx[t * ergoSpec.top_k + k] = r.indices[k];
    ergoRefW[t * ergoSpec.top_k + k] = r.weights[k];
  }
}

// Sparse MoE full FFN reference (gate/up silu + down accum + residual)
const moeRefOut = new Float32Array(moeInitOut);
for (let t = 0; t < moeSpec.tokens; t++) {
  for (let k = 0; k < moeSpec.top_k; k++) {
    const eid = moeRefIdx[t * moeSpec.top_k + k];
    const w = moeRefW[t * moeSpec.top_k + k];
    const hidden = new Float32Array(moeSpec.expert_dim);
    for (let r = 0; r < moeSpec.expert_dim; r++) {
      let g = 0;
      let u = 0;
      const wOff = (eid * moeSpec.expert_dim + r) * moeSpec.dim;
      for (let d = 0; d < moeSpec.dim; d++) {
        g += moeW1[wOff + d] * moeX[t * moeSpec.dim + d];
        u += moeW3[wOff + d] * moeX[t * moeSpec.dim + d];
      }
      hidden[r] = (g / (1 + Math.exp(-g))) * u;
    }
    for (let d = 0; d < moeSpec.dim; d++) {
      let acc = 0;
      const w2Off = (eid * moeSpec.dim + d) * moeSpec.expert_dim;
      for (let r = 0; r < moeSpec.expert_dim; r++) acc += moeW2[w2Off + r] * hidden[r];
      moeRefOut[t * moeSpec.dim + d] += w * acc;
    }
  }
}

const spBlockScoresRef = new Float32Array(spNumBlocks);
for (let b = 0; b < spNumBlocks; b++) {
  const scale = 1 / Math.sqrt(spSpec.index_dim);
  let total = 0;
  for (let h = 0; h < spSpec.index_heads; h++) {
    let dot = 0;
    for (let d = 0; d < spSpec.index_dim; d++) dot += spQIndex[h * spSpec.index_dim + d] * spKBlocks[b * spSpec.index_dim + d];
    total += dot * scale;
  }
  spBlockScoresRef[b] = total / spSpec.index_heads;
}

const spAttnRef = sparseAttentionCpu({
  q: spQ,
  keys: spK,
  values: spV,
  selectedBlocks: Int32Array.from(spSelected),
  pos: spSpec.pos,
  seqLen: spSpec.seq_len,
  nHeads: spSpec.n_heads,
  nKvHeads: spSpec.n_kv_heads,
  headSize: spSpec.head_size,
  blockSize: spSpec.block_size,
});

const grRef = gatedResidualWriteCpu(grStreamsIn, grSubOut, grBeta, grMix, grSpec.streams, grSpec.dim);
const erRef = ergoPerDimResidualAddCpu(erResidual, erSublayer, erNormOut, erGate, ergoSpec.eps, true);

// Uniform parameter buffers
const uMoeRouter = moeRouterParams(moeSpec.dim, moeSpec.experts, moeSpec.top_k, moeSpec.norm_topk, 0, moeSpec.dim, moeSpec.tokens);
const uErgoRouter = ergoMoeRouterParams(ergoSpec.dim, ergoSpec.experts, ergoSpec.top_k, ergoSpec.norm_topk, 0, ergoSpec.dim, ergoSpec.tokens, true, ergoSpec.routed_scaling_factor);
const uMoeExpert = moeExpertParams(moeSpec.dim, moeSpec.expert_dim, moeSpec.experts, moeSpec.top_k, 0, moeSpec.dim, moeSpec.tokens, 0);
const uMoeDown = moeDownParams(moeSpec.dim, moeSpec.expert_dim, moeSpec.experts, moeSpec.top_k, moeSpec.dim, true, moeSpec.tokens, 0);
const uSpIndexer = sparseIndexerParams(spNumBlocks, spSpec.index_heads, spSpec.index_dim, spSpec.top_blocks);
const uSpAttn = sparseAttnParams(spSpec.n_heads, spSpec.n_kv_heads, spSpec.head_size, spSpec.seq_len, spSpec.pos, spSpec.block_size, spSelected.length);
const uGr = gatedResidualParams(grSpec.dim, grSpec.streams);
const uEr = ergoResidualParams(ergoSpec.dim, ergoSpec.eps, true);


// 7. ViT patch embedding + bidirectional attention (T879.2, T884.3)
const vitNumPatches = 16;
const vitPatchDim = 48;
const vitEmbedDim = 64;
const vitHeads = 4;
const vitHeadDim = 16;
const vitPatches = mkF32(vitNumPatches * vitPatchDim, 701, 0.3);
const vitWeight = mkF32(vitEmbedDim * vitPatchDim, 702, 0.2);
const vitBias = mkF32(vitEmbedDim, 703, 0.1);
const vitPosEmbed = mkF32(vitNumPatches * vitEmbedDim, 704, 0.15);
const uVitPatch = vitPatchParams(vitNumPatches, vitPatchDim, vitEmbedDim, true);
const vitPatchRef = vitPatchEmbedLikeCpu(vitPatches, vitWeight, vitBias, vitPosEmbed, vitNumPatches, vitPatchDim, vitEmbedDim);

const vitQ = mkF32(vitHeads * vitNumPatches * vitHeadDim, 711, 0.35);
const vitK = mkF32(vitHeads * vitNumPatches * vitHeadDim, 712, 0.35);
const vitV = mkF32(vitHeads * vitNumPatches * vitHeadDim, 713, 0.35);
const uVitAttn = vitAttnParams(vitNumPatches, vitHeads, vitHeadDim);
const vitAttnRef = vitAttnLikeCpu(vitQ, vitK, vitV, vitNumPatches, vitHeads, vitHeadDim);

// Cross-check TS CPU references against tests/gpu/gpu_answers.py (T874.1.2)
const toB64 = (v: ArrayBufferView) => Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64");
const pyCheck = `
import base64, json, sys
import numpy as np
sys.path.insert(0, "src/python")
sys.path.insert(0, "tests/gpu")
import gpu_answers as ga

d = json.loads(sys.stdin.read())
b = lambda k: base64.b64decode(d[k])
m_idx, m_w = ga.moe_router_topk(b("moeX"), b("moeRouterW"), b("uMoeRouter"))
e_idx, e_w = ga.ergo_moe_router_topk(b("moeX"), b("moeRouterW"), b("ergoBias"), b("uErgoRouter"))
sp_scores = ga.sparse_block_indexer(b("spQIndex"), b("spKBlocks"), b("uSpIndexer"))
sp_out = ga.sparse_flash_attn(b("spQ"), b("spK"), b("spV"), b("spSelected"), b("uSpAttn"))
gr_out = ga.gated_residual_mix(b("grStreamsIn"), b("grSubOut"), b("grBeta"), b("grMix"), b("uGr"))
er_out = ga.ergo_per_dim_residual(b("erResidual"), b("erSublayer"), b("erNormOut"), b("erGate"), b("uEr"))
mx_vec = ga.mxfp4_matvec(b("mxBlocks"), b("mxScales"), b("mxX0"), b("mxY0"), b("uMxVec"))
mx_mat = ga.mxfp4_matmul(b("mxBlocks"), b("mxScales"), b("mxX"), b("mxY"), b("uMxMat"))
vit_patch = ga.vit_patch_embed(b("vitPatches"), b("vitWeight"), b("vitBias"), b("vitPosEmbed"), b("uVitPatch"))
vit_attn_out = ga.vit_attn(b("vitQ"), b("vitK"), b("vitV"), b("uVitAttn"))
print(json.dumps({
  "m_idx": base64.b64encode(m_idx).decode(),
  "m_w": base64.b64encode(m_w).decode(),
  "e_idx": base64.b64encode(e_idx).decode(),
  "e_w": base64.b64encode(e_w).decode(),
  "sp_scores": base64.b64encode(sp_scores).decode(),
  "sp_out": base64.b64encode(sp_out).decode(),
  "gr_out": base64.b64encode(gr_out).decode(),
  "er_out": base64.b64encode(er_out).decode(),
  "mx_vec": base64.b64encode(mx_vec).decode(),
  "mx_mat": base64.b64encode(mx_mat).decode(),
  "vit_patch": base64.b64encode(vit_patch).decode(),
  "vit_attn": base64.b64encode(vit_attn_out).decode(),
}))
`;
const pyRaw = execFileSync("python3", ["-c", pyCheck], {
  input: JSON.stringify({
    moeX: toB64(moeX),
    moeRouterW: toB64(moeRouterW),
    ergoBias: toB64(ergoBias),
    uMoeRouter: toB64(uMoeRouter),
    uErgoRouter: toB64(uErgoRouter),
    spQIndex: toB64(spQIndex),
    spKBlocks: toB64(spKBlocks),
    uSpIndexer: toB64(uSpIndexer),
    spQ: toB64(spQ),
    spK: toB64(spK),
    spV: toB64(spV),
    spSelected: toB64(spSelected),
    uSpAttn: toB64(uSpAttn),
    grStreamsIn: toB64(grStreamsIn),
    grSubOut: toB64(grSubOut),
    grBeta: toB64(grBeta),
    grMix: toB64(grMix),
    uGr: toB64(uGr),
    erResidual: toB64(erResidual),
    erSublayer: toB64(erSublayer),
    erNormOut: toB64(erNormOut),
    erGate: toB64(erGate),
    uEr: toB64(uEr),
    mxBlocks: toB64(mxBlocksU32),
    mxScales: toB64(mxScalesU32),
    mxX0: toB64(mxX.subarray(0, mxCols)),
    mxY0: toB64(mxInitY.subarray(0, mxRows)),
    mxX: toB64(mxX),
    mxY: toB64(mxInitY),
    uMxVec: toB64(uMxVec),
    uMxMat: toB64(uMxMat),
    vitPatches: toB64(vitPatches),
    vitWeight: toB64(vitWeight),
    vitBias: toB64(vitBias),
    vitPosEmbed: toB64(vitPosEmbed),
    uVitPatch: toB64(uVitPatch),
    vitQ: toB64(vitQ),
    vitK: toB64(vitK),
    vitV: toB64(vitV),
    uVitAttn: toB64(uVitAttn),
  }),
  encoding: "utf8",
});
const pyOut = JSON.parse(pyRaw) as Record<string, string>;
const fromB64F32 = (k: string) => {
  const buf = Buffer.from(pyOut[k], "base64");
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
};
const fromB64U32 = (k: string) => {
  const buf = Buffer.from(pyOut[k], "base64");
  return new Uint32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
};

const LINE = 1e-5;
const FFN_LINE = 1e-4;
assert.deepEqual(Array.from(fromB64U32("m_idx")), Array.from(moeRefIdx), "NumPy vs TS moe_router_topk indices");
assert.ok(apart(fromB64F32("m_w"), moeRefW) <= LINE, "NumPy vs TS moe_router_topk weights");
assert.deepEqual(Array.from(fromB64U32("e_idx")), Array.from(ergoRefIdx), "NumPy vs TS ergo_moe_router_topk indices");
assert.ok(apart(fromB64F32("e_w"), ergoRefW) <= LINE, "NumPy vs TS ergo_moe_router_topk weights");
assert.ok(apart(fromB64F32("sp_scores"), spBlockScoresRef) <= LINE, "NumPy vs TS sparse_block_indexer");
assert.ok(apart(fromB64F32("sp_out"), spAttnRef) <= LINE, "NumPy vs TS sparse_flash_attn");
assert.ok(apart(fromB64F32("gr_out"), grRef) <= LINE, "NumPy vs TS gated_residual_mix");
assert.ok(apart(fromB64F32("er_out"), erRef) <= LINE, "NumPy vs TS ergo_per_dim_residual");
assert.ok(apart(fromB64F32("mx_vec"), mxVecRef) <= LINE, "NumPy vs TS mxfp4_matvec");
assert.ok(apart(fromB64F32("mx_mat"), mxMatRef) <= LINE, "NumPy vs TS mxfp4_matmul");
assert.ok(apart(fromB64F32("vit_patch"), vitPatchRef) <= LINE, "NumPy vs TS vit_patch_embed");
assert.ok(apart(fromB64F32("vit_attn"), vitAttnRef) <= LINE, "NumPy vs TS vit_attn");

if (arg === "--numpy-only") {
  console.log("nextgen-gpu-check (--numpy-only): ok (10 NumPy gpu_answers.py references incl. MXFP4 & ViT match TS CPU within 1e-5)");
  process.exit(0);
}

// Run all 7 real WGSL shaders on Dawn (lavapipe)
const { create, globals } = await import(pathToFileURL(path.resolve(arg, "index.js")).href);
Object.assign(globalThis, globals);
Object.defineProperty(globalThis, "navigator", { value: { gpu: create([]) }, configurable: true });
const { ENGINE } = await import(runtimeUrl("shaders.js"));
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("no WebGPU adapter");
const device = await adapter.requestDevice();
const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;

const made = (data: GPUAllowSharedBufferSource, usage = STORAGE | COPY_DST | COPY_SRC) => {
  const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
  const buffer = device.createBuffer({ size, usage });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
};
const empty = (bytes: number) => device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage: STORAGE | COPY_DST | COPY_SRC });

async function readBack(buf: GPUBuffer, byteLength: number): Promise<ArrayBuffer> {
  const back = device.createBuffer({ size: buf.size, usage: MAP_READ | COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, back, 0, buf.size);
  device.queue.submit([enc.finish()]);
  await back.mapAsync(GPUMapMode.READ);
  const copy = back.getMappedRange().slice(0, byteLength);
  back.unmap();
  back.destroy();
  return copy;
}

async function runPass(code: string, buffers: GPUBuffer[], dx: number, dy = 1, dz = 1) {
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
  });
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(dx, dy, dz);
  pass.end();
  device.queue.submit([enc.finish()]);
}

const failures: string[] = [];

// 1. Sparse MoE Router + Gate/Up + Down/Accum
{
  const bX = made(moeX);
  const bRouter = made(moeRouterW);
  const bIdx = empty(moeRefIdx.byteLength);
  const bW = empty(moeRefW.byteLength);
  const bRP = made(uMoeRouter, UNIFORM | COPY_DST);
  const bDummyBias = empty(16);
  await runPass(ENGINE.MOE_ROUTER_TOPK, [bX, bRouter, bIdx, bW, bRP, bDummyBias], moeSpec.tokens);
  const gotIdx = new Uint32Array(await readBack(bIdx, moeRefIdx.byteLength));
  const gotW = new Float32Array(await readBack(bW, moeRefW.byteLength));
  const wOff = apart(gotW, moeRefW);
  console.log(`MOE_ROUTER_TOPK: indices=${Array.from(gotIdx).join(",")}, weight diff=${wOff.toExponential(2)} (line ${LINE})`);
  if (Array.from(gotIdx).join(",") !== Array.from(moeRefIdx).join(",")) failures.push(`MOE_ROUTER_TOPK indices mismatch`);
  if (!(wOff <= LINE)) failures.push(`MOE_ROUTER_TOPK weight diff ${wOff.toExponential(2)} > ${LINE}`);

  const bW1 = made(moeW1);
  const bW3 = made(moeW3);
  const bHidden = empty(moeSpec.tokens * moeSpec.top_k * moeSpec.expert_dim * 4);
  const bEP = made(uMoeExpert, UNIFORM | COPY_DST);
  await runPass(
    ENGINE.moeExpertGateUpShader({ activation: "silu" }),
    [bX, bW1, bW3, bIdx, bHidden, bEP, bDummyBias, bDummyBias],
    Math.ceil(moeSpec.expert_dim / 64),
    moeSpec.tokens * moeSpec.top_k,
  );
  const bW2 = made(moeW2);
  const bOut = made(moeInitOut);
  const bDP = made(uMoeDown, UNIFORM | COPY_DST);
  await runPass(
    ENGINE.MOE_EXPERT_DOWN_ACCUM,
    [bHidden, bW2, bIdx, bW, bOut, bDP, bDummyBias],
    Math.ceil(moeSpec.dim / 64),
    moeSpec.tokens,
  );
  const gotOut = new Float32Array(await readBack(bOut, moeRefOut.byteLength));
  const outOff = apart(gotOut, moeRefOut);
  console.log(`MOE_EXPERT_GATE_UP + DOWN_ACCUM: diff=${outOff.toExponential(2)} (line ${FFN_LINE})`);
  if (!(outOff <= FFN_LINE)) failures.push(`MOE FFN diff ${outOff.toExponential(2)} > ${FFN_LINE}`);
}

// 2. Ergo Sigmoid MoE Router (with selection-only bias + scaling factor)
{
  const bX = made(moeX);
  const bRouter = made(moeRouterW);
  const bBias = made(ergoBias);
  const bIdx = empty(ergoRefIdx.byteLength);
  const bW = empty(ergoRefW.byteLength);
  const bRP = made(uErgoRouter, UNIFORM | COPY_DST);
  await runPass(ENGINE.ERGO_MOE_ROUTER_TOPK, [bX, bRouter, bBias, bIdx, bW, bRP], ergoSpec.tokens);
  const gotIdx = new Uint32Array(await readBack(bIdx, ergoRefIdx.byteLength));
  const gotW = new Float32Array(await readBack(bW, ergoRefW.byteLength));
  const wOff = apart(gotW, ergoRefW);
  console.log(`ERGO_MOE_ROUTER_TOPK: indices=${Array.from(gotIdx).join(",")}, weight diff=${wOff.toExponential(2)} (line ${LINE})`);
  if (Array.from(gotIdx).join(",") !== Array.from(ergoRefIdx).join(",")) failures.push(`ERGO_MOE_ROUTER_TOPK indices mismatch`);
  if (!(wOff <= LINE)) failures.push(`ERGO_MOE_ROUTER_TOPK weight diff ${wOff.toExponential(2)} > ${LINE}`);
}

// 3. Qwen Sparse Attention (block indexer + selected-block flash attention)
{
  const bQI = made(spQIndex);
  const bKB = made(spKBlocks);
  const bScores = empty(spBlockScoresRef.byteLength);
  const bIP = made(uSpIndexer, UNIFORM | COPY_DST);
  await runPass(ENGINE.SPARSE_BLOCK_INDEXER, [bQI, bKB, bScores, bIP], Math.ceil(spNumBlocks / 64));
  const gotScores = new Float32Array(await readBack(bScores, spBlockScoresRef.byteLength));
  const sOff = apart(gotScores, spBlockScoresRef);
  console.log(`SPARSE_BLOCK_INDEXER: diff=${sOff.toExponential(2)} (line ${LINE})`);
  if (!(sOff <= LINE)) failures.push(`SPARSE_BLOCK_INDEXER diff ${sOff.toExponential(2)} > ${LINE}`);

  const bQ = made(spQ);
  const bK = made(spK);
  const bV = made(spV);
  const bSel = made(spSelected);
  const bOut = empty(spAttnRef.byteLength);
  const bAP = made(uSpAttn, UNIFORM | COPY_DST);
  await runPass(ENGINE.SPARSE_FLASH_ATTN, [bQ, bK, bV, bSel, bOut, bAP], Math.ceil(spSpec.head_size / 64), spSpec.n_heads);
  const gotOut = new Float32Array(await readBack(bOut, spAttnRef.byteLength));
  const aOff = apart(gotOut, spAttnRef);
  console.log(`SPARSE_FLASH_ATTN: diff=${aOff.toExponential(2)} (line ${LINE})`);
  if (!(aOff <= LINE)) failures.push(`SPARSE_FLASH_ATTN diff ${aOff.toExponential(2)} > ${LINE}`);
}

// 4. Gated Residuals 4-stream mixing
{
  const bIn = made(grStreamsIn);
  const bSub = made(grSubOut);
  const bBeta = made(grBeta);
  const bMix = made(grMix);
  const bOut = empty(grRef.byteLength);
  const bP = made(uGr, UNIFORM | COPY_DST);
  await runPass(ENGINE.GATED_RESIDUAL_MIX, [bIn, bSub, bBeta, bMix, bOut, bP], Math.ceil(grSpec.dim / 64), grSpec.streams);
  const gotOut = new Float32Array(await readBack(bOut, grRef.byteLength));
  const gOff = apart(gotOut, grRef);
  console.log(`GATED_RESIDUAL_MIX: diff=${gOff.toExponential(2)} (line ${LINE})`);
  if (!(gOff <= LINE)) failures.push(`GATED_RESIDUAL_MIX diff ${gOff.toExponential(2)} > ${LINE}`);
}

// 5. Ergo post-sublayer RMSNorm + per-dim learned gate residual add
{
  const bRes = made(erResidual);
  const bSub = made(erSublayer);
  const bNorm = made(erNormOut);
  const bGate = made(erGate);
  const bP = made(uEr, UNIFORM | COPY_DST);
  await runPass(ENGINE.ERGO_PER_DIM_RESIDUAL, [bRes, bSub, bNorm, bGate, bP], 1);
  const gotOut = new Float32Array(await readBack(bRes, erRef.byteLength));
  const eOff = apart(gotOut, erRef);
  console.log(`ERGO_PER_DIM_RESIDUAL: diff=${eOff.toExponential(2)} (line ${LINE})`);
  if (!(eOff <= LINE)) failures.push(`ERGO_PER_DIM_RESIDUAL diff ${eOff.toExponential(2)} > ${LINE}`);
}

// 6. MXFP4 decode matvec + prefill matmul (T877.1, T877.2, T877.3)
{
  const bBlocks = made(mxBlocksU32);
  const bScales = made(mxScalesU32);
  const bX0 = made(mxX.subarray(0, mxCols));
  const bY0 = made(mxInitY.subarray(0, mxRows));
  const bPV = made(uMxVec, UNIFORM | COPY_DST);
  await runPass(ENGINE.MXFP4_MATVEC, [bBlocks, bScales, bX0, bY0, bPV], Math.ceil(mxRows / 64));
  const gotVec = new Float32Array(await readBack(bY0, mxVecRef.byteLength));
  const vecOff = apart(gotVec, mxVecRef);
  console.log(`MXFP4_MATVEC: diff=${vecOff.toExponential(2)} (line ${LINE})`);
  if (!(vecOff <= LINE)) failures.push(`MXFP4_MATVEC diff ${vecOff.toExponential(2)} > ${LINE}`);

  const bX = made(mxX);
  const bY = made(mxInitY);
  const bPM = made(uMxMat, UNIFORM | COPY_DST);
  await runPass(ENGINE.MXFP4_MATMUL, [bBlocks, bScales, bX, bY, bPM], Math.ceil(mxRows / 64), mxTokens);
  const gotMat = new Float32Array(await readBack(bY, mxMatRef.byteLength));
  const matOff = apart(gotMat, mxMatRef);
  console.log(`MXFP4_MATMUL: diff=${matOff.toExponential(2)} (line ${LINE})`);
  if (!(matOff <= LINE)) failures.push(`MXFP4_MATMUL diff ${matOff.toExponential(2)} > ${LINE}`);
}


// 7. ViT patch embedding + bidirectional attention (T879.2, T884.3)
{
  const bP = made(vitPatches);
  const bW = made(vitWeight);
  const bB = made(vitBias);
  const bPos = made(vitPosEmbed);
  const bOut = empty(vitPatchRef.byteLength);
  const bU = made(uVitPatch, UNIFORM | COPY_DST);
  await runPass(VIT_PATCH_EMBED, [bP, bW, bB, bPos, bOut, bU], Math.ceil(vitEmbedDim / 64), vitNumPatches);
  const gotPatch = new Float32Array(await readBack(bOut, vitPatchRef.byteLength));
  const pOff = apart(gotPatch, vitPatchRef);
  console.log(`VIT_PATCH_EMBED: diff=${pOff.toExponential(2)} (line ${LINE})`);
  if (!(pOff <= LINE)) failures.push(`VIT_PATCH_EMBED diff ${pOff.toExponential(2)} > ${LINE}`);

  const bQ = made(vitQ);
  const bK = made(vitK);
  const bV = made(vitV);
  const bAOut = empty(vitAttnRef.byteLength);
  const bAU = made(uVitAttn, UNIFORM | COPY_DST);
  await runPass(VIT_ATTN, [bQ, bK, bV, bAOut, bAU], Math.ceil(vitHeadDim / 64), vitNumPatches, vitHeads);
  const gotAttn = new Float32Array(await readBack(bAOut, vitAttnRef.byteLength));
  const aOff = apart(gotAttn, vitAttnRef);
  console.log(`VIT_ATTN: diff=${aOff.toExponential(2)} (line ${LINE})`);
  if (!(aOff <= LINE)) failures.push(`VIT_ATTN diff ${aOff.toExponential(2)} > ${LINE}`);
}

device.destroy();
if (failures.length) {
  console.log(`nextgen-gpu-check: FAILED\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log("nextgen-gpu-check: ok (11 WGSL shaders incl. MXFP4 & ViT on Dawn match CPU + NumPy references)");
process.exit(0);
