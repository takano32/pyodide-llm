// tests/gpu/kv-q8-0-dawn-check.ts (T1059):
// Numerical accuracy verification of kv_q8_0_attn.wgsl online softmax against:
//   (1) two-pass FP32 reference on the same Q8_0-quantized K/V (kvQ8_0AttnLikeCpu), and
//   (2) unquantized FP32 reference attention,
// across all head sizes (64, 128, 256), GQA ratios, sequence lengths (pos = 0, 15, 63),
// and extreme-logit stress cases.
//
// Usage:
//   node tests/gpu/kv-q8-0-dawn-check.ts --cpu-only
//   node tests/gpu/kv-q8-0-dawn-check.ts <path-to-dawn-webgpu-package>

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  KV_Q8_0_ATTN,
  kvQ8_0AttnLikeCpu,
  kvQ8_0AttnParams,
  packKvQ8_0ForWgsl,
} from "../../src/runtime/shaders/kv-q8-0.ts";

type TestCase = {
  label: string;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  pos: number;
  scale: number;
  seed: number;
};

const CASES: TestCase[] = [
  { label: "hd64-pos0", nHeads: 4, nKvHeads: 2, headSize: 64, pos: 0, scale: 0.7, seed: 105901 },
  { label: "hd64-pos15", nHeads: 8, nKvHeads: 2, headSize: 64, pos: 15, scale: 0.7, seed: 105902 },
  { label: "hd64-pos63-extreme", nHeads: 4, nKvHeads: 2, headSize: 64, pos: 63, scale: 3.5, seed: 105903 },
  { label: "hd128-pos0", nHeads: 4, nKvHeads: 2, headSize: 128, pos: 0, scale: 0.6, seed: 105904 },
  { label: "hd128-pos31", nHeads: 8, nKvHeads: 2, headSize: 128, pos: 31, scale: 0.6, seed: 105905 },
  { label: "hd128-pos63-extreme", nHeads: 4, nKvHeads: 1, headSize: 128, pos: 63, scale: 3.0, seed: 105906 },
  { label: "hd256-pos0", nHeads: 4, nKvHeads: 2, headSize: 256, pos: 0, scale: 0.5, seed: 105907 },
  { label: "hd256-pos31", nHeads: 4, nKvHeads: 2, headSize: 256, pos: 31, scale: 0.5, seed: 105908 },
  { label: "hd256-pos63-extreme", nHeads: 4, nKvHeads: 2, headSize: 256, pos: 63, scale: 2.5, seed: 105909 },
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRandF32(len: number, scale: number, rng: () => number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = Math.fround((rng() * 2 - 1) * scale);
  }
  return out;
}

/** Exact unquantized FP32 attention reference (two-pass stable softmax). */
function fp32AttentionRef(
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  nHeads: number,
  nKvHeads: number,
  headSize: number,
  pos: number,
): Float32Array {
  const kvMul = nHeads / nKvHeads;
  const kvDim = nKvHeads * headSize;
  const invSqrt = 1 / Math.sqrt(headSize);
  const out = new Float32Array(nHeads * headSize);
  const scores = new Float64Array(pos + 1);

  for (let h = 0; h < nHeads; h++) {
    const kvh = (h / kvMul) | 0;
    const qBase = h * headSize;
    let maxScore = -Infinity;
    for (let t = 0; t <= pos; t++) {
      const kBase = t * kvDim + kvh * headSize;
      let dot = 0;
      for (let d = 0; d < headSize; d++) dot += q[qBase + d] * k[kBase + d];
      const s = dot * invSqrt;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }
    let sumExp = 0;
    for (let t = 0; t <= pos; t++) {
      const w = Math.exp(scores[t] - maxScore);
      scores[t] = w;
      sumExp += w;
    }
    for (let d = 0; d < headSize; d++) {
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        acc += (scores[t] / sumExp) * v[t * kvDim + kvh * headSize + d];
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}

/** CPU mirror of the WGSL online-softmax recurrence (single-pass max_score/sum_exp/acc update). */
function onlineSoftmaxCpuFromQ8(opts: {
  q: Float32Array;
  kQuants: Uint32Array;
  kScales: Uint32Array;
  vQuants: Uint32Array;
  vScales: Uint32Array;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  pos: number;
}): Float32Array {
  const { q, kQuants, kScales, vQuants, vScales, nHeads, nKvHeads, headSize, pos } = opts;
  const kvMul = nHeads / nKvHeads;
  const headWords = headSize >> 2;
  const headBlocks = headSize >> 5;
  const kvDimWords = nKvHeads * headWords;
  const kvDimBlocks = nKvHeads * headBlocks;
  const invSqrt = Math.fround(1 / Math.sqrt(headSize));
  const out = new Float32Array(nHeads * headSize);

  const f16ToF32 = (bits: number): number => {
    const sign = (bits & 0x8000) !== 0 ? -1 : 1;
    const exp = (bits >>> 10) & 0x1f;
    const mant = bits & 0x3ff;
    if (exp === 0) return sign * mant * Math.pow(2, -24);
    if (exp === 31) return mant === 0 ? sign * Infinity : NaN;
    return sign * (1 + mant / 1024) * Math.pow(2, exp - 15);
  };
  const unpackI8 = (word: number, lane: number) => (word << (24 - lane * 8)) >> 24;
  const readScale = (scales: Uint32Array, idx: number) => {
    const word = scales[idx >>> 1];
    return f16ToF32((idx & 1) === 0 ? word & 0xffff : (word >>> 16) & 0xffff);
  };

  for (let h = 0; h < nHeads; h++) {
    const kvh = (h / kvMul) | 0;
    const qBase = h * headSize;
    for (let d = 0; d < headSize; d++) {
      const dWord = d >> 2;
      const dLane = d & 3;
      const dBlock = d >> 5;
      let maxScore = Math.fround(-3.4028234e38);
      let sumExp = 0;
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const kWordBase = t * kvDimWords + kvh * headWords;
        const kBlkBase = t * kvDimBlocks + kvh * headBlocks;
        let dot = 0;
        for (let b = 0; b < headBlocks; b++) {
          const sc = readScale(kScales, kBlkBase + b);
          let bDot = 0;
          const w0 = b * 8;
          const e0 = b * 32;
          for (let w = 0; w < 8; w++) {
            const word = kQuants[kWordBase + w0 + w];
            const e = e0 + w * 4;
            bDot = Math.fround(bDot + q[qBase + e + 0] * unpackI8(word, 0));
            bDot = Math.fround(bDot + q[qBase + e + 1] * unpackI8(word, 1));
            bDot = Math.fround(bDot + q[qBase + e + 2] * unpackI8(word, 2));
            bDot = Math.fround(bDot + q[qBase + e + 3] * unpackI8(word, 3));
          }
          dot = Math.fround(dot + bDot * sc);
        }
        const score = Math.fround(dot * invSqrt);
        const vWord = vQuants[kWordBase + dWord];
        const vSc = readScale(vScales, kBlkBase + dBlock);
        const vVal = Math.fround(unpackI8(vWord, dLane) * vSc);

        if (score > maxScore) {
          const corr = Math.fround(Math.exp(maxScore - score));
          sumExp = Math.fround(sumExp * corr + 1.0);
          acc = Math.fround(acc * corr + vVal);
          maxScore = score;
        } else {
          const w = Math.fround(Math.exp(score - maxScore));
          sumExp = Math.fround(sumExp + w);
          acc = Math.fround(acc + w * vVal);
        }
      }
      out[qBase + d] = sumExp > 0 ? Math.fround(acc / sumExp) : 0;
    }
  }
  return out;
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    assert.ok(Number.isFinite(a[i]), `non-finite value in actual[${i}]=${a[i]}`);
    assert.ok(Number.isFinite(b[i]), `non-finite value in ref[${i}]=${b[i]}`);
    const d = Math.abs(a[i] - b[i]);
    if (d > best) best = d;
  }
  return best;
}

// Sanity-check WGSL structure
assert.ok(KV_Q8_0_ATTN.includes("struct KvQ8AttnParams"), "KvQ8AttnParams struct present");
assert.ok(KV_Q8_0_ATTN.includes("unpack2x16float"), "f16 scale unpack present");
assert.ok(KV_Q8_0_ATTN.includes("exp(max_score - score)"), "online softmax rescaling present");

const prepared = CASES.map((tc) => {
  const rng = mulberry32(tc.seed);
  const q = makeRandF32(tc.nHeads * tc.headSize, tc.scale, rng);
  const k = makeRandF32((tc.pos + 1) * tc.nKvHeads * tc.headSize, tc.scale, rng);
  const v = makeRandF32((tc.pos + 1) * tc.nKvHeads * tc.headSize, 1.0, rng);
  const kPacked = packKvQ8_0ForWgsl(k);
  const vPacked = packKvQ8_0ForWgsl(v);
  const refTwoPass = kvQ8_0AttnLikeCpu({
    q,
    kQuants: kPacked.quants,
    kScales: kPacked.scales,
    vQuants: vPacked.quants,
    vScales: vPacked.scales,
    nHeads: tc.nHeads,
    nKvHeads: tc.nKvHeads,
    headSize: tc.headSize,
    pos: tc.pos,
  });
  const refOnlineCpu = onlineSoftmaxCpuFromQ8({
    q,
    kQuants: kPacked.quants,
    kScales: kPacked.scales,
    vQuants: vPacked.quants,
    vScales: vPacked.scales,
    nHeads: tc.nHeads,
    nKvHeads: tc.nKvHeads,
    headSize: tc.headSize,
    pos: tc.pos,
  });
  const refFp32 = fp32AttentionRef(q, k, v, tc.nHeads, tc.nKvHeads, tc.headSize, tc.pos);

  const onlineVsTwoPass = maxAbsDiff(refOnlineCpu, refTwoPass);
  const q8VsFp32 = maxAbsDiff(refOnlineCpu, refFp32);
  assert.ok(onlineVsTwoPass < 1e-5, `${tc.label}: CPU online softmax vs two-pass diff=${onlineVsTwoPass}`);
  assert.ok(q8VsFp32 < 0.05, `${tc.label}: Q8_0 vs unquantized FP32 diff=${q8VsFp32}`);
  return { tc, q, kPacked, vPacked, refTwoPass, refFp32, onlineVsTwoPass, q8VsFp32 };
});

const [arg] = process.argv.slice(2);
if (!arg || arg === "--cpu-only") {
  const worstOnline = Math.max(...prepared.map((p) => p.onlineVsTwoPass));
  const worstQ8 = Math.max(...prepared.map((p) => p.q8VsFp32));
  console.log(
    `kv-q8-0-dawn-check: ok (cpu-only: ${prepared.length} cases across headSize=64/128/256, maxOnlineDiff=${worstOnline.toExponential(2)}, maxQ8vsFp32=${worstQ8.toExponential(2)}; dawn=skipped)`,
  );
  process.exit(0);
}

// Live Dawn execution for all head sizes (64, 128, 256)
const webgpuEntry = ["index.js", "dist/index.cjs", "index.cjs"].map((f) => path.resolve(arg, f)).find((c) => fs.existsSync(c)) ?? path.resolve(arg, "index.js");
const webgpuMod = await import(pathToFileURL(webgpuEntry).href);
const create = webgpuMod.create ?? webgpuMod.default?.create;
const globals = webgpuMod.globals ?? webgpuMod.default?.globals;
assert.ok(typeof create === "function", `webgpu package at ${arg} does not export create()`);
if (globals) Object.assign(globalThis, globals);

const gpu = create([]);
const adapter = await gpu.requestAdapter();
assert.ok(adapter, "Dawn requestAdapter() returned null");
const device: GPUDevice = await adapter.requestDevice();

const STORAGE = 0x80;
const UNIFORM = 0x40;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;

const uploadBuf = (data: Float32Array | Uint32Array, usage: number, owned: GPUBuffer[]): GPUBuffer => {
  const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
  const buf = device.createBuffer({ size, usage: usage | COPY_DST });
  owned.push(buf);
  device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  return buf;
};

let worstGpuVsTwoPass = 0;
let worstGpuVsFp32 = 0;

try {
  const mod = device.createShaderModule({ label: "kv_q8_0_attn.wgsl", code: KV_Q8_0_ATTN });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === "error");
  assert.equal(errs.length, 0, `Tint compile errors: ${errs.map((e) => e.message).join("; ")}`);

  const pipeline = await device.createComputePipelineAsync({
    label: "kv_q8_0_attn",
    layout: "auto",
    compute: { module: mod, entryPoint: "main" },
  });

  for (const { tc, q, kPacked, vPacked, refTwoPass, refFp32 } of prepared) {
    const owned: GPUBuffer[] = [];
    try {
      device.pushErrorScope("out-of-memory");
      device.pushErrorScope("validation");

      const bQ = uploadBuf(q, STORAGE, owned);
      const bKQ = uploadBuf(kPacked.quants, STORAGE, owned);
      const bKS = uploadBuf(kPacked.scales, STORAGE, owned);
      const bVQ = uploadBuf(vPacked.quants, STORAGE, owned);
      const bVS = uploadBuf(vPacked.scales, STORAGE, owned);
      const outBytes = tc.nHeads * tc.headSize * 4;
      const bOut = device.createBuffer({ size: outBytes, usage: STORAGE | COPY_SRC });
      owned.push(bOut);
      const bRead = device.createBuffer({ size: outBytes, usage: MAP_READ | COPY_DST });
      owned.push(bRead);
      const bParams = uploadBuf(kvQ8_0AttnParams(tc.nHeads, tc.nKvHeads, tc.headSize, tc.pos), UNIFORM, owned);

      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bQ } },
          { binding: 1, resource: { buffer: bKQ } },
          { binding: 2, resource: { buffer: bKS } },
          { binding: 3, resource: { buffer: bVQ } },
          { binding: 4, resource: { buffer: bVS } },
          { binding: 5, resource: { buffer: bOut } },
          { binding: 6, resource: { buffer: bParams } },
        ],
      });

      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(tc.headSize / 64), tc.nHeads, 1);
      pass.end();
      enc.copyBufferToBuffer(bOut, 0, bRead, 0, outBytes);
      device.queue.submit([enc.finish()]);

      await bRead.mapAsync(MAP_READ, 0, outBytes);
      let gpuOut: Float32Array;
      try {
        gpuOut = new Float32Array(bRead.getMappedRange(0, outBytes).slice(0));
      } finally {
        bRead.unmap();
      }

      const [valErr, oomErr] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      assert.equal(valErr, null, `${tc.label}: Dawn validation error: ${valErr?.message}`);
      assert.equal(oomErr, null, `${tc.label}: Dawn OOM error: ${oomErr?.message}`);

      const dTwoPass = maxAbsDiff(gpuOut, refTwoPass);
      const dFp32 = maxAbsDiff(gpuOut, refFp32);
      if (dTwoPass > worstGpuVsTwoPass) worstGpuVsTwoPass = dTwoPass;
      if (dFp32 > worstGpuVsFp32) worstGpuVsFp32 = dFp32;
      assert.ok(dTwoPass < 2e-5, `${tc.label}: GPU online softmax vs two-pass Q8_0 ref diff=${dTwoPass}`);
      assert.ok(dFp32 < 0.05, `${tc.label}: GPU Q8_0 vs FP32 ref diff=${dFp32}`);
    } finally {
      for (const b of owned) b.destroy();
    }
  }
} finally {
  device.destroy();
}

console.log(
  `kv-q8-0-dawn-check: ok (dawn: ${prepared.length} cases across headSize=64/128/256, maxGpuVsTwoPass=${worstGpuVsTwoPass.toExponential(2)}, maxGpuVsFp32=${worstGpuVsFp32.toExponential(2)})`,
);
