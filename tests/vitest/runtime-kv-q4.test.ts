// tests/vitest/runtime-kv-q4.test.ts (T3160.1.1):
// End-to-end runtime wiring, VRAM reduction vs Q8_0 / FP16, and numerical accuracy tests
// for block-32 symmetric Q4_0 KV cache quantization, dequantization, and GQA decode attention.
import { describe, expect, it } from "vitest";
import { createQ4KvCache, q4KvAttnPass, q4KvWritePairPasses } from "../../src/runtime/gpu/block-cache.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";
import {
  kvQ4AttnPass,
  kvQ4QuantizePass,
  prepareGpuExtensions,
  prepareKvQ4Attn,
  releaseGpuExtensions,
} from "../../src/runtime/gpu/extensions.ts";
import { tokenPass } from "../../src/runtime/gpu/tokenrun.ts";
import type { TokenForm } from "../../src/runtime/gpu/tokens.ts";
import { ENGINE } from "../../src/runtime/shaders/engine.ts";
import {
  KV_Q4_0_ATTN,
  KV_Q4_0_QUANTIZE,
  KV_Q4_BLOCK_BYTES,
  KV_Q4_BLOCK_SIZE,
  KV_Q4_BYTES_PER_ELEM,
  KV_Q8_BLOCK_BYTES,
  KV_Q8_BYTES_PER_ELEM,
  kvQ4_0AttnLikeCpu,
  kvQ4_0AttnParams,
  kvQ4_0CacheLayout,
  kvQ4_0QuantizeParams,
  kvQ4_0VramComparison,
  packKvQ4_0ForWgsl,
  unpackKvQ4_0FromWgsl,
} from "../../src/runtime/shaders/kv-q4-0.ts";
import { kvQ8_0AttnLikeCpu, packKvQ8_0ForWgsl } from "../../src/runtime/shaders/kv-q8-0.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function fakeBuf(label: string, size = 65536, onDestroy?: () => void): GPUBuffer {
  return {
    label,
    size,
    destroy() {
      onDestroy?.();
    },
  } as unknown as GPUBuffer;
}

function fakePipe(label: string): GPUComputePipeline {
  return {
    label,
    getBindGroupLayout() {
      return { label: `${label}:layout` } as unknown as GPUBindGroupLayout;
    },
  } as unknown as GPUComputePipeline;
}

function makeMockGpuModel() {
  const compiledCodes: string[] = [];
  const writtenUniforms: Array<{ buf: GPUBuffer; bytes: number }> = [];
  const bindGroups: Array<{ pipeLabel: string; count: number }> = [];
  let destroyedCount = 0;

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
      return fakeBuf(`buf:${desc.size}`, desc.size, () => {
        destroyedCount++;
      });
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
    limit: 256 * 1024 * 1024,
    features: {
      half: false,
      shuffles: false,
      subgroups: false,
      packed: false,
    },
    plan: {
      layers: 1,
      dim: 128,
      hidden: 256,
      heads: 4,
      kvHeads: 2,
      headSize: 32,
      seqLen: 128,
      eps: 1e-5,
      parallel: false,
      layerNorm: false,
      rotated: null,
      kinds: ["attention"],
      places: [0],
      shapes: [{ head: 32, kvHeads: 2, kept: 0, reads: -1, double: false }],
      windows: [0],
      local: [],
      vectors: {},
      matrices: {
        w1: { rows: 256, cols: 128 },
        w2: { rows: 128, cols: 256 },
        w3: { rows: 256, cols: 128 },
      },
    },
    weights: {
      vectors: {
        attention: fakeBuf("v.attn"),
        ffn: fakeBuf("v.ffn"),
      },
      tables: {
        embedding: [],
      },
      joined: [{ gateUp: [fakeBuf("w1w3"), null, "int8"] }],
      matrices: {
        w1: { pieces: [{ layers: [[fakeBuf("w1"), null, "int8"]] }] },
        w2: { pieces: [{ layers: [[fakeBuf("w2"), null, "int8"]] }] },
        w3: { pieces: [{ layers: [[fakeBuf("w3"), null, "int8"]] }] },
      },
    },
    block: {
      norm: fakePipe("norm"),
      add: fakePipe("add"),
      quantize: fakePipe("quantize"),
      normAdd: null,
      cache: {
        capacity: 16,
        keys: [fakeBuf("kcache")],
        values: [fakeBuf("vcache")],
      },
      extensions: undefined,
    },
    tokens: {
      h: fakeBuf("g.h"),
      xb: fakeBuf("g.xb"),
      q: fakeBuf("g.q"),
      k: fakeBuf("g.k"),
      v: fakeBuf("g.v"),
      att: fakeBuf("g.att"),
      gate: fakeBuf("g.gate"),
      xq: fakeBuf("g.xq"),
      xs: fakeBuf("g.xs"),
      step: fakeBuf("g.step"),
      u: {
        norm: [fakeBuf("u.norm0")],
        quantizeNormed: fakeBuf("u.qnorm"),
        quantizeGate: { 256: fakeBuf("u.qgate") },
        gateUp: [fakeBuf("u.gateUp")],
        down: { 256: fakeBuf("u.down") },
        w1: [fakeBuf("u.w1")],
        w2: [fakeBuf("u.w2")],
        w3: [fakeBuf("u.w3")],
        glu: [fakeBuf("u.glu")],
      },
      kinds: {
        attention: {
          step: () => [],
        },
      },
    },
  } as unknown as Model;

  const form = {
    dp4a: false,
    normApart: false,
    pipes: {
      glu: fakePipe("glu"),
      add: fakePipe("add"),
      write: fakePipe("write"),
      qkv: fakePipe("qkv"),
      mix: fakePipe("mix"),
      classifier: fakePipe("classifier"),
      normQuantize: fakePipe("normQuantize"),
    },
  } as unknown as TokenForm;

  return { m, form, compiledCodes, writtenUniforms, bindGroups, getDestroyed: () => destroyedCount };
}

function deterministicGaussianLike(n: number, seed: number): Float32Array {
  // Deterministic Box-Muller-like bounded vector without Math.random
  const out = new Float32Array(n);
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < n; i++) {
    out[i] = (next() + next() + next()) * 0.5;
  }
  return out;
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 1;
}

function errorMetrics(ref: Float32Array, approx: Float32Array): { cosine: number; rmse: number; maxAbs: number } {
  let sq = 0;
  let maxAbs = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs((ref[i] ?? 0) - (approx[i] ?? 0));
    sq += d * d;
    if (d > maxAbs) maxAbs = d;
  }
  return {
    cosine: cosineSimilarity(ref, approx),
    rmse: Math.sqrt(sq / Math.max(1, ref.length)),
    maxAbs,
  };
}

function fp32DecodeAttnReference(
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
  for (let h = 0; h < nHeads; h++) {
    const kvh = Math.floor(h / kvMul);
    const qBase = h * headSize;
    const scores = new Float32Array(pos + 1);
    let maxScore = -Infinity;
    for (let t = 0; t <= pos; t++) {
      const kBase = t * kvDim + kvh * headSize;
      let dot = 0;
      for (let d = 0; d < headSize; d++) {
        dot += (q[qBase + d] ?? 0) * (k[kBase + d] ?? 0);
      }
      const s = dot * invSqrt;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }
    let sumExp = 0;
    for (let t = 0; t <= pos; t++) {
      const w = Math.exp((scores[t] ?? 0) - maxScore);
      scores[t] = w;
      sumExp += w;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let d = 0; d < headSize; d++) {
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const vBase = t * kvDim + kvh * headSize;
        acc += (scores[t] ?? 0) * invSum * (v[vBase + d] ?? 0);
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}

describe("T3160.1.1: Q4_0 KV cache VRAM footprint vs Q8_0 and FP16", () => {
  it("reports exact 18B/32-elem Q4_0 layout achieving ~47.06% (~50%) VRAM reduction vs Q8_0 and 71.88% vs FP16", () => {
    expect(KV_Q4_BLOCK_SIZE).toBe(32);
    expect(KV_Q4_BLOCK_BYTES).toBe(18);
    expect(KV_Q4_BYTES_PER_ELEM).toBeCloseTo(0.5625, 6);
    expect(KV_Q8_BLOCK_BYTES).toBe(34);
    expect(KV_Q8_BYTES_PER_ELEM).toBeCloseTo(1.0625, 6);

    // Llama-3 8B-style KV config: 32 layers, 8 KV heads, 128 head_size, 4096 context
    const vram = kvQ4_0VramComparison(8, 128, 4096, 32);
    expect(vram.q4BytesPerElem).toBeCloseTo(18 / 32, 6);
    expect(vram.q8BytesPerElem).toBeCloseTo(34 / 32, 6);
    expect(vram.reductionVsQ8).toBeCloseTo(1 - 18 / 34, 6);
    expect(vram.reductionVsQ8).toBeGreaterThan(0.47);
    expect(vram.reductionVsFp16).toBeCloseTo(1 - 18 / 64, 6);
    expect(vram.compressionVsQ8).toBeCloseTo(34 / 18, 5);
    expect(vram.compressionVsFp16).toBeCloseTo(64 / 18, 5);

    const singleLayout = kvQ4_0CacheLayout(8, 128, 4096);
    expect(singleLayout.totalKvBytes * 32).toBe(vram.q4Bytes);
  });
});

describe("T3160.1.1: Q4_0 KV runtime wiring in extensions.ts, block-cache.ts, and tokenrun.ts", () => {
  it("compiles KV_Q4_0_ATTN and KV_Q4_0_QUANTIZE via prepareGpuExtensions({ kvQ4Attn: true }) and releases buffers", async () => {
    expect(ENGINE.KV_Q4_0_ATTN).toBe(KV_Q4_0_ATTN);
    expect(ENGINE.KV_Q4_0_QUANTIZE).toBe(KV_Q4_0_QUANTIZE);
    expect(KV_Q4_0_ATTN).toBe(WGSL_MODULES.kv_q4_0_attn);
    expect(KV_Q4_0_QUANTIZE).toBe(WGSL_MODULES.kv_q4_0_quantize);

    const { m, getDestroyed } = makeMockGpuModel();
    const ext = await prepareGpuExtensions(m, { kvQ4Attn: true });
    expect(ext?.kvQ4Attn).toBeDefined();
    expect(ext?.kvQ4Attn?.attnPipe).toBeDefined();
    expect(ext?.kvQ4Attn?.quantizePipe).toBeDefined();
    expect(ext?.kvQ4Attn?.paramsBuf).toBeDefined();
    expect(ext?.kvQ4Attn?.quantizeParamsBuf).toBeDefined();

    const released = releaseGpuExtensions(ext);
    expect(released).toBe(2);
    expect(getDestroyed()).toBe(2);
  });

  it("wires kvQ4QuantizePass and kvQ4AttnPass into tokenPass with separate quantize/attn uniforms", async () => {
    const { m, form, writtenUniforms } = makeMockGpuModel();
    const ext = await prepareGpuExtensions(m, { kvQ4Attn: true });
    expect(ext?.kvQ4Attn).toBeDefined();
    m.block.extensions = {
      ...ext,
      bindings: {
        kvQ4Attn: {
          kQuantsBuf: fakeBuf("q4.kq"),
          kScalesBuf: fakeBuf("q4.ks"),
          vQuantsBuf: fakeBuf("q4.vq"),
          vScalesBuf: fakeBuf("q4.vs"),
          kSrcBuf: fakeBuf("q4.ksrc"),
          vSrcBuf: fakeBuf("q4.vsrc"),
        },
      },
    };

    const passes = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 6 });
    const labels = passes.map((p) => (p[0] as unknown as { label: string }).label);
    expect(labels.slice(0, 3)).toEqual(["KV_Q4_0_QUANTIZE", "KV_Q4_0_QUANTIZE", "KV_Q4_0_ATTN"]);
    expect(writtenUniforms.length).toBeGreaterThanOrEqual(3);
    // Quantize uniform buffer is distinct from attention uniform buffer (no single-encoder race)
    expect(writtenUniforms[0]?.buf).not.toBe(writtenUniforms[2]?.buf);
  });

  it("allocates Q4KvCacheState in block-cache.ts and builds quantize pair + attention passes", async () => {
    const { m } = makeMockGpuModel();
    const state = await prepareKvQ4Attn(m);
    const cache = createQ4KvCache(m, 2, 64, 32);
    expect(cache.layout.totalKvBytes).toBe(2 * (32 * 16 * 4 + 32 * 2 * 4));

    const [kPass, vPass] = q4KvWritePairPasses(m, state.quantizePipe, fakeBuf("ksrc"), fakeBuf("vsrc"), cache, 5);
    expect((kPass[0] as unknown as { label: string }).label).toBe("KV_Q4_0_QUANTIZE");
    expect((vPass[0] as unknown as { label: string }).label).toBe("KV_Q4_0_QUANTIZE");

    const aPass = q4KvAttnPass(m, state.attnPipe, fakeBuf("q"), cache, fakeBuf("out"), 4, 5);
    expect((aPass[0] as unknown as { label: string }).label).toBe("KV_Q4_0_ATTN");
    expect(aPass[2]).toBe(1);
    expect(aPass[3]).toBe(4);

    // Direct extension helpers also work cleanly
    const directQ = kvQ4QuantizePass(m, state, {
      srcBuf: fakeBuf("ksrc"),
      quantsBuf: cache.kQuants,
      scalesBuf: cache.kScales,
      pos: 5,
      nKvHeads: 2,
      headSize: 64,
    });
    const directA = kvQ4AttnPass(m, state, {
      qBuf: fakeBuf("q"),
      kQuantsBuf: cache.kQuants,
      kScalesBuf: cache.kScales,
      vQuantsBuf: cache.vQuants,
      vScalesBuf: cache.vScales,
      outBuf: fakeBuf("out"),
      pos: 5,
      nHeads: 4,
      nKvHeads: 2,
      headSize: 64,
    });
    expect(directQ[2]).toBe(1);
    expect(directA[3]).toBe(4);

    expect(() => q4KvWritePairPasses(m, state.quantizePipe, fakeBuf("ksrc"), fakeBuf("vsrc"), cache, 32)).toThrow(
      /capacity/i,
    );
    expect(() => q4KvAttnPass(m, state.attnPipe, fakeBuf("q"), cache, fakeBuf("out"), 4, 32)).toThrow(/capacity/i);

    cache.destroy();
    expect(cache.owned.length).toBe(0);

    expect(Array.from(kvQ4_0QuantizeParams(2, 64, 5))).toEqual([2, 64, 5, 2, 16, 4, 0, 0]);
    expect(Array.from(kvQ4_0AttnParams(4, 2, 64, 5))).toEqual([4, 2, 64, 5, 2, 16, 4, 0]);
  });
});

describe("T3160.1.1: Q4_0 numerical accuracy tolerance vs FP32 and Q8_0", () => {
  it("stays within documented cosine similarity, RMSE, and max error tolerances for pack/unpack and GQA decode attention", () => {
    const nHeads = 8;
    const nKvHeads = 2;
    const headSize = 128;
    const pos = 15;
    const seqLen = pos + 1;

    const q = deterministicGaussianLike(nHeads * headSize, 1001);
    const k = deterministicGaussianLike(seqLen * nKvHeads * headSize, 2002);
    const v = deterministicGaussianLike(seqLen * nKvHeads * headSize, 3003);

    // 1. Quantize + dequantize roundtrip accuracy
    const kQ4 = packKvQ4_0ForWgsl(k);
    const vQ4 = packKvQ4_0ForWgsl(v);
    const kDeq = unpackKvQ4_0FromWgsl(kQ4.quants, kQ4.scales, k.length);
    const rtMetrics = errorMetrics(k, kDeq);
    expect(rtMetrics.cosine).toBeGreaterThan(0.99);
    expect(rtMetrics.rmse).toBeLessThan(0.08);
    expect(rtMetrics.maxAbs).toBeLessThan(0.25);

    // 2. GQA decode attention vs FP32 and Q8_0
    const fp32Out = fp32DecodeAttnReference(q, k, v, nHeads, nKvHeads, headSize, pos);
    const q4Out = kvQ4_0AttnLikeCpu({
      q,
      kQuants: kQ4.quants,
      kScales: kQ4.scales,
      vQuants: vQ4.quants,
      vScales: vQ4.scales,
      nHeads,
      nKvHeads,
      headSize,
      pos,
    });
    const kQ8 = packKvQ8_0ForWgsl(k);
    const vQ8 = packKvQ8_0ForWgsl(v);
    const q8Out = kvQ8_0AttnLikeCpu({
      q,
      kQuants: kQ8.quants,
      kScales: kQ8.scales,
      vQuants: vQ8.quants,
      vScales: vQ8.scales,
      nHeads,
      nKvHeads,
      headSize,
      pos,
    });

    const q4VsFp32 = errorMetrics(fp32Out, q4Out);
    const q4VsQ8 = errorMetrics(q8Out, q4Out);
    const q8VsFp32 = errorMetrics(fp32Out, q8Out);

    expect(q8VsFp32.cosine).toBeGreaterThan(0.999);
    expect(q4VsFp32.cosine).toBeGreaterThan(0.985);
    expect(q4VsFp32.rmse).toBeLessThan(0.06);
    expect(q4VsFp32.maxAbs).toBeLessThan(0.25);
    expect(q4VsQ8.cosine).toBeGreaterThan(0.985);
    expect(q4VsQ8.rmse).toBeLessThan(0.06);
  });
});
