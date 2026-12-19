// tests/unit/gpu-t3139-3-wgsl-audit.test.ts (T3139.3):
// Strict WGSL audit across all src/runtime/shaders/wgsl/*.wgsl modules plus unit & parity gates
// for Q4 KV cache, Dynamic Buffer Offsets / MoE dispatchWorkgroupsIndirect, WebGPU timestamp-query,
// and Cooperative Matrices (subgroup_matrix).

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  alignDynamicOffset,
  buildDynamicUniformSlab,
  encodeMoeIndirectPasses,
} from "../../src/runtime/gpu/moe.ts";
import type { MoeIndirectPassEncoder } from "../../src/runtime/gpu/moe.ts";
import {
  createTimestampQueryCollector,
  supportsTimestampQuery,
} from "../../src/runtime/gpu/timing.ts";
import type {
  TimestampQueryBufferLike,
  TimestampQueryDeviceLike,
  TimestampResolveEncoderLike,
} from "../../src/runtime/gpu/timing.ts";
import {
  KV_Q4_0_ATTN,
  KV_Q4_0_QUANTIZE,
  kvQ4_0AttnLikeCpu,
  kvQ4_0AttnParams,
  kvQ4_0CacheLayout,
  kvQ4_0QuantizeParams,
  packKvQ4_0ForWgsl,
  unpackKvQ4_0FromWgsl,
} from "../../src/runtime/shaders/kv-q4-0.ts";
import {
  MOE_INDIRECT_ARGS,
  MOE_INDIRECT_BUFFER_BYTES,
  MOE_INDIRECT_DOWN_ACCUM_OFFSET,
  MOE_INDIRECT_GATE_UP_OFFSET,
  moeIndirectArgsParams,
} from "../../src/runtime/shaders/moe.ts";
import {
  SUBGROUP_MATRIX_TILE_K,
  SUBGROUP_MATRIX_TILE_M,
  SUBGROUP_MATRIX_TILE_N,
  detectSubgroupMatrixSupport,
  subgroupMatrixMatmulLikeCpu,
  subgroupMatrixMatmulParams,
  subgroupMatrixMatmulShader,
} from "../../src/runtime/shaders/subgroup-matrix.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { findUnusedWgslSymbols } from "../contracts/wgsl-validator-bridge.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_DIR = path.resolve(process.cwd(), "src/runtime/shaders/wgsl");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function listWgslFiles(): string[] {
  return fs
    .readdirSync(WGSL_DIR)
    .filter((file) => file.endsWith(".wgsl"))
    .sort();
}

function deterministicFloatVector(length: number, seed: number): Float32Array {
  const out = new Float32Array(length);
  let state = seed >>> 0;
  for (let i = 0; i < length; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const u = (state / 0x1_0000_0000) * 2 - 1;
    out[i] = Math.fround(u * 1.5);
  }
  return out;
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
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
      const kvBase = t * kvDim + kvh * headSize;
      let dot = 0;
      for (let d = 0; d < headSize; d++) {
        dot += (q[qBase + d] ?? 0) * (k[kvBase + d] ?? 0);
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
    for (let d = 0; d < headSize; d++) {
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const kvBase = t * kvDim + kvh * headSize;
        acc += ((scores[t] ?? 0) / sumExp) * (v[kvBase + d] ?? 0);
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}

describe("T3139.3.3: strict WGSL audit across all src/runtime/shaders/wgsl/*.wgsl modules", () => {
  const wgslFiles = listWgslFiles();

  it("audits all >= 26 .wgsl files with 1-to-1 wgsl-bundle.ts parity and valid @module headers", () => {
    expect(wgslFiles.length).toBeGreaterThanOrEqual(29);
    const keys = wgslFiles.map((f) => f.slice(0, -".wgsl".length));
    expect(Object.keys(WGSL_MODULES)).toEqual(keys);

    for (const file of wgslFiles) {
      const key = file.slice(0, -".wgsl".length);
      const src = fs.readFileSync(path.join(WGSL_DIR, file), "utf8");
      expect(src, `${file} @module header`).toMatch(new RegExp(`^// @module ${key}$`, "m"));
      const bundled = WGSL_MODULES[key as keyof typeof WGSL_MODULES];
      expect(bundled.trim(), `${file} bundle sync`).toBe(minifyWgsl(src));
    }
  });

  it("enforces Naga/WebGPU compatibility, balanced delimiters, workgroup limits, and 16-byte uniform alignment", () => {
    for (const file of wgslFiles) {
      const src = fs.readFileSync(path.join(WGSL_DIR, file), "utf8");
      const code = stripComments(src);

      // Balanced delimiters
      let braces = 0;
      let parens = 0;
      let brackets = 0;
      for (const ch of code) {
        if (ch === "{") braces++;
        else if (ch === "}") braces--;
        else if (ch === "(") parens++;
        else if (ch === ")") parens--;
        else if (ch === "[") brackets++;
        else if (ch === "]") brackets--;
        expect(braces, `${file} negative brace depth`).toBeGreaterThanOrEqual(0);
        expect(parens, `${file} negative paren depth`).toBeGreaterThanOrEqual(0);
        expect(brackets, `${file} negative bracket depth`).toBeGreaterThanOrEqual(0);
      }
      expect(braces, `${file} unbalanced braces`).toBe(0);
      expect(parens, `${file} unbalanced parens`).toBe(0);
      expect(brackets, `${file} unbalanced brackets`).toBe(0);

      // No C/GLSL keywords or trailing struct semicolons
      expect(code, `${file} C/GLSL keywords`).not.toMatch(/\b(float|uint|double|f64|#define|#include)\b/);
      expect(code, `${file} trailing struct semicolon`).not.toMatch(/struct\s+\w+\s*\{[^}]*\}\s*;/);

      // Workgroup size <= 256 per axis and total invocations
      for (const m of code.matchAll(/@workgroup_size\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)/g)) {
        const x = Number(m[1]);
        const y = Number(m[2] ?? 1);
        const z = Number(m[3] ?? 1);
        expect(x, `${file} workgroup x`).toBeGreaterThan(0);
        expect(x * y * z, `${file} workgroup total <= 256`).toBeLessThanOrEqual(256);
      }

      // Every var<uniform> struct has 16-byte aligned scalar field count (multiple of 4 x 4-byte fields)
      for (const um of code.matchAll(/var<uniform>\s+\w+\s*:\s*(\w+)\s*;/g)) {
        const structName = um[1];
        const structMatch = code.match(new RegExp(`struct\\s+${structName}\\s*\\{([^}]*)\\}`));
        expect(structMatch, `${file} uniform struct ${structName} defined`).not.toBeNull();
        const fields = (structMatch?.[1] ?? "")
          .split(",")
          .map((f) => f.trim())
          .filter((f) => f.length > 0);
        expect(fields.length % 4, `${file} uniform struct ${structName} 16-byte aligned`).toBe(0);
      }

      // Standalone compute shaders must have no unused symbols and must contain bounds guards
      if (/@compute\b/.test(code)) {
        const unused = findUnusedWgslSymbols(src);
        expect(unused.unusedFunctions, `${file} unused functions`).toEqual([]);
        expect(unused.unusedBindings, `${file} unused bindings`).toEqual([]);
        expect(code, `${file} compute bounds guard`).toMatch(/if\s*\([^\n{]*(?:>=|!=|==|>)[^\n{]*\)\s*\{\s*return;\s*\}|for\s*\(var\s+\w+\s*=\s*tid;\s*\w+\s*<\s*[\w.]+;/);
      }
    }
  });

  it("verifies specific numerical safety and bounds-guard fixes from the T3139.3.3 audit", () => {
    const read = (name: string) => fs.readFileSync(path.join(WGSL_DIR, name), "utf8");

    // activations.wgsl: silu exp clamp + softcap cap <= 0 guard
    expect(read("activations.wgsl")).toContain("exp(clamp(-v, -88.0, 88.0))");
    expect(read("activations.wgsl")).toContain("cap <= 0.0");

    // rmsnorm.wgsl: size == 0u guard
    expect(read("rmsnorm.wgsl")).toContain("if (size == 0u)");

    // dequant.wgsl: shift width mask
    expect(read("dequant.wgsl")).toContain("(index & 3u) * 8u");

    // moe.wgsl & ergo_moe.wgsl: dim == 0u guard before r_base / dim
    expect(read("moe.wgsl")).toContain("if (moe_rp.dim == 0u) { return; }");
    expect(read("ergo_moe.wgsl")).toContain("if (em_p.dim == 0u) { return; }");

    // kv_q8_0_attn.wgsl: head_size/n_kv_heads zero guard + safe kv_mul
    expect(read("kv_q8_0_attn.wgsl")).toContain("if (q8_p.head_size == 0u || q8_p.n_kv_heads == 0u) { return; }");
    expect(read("kv_q8_0_attn.wgsl")).toContain("max(q8_p.n_heads / q8_p.n_kv_heads, 1u)");

    // mla_attn.wgsl & mla_attn_subgroup.wgsl: qk_head_dim == 0u guard & no eager OOB select()
    expect(read("mla_attn.wgsl")).toContain("if (mla_p.qk_head_dim == 0u) { return; }");
    expect(read("mla_attn_subgroup.wgsl")).toContain("mla_p.qk_head_dim == 0u");
    expect(read("mla_attn_subgroup.wgsl")).not.toContain("select(0.0, mla_kv_cache[slot_base + c]");

    // vit_attn.wgsl: initial rescale guard
    expect(read("vit_attn.wgsl")).toContain("select(0.0, exp(m_max - next_max), m_max > -1.0e37)");

    // subgroup.wgsl and subgroup_fallback.wgsl export parity
    const sg = read("subgroup.wgsl");
    const sgFb = read("subgroup_fallback.wgsl");
    for (const fnName of ["shuffle_down", "shuffle_down4", "shuffle", "lanes_max", "lanes_add", "lanes_add4"]) {
      expect(sg).toContain(`fn ${fnName}(`);
      expect(sgFb).toContain(`fn ${fnName}(`);
    }
  });
});

describe("T3139.3.1: Q4 KV cache quantization, attention accuracy gate, and buffer layout", () => {
  it("computes Q4 KV cache buffer layout with >3.5x memory savings vs FP16", () => {
    const layout = kvQ4_0CacheLayout(8, 128, 2048);
    expect(layout.blocksPerHead).toBe(4);
    expect(layout.kvDimWords).toBe(128);
    expect(layout.kvDimBlocks).toBe(32);
    expect(layout.quantsBytes).toBe(2048 * 128 * 4);
    expect(layout.scalesBytes).toBe(2048 * 16 * 4);
    expect(layout.compressionRatio).toBeGreaterThan(3.5);
    expect(layout.compressionRatio).toBeLessThan(4.0);

    const qParams = kvQ4_0QuantizeParams(8, 128, 17);
    expect(qParams.byteLength).toBe(32);
    expect(Array.from(qParams)).toEqual([8, 128, 17, 4, 128, 32, 0, 0]);

    const aParams = kvQ4_0AttnParams(32, 8, 128, 17);
    expect(aParams.byteLength).toBe(32);
    expect(Array.from(aParams)).toEqual([32, 8, 128, 17, 4, 128, 32, 0]);
  });

  it("passes Q4_0 round-trip quantization accuracy gate and rejects non-finite inputs", () => {
    const src = deterministicFloatVector(512, 42);
    const { quants, scales } = packKvQ4_0ForWgsl(src);
    expect(quants.length).toBe(512 / 8);
    expect(scales.length).toBe(Math.ceil((512 / 32) / 2));

    const deq = unpackKvQ4_0FromWgsl(quants, scales, src.length);
    const cos = cosineSimilarity(src, deq);
    expect(cos).toBeGreaterThan(0.99);

    // Zero block stays exact 0
    const zeros = new Float32Array(64);
    const packedZeros = packKvQ4_0ForWgsl(zeros);
    const deqZeros = unpackKvQ4_0FromWgsl(packedZeros.quants, packedZeros.scales, 64);
    expect(Array.from(deqZeros).every((v) => v === 0)).toBe(true);

    // Non-finite values rejected
    const bad = new Float32Array(32);
    bad[5] = Number.NaN;
    expect(() => packKvQ4_0ForWgsl(bad)).toThrow(/non-finite/i);
  });

  it("matches FP32 reference decode attention within Q4 accuracy gate for multi-head GQA", () => {
    const nHeads = 8;
    const nKvHeads = 2;
    const headSize = 64;
    const pos = 7;
    const seqLen = pos + 1;

    const q = deterministicFloatVector(nHeads * headSize, 101);
    const k = deterministicFloatVector(seqLen * nKvHeads * headSize, 202);
    const v = deterministicFloatVector(seqLen * nKvHeads * headSize, 303);

    const kPacked = packKvQ4_0ForWgsl(k);
    const vPacked = packKvQ4_0ForWgsl(v);

    const q4Out = kvQ4_0AttnLikeCpu({
      q,
      kQuants: kPacked.quants,
      kScales: kPacked.scales,
      vQuants: vPacked.quants,
      vScales: vPacked.scales,
      nHeads,
      nKvHeads,
      headSize,
      pos,
    });
    const fp32Out = fp32DecodeAttnReference(q, k, v, nHeads, nKvHeads, headSize, pos);

    expect(q4Out.length).toBe(fp32Out.length);
    expect(cosineSimilarity(fp32Out, q4Out)).toBeGreaterThan(0.985);
    expect(KV_Q4_0_ATTN).toContain("fn unpack_q4(");
    expect(KV_Q4_0_QUANTIZE).toContain("fn quantize_block_q4(");
  });
});

describe("T3139.3.1: Dynamic Buffer Offsets and MoE dispatchWorkgroupsIndirect", () => {
  it("aligns dynamic uniform buffer offsets and packs multi-layer uniform slabs", () => {
    expect(alignDynamicOffset(0)).toBe(0);
    expect(alignDynamicOffset(32)).toBe(256);
    expect(alignDynamicOffset(256)).toBe(256);
    expect(alignDynamicOffset(257)).toBe(512);
    expect(alignDynamicOffset(48, 64)).toBe(64);
    expect(() => alignDynamicOffset(32, 48)).toThrow(/power of two/i);

    const layer0 = new Uint8Array([1, 2, 3, 4]);
    const layer1 = new Uint8Array([5, 6, 7, 8]);
    const layer2 = new Uint8Array([9, 10, 11, 12]);
    const slab = buildDynamicUniformSlab([layer0, layer1, layer2], 256);
    expect(slab.stride).toBe(256);
    expect(slab.offsets).toEqual([0, 256, 512]);
    expect(slab.data.byteLength).toBe(768);
    expect(Array.from(slab.data.slice(0, 4))).toEqual([1, 2, 3, 4]);
    expect(Array.from(slab.data.slice(256, 260))).toEqual([5, 6, 7, 8]);
    expect(Array.from(slab.data.slice(512, 516))).toEqual([9, 10, 11, 12]);
  });

  it("encodes router -> indirect args -> dispatchWorkgroupsIndirect gate/up & down/accum passes", () => {
    const params = moeIndirectArgsParams(4, 2, 8, 256, 128);
    expect(params.byteLength).toBe(32);
    expect(Array.from(params)).toEqual([4, 2, 8, 256, 128, 0, 0, 0]);
    expect(MOE_INDIRECT_BUFFER_BYTES).toBe(32);
    expect(MOE_INDIRECT_GATE_UP_OFFSET).toBe(0);
    expect(MOE_INDIRECT_DOWN_ACCUM_OFFSET).toBe(16);
    expect(MOE_INDIRECT_ARGS).toContain("mia_args[0] = gate_up_x;");
    expect(MOE_INDIRECT_ARGS).toContain("mia_args[4] = down_x;");

    const calls: string[] = [];
    const mockEncoder: MoeIndirectPassEncoder = {
      setPipeline(_pipeline) {
        calls.push("setPipeline");
      },
      setBindGroup(index, _group, dynamicOffsets) {
        const offs = dynamicOffsets ? Array.from(dynamicOffsets).join(",") : "none";
        calls.push(`setBindGroup:${index}:${offs}`);
      },
      dispatchWorkgroups(x, y, z) {
        calls.push(`dispatch:${x},${y ?? 1},${z ?? 1}`);
      },
      dispatchWorkgroupsIndirect(_buf, offset) {
        calls.push(`dispatchIndirect:${offset}`);
      },
    };

    const fakePipe = {} as GPUComputePipeline;
    const fakeGroup = {} as GPUBindGroup;
    const fakeIndirect = {} as GPUBuffer;

    encodeMoeIndirectPasses(mockEncoder, {
      routerPass: [fakePipe, fakeGroup, 4, 1],
      indirectArgsPass: [fakePipe, fakeGroup, 1, 1],
      gateUpPipeline: fakePipe,
      gateUpBindGroup: fakeGroup,
      downAccumPipeline: fakePipe,
      downAccumBindGroup: fakeGroup,
      indirectBuffer: fakeIndirect,
      routerDynamicOffsets: [0],
      gateUpDynamicOffsets: [256],
      downAccumDynamicOffsets: [512],
    });

    expect(calls).toEqual([
      "setPipeline",
      "setBindGroup:0:0",
      "dispatch:4,1,1",
      "setPipeline",
      "setBindGroup:0:none",
      "dispatch:1,1,1",
      "setPipeline",
      "setBindGroup:0:256",
      "dispatchIndirect:0",
      "setPipeline",
      "setBindGroup:0:512",
      "dispatchIndirect:16",
    ]);
  });
});

describe("T3139.3.2: WebGPU timestamp-query collector and Cooperative Matrices (subgroup_matrix)", () => {
  it("collects native nanosecond pass timings when timestamp-query is supported", async () => {
    const rawTimestamps = new ArrayBuffer(32);
    const dv = new DataView(rawTimestamps);
    // Pass 0 ("attn"): 1_000_000 ns -> 2_250_000 ns = 1.25 ms
    dv.setBigUint64(0, 1_000_000n, true);
    dv.setBigUint64(8, 2_250_000n, true);
    // Pass 1 ("ffn"): 3_000_000 ns -> 3_500_000 ns = 0.50 ms
    dv.setBigUint64(16, 3_000_000n, true);
    dv.setBigUint64(24, 3_500_000n, true);

    let destroyedCount = 0;
    let resolvedCount = 0;
    let copiedBytes = 0;
    let unmappedCount = 0;

    const makeMockBuffer = (): TimestampQueryBufferLike => ({
      async mapAsync(_mode: number) {},
      getMappedRange(offset = 0, size = rawTimestamps.byteLength) {
        return rawTimestamps.slice(offset, offset + size);
      },
      unmap() {
        unmappedCount += 1;
      },
      destroy() {
        destroyedCount += 1;
      },
    });

    const mockDevice: TimestampQueryDeviceLike = {
      features: { has: (name: string) => name === "timestamp-query" },
      createQuerySet() {
        return {
          destroy() {
            destroyedCount += 1;
          },
        };
      },
      createBuffer() {
        return makeMockBuffer();
      },
    };

    expect(supportsTimestampQuery(mockDevice)).toBe(true);
    const collector = createTimestampQueryCollector(mockDevice, 8);
    expect(collector.supported).toBe(true);
    expect(collector.mode).toBe("timestamp-query");

    const w0 = collector.timestampWritesFor("attn");
    const w1 = collector.timestampWritesFor("ffn");
    expect(w0?.beginningOfPassWriteIndex).toBe(0);
    expect(w0?.endOfPassWriteIndex).toBe(1);
    expect(w1?.beginningOfPassWriteIndex).toBe(2);
    expect(w1?.endOfPassWriteIndex).toBe(3);

    const mockEncoder: TimestampResolveEncoderLike = {
      resolveQuerySet(_qs, _first, count) {
        resolvedCount = count;
      },
      copyBufferToBuffer(_src, _srcOff, _dst, _dstOff, size) {
        copiedBytes = size;
      },
    };
    collector.resolve(mockEncoder);
    expect(resolvedCount).toBe(4);
    expect(copiedBytes).toBe(32);

    const report = await collector.readResults();
    expect(report.supported).toBe(true);
    expect(report.mode).toBe("timestamp-query");
    expect(report.passes).toHaveLength(2);
    expect(report.passes[0]?.label).toBe("attn");
    expect(report.passes[0]?.durationMs).toBeCloseTo(1.25, 6);
    expect(report.passes[1]?.label).toBe("ffn");
    expect(report.passes[1]?.durationMs).toBeCloseTo(0.5, 6);
    expect(report.totalMs).toBeCloseTo(1.75, 6);
    expect(unmappedCount).toBe(1);

    // JSON-serializable telemetry output
    expect(() => JSON.stringify(report)).not.toThrow();

    collector.destroy();
    expect(destroyedCount).toBe(3);
  });

  it("falls back gracefully without throwing when timestamp-query is absent", async () => {
    const noTimestampDevice: TimestampQueryDeviceLike = {
      features: { has: () => false },
    };
    expect(supportsTimestampQuery(noTimestampDevice)).toBe(false);

    const collector = createTimestampQueryCollector(noTimestampDevice, 8);
    expect(collector.supported).toBe(false);
    expect(collector.mode).toBe("fallback");
    expect(collector.timestampWritesFor("attn")).toBeUndefined();

    collector.recordFallbackPass("attn", 2.4);
    collector.recordFallbackPass("ffn", 1.6);

    const report = await collector.readResults();
    expect(report.supported).toBe(false);
    expect(report.mode).toBe("fallback");
    expect(report.passes).toHaveLength(2);
    expect(report.totalMs).toBeCloseTo(4.0, 6);
    collector.destroy();
  });

  it("detects Cooperative Matrices (subgroup_matrix) support and provides safe fallback WGSL", () => {
    const supportedCaps = detectSubgroupMatrixSupport(
      { features: new Set(["subgroups", "shader-f16", "chromium-experimental-subgroup-matrix"]) },
      new Set(["chromium_experimental_subgroup_matrix"]),
    );
    expect(supportedCaps.supported).toBe(true);
    expect(supportedCaps.elementType).toBe("f16");
    expect(supportedCaps.tileM).toBe(SUBGROUP_MATRIX_TILE_M);
    expect(supportedCaps.tileN).toBe(SUBGROUP_MATRIX_TILE_N);
    expect(supportedCaps.tileK).toBe(SUBGROUP_MATRIX_TILE_K);
    expect(supportedCaps.fallbackReason).toBeNull();

    const unsupportedCaps = detectSubgroupMatrixSupport({ features: new Set(["shader-f16"]) }, new Set());
    expect(unsupportedCaps.supported).toBe(false);
    expect(unsupportedCaps.fallbackReason).toMatch(/subgroups/i);

    const coopWgsl = subgroupMatrixMatmulShader({ useCooperativeMatrix: true, useF16: true });
    expect(coopWgsl).toContain("enable chromium_experimental_subgroup_matrix;");
    expect(coopWgsl).toContain("subgroupMatrixMultiplyAccumulate");

    const fallbackWgsl = subgroupMatrixMatmulShader({ useCooperativeMatrix: false });
    expect(fallbackWgsl).not.toContain("chromium_experimental_subgroup_matrix");
    expect(fallbackWgsl).toContain("@compute @workgroup_size(8, 8, 1)");
    expect(fallbackWgsl).toContain("arrayLength(&sm_c)");

    const params = subgroupMatrixMatmulParams(8, 8, 16);
    expect(Array.from(params)).toEqual([8, 8, 16, 0]);

    const a = new Float32Array([1, 2, 3, 4]);
    const b = new Float32Array([5, 6, 7, 8]);
    const c = subgroupMatrixMatmulLikeCpu(a, b, 2, 2, 2);
    expect(Array.from(c)).toEqual([19, 22, 43, 50]);
  });
});
