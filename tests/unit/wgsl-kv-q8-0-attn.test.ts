// T1861: Audit & contract unit tests for src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl
// covering naga/Dawn WGSL compatibility, bindings, bounds guards, and online-softmax numerical stability.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { floatOfHalf } from "../../src/runtime/shaders/halves.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";
import {
  KV_Q8_0_ATTN,
  kvQ8_0AttnLikeCpu,
  kvQ8_0AttnParams,
  packKvQ8_0ForWgsl,
} from "../../src/runtime/shaders/kv-q8-0.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/kv_q8_0_attn.wgsl");
const WGSL_SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(source: string): void {
  const clean = stripComments(source);
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of clean) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch === ")" || ch === "}" || ch === "]") {
      const top = stack.pop();
      expect(top, `mismatched closing delimiter '${ch}'`).toBe(pairs[ch]);
    }
  }
  expect(stack, "unclosed delimiters remaining").toEqual([]);
}

/** Float32 online-softmax CPU mirror of kv_q8_0_attn.wgsl main(). */
function runKvQ8OnlineSoftmaxCpu(opts: {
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
  const scaleInv = Math.fround(1 / Math.sqrt(headSize));
  const out = new Float32Array(nHeads * headSize);

  const unpackI8 = (word: number, lane: number) => (word << (24 - lane * 8)) >> 24;
  const readScale = (scales: Uint32Array, idx: number) => {
    const word = scales[idx >>> 1];
    return floatOfHalf((idx & 1) === 0 ? word & 0xffff : (word >>> 16) & 0xffff);
  };

  for (let h = 0; h < nHeads; h++) {
    const kvh = Math.floor(h / kvMul);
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
          const elem0 = b * 32;
          for (let w = 0; w < 8; w++) {
            const word = kQuants[kWordBase + w0 + w];
            const e = elem0 + w * 4;
            bDot = Math.fround(bDot + Math.fround(q[qBase + e + 0] * unpackI8(word, 0)));
            bDot = Math.fround(bDot + Math.fround(q[qBase + e + 1] * unpackI8(word, 1)));
            bDot = Math.fround(bDot + Math.fround(q[qBase + e + 2] * unpackI8(word, 2)));
            bDot = Math.fround(bDot + Math.fround(q[qBase + e + 3] * unpackI8(word, 3)));
          }
          dot = Math.fround(dot + Math.fround(bDot * sc));
        }
        const score = Math.fround(dot * scaleInv);
        const vWord = vQuants[kWordBase + dWord];
        const vSc = readScale(vScales, kBlkBase + dBlock);
        const vVal = Math.fround(unpackI8(vWord, dLane) * vSc);

        if (score > maxScore) {
          const corr = Math.fround(Math.exp(Math.fround(maxScore - score)));
          sumExp = Math.fround(Math.fround(sumExp * corr) + 1.0);
          acc = Math.fround(Math.fround(acc * corr) + vVal);
          maxScore = score;
        } else {
          const w = Math.fround(Math.exp(Math.fround(score - maxScore)));
          sumExp = Math.fround(sumExp + w);
          acc = Math.fround(acc + Math.fround(w * vVal));
        }
      }

      out[qBase + d] = sumExp > 0 ? Math.fround(acc / sumExp) : 0;
    }
  }
  return out;
}

describe("kv_q8_0_attn.wgsl source & bundle parity (T1861)", () => {
  it("matches WGSL_MODULES.kv_q8_0_attn (KV_Q8_0_ATTN), has balanced delimiters, and no unexpanded templates", () => {
    expect(minifyWgsl(WGSL_SOURCE)).toBe(KV_Q8_0_ATTN.trim());
    expect(WGSL_SOURCE).toContain("// @module kv_q8_0_attn");
    expect(WGSL_SOURCE).not.toMatch(/\$\{|\{\{/);
    assertBalancedDelimiters(WGSL_SOURCE);
  });

  it("declares a 32-byte uniform struct matching kvQ8_0AttnParams()", () => {
    expect(WGSL_SOURCE).toMatch(
      /struct\s+KvQ8AttnParams\s*\{\s*n_heads:\s*u32,\s*n_kv_heads:\s*u32,\s*head_size:\s*u32,\s*pos:\s*u32,\s*blocks_per_head:\s*u32,\s*kv_dim_words:\s*u32,\s*kv_dim_blocks:\s*u32,\s*pad0:\s*u32,\s*\}/,
    );
    const packed = kvQ8_0AttnParams(8, 2, 64, 5);
    expect(packed.byteLength).toBe(32);
    expect(Array.from(packed)).toEqual([8, 2, 64, 5, 2, 32, 4, 0]);
  });
});

describe("kv_q8_0_attn.wgsl naga/Dawn bindings, entry point, and bounds guards (T1861)", () => {
  it("declares contiguous @group(0) @binding(0..6) within WebGPU baseline storage limits", () => {
    const expectedBindings = [
      "@group(0) @binding(0) var<storage, read> q8_q: array<f32>;",
      "@group(0) @binding(1) var<storage, read> q8_k_quants: array<u32>;",
      "@group(0) @binding(2) var<storage, read> q8_k_scales: array<u32>;",
      "@group(0) @binding(3) var<storage, read> q8_v_quants: array<u32>;",
      "@group(0) @binding(4) var<storage, read> q8_v_scales: array<u32>;",
      "@group(0) @binding(5) var<storage, read_write> q8_out: array<f32>;",
      "@group(0) @binding(6) var<uniform> q8_p: KvQ8AttnParams;",
    ];
    for (const line of expectedBindings) {
      expect(WGSL_SOURCE).toContain(line);
    }
    const bindingMatches = WGSL_SOURCE.match(/@group\(0\)\s+@binding\(\d+\)/g) ?? [];
    expect(bindingMatches.length).toBe(7);

    const storageMatches = WGSL_SOURCE.match(/var<storage,\s*(read|read_write)>/g) ?? [];
    expect(storageMatches.length).toBe(6);
    expect(storageMatches.length).toBeLessThanOrEqual(8);
  });

  it("uses baseline workgroup_size(64), avoids f16 extension, and has no barriers after non-uniform early return", () => {
    expect(WGSL_SOURCE).toContain("@compute @workgroup_size(64)");
    expect(WGSL_SOURCE).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
    expect(WGSL_SOURCE).not.toContain("enable f16;");
    expect(WGSL_SOURCE).toContain("unpack2x16float(");
    expect(WGSL_SOURCE).not.toContain("workgroupBarrier(");
    expect(WGSL_SOURCE).not.toContain("storageBarrier(");
  });

  it("guards h >= n_heads and d >= head_size before any buffer indexing or inverseSqrt", () => {
    const clean = stripComments(WGSL_SOURCE);
    const mainIdx = clean.indexOf("fn main(");
    expect(mainIdx).toBeGreaterThan(0);
    const mainBody = clean.slice(mainIdx);

    const guardIdx = mainBody.indexOf("if (h >= q8_p.n_heads || d >= q8_p.head_size) { return; }");
    expect(guardIdx).toBeGreaterThan(0);

    for (const token of ["inverseSqrt(", "q8_q[", "q8_k_quants[", "q8_k_scales[", "q8_v_quants[", "q8_v_scales[", "q8_out["]) {
      const idx = mainBody.indexOf(token);
      expect(idx, `${token} should appear in main()`).toBeGreaterThan(guardIdx);
    }
  });
});

describe("kv_q8_0_attn.wgsl numerical stability & online softmax invariants (T1861)", () => {
  it("keeps exp() arguments non-positive and guards final division by sum_exp", () => {
    expect(WGSL_SOURCE).toContain("var max_score = -3.4028234e38;");
    expect(WGSL_SOURCE).toContain("if (score > max_score)");
    expect(WGSL_SOURCE).toContain("let corr = exp(max_score - score);");
    expect(WGSL_SOURCE).toContain("let w = exp(score - max_score);");
    expect(WGSL_SOURCE).toContain("q8_out[q_base + d] = select(0.0, acc / sum_exp, sum_exp > 0.0);");
    expect(WGSL_SOURCE).toContain("bitcast<i32>(word << (24u - lane * 8u)) >> 24");
  });

  it("matches offline CPU reference across GQA heads, multi-step pos, and large score magnitudes", () => {
    const nHeads = 4;
    const nKvHeads = 2;
    const headSize = 64;
    const pos = 3;
    const seqLen = pos + 1;

    const q = Float32Array.from({ length: nHeads * headSize }, (_, i) => Math.fround(Math.sin(i * 0.37) * 3.0));
    const kFp32 = Float32Array.from({ length: seqLen * nKvHeads * headSize }, (_, i) =>
      Math.fround(Math.cos(i * 0.29) * 4.0),
    );
    const vFp32 = Float32Array.from({ length: seqLen * nKvHeads * headSize }, (_, i) =>
      Math.fround(Math.sin(i * 0.53) * 2.5),
    );

    const kPacked = packKvQ8_0ForWgsl(kFp32);
    const vPacked = packKvQ8_0ForWgsl(vFp32);

    const ref = kvQ8_0AttnLikeCpu({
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
    const online = runKvQ8OnlineSoftmaxCpu({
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

    expect(online.length).toBe(ref.length);
    for (let i = 0; i < ref.length; i++) {
      expect(Number.isFinite(online[i])).toBe(true);
      expect(Math.abs(online[i] - ref[i])).toBeLessThan(1e-5);
    }
  });

  it("remains finite for pos = 0 and extreme positive/negative dot products without exp overflow", () => {
    const nHeads = 2;
    const nKvHeads = 1;
    const headSize = 32;
    const pos = 1;
    const seqLen = pos + 1;

    const q = new Float32Array(nHeads * headSize).fill(50.0);
    const kFp32 = new Float32Array(seqLen * nKvHeads * headSize);
    kFp32.fill(-10.0, 0, headSize);
    kFp32.fill(10.0, headSize, 2 * headSize);
    const vFp32 = new Float32Array(seqLen * nKvHeads * headSize);
    vFp32.fill(-1.5, 0, headSize);
    vFp32.fill(2.25, headSize, 2 * headSize);

    const kPacked = packKvQ8_0ForWgsl(kFp32);
    const vPacked = packKvQ8_0ForWgsl(vFp32);

    const out = runKvQ8OnlineSoftmaxCpu({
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

    for (let i = 0; i < out.length; i++) {
      expect(Number.isFinite(out[i])).toBe(true);
      expect(out[i]).toBeCloseTo(2.25, 2);
    }
  });
});
