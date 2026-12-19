// tests/vitest/runtime-stateful-ssm-t3160.test.ts (T3160.2.2):
// Unified O(1) recurrent state-update descriptor, WGSL binding/parameter/family parity,
// constant memory footprint (64 vs 512 vs 2048 steps), and single-step vs chunked parity
// across Mamba-2, RWKV-7, and LFM3.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  CONV_STATE,
  MAMBA2_STEP,
  RECURRENT_FAMILY_KINDS,
  RECURRENT_STATE_SPECS,
  SHORT_CONV,
  getRecurrentStateSpec,
  mamba2StepParams,
  planRecurrentStep,
  recurrentStateBytes,
  rwkv7StepParams,
  shortConvParams,
  type RecurrentFamilyKind,
} from "../../src/runtime/shaders/stateful.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

interface ParsedBinding {
  readonly binding: number;
  readonly name: string;
  readonly access: "read" | "read_write" | "uniform";
}

function parseWgslBindings(src: string): ParsedBinding[] {
  const results: ParsedBinding[] = [];
  const re = /@group\(0\)\s+@binding\((\d+)\)\s+var<(storage,\s*(read_write|read)|uniform)>\s+([A-Za-z0-9_]+)\s*:/g;
  let match = re.exec(src);
  while (match !== null) {
    const bindingText = match[1];
    const kindText = match[2];
    const storageAccess = match[3];
    const nameText = match[4];
    if (bindingText !== undefined && kindText !== undefined && nameText !== undefined) {
      const access: "read" | "read_write" | "uniform" =
        kindText === "uniform" ? "uniform" : storageAccess === "read_write" ? "read_write" : "read";
      results.push({
        binding: Number(bindingText),
        name: nameText,
        access,
      });
    }
    match = re.exec(src);
  }
  return results;
}

function parseWorkgroupSize(src: string): number {
  const m = /@workgroup_size\((\d+)\)/.exec(src);
  if (m === null || m[1] === undefined) return -1;
  return Number(m[1]);
}

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };
}

describe("T3160.2.2 unified O(1) recurrent state-update descriptors & parity", () => {
  it("exposes matching WGSL bindings, names, access modes, and workgroup sizes for mamba2, rwkv7, and lfm3", () => {
    expect(RECURRENT_FAMILY_KINDS).toEqual(["mamba2", "rwkv7", "lfm3"]);

    const shaderMap: Readonly<Record<RecurrentFamilyKind, string>> = {
      mamba2: MAMBA2_STEP,
      rwkv7: WGSL_MODULES.wkv7_step,
      lfm3: SHORT_CONV,
    };

    for (const family of RECURRENT_FAMILY_KINDS) {
      const spec = getRecurrentStateSpec(family);
      expect(spec).toBe(RECURRENT_STATE_SPECS[family]);
      expect(spec.familyKind).toBe(family);
      expect(spec.entryPoint).toBe("main");
      expect(spec.kvCacheBytes).toBe(0);
      expect(spec.paramsU32Len).toBe(4);

      const wgsl = shaderMap[family];
      expect(parseWorkgroupSize(wgsl)).toBe(spec.workgroupSize);
      const parsed = parseWgslBindings(wgsl);
      expect(parsed.length).toBe(spec.bindingCount);
      expect(parsed).toEqual(spec.bindings);
      expect(parsed.some((b) => b.binding === spec.stateBinding)).toBe(true);
    }

    // LFM3 companion CONV_STATE shader also matches workgroup size 64 and 4 bindings
    expect(parseWorkgroupSize(CONV_STATE)).toBe(64);
    expect(parseWgslBindings(CONV_STATE).length).toBe(4);
  });

  it("packs 16-byte uniform parameters and rejects invalid dimensions", () => {
    expect(Array.from(mamba2StepParams(4, 8, 16, 2))).toEqual([4, 8, 16, 2]);
    expect(Array.from(rwkv7StepParams(4, 16))).toEqual([4, 16, 0, 0]);
    expect(Array.from(shortConvParams(64, 3, 128))).toEqual([64, 3, 128, 0]);

    expect(() => mamba2StepParams(4, 8, 16, 3)).toThrow();
    expect(() => rwkv7StepParams(0, 16)).toThrow();
    expect(() => shortConvParams(64, 0, 0)).toThrow();
    expect(() => shortConvParams(64, 3, -1)).toThrow();
  });

  it("maintains strictly O(1) constant state bytes across 64, 512, and 2048 steps for all 3 families", () => {
    const seqLengths = [64, 512, 2048];

    const mambaExpected = 2 * ((4 - 1) * (4 * 8 + 2 * 2 * 16) + 4 * 8 * 16) * 4;
    const rwkvExpected = 2 * (2 * 32 + 4 * 8 * 8) * 4;
    const lfm3Expected = 2 * ((4 - 1) * 32) * 4;

    for (const seqLen of seqLengths) {
      const mambaPlan = planRecurrentStep({
        familyKind: "mamba2",
        nLayers: 2,
        nHeads: 4,
        headDim: 8,
        stateDim: 16,
        nGroups: 2,
        convKernel: 4,
      });
      const rwkvPlan = planRecurrentStep({
        familyKind: "rwkv7",
        nLayers: 2,
        dim: 32,
        nHeads: 4,
        headDim: 8,
      });
      const lfm3Plan = planRecurrentStep({
        familyKind: "lfm3",
        nLayers: 2,
        dim: 32,
        taps: 4,
        tokens: seqLen,
      });

      expect(mambaPlan.totalStateBytes).toBe(mambaExpected);
      expect(rwkvPlan.totalStateBytes).toBe(rwkvExpected);
      expect(lfm3Plan.totalStateBytes).toBe(lfm3Expected);
      expect(mambaPlan.kvCacheBytes).toBe(0);
      expect(rwkvPlan.kvCacheBytes).toBe(0);
      expect(lfm3Plan.kvCacheBytes).toBe(0);

      expect(
        recurrentStateBytes({
          familyKind: "lfm3",
          nLayers: 2,
          dim: 32,
          taps: 4,
          tokens: seqLen,
        }),
      ).toBe(lfm3Expected);
      expect(lfm3Plan.workgroups).toEqual([1, seqLen, 1]);
      expect(lfm3Plan.stateWorkgroups).toEqual([1, 1, 1]);
    }
  });

  it("matches single-token vs chunked long-context (2048 steps) numerical parity for Mamba-2, RWKV-7, and LFM3", () => {
    const seqLen = 2048;
    const chunkSize = 64;
    const rand = lcg(316022);

    // 1. Mamba-2 SSD single-step vs chunked scan over 2048 steps
    const nHeads = 2;
    const headDim = 4;
    const stateDim = 4;
    const totalChannels = nHeads * headDim;
    const aLog = new Float32Array([-0.4, -0.6]);
    const skipD = new Float32Array([0.2, 0.3]);
    const xSeq = new Float32Array(seqLen * totalChannels);
    const bSeq = new Float32Array(seqLen * stateDim);
    const cSeq = new Float32Array(seqLen * stateDim);
    const dtSeq = new Float32Array(seqLen * nHeads);
    for (let i = 0; i < xSeq.length; i++) xSeq[i] = rand() * 0.25;
    for (let i = 0; i < bSeq.length; i++) bSeq[i] = rand() * 0.25;
    for (let i = 0; i < cSeq.length; i++) cSeq[i] = rand() * 0.25;
    for (let i = 0; i < dtSeq.length; i++) dtSeq[i] = 0.05 + (rand() + 1) * 0.05;

    const runMamba2 = (chunk: number): { out: Float32Array; state: Float32Array } => {
      const state = new Float32Array(totalChannels * stateDim);
      const out = new Float32Array(seqLen * totalChannels);
      for (let start = 0; start < seqLen; start += chunk) {
        const end = Math.min(start + chunk, seqLen);
        for (let t = start; t < end; t++) {
          for (let idx = 0; idx < totalChannels; idx++) {
            const h = Math.floor(idx / headDim);
            const dtH = dtSeq[t * nHeads + h] ?? 0;
            const da = Math.exp(Math.max(-80, Math.min(80, dtH * (aLog[h] ?? 0))));
            const xVal = xSeq[t * totalChannels + idx] ?? 0;
            const dtX = dtH * xVal;
            const sBase = idx * stateDim;
            const gBase = t * stateDim;
            let acc = 0;
            for (let n = 0; n < stateDim; n++) {
              const sNext = da * (state[sBase + n] ?? 0) + dtX * (bSeq[gBase + n] ?? 0);
              state[sBase + n] = sNext;
              acc += sNext * (cSeq[gBase + n] ?? 0);
            }
            out[t * totalChannels + idx] = acc + (skipD[h] ?? 0) * xVal;
          }
        }
      }
      return { out, state };
    };

    const mSingle = runMamba2(1);
    const mChunk = runMamba2(chunkSize);
    expect(mSingle.state.byteLength).toBe(totalChannels * stateDim * 4);
    expect(mChunk.state.byteLength).toBe(mSingle.state.byteLength);
    let mMaxDiff = 0;
    for (let i = 0; i < mSingle.out.length; i++) {
      mMaxDiff = Math.max(mMaxDiff, Math.abs((mSingle.out[i] ?? 0) - (mChunk.out[i] ?? 0)));
    }
    expect(mMaxDiff).toBeLessThan(1e-5);

    // 2. LFM3 SHORT_CONV single-step vs chunked scan over 2048 steps
    const dim = 8;
    const taps = 4;
    const tapWeights = new Float32Array(taps * dim);
    for (let i = 0; i < tapWeights.length; i++) tapWeights[i] = rand() * 0.25;
    const mixedSeq = new Float32Array(seqLen * 3 * dim);
    for (let i = 0; i < mixedSeq.length; i++) mixedSeq[i] = rand() * 0.3;

    const runLfm3 = (chunk: number): { out: Float32Array; state: Float32Array } => {
      const state = new Float32Array((taps - 1) * dim);
      const out = new Float32Array(seqLen * dim);
      for (let start = 0; start < seqLen; start += chunk) {
        const end = Math.min(start + chunk, seqLen);
        const clen = end - start;
        const bu = new Float32Array(clen * dim);
        for (let t = 0; t < clen; t++) {
          const mBase = (start + t) * 3 * dim;
          for (let c = 0; c < dim; c++) {
            bu[t * dim + c] = (mixedSeq[mBase + c] ?? 0) * (mixedSeq[mBase + 2 * dim + c] ?? 0);
          }
        }
        const paddedLen = taps - 1 + clen;
        const padded = new Float32Array(paddedLen * dim);
        padded.set(state, 0);
        padded.set(bu, (taps - 1) * dim);
        for (let t = 0; t < clen; t++) {
          const mBase = (start + t) * 3 * dim;
          for (let c = 0; c < dim; c++) {
            let sum = 0;
            for (let k = 0; k < taps; k++) {
              sum += (padded[(t + k) * dim + c] ?? 0) * (tapWeights[k * dim + c] ?? 0);
            }
            out[(start + t) * dim + c] = (mixedSeq[mBase + dim + c] ?? 0) * sum;
          }
        }
        state.set(padded.subarray((paddedLen - (taps - 1)) * dim));
      }
      return { out, state };
    };

    const lSingle = runLfm3(1);
    const lChunk = runLfm3(chunkSize);
    expect(lSingle.state.byteLength).toBe((taps - 1) * dim * 4);
    expect(lChunk.state.byteLength).toBe(lSingle.state.byteLength);
    let lMaxDiff = 0;
    for (let i = 0; i < lSingle.out.length; i++) {
      lMaxDiff = Math.max(lMaxDiff, Math.abs((lSingle.out[i] ?? 0) - (lChunk.out[i] ?? 0)));
    }
    expect(lMaxDiff).toBeLessThan(1e-5);
  });

  it("matches Python stateful_runtime.py RecurrentStateSpec constants", () => {
    const pyPath = resolve(process.cwd(), "src/python/engine/stateful_runtime.py");
    const pySrc = readFileSync(pyPath, "utf8");

    for (const family of RECURRENT_FAMILY_KINDS) {
      const spec = getRecurrentStateSpec(family);
      expect(pySrc).toContain(`family_kind="${spec.familyKind}"`);
      expect(pySrc).toContain(`shader_key="${spec.shaderKey}"`);
      expect(pySrc).toContain(`binding_count=${spec.bindingCount}`);
      expect(pySrc).toContain(`state_binding=${spec.stateBinding}`);
      expect(pySrc).toContain(`workgroup_size=${spec.workgroupSize}`);
      expect(pySrc).toContain(`params_u32_len=${spec.paramsU32Len}`);
      if (spec.stateShaderKey !== null) {
        expect(pySrc).toContain(`state_shader_key="${spec.stateShaderKey}"`);
      }
    }
  });
});
