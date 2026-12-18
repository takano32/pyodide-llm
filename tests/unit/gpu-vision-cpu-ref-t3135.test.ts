import { describe, expect, it, vi } from "vitest";
import { encodeVitLikeCpu } from "../../src/runtime/gpu/vision/cpu-ref.ts";
import type { VitConfig, VitLayerWeights, VitWeights } from "../../src/runtime/gpu/vision/shaders.ts";

function makeDeterministicWeights(config: VitConfig, opts?: { scale?: number; withPosEmbed?: boolean; nPatches?: number }): VitWeights {
  const s = opts?.scale ?? 0.1;
  let seed = 1337;
  const next = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return ((seed / 0x7fffffff) * 2 - 1) * s;
  };
  const fill = (len: number, offset = 0) => {
    const arr = new Float32Array(len);
    for (let i = 0; i < len; i++) arr[i] = next() + offset;
    return arr;
  };

  const { nLayers, embedDim, ffnDim, mergeSize, projectionDim, patchDim, mergerHiddenDim } = config;
  const mergedDim = mergeSize * mergeSize * embedDim;
  const layers: VitLayerWeights[] = [];
  for (let i = 0; i < nLayers; i++) {
    layers.push({
      ln1W: fill(embedDim, 1.0),
      ln1B: fill(embedDim, 0.0),
      qkvW: fill(3 * embedDim * embedDim),
      qkvB: fill(3 * embedDim),
      outW: fill(embedDim * embedDim),
      outB: fill(embedDim),
      ln2W: fill(embedDim, 1.0),
      ln2B: fill(embedDim, 0.0),
      ffnUpW: fill(ffnDim * embedDim),
      ffnUpB: fill(ffnDim),
      ffnDownW: fill(embedDim * ffnDim),
      ffnDownB: fill(embedDim),
    });
  }

  return {
    config,
    patchW: fill(embedDim * patchDim),
    patchB: fill(embedDim),
    posEmbed: opts?.withPosEmbed ? fill((opts.nPatches ?? 4) * embedDim) : null,
    layers,
    postLnW: fill(embedDim, 1.0),
    postLnB: fill(embedDim, 0.0),
    mm0W: fill(mergerHiddenDim * mergedDim),
    mm0B: fill(mergerHiddenDim),
    mm2W: fill(projectionDim * mergerHiddenDim),
    mm2B: fill(projectionDim),
  };
}

describe("T3135.3.3 gpu/vision/cpu-ref encodeVitLikeCpu", () => {
  it("produces deterministic output of shape (numTokens * projectionDim) and reports layer progress", () => {
    const config: VitConfig = {
      nLayers: 2,
      embedDim: 8,
      nHeads: 2,
      headDim: 4,
      ffnDim: 16,
      eps: 1e-5,
      mergeSize: 2,
      projectionDim: 6,
      patchDim: 4,
      mergerHiddenDim: 10,
    };
    const gh = 2;
    const gw = 4; // 8 patches -> 2 merged tokens (mergeSize=2 => mergeFactor=4)
    const n = gh * gw;
    const patches = new Float32Array(n * config.patchDim);
    for (let i = 0; i < patches.length; i++) patches[i] = ((i % 7) - 3) * 0.25;

    const weights = makeDeterministicWeights(config, { withPosEmbed: false });
    const progressCalls: [number, number][] = [];
    const out1 = encodeVitLikeCpu(patches, weights, {
      gh,
      gw,
      onProgress: (done, total) => progressCalls.push([done, total]),
    });
    const out2 = encodeVitLikeCpu(patches, weights, { gh, gw });

    expect(out1.length).toBe((n / 4) * config.projectionDim);
    expect(progressCalls).toEqual([
      [1, 2],
      [2, 2],
    ]);
    for (let i = 0; i < out1.length; i++) {
      expect(Number.isFinite(out1[i])).toBe(true);
      expect(out1[i]).toBe(out2[i]);
    }
  });

  it("matches exact analytical GELU + LayerNorm + linear merger output on a zero-weight identity-bias network", () => {
    // With zero weights in patch/attn/ffn, x after patch+layers is constant patchB + outB + ffnDownB.
    // LayerNorm of a constant vector is 0, so postLn outputs postLnB everywhere.
    // Then mm0 outputs gelu(mm0B), and mm2 outputs mm2W * gelu(mm0B) + mm2B.
    const config: VitConfig = {
      nLayers: 1,
      embedDim: 4,
      nHeads: 1,
      headDim: 4,
      ffnDim: 4,
      eps: 1e-6,
      mergeSize: 2,
      projectionDim: 2,
      patchDim: 3,
      mergerHiddenDim: 2,
    };
    const mergedDim = 4 * config.embedDim;
    const zero = (n: number) => new Float32Array(n);
    const ones = (n: number) => new Float32Array(n).fill(1);
    const weights: VitWeights = {
      config,
      patchW: zero(config.embedDim * config.patchDim),
      patchB: ones(config.embedDim),
      posEmbed: null,
      layers: [
        {
          ln1W: ones(config.embedDim),
          ln1B: zero(config.embedDim),
          qkvW: zero(3 * config.embedDim * config.embedDim),
          qkvB: zero(3 * config.embedDim),
          outW: zero(config.embedDim * config.embedDim),
          outB: zero(config.embedDim),
          ln2W: ones(config.embedDim),
          ln2B: zero(config.embedDim),
          ffnUpW: zero(config.ffnDim * config.embedDim),
          ffnUpB: zero(config.ffnDim),
          ffnDownW: zero(config.embedDim * config.ffnDim),
          ffnDownB: zero(config.embedDim),
        },
      ],
      postLnW: ones(config.embedDim),
      postLnB: zero(config.embedDim),
      mm0W: zero(config.mergerHiddenDim * mergedDim),
      mm0B: new Float32Array([1.0, -1.0]),
      mm2W: new Float32Array([2.0, 0.0, 0.0, 3.0]),
      mm2B: new Float32Array([0.5, -0.25]),
    };

    const patches = new Float32Array(4 * config.patchDim).fill(0.5);
    const out = encodeVitLikeCpu(patches, weights, { gh: 2, gw: 2 });

    const gelu = (v: number) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));
    expect(out.length).toBe(2);
    expect(out[0]).toBeCloseTo(2.0 * gelu(1.0) + 0.5, 5);
    expect(out[1]).toBeCloseTo(3.0 * gelu(-1.0) - 0.25, 5);
  });

  it("applies posEmbed and ropeTheta when provided", () => {
    const config: VitConfig = {
      nLayers: 1,
      embedDim: 16,
      nHeads: 2,
      headDim: 8,
      ffnDim: 16,
      eps: 1e-5,
      mergeSize: 2,
      projectionDim: 4,
      patchDim: 4,
      mergerHiddenDim: 6,
    };
    const patches = new Float32Array(4 * config.patchDim);
    for (let i = 0; i < patches.length; i++) patches[i] = (i + 1) * 0.1;

    const baseWeights = makeDeterministicWeights(config, { scale: 0.35, withPosEmbed: false });
    const withPosWeights: VitWeights = {
      ...baseWeights,
      posEmbed: Float32Array.from({ length: 4 * config.embedDim }, (_, i) => (i % 5) * 0.2),
    };

    const outBase = encodeVitLikeCpu(patches, baseWeights, { gh: 2, gw: 2, ropeTheta: 10000 });
    const outPos = encodeVitLikeCpu(patches, withPosWeights, { gh: 2, gw: 2, ropeTheta: 10000 });
    const outTheta = encodeVitLikeCpu(patches, baseWeights, { gh: 2, gw: 2, ropeTheta: 500 });

    const diffPos = outBase.reduce((acc, v, i) => acc + Math.abs(v - outPos[i]), 0);
    const diffTheta = outBase.reduce((acc, v, i) => acc + Math.abs(v - outTheta[i]), 0);
    expect(diffPos).toBeGreaterThan(1e-4);
    expect(diffTheta).toBeGreaterThan(1e-6);
  });

  it("aborts immediately when opts.signal is already aborted", () => {
    const config: VitConfig = {
      nLayers: 2,
      embedDim: 4,
      nHeads: 1,
      headDim: 4,
      ffnDim: 4,
      eps: 1e-5,
      mergeSize: 2,
      projectionDim: 2,
      patchDim: 2,
      mergerHiddenDim: 2,
    };
    const weights = makeDeterministicWeights(config);
    const controller = new AbortController();
    controller.abort(new Error("cancelled by user"));
    const onProgress = vi.fn(() => {});

    expect(() =>
      encodeVitLikeCpu(new Float32Array(4 * config.patchDim), weights, {
        gh: 2,
        gw: 2,
        signal: controller.signal,
        onProgress,
      }),
    ).toThrow("cancelled by user");
    expect(onProgress).not.toHaveBeenCalled();
  });
});
