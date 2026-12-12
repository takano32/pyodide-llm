import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function cpuStableTopK(scores: readonly number[], topK: number): number[] {
  const k = Math.min(topK, scores.length);
  return scores
    .map((score, idx) => ({ score, idx }))
    .sort((a, b) => (b.score !== a.score ? b.score - a.score : a.idx - b.idx))
    .slice(0, k)
    .map((x) => x.idx);
}

function wgslTopKSim(scores: readonly number[], topK: number): number[] {
  const nExp = Math.min(scores.length, 256);
  const safeTopK = Math.min(topK, nExp);
  const used = new Uint8Array(nExp);
  const out: number[] = [];
  for (let k = 0; k < safeTopK; k += 1) {
    let found = false;
    let bestE = 0;
    let bestS = -3.402823466e38;
    for (let e = 0; e < nExp; e += 1) {
      if (used[e] !== 0) continue;
      const s = scores[e]!;
      if (!found || s > bestS) {
        bestS = s;
        bestE = e;
        found = true;
      }
    }
    out.push(bestE);
    used[bestE] = 1;
  }
  return out;
}

describe("T1063 moe.wgsl & ergo_moe.wgsl Top-K tie-break CPU/GPU determinism", () => {
  it("both shaders guard n_exp==0, clamp safe_topk, and use explicit visited masks with strict > comparison", () => {
    for (const [name, usedVar] of [
      ["moe", "moe_used_smem"],
      ["ergo_moe", "em_used_smem"],
    ] as const) {
      const wgsl = WGSL_MODULES[name];
      expect(wgsl).toContain(usedVar);
      expect(wgsl).toContain("safe_topk = min(");
      expect(wgsl).toContain("n_exp == 0u");
      expect(wgsl).toContain("!found ||");
    }
  });

  it("matches CPU stable argsort lowest-index-first on full ties, partial ties, and extreme negative ties", () => {
    const cases: Array<{ scores: number[]; topK: number }> = [
      { scores: [0.25, 0.25, 0.25, 0.25, 0.25, 0.25], topK: 4 },
      { scores: [0.1, 0.5, 0.5, 0.5, 0.2, 0.5, 0.1, 0.2], topK: 3 },
      { scores: [-3.402823466e38, -3.402823466e38, -3.402823466e38], topK: 3 },
      { scores: [0.0, 0.0, 0.0, 0.0], topK: 8 },
    ];
    for (const { scores, topK } of cases) {
      const cpu = cpuStableTopK(scores, topK);
      const gpu = wgslTopKSim(scores, topK);
      expect(gpu).toEqual(cpu);
      expect(new Set(gpu).size).toBe(gpu.length);
    }
  });
});
