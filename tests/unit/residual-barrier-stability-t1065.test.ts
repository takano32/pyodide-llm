import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function runErgoResidualF32(
  residual: Float32Array,
  sublayer: Float32Array,
  normOut: Float32Array,
  gate: Float32Array,
  useSigmoid: boolean,
  eps: number,
): Float32Array {
  const dim = sublayer.length;
  const out = new Float32Array(residual);
  const partials = new Float32Array(64);
  for (let tid = 0; tid < 64; tid += 1) {
    let localSs = 0;
    for (let i = tid; i < dim; i += 64) {
      const v = sublayer[i]!;
      localSs = Math.fround(localSs + Math.fround(v * v));
    }
    partials[tid] = localSs;
  }
  let total = 0;
  for (let t = 0; t < 64; t += 1) total = Math.fround(total + partials[t]!);
  const safeDim = Math.max(dim, 1);
  const safeEps = Math.max(eps, 1e-12);
  const inv = Math.fround(1 / Math.sqrt(Math.fround(Math.fround(total / safeDim) + safeEps)));

  for (let i = 0; i < dim; i += 1) {
    const yNorm = Math.fround(Math.fround(sublayer[i]! * inv) * normOut[i]!);
    const gRaw = gate[i]!;
    const clamped = Math.max(-60, Math.min(60, gRaw));
    const g = useSigmoid ? Math.fround(1 / Math.fround(1 + Math.fround(Math.exp(-clamped)))) : gRaw;
    out[i] = Math.fround(out[i]! + Math.fround(g * yNorm));
  }
  return out;
}

describe("T1065 gated_residual.wgsl & ergo_residual.wgsl barrier sync & numerical stability", () => {
  it("verifies uniform workgroupBarrier control flow in ergo_residual and non-aliasing buffers in gated_residual", () => {
    const ergo = WGSL_MODULES.ergo_residual;
    const fnStart = ergo.indexOf("fn main(");
    const body = ergo.slice(fnStart);
    const barriers = [...body.matchAll(/workgroupBarrier\(\)/g)];
    expect(barriers).toHaveLength(2);
    const lastBarrierIdx = barriers[1]!.index ?? 0;
    const beforeLastBarrier = body.slice(0, lastBarrierIdx);
    // No divergent early return before workgroupBarrier()
    expect(beforeLastBarrier).not.toContain("return;");
    expect(ergo).toContain("max(er_p.dim, 1u)");
    expect(ergo).toContain("max(er_p.eps, 1e-12)");

    const gated = WGSL_MODULES.gated_residual;
    expect(gated).toContain("var<storage, read> gr_streams_in");
    expect(gated).toContain("var<storage, read_write> gr_streams_out");
  });

  it("stays finite and matches FP64 reference across zero, subnormal, large, and extreme sigmoid inputs", () => {
    const cases: Array<{ name: string; dim: number; sublayerVal: number; gateVal: number; eps: number }> = [
      { name: "zero-sublayer-zero-eps", dim: 73, sublayerVal: 0, gateVal: 0, eps: 0 },
      { name: "tiny-subnormal", dim: 65, sublayerVal: 1e-20, gateVal: -1000, eps: 1e-6 },
      { name: "large-magnitude-extreme-gate", dim: 130, sublayerVal: 1e3, gateVal: 1000, eps: 1e-5 },
    ];
    for (const c of cases) {
      const residual = Float32Array.from({ length: c.dim }, (_, i) => Math.fround((i % 7) * 0.25 - 0.75));
      const sublayer = Float32Array.from({ length: c.dim }, (_, i) => Math.fround(c.sublayerVal * (i % 2 === 0 ? 1 : -1)));
      const normOut = Float32Array.from({ length: c.dim }, () => 1.0);
      const gate = Float32Array.from({ length: c.dim }, () => c.gateVal);

      const gpu = runErgoResidualF32(residual, sublayer, normOut, gate, true, c.eps);
      const meanSq = sublayer.reduce((acc, v) => acc + v * v, 0) / Math.max(c.dim, 1);
      const inv64 = 1 / Math.sqrt(meanSq + Math.max(c.eps, 1e-12));
      const clampedGate = Math.max(-60, Math.min(60, c.gateVal));
      const sig64 = 1 / (1 + Math.exp(-clampedGate));

      for (let i = 0; i < c.dim; i += 1) {
        expect(Number.isFinite(gpu[i])).toBe(true);
        const ref = residual[i]! + sig64 * (sublayer[i]! * inv64 * normOut[i]!);
        expect(Math.abs(gpu[i]! - ref)).toBeLessThan(1e-4);
      }
    }
  });
});
