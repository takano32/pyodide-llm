// tests/unit/gpt-oss-moe.test.ts (T3007.2):
// Verifies clipped gpt-oss SwiGLU, additive router bias, per-expert biases (resident + ExpertLruCache),
// WebGPU shader/uniform/pass wiring, and numerical Python-vs-TS parity.
import { execFileSync } from "node:child_process";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Moe } from "../../src/runtime/contracts/form.ts";
import type { Plan } from "../../src/runtime/contracts/plan.ts";
import { ExpertLruCache } from "../../src/runtime/forward/expert-cache.ts";
import { GPT_OSS_SWIGLU_ALPHA, gptOssSwigluInPlace, moeFfn } from "../../src/runtime/forward/ffn.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import type { Kernels } from "../../src/runtime/forward/wasm.ts";
import { KIND } from "../../src/runtime/jobs.ts";
import {
  MOE_EXPERT_DOWN_ACCUM,
  MOE_ROUTER_TOPK,
  moeDownParams,
  moeExpertGateUpShader,
  moeExpertParams,
  moeRouteLikeCpu,
  moeRouterParams,
} from "../../src/runtime/shaders/moe.ts";

function makeRoom(bytes: number): { room: Room; F: Float32Array; U: Uint8Array } {
  const buf = new ArrayBuffer(bytes);
  const F = new Float32Array(buf);
  const U = new Uint8Array(buf);
  let cursor = 64;
  const room: Room = {
    F,
    U,
    alloc(n: number) {
      const at = cursor;
      cursor += Math.ceil(n / 64) * 64;
      return at;
    },
    floats(n: number) {
      return room.alloc(n * 4);
    },
    size() {
      return cursor;
    },
  };
  return { room, F, U };
}

function makeFakeKernels(F: Float32Array): Kernels {
  const noop = () => {};
  return {
    add(a: number, b: number, n: number) {
      const ao = a / 4, bo = b / 4;
      for (let i = 0; i < n; i++) F[ao + i] += F[bo + i];
    },
    mul_mat_vec_f32(out: number, x: number, w: number, n: number, start: number, end: number) {
      const oo = out / 4, xo = x / 4, wo = w / 4;
      for (let r = start; r < end; r++) {
        let acc = 0;
        const row = wo + r * n;
        for (let c = 0; c < n; c++) acc += F[row + c] * F[xo + c];
        F[oo + r] = acc;
      }
    },
    swiglu(out: number, gate: number, up: number, n: number) {
      const oo = out / 4, go = gate / 4, uo = up / 4;
      for (let i = 0; i < n; i++) {
        const g = F[go + i];
        F[oo + i] = (g / (1 + Math.exp(-g))) * F[uo + i];
      }
    },
    rms_norm: noop,
    norm: noop,
    gelu: noop,
    geglu: noop,
    geglu_erf: noop,
    reglu2: noop,
    rope: noop,
    attention: noop,
    attention_f16: noop,
    mul_mat_vec_q8: noop,
    mul_mat_vec_q8_f32: noop,
    mul_mat_vec_q6: noop,
    mul_mat_vec_ternary: noop,
    mul_mat_vec_binary: noop,
    quantize_f32: noop,
    f16_to_f32: noop,
    f32_to_f16: noop,
    hadamard: noop,
    short_conv: noop,
    delta_step: noop,
  } as unknown as Kernels;
}

function makeCpuMatmuls(F: Float32Array) {
  return (input: number, count: number, list: Product[]) => {
    const inStride = 64;
    for (const [held, out, outStride, layerIdx] of list) {
      const [wAddr] = held.layer(layerIdx);
      for (let t = 0; t < count; t++) {
        const xo = (input + t * inStride) / 4;
        const oo = (out + t * outStride) / 4;
        const wo = wAddr / 4;
        for (let r = 0; r < held.rows; r++) {
          let acc = 0;
          const row = wo + r * held.n;
          for (let c = 0; c < held.n; c++) acc += F[row + c] * F[xo + c];
          F[oo + r] = acc;
        }
      }
    }
  };
}

describe("T3007.2 gpt-oss MoE runtime extensions", () => {
  it("computes clipped gpt-oss SwiGLU with upper-only gate clip, symmetric up clip, and +1 offset", () => {
    const gate = new Float32Array([-20.0, -7.0, 0.0, 3.0, 7.0, 15.0]);
    const up = new Float32Array([-12.0, -7.0, 0.0, 2.5, 7.0, 20.0]);
    const buf = new Float32Array(12);
    buf.set(gate, 0);
    buf.set(up, 6);

    gptOssSwigluInPlace(buf, 0, 6, 6, 7.0, GPT_OSS_SWIGLU_ALPHA);

    for (let i = 0; i < 6; i++) {
      const gc = Math.min(gate[i], 7.0);
      const uc = Math.max(-7.0, Math.min(7.0, up[i]));
      const expected = ((uc + 1.0) * gc) / (1.0 + Math.exp(-1.702 * gc));
      expect(buf[i]).toBeCloseTo(expected, 5);
    }

    // Verify gate > limit clips to limit, gate < -limit is NOT clipped, and up == 0 still has +1 offset
    const check = new Float32Array([15.0, 7.0, -12.0, -7.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    gptOssSwigluInPlace(check, 0, 5, 5, 7.0);
    expect(check[0]).toBeCloseTo(check[1], 6);
    expect(Math.abs(check[2] - check[3])).toBeGreaterThan(1e-5);
    expect(check[4]).toBeCloseTo(2.0 / (1.0 + Math.exp(-1.702 * 2.0)), 6);
  });

  it("applies additive router bias before softmax and Top-K selection in moeRouteLikeCpu", () => {
    const logits = new Float32Array([1.0, 0.2, 0.5, 0.1]);
    const bias = new Float32Array([-2.0, 3.0, -1.0, 2.5]);
    const res = moeRouteLikeCpu(logits, 2, true, bias);
    expect(Array.from(res.indices)).toEqual([1, 3]);
    const p1 = Math.exp(3.2);
    const p3 = Math.exp(2.6);
    expect(res.weights[0]).toBeCloseTo(p1 / (p1 + p3), 6);
    expect(res.weights[1]).toBeCloseTo(p3 / (p1 + p3), 6);

    expect(() => moeRouteLikeCpu(logits, 2, true, new Float32Array([1.0, 2.0]))).toThrow("bias length");
    expect(() => moeRouteLikeCpu(logits, 2, true, new Float32Array([0, Number.NaN, 0, 0]))).toThrow("bias at index 1");
  });

  it("wires WGSL shaders and 48-byte uniform builders for router bias, expert biases, and gpt_oss_swiglu", () => {
    expect(MOE_ROUTER_TOPK).toContain("has_bias: u32");
    expect(MOE_ROUTER_TOPK).toContain("@group(0) @binding(5) var<storage, read> moe_router_bias: array<f32>;");
    expect(MOE_EXPERT_DOWN_ACCUM).toContain("@group(0) @binding(6) var<storage, read> b2: array<f32>;");
    expect(MOE_EXPERT_DOWN_ACCUM).toContain("if (p.has_bias != 0u)");

    const wgsl = moeExpertGateUpShader({ activation: "gpt_oss_swiglu" });
    expect(wgsl).toContain("@group(0) @binding(6) var<storage, read> b1: array<f32>;");
    expect(wgsl).toContain("@group(0) @binding(7) var<storage, read> b3: array<f32>;");
    expect(wgsl).toContain("min(g, p.swiglu_limit)");
    expect(wgsl).toContain("clamp(u, -p.swiglu_limit, p.swiglu_limit)");
    expect(wgsl).toContain("(uc + 1.0) * gc");

    const rp = moeRouterParams(16, 4, 2, true, 0, 16, 1, true);
    expect(rp.byteLength).toBe(32);
    expect(rp[7]).toBe(1);

    const ep = moeExpertParams(16, 12, 4, 2, 768, 16, 1, 0, true, 7.0, 1.702);
    expect(ep.byteLength).toBe(48);
    expect(new Uint32Array(ep.buffer)[8]).toBe(1);
    expect(new Float32Array(ep.buffer)[9]).toBeCloseTo(7.0, 6);
    expect(new Float32Array(ep.buffer)[10]).toBeCloseTo(1.702, 6);

    const dp = moeDownParams(16, 12, 4, 2, 16, true, 1, 0, true);
    expect(dp.byteLength).toBe(48);
    expect(dp[8]).toBe(1);
  });

  it("matches Python CPU reference on router bias, expert biases, clipped SwiGLU, and ExpertLruCache", () => {
    const dim = 4;
    const expertDim = 6;
    const experts = 4;
    const topK = 2;
    const xVec = [0.8, -1.2, 0.5, 1.1];
    const routerW = [
      0.1, -0.2, 0.3, 0.05,
      -0.1, 0.05, 0.1, -0.2,
      0.2, 0.1, -0.1, 0.15,
      -0.3, 0.2, 0.05, 0.1,
    ];
    const routerBias = [-0.5, 2.8, 0.1, 1.9];
    // Deterministic weights with large magnitudes to exercise swiglu_limit=7.0 clipping
    const fill = (n: number, scale: number, seed: number) =>
      Array.from({ length: n }, (_, i) => Math.sin((i + 1) * seed) * scale);
    const w1Data = fill(experts * expertDim * dim, 4.5, 1.3);
    const w2Data = fill(experts * dim * expertDim, 0.3, 2.1);
    const w3Data = fill(experts * expertDim * dim, 4.5, 3.7);
    const b1Data = fill(experts * expertDim, 2.0, 0.7);
    const b2Data = fill(experts * dim, 0.5, 1.9);
    const b3Data = fill(experts * expertDim, 2.0, 2.9);

    const pyScript = `
import json, sys, numpy as np
sys.path.insert(0, ${JSON.stringify(path.resolve("src/python"))})
from engine.layers import gpt_oss_swiglu
from engine.moe import shared_routed_moe_forward, topk_route

d = json.loads(sys.stdin.read())
x = np.array(d["x"], dtype=np.float32)
rw = np.array(d["routerW"], dtype=np.float32).reshape(4, 4)
rb = np.array(d["routerBias"], dtype=np.float32)
w1 = np.array(d["w1"], dtype=np.float32).reshape(4, 6, 4)
w2 = np.array(d["w2"], dtype=np.float32).reshape(4, 4, 6)
w3 = np.array(d["w3"], dtype=np.float32).reshape(4, 6, 4)
b1 = np.array(d["b1"], dtype=np.float32).reshape(4, 6)
b2 = np.array(d["b2"], dtype=np.float32).reshape(4, 4)
b3 = np.array(d["b3"], dtype=np.float32).reshape(4, 6)

idx, w = topk_route(x, rw, top_k=2, norm_topk_prob=True, router_act="softmax", router_bias=rb)
out = shared_routed_moe_forward(
    x, rw, w1, w2, w3,
    top_k=2, router_act="softmax", norm_topk_prob=True,
    router_bias=rb, expert_b1=b1, expert_b2=b2, expert_b3=b3,
    swiglu_limit=7.0, swiglu_alpha=1.702,
)
sw = gpt_oss_swiglu(np.array([-15.0, 0.0, 3.0, 12.0], dtype=np.float32), np.array([-10.0, 0.0, 2.0, 10.0], dtype=np.float32), limit=7.0, alpha=1.702)
print(json.dumps({"idx": idx.tolist(), "w": w.tolist(), "out": out.tolist(), "sw": sw.tolist()}))
`;
    const pyOut = JSON.parse(
      execFileSync("python3", ["-c", pyScript], {
        input: JSON.stringify({
          x: xVec,
          routerW,
          routerBias,
          w1: w1Data,
          w2: w2Data,
          w3: w3Data,
          b1: b1Data,
          b2: b2Data,
          b3: b3Data,
        }),
        encoding: "utf8",
      }),
    ) as { idx: number[]; w: number[]; out: number[]; sw: number[] };

    // 1. SwiGLU parity
    const tsSw = new Float32Array([-15.0, 0.0, 3.0, 12.0, -10.0, 0.0, 2.0, 10.0]);
    gptOssSwigluInPlace(tsSw, 0, 4, 4, 7.0, 1.702);
    for (let i = 0; i < 4; i++) {
      expect(tsSw[i]).toBeCloseTo(pyOut.sw[i], 5);
    }

    // 2. Router parity
    const logits = new Float32Array(experts);
    for (let e = 0; e < experts; e++) {
      let s = 0;
      for (let c = 0; c < dim; c++) s += routerW[e * dim + c] * xVec[c];
      logits[e] = s;
    }
    const tsRoute = moeRouteLikeCpu(logits, topK, true, new Float32Array(routerBias));
    expect(Array.from(tsRoute.indices)).toEqual(pyOut.idx);
    for (let i = 0; i < topK; i++) {
      expect(tsRoute.weights[i]).toBeCloseTo(pyOut.w[i], 5);
    }

    // 3. Resident moeFfn parity
    const runMoeFfn = (useCache: boolean): number[] => {
      const { room, F, U } = makeRoom(65536);
      const k = makeFakeKernels(F);
      const matmuls = makeCpuMatmuls(F);
      const put = (arr: number[]) => {
        const at = room.floats(arr.length);
        F.set(arr, at / 4);
        return at;
      };
      const xAt = put(xVec);
      const xbAt = put(xVec);
      const xb2At = room.floats(dim);
      const hbAt = room.floats(expertDim);
      const hb2At = room.floats(expertDim);
      const moeLogitsAt = room.floats(experts);
      const moeOutAt = room.floats(dim);
      const routerAt = put(routerW);
      const routerBiasAt = put(routerBias);
      const w1At = put(w1Data);
      const w2At = put(w2Data);
      const w3At = put(w3Data);
      const b1At = put(b1Data);
      const b2At = put(b2Data);
      const b3At = put(b3Data);

      const makeHeld = (base: number, rows: number, n: number): Held => ({
        rows,
        n,
        kind: "f32",
        job: KIND.matmul_f32,
        ready: null,
        layer: (idx: number) => [base + idx * rows * n * 4],
      });

      const moeCfg: Moe = {
        experts,
        top_k: topK,
        shared: 0,
        expert_dim: expertDim,
        shared_dim: 0,
        norm_topk: true,
        router_bias: true,
        expert_bias: true,
        swiglu_limit: 7.0,
        swiglu_alpha: 1.702,
      };
      const plan = { dim, hidden_dim: expertDim, activation: "silu", moe: moeCfg } as unknown as Plan;

      let expertCache: ExpertLruCache | undefined;
      if (useCache) {
        const entries = Array.from({ length: experts }, (_, e) => ({
          layer: 0,
          expert: e,
          w1: { offset: w1At + e * expertDim * dim * 4, bytes: expertDim * dim * 4, scalesOffset: 0, scalesBytes: 0 },
          w2: { offset: w2At + e * dim * expertDim * 4, bytes: dim * expertDim * 4, scalesOffset: 0, scalesBytes: 0 },
          w3: { offset: w3At + e * expertDim * dim * 4, bytes: expertDim * dim * 4, scalesOffset: 0, scalesBytes: 0 },
          b1: { offset: b1At + e * expertDim * 4, bytes: expertDim * 4, scalesOffset: 0, scalesBytes: 0 },
          b2: { offset: b2At + e * dim * 4, bytes: dim * 4, scalesOffset: 0, scalesBytes: 0 },
          b3: { offset: b3At + e * expertDim * 4, bytes: expertDim * 4, scalesOffset: 0, scalesBytes: 0 },
        }));
        expertCache = new ExpertLruCache({
          room,
          reader: (offset, bytes, to) => {
            U.copyWithin(to, offset, offset + bytes);
          },
          experts,
          entries,
          maxSlots: 2,
        });
      }

      const ffn = moeFfn({
        plan,
        sizes: { batch: 1, hidden: expertDim, qDim: dim, kvDim: dim, kvStart: 0 },
        eps: 1e-5,
        k,
        room,
        floats: (name) => {
          if (name === "moe_router") return routerAt;
          if (name === "moe_router_bias") return routerBiasAt;
          if (!useCache && name === "moe_b1") return b1At;
          if (!useCache && name === "moe_b2") return b2At;
          if (!useCache && name === "moe_b3") return b3At;
          return 0;
        },
        matrix: (name) => {
          if (useCache) return null;
          if (name === "moe_w1") return makeHeld(w1At, expertDim, dim);
          if (name === "moe_w2") return makeHeld(w2At, dim, expertDim);
          if (name === "moe_w3") return makeHeld(w3At, expertDim, dim);
          return null;
        },
        at: {
          x: xAt,
          xb: xbAt,
          xb2: xb2At,
          hb: hbAt,
          hb2: hb2At,
          q: 0,
          att: 0,
          moeLogits: moeLogitsAt,
          moeOut: moeOutAt,
        },
        S: 64,
        matmuls,
        phase: () => {},
        cache: {} as Core["cache"],
        extensions: expertCache ? { expertCache } : undefined,
      });

      ffn(0, 1);
      // moeFfn adds moeOut into x, so subtract initial xVec to get pure FFN output
      return Array.from({ length: dim }, (_, j) => F[xAt / 4 + j] - xVec[j]);
    };

    const residentOut = runMoeFfn(false);
    const cachedOut = runMoeFfn(true);
    for (let j = 0; j < dim; j++) {
      expect(residentOut[j]).toBeCloseTo(pyOut.out[j], 4);
      expect(cachedOut[j]).toBeCloseTo(pyOut.out[j], 4);
    }
  });
});
