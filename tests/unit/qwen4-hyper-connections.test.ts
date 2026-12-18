// tests/unit/qwen4-hyper-connections.test.ts (T3009.2):
// Verifies Qwen4 4-stream Hyper-Connections helpers, shared-expert sigmoid gating (moe_shared_gate),
// engine loop Hyper-Connections forward (single + batched + hiddenOut + output_hc collapse),
// and numerical Python-vs-TS parity.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Moe } from "../../src/runtime/contracts/form.ts";
import type { Plan } from "../../src/runtime/contracts/plan.ts";
import { createEngineLoop } from "../../src/runtime/forward/engineloop.ts";
import { moeFfn } from "../../src/runtime/forward/ffn.ts";
import { hyperConnectionCombineCpu, hyperConnectionMixCpu } from "../../src/runtime/forward/gated-residual.ts";
import type { Core, Product, Room } from "../../src/runtime/forward/kinds.ts";
import type { Kernels } from "../../src/runtime/jobs.ts";

type Held = NonNullable<Product[0]>;

function isKernels(obj: Record<string, unknown>): obj is Kernels {
  return typeof obj.rms_norm === "function" && typeof obj.add === "function";
}

function isPlan(obj: Record<string, unknown>): obj is Plan {
  return typeof obj.dim === "number";
}

function makeRoom(bytes: number): { room: Room; F: Float32Array; U: Uint8Array; H: Uint16Array } {
  const buf = new ArrayBuffer(bytes);
  const F = new Float32Array(buf);
  const U = new Uint8Array(buf);
  const H = new Uint16Array(buf);
  let cursor = 64;
  const room: Room = {
    F,
    U,
    H,
    alloc(n: number) {
      const at = cursor;
      cursor += Math.ceil(n / 64) * 64;
      return at;
    },
  };
  return { room, F, U, H };
}

function makeKernels(F: Float32Array): Kernels {
  const rec: Record<string, unknown> = {
    rms_norm(out: number, x: number, w: number, n: number, eps: number) {
      const oo = out / 4;
      const xo = x / 4;
      const wo = w / 4;
      let ss = 0;
      for (let i = 0; i < n; i++) ss += F[xo + i] * F[xo + i];
      const scale = 1 / Math.sqrt(ss / n + eps);
      for (let i = 0; i < n; i++) F[oo + i] = F[xo + i] * scale * F[wo + i];
    },
    add(a: number, b: number, n: number) {
      const ao = a / 4;
      const bo = b / 4;
      for (let i = 0; i < n; i++) F[ao + i] += F[bo + i];
    },
    swiglu(out: number, h1: number, h3: number, n: number) {
      const oo = out / 4;
      const o1 = h1 / 4;
      const o3 = h3 / 4;
      for (let i = 0; i < n; i++) {
        const g = F[o1 + i];
        F[oo + i] = (g / (1 + Math.exp(-g))) * F[o3 + i];
      }
    },
    mul_mat_vec_f32(out: number, x: number, w: number, n: number, start: number, end: number) {
      const oo = out / 4;
      const xo = x / 4;
      const wo = w / 4;
      for (let r = start; r < end; r++) {
        let acc = 0;
        const row = wo + r * n;
        for (let c = 0; c < n; c++) acc += F[row + c] * F[xo + c];
        F[oo + r] = acc;
      }
    },
  };
  if (!isKernels(rec)) throw new Error("Failed to construct fake kernels");
  return rec;
}

function makeHeldMatrix(room: Room, F: Float32Array, data: number[], rows: number, n: number, layers = 1): Held {
  const addr = room.alloc(data.length * 4);
  F.set(data, addr / 4);
  const layerBytes = rows * n * 4;
  return {
    rows,
    n,
    job: 1,
    kind: "f32",
    layer(l: number) {
      return [addr + l * layerBytes, 0, 0];
    },
  };
}

function runPhaseMatmul(F: Float32Array, jobs: number[][]) {
  for (const job of jobs) {
    const [, out, input, , w, , , n, , rows, count, outStride, inStride] = job;
    for (let t = 0; t < count; t++) {
      const xo = (input + t * inStride) / 4;
      const oo = (out + t * outStride) / 4;
      const wo = w / 4;
      for (let r = 0; r < rows; r++) {
        let acc = 0;
        const row = wo + r * n;
        for (let c = 0; c < n; c++) acc += F[row + c] * F[xo + c];
        F[oo + r] = acc;
      }
    }
  }
}

describe("T3009.2 Qwen4 Hyper-Connections and shared-expert gate", () => {
  it("computes hyperConnectionMixCpu and hyperConnectionCombineCpu accurately", () => {
    const numStreams = 2;
    const dim = 4;
    const rank = 3;
    const streams = new Float32Array([1.0, 2.0, -1.0, 0.5, 0.5, -0.5, 1.5, 2.0]);
    const normWeight = new Float32Array(numStreams * dim).fill(1.0);
    const downZero = new Float32Array((rank + numStreams) * numStreams * dim);
    const upZero = new Float32Array(numStreams * dim * rank);

    const { mixed, inject } = hyperConnectionMixCpu({
      streams,
      hcNorm: normWeight,
      hcDownInject: downZero,
      hcUp: upZero,
      numStreams,
      dim,
      rank,
      eps: 1e-6,
      hasInject: true,
    });
    expect(inject).not.toBeNull();
    if (inject) {
      expect(inject[0]).toBeCloseTo(1.0, 6);
      expect(inject[1]).toBeCloseTo(1.0, 6);
    }

    // Output collapse (no inject rows)
    const outOnly = hyperConnectionMixCpu({
      streams,
      hcNorm: normWeight,
      hcDownInject: new Float32Array(rank * numStreams * dim),
      hcUp: upZero,
      numStreams,
      dim,
      rank,
      eps: 1e-6,
      hasInject: false,
    });
    expect(outOnly.inject).toBeNull();
    for (let d = 0; d < dim; d++) expect(outOnly.mixed[d]).toBeCloseTo(mixed[d], 6);

    // Combine
    const sub = new Float32Array([0.25, -0.5, 1.0, 0.75]);
    const combined = hyperConnectionCombineCpu(streams, sub, new Float32Array([0.5, 1.5]), numStreams, dim);
    for (let d = 0; d < dim; d++) {
      expect(combined[d]).toBeCloseTo(streams[d] + 0.5 * sub[d], 6);
      expect(combined[dim + d]).toBeCloseTo(streams[dim + d] + 1.5 * sub[d], 6);
    }
  });

  it("matches Python hyper_connection_mix and hyper_connection_combine on non-zero weights", () => {
    const numStreams = 4;
    const dim = 4;
    const rank = 3;
    const hcDim = numStreams * dim;
    const fill = (n: number, scale: number, seed: number) =>
      Array.from({ length: n }, (_, i) => Math.sin((i + 1) * seed) * scale);

    const streams = new Float32Array(fill(hcDim, 1.2, 0.7));
    const normWeight = new Float32Array(fill(hcDim, 0.2, 1.1).map((v) => 1 + v));
    const downWeight = new Float32Array(fill((rank + numStreams) * hcDim, 0.3, 1.7));
    const upWeight = new Float32Array(fill(hcDim * rank, 0.3, 2.3));
    const sub = new Float32Array(fill(dim, 0.9, 3.1));

    const tsMix = hyperConnectionMixCpu({
      streams,
      hcNorm: normWeight,
      hcDownInject: downWeight,
      hcUp: upWeight,
      numStreams,
      dim,
      rank,
      eps: 1e-6,
      hasInject: true,
    });
    expect(tsMix.inject).not.toBeNull();
    const tsCombined = hyperConnectionCombineCpu(streams, sub, tsMix.inject ?? new Float32Array(numStreams), numStreams, dim);

    const pyCode = `
import json, sys, numpy as np
sys.path.insert(0, "src/python")
from engine.gated_residual import hyper_connection_mix, hyper_connection_combine
p = json.loads(sys.stdin.read())
s = np.array(p["streams"], dtype=np.float32).reshape(p["S"], p["D"])
nw = np.array(p["nw"], dtype=np.float32)
dw = np.array(p["dw"], dtype=np.float32).reshape(p["R"] + p["S"], p["S"] * p["D"])
uw = np.array(p["uw"], dtype=np.float32).reshape(p["S"] * p["D"], p["R"])
sub = np.array(p["sub"], dtype=np.float32)
mixed, inj = hyper_connection_mix(s, nw, dw, uw, eps=1e-6)
comb = hyper_connection_combine(s, sub, inj)
print(json.dumps({"mixed": mixed.tolist(), "inject": inj.tolist(), "combined": comb.reshape(-1).tolist()}))
`;
    const pyOut = JSON.parse(
      execFileSync(process.env.PYTHON ?? (fs.existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3"), ["-c", pyCode], {
        cwd: path.resolve("."),
        input: JSON.stringify({
          S: numStreams,
          D: dim,
          R: rank,
          streams: Array.from(streams),
          nw: Array.from(normWeight),
          dw: Array.from(downWeight),
          uw: Array.from(upWeight),
          sub: Array.from(sub),
        }),
        encoding: "utf8",
      }),
    );

    for (let i = 0; i < dim; i++) expect(tsMix.mixed[i]).toBeCloseTo(pyOut.mixed[i], 5);
    for (let s = 0; s < numStreams; s++) expect(tsMix.inject?.[s]).toBeCloseTo(pyOut.inject[s], 5);
    for (let i = 0; i < hcDim; i++) expect(tsCombined[i]).toBeCloseTo(pyOut.combined[i], 5);
  });

  it("applies sigmoid moe_shared_gate in moeFfn matching Python shared_routed_moe_forward", () => {
    const dim = 4;
    const expertDim = 4;
    const sharedDim = 4;
    const experts = 2;
    const topK = 1;
    const fill = (n: number, scale: number, seed: number) =>
      Array.from({ length: n }, (_, i) => Math.sin((i + 1) * seed) * scale);

    const xVec = fill(dim, 1.0, 0.9);
    const routerW = fill(experts * dim, 0.3, 1.2);
    const w1 = fill(experts * expertDim * dim, 0.3, 1.5);
    const w2 = fill(experts * dim * expertDim, 0.3, 1.9);
    const w3 = fill(experts * expertDim * dim, 0.3, 2.2);
    const sw1 = fill(sharedDim * dim, 0.3, 2.7);
    const sw2 = fill(dim * sharedDim, 0.3, 3.1);
    const sw3 = fill(sharedDim * dim, 0.3, 3.5);
    const sgate = fill(dim, 0.8, 4.1);

    const { room, F } = makeRoom(65536);
    const k = makeKernels(F);
    const x = room.alloc(dim * 4);
    const xb = room.alloc(dim * 4);
    const xb2 = room.alloc(dim * 4);
    const hb = room.alloc(Math.max(expertDim, sharedDim) * 4);
    const hb2 = room.alloc(Math.max(expertDim, sharedDim) * 4);
    const moeLogits = room.alloc(experts * 4);
    const moeOut = room.alloc(dim * 4);
    F.set(xVec, xb / 4);

    const routerAddr = room.alloc(routerW.length * 4);
    F.set(routerW, routerAddr / 4);
    const w1Held = makeHeldMatrix(room, F, w1, expertDim, dim, experts);
    const w2Held = makeHeldMatrix(room, F, w2, dim, expertDim, experts);
    const w3Held = makeHeldMatrix(room, F, w3, expertDim, dim, experts);
    const sw1Held = makeHeldMatrix(room, F, sw1, sharedDim, dim);
    const sw2Held = makeHeldMatrix(room, F, sw2, dim, sharedDim);
    const sw3Held = makeHeldMatrix(room, F, sw3, sharedDim, dim);
    const sgateAddr = room.alloc(dim * 4);
    F.set(sgate, sgateAddr / 4);

    const matrices: Record<string, Held> = {
      moe_w1: w1Held,
      moe_w2: w2Held,
      moe_w3: w3Held,
      moe_shared_w1: sw1Held,
      moe_shared_w2: sw2Held,
      moe_shared_w3: sw3Held,
    };
    const floatMap: Record<string, number> = {
      moe_router: routerAddr,
      moe_shared_gate: sgateAddr,
    };
    const moe: Moe = {
      experts,
      top_k: topK,
      shared: 1,
      expert_dim: expertDim,
      shared_dim: sharedDim,
      norm_topk: true,
      shared_gate: true,
    };
    const planObj: Record<string, unknown> = {
      dim,
      n_layers: 1,
      hidden_dim: expertDim,
      activation: "silu",
      moe,
    };
    if (!isPlan(planObj)) throw new Error("invalid plan");

    const core: Core = {
      plan: planObj,
      sizes: {
        dim,
        hidden: expertDim,
        layers: 1,
        heads: 1,
        kvHeads: 1,
        headSize: dim,
        vocab: 8,
        seqLen: 16,
        widths: { q: dim, kv: dim, linear: null },
        kinds: ["attention"],
        numbers: {},
      },
      eps: 1e-6,
      k,
      room,
      floats: (name: string) => floatMap[name] ?? 0,
      matrix: (name: string) => matrices[name] ?? null,
      at: { x, xb, xb2, hb, hb2, moeLogits, moeOut },
      S: 64,
      matmuls: (input: number, count: number, list: Product[]) => {
        for (const [m, out, outStride, l] of list) {
          if (!m) throw new Error("missing matrix");
          const [wAddr] = m.layer(l);
          runPhaseMatmul(F, [[1, out, input, 0, wAddr, 0, 0, m.n, 0, m.rows, count, outStride, 64, 0]]);
        }
      },
      phase: (jobs: number[][]) => runPhaseMatmul(F, jobs),
      cache: {
        capacity: 16,
        keys: 0,
        values: 0,
        offset: () => 0,
        row: () => 0,
        index: () => 0,
        ring: () => null,
        grow: () => {},
        written: () => {},
        unfiniteBy: () => false,
        place: () => {},
        read: () => ({ keys: new Float32Array(0), values: new Float32Array(0) }),
        store: () => {},
      },
    };

    const runMoe = moeFfn(core);
    runMoe(0, 1);
    const tsOut = Array.from(F.subarray(x / 4, x / 4 + dim));

    const pyCode = `
import json, sys, numpy as np
sys.path.insert(0, "src/python")
from engine.moe import shared_routed_moe_forward
p = json.loads(sys.stdin.read())
out = shared_routed_moe_forward(
    np.array(p["x"], dtype=np.float32),
    np.array(p["router"], dtype=np.float32).reshape(2, 4),
    np.array(p["w1"], dtype=np.float32).reshape(2, 4, 4),
    np.array(p["w2"], dtype=np.float32).reshape(2, 4, 4),
    np.array(p["w3"], dtype=np.float32).reshape(2, 4, 4),
    top_k=1,
    router_act="softmax",
    norm_topk_prob=True,
    shared_w1=np.array(p["sw1"], dtype=np.float32).reshape(4, 4),
    shared_w2=np.array(p["sw2"], dtype=np.float32).reshape(4, 4),
    shared_w3=np.array(p["sw3"], dtype=np.float32).reshape(4, 4),
    shared_gate_weight=np.array(p["sgate"], dtype=np.float32),
)
print(json.dumps(out.tolist()))
`;
    const pyOut: number[] = JSON.parse(
      execFileSync(process.env.PYTHON ?? (fs.existsSync(".venv/bin/python") ? ".venv/bin/python" : "python3"), ["-c", pyCode], {
        cwd: path.resolve("."),
        input: JSON.stringify({ x: xVec, router: routerW, w1, w2, w3, sw1, sw2, sw3, sgate }),
        encoding: "utf8",
      }),
    );

    for (let i = 0; i < dim; i++) expect(tsOut[i]).toBeCloseTo(pyOut[i], 5);
  });

  it("runs createEngineLoop with Hyper-Connections (single vs batched + hiddenOut + output_hc collapse)", () => {
    const dim = 4;
    const streams = 4;
    const rank = 3;
    const hcDim = streams * dim;
    const vocab = 6;
    const S = 512;
    const { room, F } = makeRoom(65536);
    const k = makeKernels(F);

    const frameBase = room.alloc(4 * S);
    const x = frameBase + 0;
    const xb = frameBase + 32;
    const xb2 = frameBase + 64;
    const before = frameBase + 96;
    const residualStreams = frameBase + 128;
    const hcNormed = frameBase + 224;
    const hcDown = frameBase + 320;
    const hcGate = frameBase + 384;
    const logits = room.alloc(vocab * 4);

    const fill = (n: number, scale: number, seed: number) =>
      Array.from({ length: n }, (_, i) => Math.sin((i + 1) * seed) * scale);

    const attnNormAddr = room.alloc(hcDim * 4);
    F.set(fill(hcDim, 0.1, 1.1).map((v) => 1 + v), attnNormAddr / 4);
    const ffnNormAddr = room.alloc(hcDim * 4);
    F.set(fill(hcDim, 0.1, 1.3).map((v) => 1 + v), ffnNormAddr / 4);
    const outNormAddr = room.alloc(hcDim * 4);
    F.set(fill(hcDim, 0.1, 1.5).map((v) => 1 + v), outNormAddr / 4);

    const attnDown = makeHeldMatrix(room, F, fill((rank + streams) * hcDim, 0.2, 2.1), rank + streams, hcDim);
    const attnUp = makeHeldMatrix(room, F, fill(hcDim * rank, 0.2, 2.3), hcDim, rank);
    const ffnDown = makeHeldMatrix(room, F, fill((rank + streams) * hcDim, 0.2, 2.5), rank + streams, hcDim);
    const ffnUp = makeHeldMatrix(room, F, fill(hcDim * rank, 0.2, 2.7), hcDim, rank);
    const outDown = makeHeldMatrix(room, F, fill(rank * hcDim, 0.2, 2.9), rank, hcDim);
    const outUp = makeHeldMatrix(room, F, fill(hcDim * rank, 0.2, 3.1), hcDim, rank);
    const wcls = makeHeldMatrix(room, F, fill(vocab * dim, 0.25, 3.7), vocab, dim);

    const tokenEmbeds = [
      new Float32Array([0.4, -0.3, 0.7, 0.2]),
      new Float32Array([-0.5, 0.8, 0.1, -0.6]),
    ];

    const loop = createEngineLoop({
      room,
      views: () => {},
      k,
      phase: (jobs) => runPhaseMatmul(F, jobs),
      cache: {
        capacity: 16,
        keys: 0,
        values: 0,
        offset: () => 0,
        row: () => 0,
        index: () => 0,
        ring: () => null,
        grow: () => {},
        written: () => {},
        unfiniteBy: () => false,
        place: () => {},
        read: () => ({ keys: new Float32Array(0), values: new Float32Array(0) }),
        store: () => {},
      },
      dim,
      D: dim * 4,
      S,
      layers: 1,
      promptLayers: 1,
      vocab,
      eps: 1e-6,
      parallel: false,
      rotated: 0,
      signs: null,
      positions: 0,
      embedRow: (tok, out) => {
        F.set(tokenEmbeds[tok] ?? tokenEmbeds[0], out / 4);
      },
      norm: () => {
        throw new Error("Standard norm must not be called when hyperConnections is active");
      },
      steps: [
        (count) => {
          // Simple deterministic sublayer: xb2 = 0.5 * xb
          for (let t = 0; t < count; t++) {
            const src = (xb + t * S) / 4;
            const dst = (xb2 + t * S) / 4;
            for (let d = 0; d < dim; d++) F[dst + d] = 0.5 * F[src + d];
          }
        },
      ],
      ffn: (_l, count) => {
        // Simple deterministic FFN: x += -0.25 * xb
        for (let t = 0; t < count; t++) {
          const src = (xb + t * S) / 4;
          const dst = (x + t * S) / 4;
          for (let d = 0; d < dim; d++) F[dst + d] += -0.25 * F[src + d];
        }
      },
      perLayered: null,
      keeping: [],
      unroundedFirst: false,
      direct: false,
      x,
      xb,
      xb2,
      before,
      xq: 0,
      xs: 0,
      xr: 0,
      logits,
      wcls,
      attW: 0,
      attB: 0,
      attPost: 0,
      bo: 0,
      ffnW: 0,
      ffnB: 0,
      finalW: 0,
      finalB: 0,
      layerScale: 0,
      softcap: 0,
      channels: [],
      columns: 0,
      picked: 0,
      ownKinds: false,
      notHere: () => new Error("not here"),
      gatedResidual: { streams, rank, hyper_connections: true },
      residualStreams,
      hyperConnections: {
        streams,
        rank,
        hcNormed,
        hcDown,
        hcGate,
        attnNorm: attnNormAddr,
        attnDownInject: attnDown,
        attnUp,
        ffnNorm: ffnNormAddr,
        ffnDownInject: ffnDown,
        ffnUp,
        outputNorm: outNormAddr,
        outputDown: outDown,
        outputUp: outUp,
      },
    });

    // Single-token hiddenOut and logits
    const hiddenSingle0 = new Float32Array(dim);
    loop.through([0], 0, false, hiddenSingle0);
    const hiddenSingle1 = new Float32Array(dim);
    loop.through([1], 1, false, hiddenSingle1);

    loop.through([1], 1, true);
    const logitsSingle1 = Float32Array.from(F.subarray(logits / 4, logits / 4 + vocab));

    // Batched hiddenOut and logits must match single-token results
    const hiddenBatch = new Float32Array(2 * dim);
    loop.through([0, 1], 0, false, hiddenBatch);
    for (let d = 0; d < dim; d++) {
      expect(hiddenBatch[d]).toBeCloseTo(hiddenSingle0[d], 6);
      expect(hiddenBatch[dim + d]).toBeCloseTo(hiddenSingle1[d], 6);
    }

    loop.through([0, 1], 0, true);
    const logitsBatch = Float32Array.from(F.subarray(logits / 4, logits / 4 + vocab));
    for (let v = 0; v < vocab; v++) {
      expect(logitsBatch[v]).toBeCloseTo(logitsSingle1[v], 6);
    }
  });
});
