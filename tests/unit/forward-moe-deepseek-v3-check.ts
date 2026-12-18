// tests/unit/forward-moe-deepseek-v3-check.ts (T3116):
// Verifies DeepSeek-V3 / Moonlight sigmoid group-limited Top-K MoE routing,
// e_score_correction_bias (selection-only bias), routed_scaling_factor,
// preserved softmax Top-K behavior, and moeFfn integration numerically against
// Python src/python/engine/moe.py (T3067).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import type { Core, Held, Room } from "../../src/runtime/forward/kinds.ts";
import { moeFfn } from "../../src/runtime/forward/ffn.ts";
import {
  groupMaskScoresCpu,
  routeMoeLogitsCpu,
  topkRouteCpu,
} from "../../src/runtime/forward/moe-router.ts";
import type { MoeRouteOptions } from "../../src/runtime/forward/moe-router.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";

type PyRouteCase = {
  name: string;
  x: number[];
  rw: number[];
  n_experts: number;
  top_k: number;
  norm_topk_prob: boolean;
  router_act: "softmax" | "sigmoid";
  router_bias: number[] | null;
  routed_scaling_factor: number;
  n_group: number | null;
  topk_group: number | null;
  selection_bias: boolean;
  expected_indices: number[];
  expected_weights: number[];
};

type PyFfnCase = {
  name: string;
  dim: number;
  experts: number;
  top_k: number;
  expert_dim: number;
  shared_dim: number;
  norm_topk: boolean;
  router: "softmax" | "sigmoid";
  routed_scaling_factor: number;
  n_group: number | null;
  topk_group: number | null;
  selection_bias: boolean;
  x: number[];
  router_w: number[];
  router_bias: number[] | null;
  w1: number[];
  w2: number[];
  w3: number[];
  sw1: number[];
  sw2: number[];
  sw3: number[];
  expected_out: number[];
};

type PyFixture = {
  route_cases: PyRouteCase[];
  ffn_cases: PyFfnCase[];
};

const PY_SCRIPT = `
import json
import sys
import numpy as np

sys.path.insert(0, "src/python")
from engine.moe import shared_routed_moe_forward, topk_route

def make_route_case(name, seed, dim, n_experts, top_k, *, norm_topk_prob=True, router_act="sigmoid",
                    use_bias=True, routed_scaling_factor=1.0, n_group=None, topk_group=None, selection_bias=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (dim,)).astype(np.float32)
    rw = rng.normal(0.0, 0.25, (n_experts, dim)).astype(np.float32)
    bias = rng.normal(0.0, 0.3, (n_experts,)).astype(np.float32) if use_bias else None
    idx, w = topk_route(
        x, rw,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        router_act=router_act,
        router_bias=bias,
        routed_scaling_factor=routed_scaling_factor,
        n_group=n_group,
        topk_group=topk_group,
        selection_bias=selection_bias,
    )
    return {
        "name": name,
        "x": x.tolist(),
        "rw": rw.reshape(-1).tolist(),
        "n_experts": n_experts,
        "top_k": top_k,
        "norm_topk_prob": norm_topk_prob,
        "router_act": router_act,
        "router_bias": bias.tolist() if bias is not None else None,
        "routed_scaling_factor": routed_scaling_factor,
        "n_group": n_group,
        "topk_group": topk_group,
        "selection_bias": selection_bias,
        "expected_indices": [int(i) for i in idx.tolist()],
        "expected_weights": [float(v) for v in w.tolist()],
    }

route_cases = []
# 1. DeepSeek-V3 synthetic (16 experts, 4 groups, topk_group=2, top_k=4, scaling=2.5) across 5 seeds
for s in range(5):
    route_cases.append(make_route_case(
        f"deepseek_v3_16e_seed{s}", 100 + s, 32, 16, 4,
        norm_topk_prob=True, router_act="sigmoid", use_bias=True,
        routed_scaling_factor=2.5, n_group=4, topk_group=2, selection_bias=True,
    ))

# 2. DeepSeek-V3 full 256-expert scale (8 groups, topk_group=4, top_k=8, scaling=2.5)
route_cases.append(make_route_case(
    "deepseek_v3_256e", 2026, 32, 256, 8,
    norm_topk_prob=True, router_act="sigmoid", use_bias=True,
    routed_scaling_factor=2.5, n_group=8, topk_group=4, selection_bias=True,
))

# 3. Moonlight-16B-A3B style (64 experts, no groups, top_k=6, sigmoid + e_score_correction_bias, scaling=2.446)
route_cases.append(make_route_case(
    "moonlight_64e", 303, 32, 64, 6,
    norm_topk_prob=True, router_act="sigmoid", use_bias=True,
    routed_scaling_factor=2.446, n_group=None, topk_group=None, selection_bias=True,
))

# 4. Unnormalized sigmoid + selection_bias + scaling_factor
route_cases.append(make_route_case(
    "deepseek_v3_unnorm_selection_bias", 404, 16, 16, 4,
    norm_topk_prob=False, router_act="sigmoid", use_bias=True,
    routed_scaling_factor=2.0, n_group=4, topk_group=2, selection_bias=True,
))

# 5. Sigmoid group-limited without selection_bias (sum_top2=False -> group max) and group_size=1
route_cases.append(make_route_case(
    "sigmoid_group_no_bias", 505, 16, 16, 4,
    norm_topk_prob=True, router_act="sigmoid", use_bias=False,
    routed_scaling_factor=1.5, n_group=4, topk_group=2, selection_bias=False,
))
route_cases.append(make_route_case(
    "sigmoid_group_size_1", 506, 8, 8, 3,
    norm_topk_prob=True, router_act="sigmoid", use_bias=True,
    routed_scaling_factor=2.5, n_group=8, topk_group=4, selection_bias=True,
))
route_cases.append(make_route_case(
    "sigmoid_plain_llama4", 507, 16, 16, 2,
    norm_topk_prob=False, router_act="sigmoid", use_bias=False,
    routed_scaling_factor=1.0, n_group=None, topk_group=None, selection_bias=False,
))

# 6. Softmax Top-K (default, unnorm, additive bias, group-limited)
route_cases.append(make_route_case(
    "softmax_default", 601, 16, 8, 2,
    norm_topk_prob=True, router_act="softmax", use_bias=False,
    routed_scaling_factor=1.0, n_group=None, topk_group=None, selection_bias=False,
))
route_cases.append(make_route_case(
    "softmax_unnorm_additive_bias", 602, 16, 8, 2,
    norm_topk_prob=False, router_act="softmax", use_bias=True,
    routed_scaling_factor=1.0, n_group=None, topk_group=None, selection_bias=False,
))
route_cases.append(make_route_case(
    "softmax_grouped", 603, 16, 16, 4,
    norm_topk_prob=True, router_act="softmax", use_bias=False,
    routed_scaling_factor=1.25, n_group=4, topk_group=2, selection_bias=False,
))

def make_ffn_case(name, seed, *, router, norm_topk, routed_scaling_factor, n_group, topk_group, selection_bias, use_bias):
    rng = np.random.default_rng(seed)
    dim, experts, top_k, expert_dim, shared_dim = 16, 16, 4, 12, 12
    x = rng.normal(0.0, 1.0, (dim,)).astype(np.float32)
    router_w = rng.normal(0.0, 0.25, (experts, dim)).astype(np.float32)
    router_bias = rng.normal(0.0, 0.3, (experts,)).astype(np.float32) if use_bias else None
    w1 = rng.normal(0.0, 0.15, (experts, expert_dim, dim)).astype(np.float32)
    w2 = rng.normal(0.0, 0.15, (experts, dim, expert_dim)).astype(np.float32)
    w3 = rng.normal(0.0, 0.15, (experts, expert_dim, dim)).astype(np.float32)
    sw1 = rng.normal(0.0, 0.15, (shared_dim, dim)).astype(np.float32)
    sw2 = rng.normal(0.0, 0.15, (dim, shared_dim)).astype(np.float32)
    sw3 = rng.normal(0.0, 0.15, (shared_dim, dim)).astype(np.float32)
    out = shared_routed_moe_forward(
        x, router_w, w1, w2, w3,
        top_k=top_k,
        shared_w1=sw1, shared_w2=sw2, shared_w3=sw3,
        router_act=router,
        norm_topk_prob=norm_topk,
        router_bias=router_bias,
        routed_scaling_factor=routed_scaling_factor,
        n_group=n_group,
        topk_group=topk_group,
        selection_bias=selection_bias,
    )
    return {
        "name": name,
        "dim": dim, "experts": experts, "top_k": top_k, "expert_dim": expert_dim, "shared_dim": shared_dim,
        "norm_topk": norm_topk, "router": router, "routed_scaling_factor": routed_scaling_factor,
        "n_group": n_group, "topk_group": topk_group, "selection_bias": selection_bias,
        "x": x.tolist(),
        "router_w": router_w.reshape(-1).tolist(),
        "router_bias": router_bias.tolist() if router_bias is not None else None,
        "w1": w1.reshape(-1).tolist(),
        "w2": w2.reshape(-1).tolist(),
        "w3": w3.reshape(-1).tolist(),
        "sw1": sw1.reshape(-1).tolist(),
        "sw2": sw2.reshape(-1).tolist(),
        "sw3": sw3.reshape(-1).tolist(),
        "expected_out": out.tolist(),
    }

ffn_cases = [
    make_ffn_case(
        "moeFfn_deepseek_v3", 701,
        router="sigmoid", norm_topk=True, routed_scaling_factor=2.5,
        n_group=4, topk_group=2, selection_bias=True, use_bias=True,
    ),
    make_ffn_case(
        "moeFfn_moonlight", 702,
        router="sigmoid", norm_topk=True, routed_scaling_factor=2.446,
        n_group=None, topk_group=None, selection_bias=True, use_bias=True,
    ),
    make_ffn_case(
        "moeFfn_softmax_default", 703,
        router="softmax", norm_topk=True, routed_scaling_factor=1.0,
        n_group=None, topk_group=None, selection_bias=False, use_bias=False,
    ),
]

print(json.dumps({"route_cases": route_cases, "ffn_cases": ffn_cases}))
`;

const fixture = JSON.parse(
  execFileSync("python3", ["-c", PY_SCRIPT], { encoding: "utf-8", maxBuffer: 64 * 1024 * 1024 }),
) as PyFixture;

function assertAllClose(actual: ArrayLike<number>, expected: readonly number[], atol: number, label: string): void {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  let maxDiff = 0;
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    if (diff > maxDiff) maxDiff = diff;
    assert.ok(
      Number.isFinite(actual[i]) && diff <= atol,
      `${label}[${i}]: actual=${actual[i]} expected=${expected[i]} diff=${diff} > ${atol}`,
    );
  }
}

// ---- 1. Direct Python parity for topkRouteCpu across DeepSeek-V3, Moonlight, and Softmax cases
for (const c of fixture.route_cases) {
  const opts: MoeRouteOptions = {
    routerAct: c.router_act,
    routerBias: c.router_bias ? Float32Array.from(c.router_bias) : null,
    selectionBias: c.selection_bias,
    normTopK: c.norm_topk_prob,
    routedScalingFactor: c.routed_scaling_factor,
    nGroup: c.n_group,
    topkGroup: c.topk_group,
  };
  const res = topkRouteCpu(Float32Array.from(c.x), Float32Array.from(c.rw), c.n_experts, c.top_k, opts);
  assert.deepEqual(Array.from(res.indices), c.expected_indices, `${c.name}: indices mismatch`);
  assertAllClose(res.weights, c.expected_weights, 1e-5, `${c.name}: weights`);
}

// ---- 2. Selection-only bias does NOT alter unbiased output weights
{
  const logits = Float32Array.from([0.8, 0.4, -0.2, 0.0]);
  const bias = Float32Array.from([0.0, 0.0, 10.0, 0.0]);
  const res = routeMoeLogitsCpu(logits, 1, {
    routerAct: "sigmoid",
    routerBias: bias,
    selectionBias: true,
    normTopK: false,
    routedScalingFactor: 2.5,
  });
  assert.deepEqual(Array.from(res.indices), [2], "selection_bias must steer selection to expert 2");
  const expectedUnbiased = (1 / (1 + Math.exp(0.2))) * 2.5;
  assert.ok(
    Math.abs(res.weights[0] - expectedUnbiased) < 1e-5,
    `expected unbiased weight ${expectedUnbiased}, got ${res.weights[0]}`,
  );
}

// ---- 3. Deterministic lowest-index tie-breaking for groups and experts
{
  // 4 groups of 2 experts, all identical scores -> groups 0, 1 win; experts 0, 1, 2 win
  const tiedScores = Float32Array.from([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
  const masked = groupMaskScoresCpu(tiedScores, 4, 2, true);
  assert.deepEqual(Array.from(masked.slice(0, 4)), [0.5, 0.5, 0.5, 0.5]);
  for (let i = 4; i < 8; i++) assert.equal(masked[i], -Infinity);

  const tiedLogits = Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0]);
  const res = routeMoeLogitsCpu(tiedLogits, 3, {
    routerAct: "sigmoid",
    nGroup: 4,
    topkGroup: 2,
    normTopK: true,
    routedScalingFactor: 2.5,
  });
  assert.deepEqual(Array.from(res.indices), [0, 1, 2]);
  assertAllClose(res.weights, [2.5 / 3, 2.5 / 3, 2.5 / 3], 1e-5, "tied weights");
}

// ---- 4. moeFfn end-to-end synthetic forward pass parity with Python shared_routed_moe_forward
function runSyntheticMoeFfn(c: PyFfnCase): Float32Array {
  const buffer = new ArrayBuffer(2 * 1024 * 1024);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);
  const u16 = new Uint16Array(buffer);
  let cursor = 0;
  const room: Room = {
    alloc(bytes: number) {
      const aligned = (bytes + 3) & ~3;
      const offset = cursor;
      cursor += aligned;
      assert.ok(cursor <= buffer.byteLength, "synthetic room overflow");
      return offset;
    },
    get F() {
      return f32;
    },
    get U() {
      return u8;
    },
    get H() {
      return u16;
    },
  };

  const allocFloats = (vals: readonly number[]): number => {
    const addr = room.alloc(vals.length * 4);
    f32.set(vals, addr / 4);
    return addr;
  };

  const xAddr = room.alloc(c.dim * 4);
  const xbAddr = allocFloats(c.x);
  const xb2Addr = room.alloc(c.dim * 4);
  const hbAddr = room.alloc(Math.max(c.expert_dim, c.shared_dim) * 4);
  const hb2Addr = room.alloc(Math.max(c.expert_dim, c.shared_dim) * 4);
  const moeLogitsAddr = room.alloc(c.experts * 4);
  const moeOutAddr = room.alloc(c.dim * 4);

  const routerAddr = allocFloats(c.router_w);
  const routerBiasAddr = c.router_bias ? allocFloats(c.router_bias) : 0;

  type SyntheticHeld = Held & { readonly data: Float32Array; readonly stride: number };
  const makeHeld = (vals: readonly number[], rows: number, n: number): SyntheticHeld => ({
    rows,
    n,
    kind: "f32",
    job: 0,
    ready: null,
    layer: () => [0],
    data: Float32Array.from(vals),
    stride: rows * n,
  });

  const matrices: Record<string, SyntheticHeld> = {
    moe_w1: makeHeld(c.w1, c.expert_dim, c.dim),
    moe_w2: makeHeld(c.w2, c.dim, c.expert_dim),
    moe_w3: makeHeld(c.w3, c.expert_dim, c.dim),
    moe_shared_w1: makeHeld(c.sw1, c.shared_dim, c.dim),
    moe_shared_w2: makeHeld(c.sw2, c.dim, c.shared_dim),
    moe_shared_w3: makeHeld(c.sw3, c.shared_dim, c.dim),
  };

  const floatMap: Record<string, number> = {
    moe_router: routerAddr,
    ...(routerBiasAddr ? { moe_router_bias: routerBiasAddr } : {}),
  };

  const k = {
    mul_mat_vec_f32(outAddr: number, inAddr: number, matAddr: number, cols: number, _unused: number, rows: number) {
      const o = outAddr / 4;
      const xOff = inAddr / 4;
      const mOff = matAddr / 4;
      for (let r = 0; r < rows; r++) {
        let acc = 0;
        const row = mOff + r * cols;
        for (let col = 0; col < cols; col++) acc += f32[row + col] * f32[xOff + col];
        f32[o + r] = Math.fround(acc);
      }
    },
    swiglu(outAddr: number, gateAddr: number, upAddr: number, len: number) {
      const o = outAddr / 4;
      const g = gateAddr / 4;
      const u = upAddr / 4;
      for (let i = 0; i < len; i++) {
        const gv = f32[g + i];
        const neg = Math.max(-80, Math.min(80, -gv));
        const silu = gv / (1 + Math.exp(neg));
        f32[o + i] = Math.fround(silu * f32[u + i]);
      }
    },
    add(dstAddr: number, srcAddr: number, len: number) {
      const d = dstAddr / 4;
      const s = srcAddr / 4;
      for (let i = 0; i < len; i++) f32[d + i] = Math.fround(f32[d + i] + f32[s + i]);
    },
  } as unknown as Core["k"];

  const matmuls: Core["matmuls"] = (inAddr, count, ops) => {
    for (let t = 0; t < count; t++) {
      const xOff = (inAddr + t * c.dim * 4) / 4;
      for (const [m, outBase, stride, slice] of ops) {
        const sh = m as SyntheticHeld;
        const oOff = (outBase + t * stride) / 4;
        const mBase = slice * sh.stride;
        for (let r = 0; r < sh.rows; r++) {
          let acc = 0;
          const row = mBase + r * sh.n;
          for (let col = 0; col < sh.n; col++) acc += sh.data[row + col] * f32[xOff + col];
          f32[oOff + r] = Math.fround(acc);
        }
      }
    }
  };

  const sizes: Sizes = {
    dim: c.dim,
    hidden: c.expert_dim,
    heads: 2,
    kvHeads: 2,
    seqLen: 16,
    kinds: ["attention"],
    widths: { q: c.dim, kv: c.dim, linear: null, rotated: [c.dim] },
    gate: false,
    headGate: false,
    numbers: {},
  };

  const moePlan = {
    experts: c.experts,
    top_k: c.top_k,
    shared: 1,
    expert_dim: c.expert_dim,
    shared_dim: c.shared_dim,
    norm_topk: c.norm_topk,
    ...(c.router === "sigmoid" ? { router: "sigmoid" as const } : {}),
    ...(c.routed_scaling_factor !== 1 ? { routed_scaling_factor: c.routed_scaling_factor } : {}),
    ...(c.n_group !== null ? { n_group: c.n_group } : {}),
    ...(c.topk_group !== null ? { topk_group: c.topk_group } : {}),
    ...(c.selection_bias ? { selection_bias: true } : {}),
  };

  const core = {
    plan: { dim: c.dim, hidden_dim: c.expert_dim, activation: "silu", moe: moePlan } as Core["plan"],
    sizes,
    eps: 1e-6,
    k,
    room,
    floats: (name: string) => floatMap[name] ?? 0,
    matrix: (name: string) => matrices[name] ?? null,
    at: {
      x: xAddr,
      xb: xbAddr,
      xb2: xb2Addr,
      hb: hbAddr,
      hb2: hb2Addr,
      moeLogits: moeLogitsAddr,
      moeOut: moeOutAddr,
    },
    S: c.dim * 4,
    matmuls,
    phase: () => {},
    cache: {} as Core["cache"],
  } satisfies Core;

  const ffn = moeFfn(core);
  ffn(0, 1);
  return f32.slice(xAddr / 4, xAddr / 4 + c.dim);
}

for (const fc of fixture.ffn_cases) {
  const actual = runSyntheticMoeFfn(fc);
  assertAllClose(actual, fc.expected_out, 1e-4, `${fc.name}: output`);
}

// ---- 5. Input validation error checks
{
  const logits = Float32Array.from([0.1, 0.2, 0.3, 0.4]);
  assert.throws(() => routeMoeLogitsCpu(logits, 0), /topK/);
  assert.throws(() => routeMoeLogitsCpu(logits, -1), /topK/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { routedScalingFactor: 0 }), /routedScalingFactor/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { routedScalingFactor: Number.NaN }), /routedScalingFactor/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { nGroup: 3, topkGroup: 1 }), /divisible/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { nGroup: 2, topkGroup: 3 }), /<= nGroup/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { nGroup: 2 }), /topkGroup/);
  assert.throws(() => routeMoeLogitsCpu(logits, 2, { routerBias: Float32Array.from([0.1, 0.2]) }), /routerBias length/);
  assert.throws(() => routeMoeLogitsCpu(Float32Array.from([0.1, Number.NaN, 0.3, 0.4]), 2), /logits\[1\]/);
}

console.log(
  `forward-moe-deepseek-v3-check: ok (${fixture.route_cases.length} route parity cases, ${fixture.ffn_cases.length} moeFfn parity cases, tie-break + validation checks)`,
);
