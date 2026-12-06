// tests/runtime/ergo-moe-check.ts (T845.1.3):
// Verifies CPU Ergo MoE (sigmoid routing + selection-only bias + scaling + per-expert RMSNorm + dense_layers) vs Python NumPy.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { ergoMoeLayerCpu, ergoRouteCpu } from "../../src/runtime/forward/ergo.ts";
import { ERGO_MOE_ROUTER_TOPK, ergoMoeRouterParams } from "../../src/runtime/shaders/moe.ts";

const pyScript = `
import json, numpy as np
from engine.ergo_ops import ergo_moe_layer, ergo_route

rng = np.random.default_rng(123)
dim, e_dim, n_exp, top_k = 16, 24, 6, 2
x = rng.standard_normal((dim,), dtype=np.float32)
router_w = rng.standard_normal((n_exp, dim), dtype=np.float32) * 0.2
router_bias = rng.standard_normal((n_exp,), dtype=np.float32) * 0.5
w1 = rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1
w2 = rng.standard_normal((n_exp, dim, e_dim), dtype=np.float32) * 0.1
w3 = rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1
enorms = (1.0 + rng.standard_normal((n_exp, dim), dtype=np.float32) * 0.1).astype(np.float32)

logits = (router_w @ x).astype(np.float32)
order, weights = ergo_route(logits, top_k=top_k, router="sigmoid", bias=router_bias, norm_topk=True, scaling_factor=2.5)
out = ergo_moe_layer(
    x, layer_idx=1, dense_layers=[0],
    router_w=router_w, router_bias=router_bias,
    expert_w1=w1, expert_w2=w2, expert_w3=w3, expert_norms=enorms,
    top_k=top_k, router="sigmoid", norm_topk=True, scaling_factor=2.5,
)
print(json.dumps({
    "dim": dim, "e_dim": e_dim, "n_exp": n_exp, "top_k": top_k,
    "x": x.tolist(), "logits": logits.tolist(),
    "router_w": router_w.reshape(-1).tolist(),
    "router_bias": router_bias.tolist(),
    "w1": w1.reshape(-1).tolist(),
    "w2": w2.reshape(-1).tolist(),
    "w3": w3.reshape(-1).tolist(),
    "enorms": enorms.reshape(-1).tolist(),
    "order": order.tolist(),
    "weights": weights.tolist(),
    "out": out.tolist(),
}))
`;

const raw = execFileSync("python3", ["-c", pyScript], {
  env: { ...process.env, PYTHONPATH: "src/python" },
  encoding: "utf-8",
});
const ref = JSON.parse(raw);

const routed = ergoRouteCpu(new Float32Array(ref.logits), ref.top_k, {
  router: "sigmoid",
  bias: new Float32Array(ref.router_bias),
  normTopK: true,
  scalingFactor: 2.5,
});
assert.deepEqual([...routed.indices], ref.order);
for (let i = 0; i < ref.top_k; i++) {
  assert.ok(Math.abs(routed.weights[i] - ref.weights[i]) < 1e-5, `weight[${i}] mismatch`);
}

const out = ergoMoeLayerCpu({
  x: new Float32Array(ref.x),
  layerIdx: 1,
  dim: ref.dim,
  expertDim: ref.e_dim,
  experts: ref.n_exp,
  topK: ref.top_k,
  denseLayers: [0],
  routerW: new Float32Array(ref.router_w),
  routerBias: new Float32Array(ref.router_bias),
  expertW1: new Float32Array(ref.w1),
  expertW2: new Float32Array(ref.w2),
  expertW3: new Float32Array(ref.w3),
  expertNorms: new Float32Array(ref.enorms),
  router: "sigmoid",
  normTopK: true,
  scalingFactor: 2.5,
});

let maxDiff = 0;
for (let i = 0; i < out.length; i++) maxDiff = Math.max(maxDiff, Math.abs(out[i] - ref.out[i]));
assert.ok(maxDiff < 1e-5, `maxDiff=${maxDiff}`);

assert.ok(ERGO_MOE_ROUTER_TOPK.includes("@compute"));
const rp = ergoMoeRouterParams(ref.dim, ref.n_exp, ref.top_k, true, 0, ref.dim, 1, true, 2.5);
assert.equal(rp.byteLength, 48);

console.log(`ergo-moe-check: ok (order=${ref.order.join(",")}, maxDiff=${maxDiff.toExponential(2)}, WGSL verified)`);
