// tests/contracts/mla-check.ts (T957.3.2):
// Verifies CPU/WASM MLA forward path (`src/runtime/forward/mla.ts`) matches Python NumPy reference
// (`src/python/engine/mla.py`), confirms pluggable GEMV hook invocation, checks `mla_attn` WGSL bundle
// registration, and verifies compressed KV memory reduction vs GQA.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  MlaCompressedCacheCpu,
  defaultGemvCpu,
  mlaForwardStepCpu,
  type MlaConfigCpu,
  type MlaWeightsCpu,
} from "../../src/runtime/forward/mla.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

// 1. Verify WebGPU `mla_attn` WGSL module is bundled and exposes expected entry/buffers
const mlaWgsl = WGSL_MODULES.mla_attn;
assert.ok(typeof mlaWgsl === "string" && mlaWgsl.length > 200, "mla_attn WGSL module missing from wgsl-bundle.ts");
assert.ok(mlaWgsl.includes("struct MlaAttnParams"), "mla_attn WGSL missing MlaAttnParams");
assert.ok(mlaWgsl.includes("mla_kv_cache"), "mla_attn WGSL missing compressed KV cache binding");

// 2. Deterministic weights & inputs shared with Python NumPy reference
const cfg: MlaConfigCpu = {
  dim: 16,
  nHeads: 2,
  kvLoraRank: 6,
  qkNopeHeadDim: 4,
  qkRopeHeadDim: 4,
  vHeadDim: 4,
  qLoraRank: 8,
  ropeTheta: 10000,
  rmsNormEps: 1e-6,
};

function detArray(n: number, seed: number, scale = 0.2): Float32Array {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
  }
  return out;
}

const qkHeadDim = cfg.qkNopeHeadDim + cfg.qkRopeHeadDim;
const weights: MlaWeightsCpu = {
  wDq: detArray(8 * cfg.dim, 1),
  qANorm: detArray(8, 2, 0.1).map((v) => 1 + v),
  wUq: detArray(cfg.nHeads * qkHeadDim * 8, 3),
  wDkv: detArray(cfg.kvLoraRank * cfg.dim, 4),
  wKr: detArray(cfg.qkRopeHeadDim * cfg.dim, 5),
  kvANorm: detArray(cfg.kvLoraRank, 6, 0.1).map((v) => 1 + v),
  wUk: detArray(cfg.nHeads * cfg.qkNopeHeadDim * cfg.kvLoraRank, 7),
  wUv: detArray(cfg.nHeads * cfg.vHeadDim * cfg.kvLoraRank, 8),
  wO: detArray(cfg.dim * cfg.nHeads * cfg.vHeadDim, 9),
};

const steps = [detArray(cfg.dim, 100, 1.0), detArray(cfg.dim, 200, 1.0), detArray(cfg.dim, 300, 1.0)];

let gemvCalls = 0;
const countedGemv = (w: Float32Array, inp: Float32Array, r: number, c: number, out: Float32Array) => {
  gemvCalls++;
  defaultGemvCpu(w, inp, r, c, out);
};

const cacheCpu = new MlaCompressedCacheCpu(1, 8, cfg.kvLoraRank, cfg.qkRopeHeadDim);
const tsOutputs: number[][] = [];
for (let pos = 0; pos < steps.length; pos++) {
  const y = mlaForwardStepCpu(steps[pos], pos, 0, cfg, weights, cacheCpu, countedGemv);
  tsOutputs.push(Array.from(y));
}
assert.ok(gemvCalls >= steps.length * 6, `expected pluggable GEMV hook calls, got ${gemvCalls}`);

// 3. Compare TS/WASM outputs against Python NumPy reference (`engine.mla.mla_forward_step`)
const payload = JSON.stringify({
  cfg,
  weights: {
    w_dq: Array.from(weights.wDq ?? []),
    q_a_norm: Array.from(weights.qANorm ?? []),
    w_uq: Array.from(weights.wUq ?? []),
    w_dkv: Array.from(weights.wDkv),
    w_kr: Array.from(weights.wKr),
    kv_a_norm: Array.from(weights.kvANorm),
    w_uk: Array.from(weights.wUk),
    w_uv: Array.from(weights.wUv),
    w_o: Array.from(weights.wO),
  },
  steps: steps.map((s) => Array.from(s)),
});

const pyScript = `
import json, sys
sys.path.insert(0, "src/python")
import numpy as np
from engine.mla import MlaCompressedKvCache, MlaConfig, mla_forward_step

data = json.loads(sys.stdin.read())
c = data["cfg"]
cfg = MlaConfig(
    dim=c["dim"], n_heads=c["nHeads"], kv_lora_rank=c["kvLoraRank"],
    qk_nope_head_dim=c["qkNopeHeadDim"], qk_rope_head_dim=c["qkRopeHeadDim"],
    v_head_dim=c["vHeadDim"], q_lora_rank=c["qLoraRank"],
    rope_theta=c["ropeTheta"], rms_norm_eps=c["rmsNormEps"], max_seq_len=8,
)
w = data["weights"]
qk_head = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
weights = {
    "w_dq": np.array(w["w_dq"], dtype=np.float32).reshape(cfg.q_lora_rank, cfg.dim),
    "q_a_norm": np.array(w["q_a_norm"], dtype=np.float32).reshape(cfg.q_lora_rank),
    "w_uq": np.array(w["w_uq"], dtype=np.float32).reshape(cfg.n_heads * qk_head, cfg.q_lora_rank),
    "w_dkv": np.array(w["w_dkv"], dtype=np.float32).reshape(cfg.kv_lora_rank, cfg.dim),
    "w_kr": np.array(w["w_kr"], dtype=np.float32).reshape(cfg.qk_rope_head_dim, cfg.dim),
    "kv_a_norm": np.array(w["kv_a_norm"], dtype=np.float32).reshape(cfg.kv_lora_rank),
    "w_uk": np.array(w["w_uk"], dtype=np.float32).reshape(cfg.n_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank),
    "w_uv": np.array(w["w_uv"], dtype=np.float32).reshape(cfg.n_heads, cfg.v_head_dim, cfg.kv_lora_rank),
    "w_o": np.array(w["w_o"], dtype=np.float32).reshape(cfg.dim, cfg.n_heads * cfg.v_head_dim),
}
cache = MlaCompressedKvCache(1, 8, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
outs = []
for pos, x_list in enumerate(data["steps"]):
    y = mla_forward_step(np.array(x_list, dtype=np.float32), pos, 0, cfg, weights, cache, absorbed=False)
    outs.append([float(v) for v in y.tolist()])
print(json.dumps(outs))
`;

const pyRaw = execFileSync("python3", ["-c", pyScript], { input: payload, encoding: "utf8" });
const pyOutputs = JSON.parse(pyRaw) as number[][];

let maxDiff = 0;
for (let pos = 0; pos < tsOutputs.length; pos++) {
  for (let i = 0; i < cfg.dim; i++) {
    const diff = Math.abs(tsOutputs[pos][i] - pyOutputs[pos][i]);
    if (diff > maxDiff) maxDiff = diff;
  }
}
assert.ok(maxDiff < 1e-4, `TS/WASM MLA diverged from Python NumPy reference: maxDiff=${maxDiff}`);

// 4. Verify KV memory reduction ratio
const deepseekCache = new MlaCompressedCacheCpu(60, 4096, 512, 64);
const reduction = deepseekCache.compressionRatio(8, 128);
assert.ok(reduction > 0.71, `expected >71% KV reduction vs 8-head GQA, got ${(reduction * 100).toFixed(2)}%`);

console.log(
  `mla-check: ok (3-step TS/WASM vs Python NumPy maxDiff=${maxDiff.toExponential(2)}, ` +
    `gemvCalls=${gemvCalls}, GQA KV reduction=${(reduction * 100).toFixed(2)}%, mla_attn WGSL verified)`,
);
