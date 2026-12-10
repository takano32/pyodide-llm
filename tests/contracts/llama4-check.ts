// tests/contracts/llama4-check.ts (T960.3.2):
// Verifies CPU/WASM Llama 4 forward path (`src/runtime/forward/llama4.ts`) matches Python NumPy
// reference (`src/python/engine/llama4.py`) across chunk boundaries, NoPE temperature scaling,
// and Shared+Routed MoE, and confirms `llama4_attn` WGSL module registration.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  Llama4KvCacheCpu,
  llama4ForwardStepCpu,
  type Llama4ConfigCpu,
  type Llama4LayerWeightsCpu,
  type Llama4ModelWeightsCpu,
} from "../../src/runtime/forward/llama4.ts";
import { defaultGemvCpu } from "../../src/runtime/forward/mla.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

// 1. Verify WebGPU `llama4_attn` WGSL module is bundled and exposes expected entry/buffers
const wgsl = WGSL_MODULES.llama4_attn;
assert.ok(typeof wgsl === "string" && wgsl.length > 200, "llama4_attn WGSL module missing from wgsl-bundle.ts");
assert.ok(wgsl.includes("struct Llama4AttnParams"), "llama4_attn WGSL missing Llama4AttnParams");
assert.ok(wgsl.includes("is_nope"), "llama4_attn WGSL missing is_nope flag");
assert.ok(wgsl.includes("chunk_size"), "llama4_attn WGSL missing chunk_size parameter");

// 2. Deterministic synthetic Llama 4 model (2 layers: layer 0 = RoPE chunked, layer 1 = NoPE global)
const cfg: Llama4ConfigCpu = {
  dim: 12,
  nLayers: 2,
  nHeads: 4,
  nKvHeads: 2,
  headDim: 4,
  vocabSize: 16,
  maxSeqLen: 16,
  ropeTheta: 500000,
  rmsNormEps: 1e-5,
  attentionChunkSize: 3,
  nopeLayers: [false, true],
  useTemperatureTuning: true,
  floorScale: 2.0,
  attnScale: 0.15,
  useQkNorm: false,
  nExperts: 4,
  topK: 2,
  expertDim: 6,
  sharedDim: 6,
  denseDim: 8,
  moeLayers: [true, true],
  routerAct: "sigmoid",
  normTopkProb: false,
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

const layers: Llama4LayerWeightsCpu[] = [];
for (let l = 0; l < cfg.nLayers; l++) {
  const base = (l + 1) * 100;
  layers.push({
    attNorm: detArray(cfg.dim, base + 1, 0.05).map((v) => 1 + v),
    ffnNorm: detArray(cfg.dim, base + 2, 0.05).map((v) => 1 + v),
    wq: detArray(cfg.nHeads * cfg.headDim * cfg.dim, base + 3),
    wk: detArray(cfg.nKvHeads * cfg.headDim * cfg.dim, base + 4),
    wv: detArray(cfg.nKvHeads * cfg.headDim * cfg.dim, base + 5),
    wo: detArray(cfg.dim * cfg.nHeads * cfg.headDim, base + 6),
    routerWeight: detArray(cfg.nExperts * cfg.dim, base + 7, 0.4),
    expertW1: detArray(cfg.nExperts * cfg.expertDim * cfg.dim, base + 8),
    expertW2: detArray(cfg.nExperts * cfg.dim * cfg.expertDim, base + 9),
    expertW3: detArray(cfg.nExperts * cfg.expertDim * cfg.dim, base + 10),
    sharedW1: detArray(cfg.sharedDim * cfg.dim, base + 11),
    sharedW2: detArray(cfg.dim * cfg.sharedDim, base + 12),
    sharedW3: detArray(cfg.sharedDim * cfg.dim, base + 13),
  });
}

const model: Llama4ModelWeightsCpu = {
  embedTokens: detArray(cfg.vocabSize * cfg.dim, 1, 0.3),
  finalNorm: detArray(cfg.dim, 2, 0.05).map((v) => 1 + v),
  lmHead: detArray(cfg.vocabSize * cfg.dim, 3, 0.2),
  layers,
};

const tokens = [1, 4, 9, 2, 7]; // 5 steps crosses chunk boundary at pos=3 (chunkSize=3)
let gemvCalls = 0;
const countedGemv = (w: Float32Array, inp: Float32Array, r: number, c: number, out: Float32Array) => {
  gemvCalls++;
  defaultGemvCpu(w, inp, r, c, out);
};

const cacheCpu = new Llama4KvCacheCpu(cfg.nLayers, cfg.maxSeqLen, cfg.nKvHeads, cfg.headDim);
const tsOutputs: number[][] = [];
for (let pos = 0; pos < tokens.length; pos++) {
  const logits = llama4ForwardStepCpu(tokens[pos], pos, cfg, model, cacheCpu, countedGemv);
  tsOutputs.push(Array.from(logits));
}
assert.ok(gemvCalls >= tokens.length * cfg.nLayers * 10, `expected pluggable GEMV calls, got ${gemvCalls}`);

// 3. Compare TS/WASM outputs against Python NumPy reference (`engine.llama4.llama4_forward_step`)
const payload = JSON.stringify({
  cfg,
  tokens,
  model: {
    embed_tokens: Array.from(model.embedTokens),
    final_norm: Array.from(model.finalNorm),
    lm_head: Array.from(model.lmHead),
    layers: model.layers.map((ly) => ({
      att_norm: Array.from(ly.attNorm),
      ffn_norm: Array.from(ly.ffnNorm),
      wq: Array.from(ly.wq),
      wk: Array.from(ly.wk),
      wv: Array.from(ly.wv),
      wo: Array.from(ly.wo),
      router_weight: Array.from(ly.routerWeight ?? []),
      expert_w1: Array.from(ly.expertW1 ?? []),
      expert_w2: Array.from(ly.expertW2 ?? []),
      expert_w3: Array.from(ly.expertW3 ?? []),
      shared_w1: Array.from(ly.sharedW1 ?? []),
      shared_w2: Array.from(ly.sharedW2 ?? []),
      shared_w3: Array.from(ly.sharedW3 ?? []),
    })),
  },
});

const pyScript = `
import json, sys
sys.path.insert(0, "src/python")
import numpy as np
from engine.llama4 import Llama4Config, Llama4KvCache, llama4_forward_step

data = json.loads(sys.stdin.read())
c = data["cfg"]
cfg = Llama4Config(
    dim=c["dim"], n_layers=c["nLayers"], n_heads=c["nHeads"], n_kv_heads=c["nKvHeads"],
    head_dim=c["headDim"], vocab_size=c["vocabSize"], max_seq_len=c["maxSeqLen"],
    rope_theta=c["ropeTheta"], rms_norm_eps=c["rmsNormEps"],
    attention_chunk_size=c["attentionChunkSize"], nope_layers=tuple(c["nopeLayers"]),
    use_temperature_tuning=c["useTemperatureTuning"], floor_scale=c["floorScale"],
    attn_scale=c["attnScale"], use_qk_norm=c["useQkNorm"],
    n_experts=c["nExperts"], top_k=c["topK"], expert_dim=c["expertDim"],
    shared_dim=c["sharedDim"], dense_dim=c["denseDim"], moe_layers=tuple(c["moeLayers"]),
    router_act=c["routerAct"], norm_topk_prob=c["normTopkProb"],
)
m = data["model"]
layers = []
for ly in m["layers"]:
    layers.append({
        "att_norm": np.array(ly["att_norm"], dtype=np.float32).reshape(cfg.dim),
        "ffn_norm": np.array(ly["ffn_norm"], dtype=np.float32).reshape(cfg.dim),
        "wq": np.array(ly["wq"], dtype=np.float32).reshape(cfg.n_heads * cfg.head_dim, cfg.dim),
        "wk": np.array(ly["wk"], dtype=np.float32).reshape(cfg.n_kv_heads * cfg.head_dim, cfg.dim),
        "wv": np.array(ly["wv"], dtype=np.float32).reshape(cfg.n_kv_heads * cfg.head_dim, cfg.dim),
        "wo": np.array(ly["wo"], dtype=np.float32).reshape(cfg.dim, cfg.n_heads * cfg.head_dim),
        "router_weight": np.array(ly["router_weight"], dtype=np.float32).reshape(cfg.n_experts, cfg.dim),
        "expert_w1": np.array(ly["expert_w1"], dtype=np.float32).reshape(cfg.n_experts, cfg.expert_dim, cfg.dim),
        "expert_w2": np.array(ly["expert_w2"], dtype=np.float32).reshape(cfg.n_experts, cfg.dim, cfg.expert_dim),
        "expert_w3": np.array(ly["expert_w3"], dtype=np.float32).reshape(cfg.n_experts, cfg.expert_dim, cfg.dim),
        "shared_w1": np.array(ly["shared_w1"], dtype=np.float32).reshape(cfg.shared_dim, cfg.dim),
        "shared_w2": np.array(ly["shared_w2"], dtype=np.float32).reshape(cfg.dim, cfg.shared_dim),
        "shared_w3": np.array(ly["shared_w3"], dtype=np.float32).reshape(cfg.shared_dim, cfg.dim),
    })
weights = {
    "embed_tokens": np.array(m["embed_tokens"], dtype=np.float32).reshape(cfg.vocab_size, cfg.dim),
    "final_norm": np.array(m["final_norm"], dtype=np.float32).reshape(cfg.dim),
    "lm_head": np.array(m["lm_head"], dtype=np.float32).reshape(cfg.vocab_size, cfg.dim),
    "layers": layers,
}
cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
outs = [llama4_forward_step(tok, pos, cfg, weights, cache).tolist() for pos, tok in enumerate(data["tokens"])]
print(json.dumps(outs))
`;

const pyOut = execFileSync("python3", ["-c", pyScript], { input: payload, encoding: "utf-8" }).trim();
const pyOutputs: number[][] = JSON.parse(pyOut);

let maxDiff = 0;
for (let step = 0; step < tokens.length; step++) {
  for (let i = 0; i < cfg.vocabSize; i++) {
    const diff = Math.abs(tsOutputs[step][i] - pyOutputs[step][i]);
    if (diff > maxDiff) maxDiff = diff;
  }
}
assert.ok(maxDiff < 1e-5, `Llama 4 TS/WASM vs Python NumPy maxDiff ${maxDiff} >= 1e-5`);

console.log(
  `llama4-check: ok (steps=${tokens.length}, layers=${cfg.nLayers}, maxDiff=${maxDiff.toExponential(2)}, gemvCalls=${gemvCalls})`,
);
