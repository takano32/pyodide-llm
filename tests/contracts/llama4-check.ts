// tests/contracts/llama4-check.ts (T960.3.2, T1161):
// Verifies CPU/WASM Llama 4 forward path (`src/runtime/forward/llama4.ts`), Python NumPy
// reference (`src/python/engine/llama4.py`), and `llama4_attn.wgsl` online-softmax kernel
// numerical parity across iRoPE (RoPE vs NoPE), QK RMSNorm, Chunked Local Attention isolation,
// NoPE long-context temperature scaling, and Shared+Routed MoE (sigmoid/softmax) + Dense layers.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  Llama4KvCacheCpu,
  chunkedAttentionStart,
  llama4ForwardStepCpu,
  llama4LayerForwardStepCpu,
  nopeTemperatureScale,
  type Llama4ConfigCpu,
  type Llama4LayerWeightsCpu,
  type Llama4ModelWeightsCpu,
} from "../../src/runtime/forward/llama4.ts";
import { defaultGemvCpu } from "../../src/runtime/forward/mla.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

// 1. Verify WebGPU `llama4_attn` WGSL module contract
const wgsl = WGSL_MODULES.llama4_attn;
assert.ok(typeof wgsl === "string" && wgsl.length > 200, "llama4_attn WGSL module missing from wgsl-bundle.ts");
for (const token of [
  "struct Llama4AttnParams",
  "is_nope",
  "chunk_size",
  "@binding(0)",
  "@binding(1)",
  "@binding(2)",
  "@binding(3)",
  "@binding(4)",
  "select(0.0, 1.0 / sum_exp, sum_exp > 0.0)",
]) {
  assert.ok(wgsl.includes(token), `llama4_attn WGSL missing expected contract token: ${token}`);
}

function detArray(n: number, seed: number, scale = 0.2): Float32Array {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
  }
  return out;
}

function buildSyntheticModel(cfg: Llama4ConfigCpu, seedOffset = 0): Llama4ModelWeightsCpu {
  const layers: Llama4LayerWeightsCpu[] = [];
  for (let l = 0; l < cfg.nLayers; l++) {
    const base = (l + 1 + seedOffset) * 100;
    const isMoe = cfg.moeLayers[l];
    layers.push({
      attNorm: detArray(cfg.dim, base + 1, 0.05).map((v) => 1 + v),
      ffnNorm: detArray(cfg.dim, base + 2, 0.05).map((v) => 1 + v),
      wq: detArray(cfg.nHeads * cfg.headDim * cfg.dim, base + 3),
      wk: detArray(cfg.nKvHeads * cfg.headDim * cfg.dim, base + 4),
      wv: detArray(cfg.nKvHeads * cfg.headDim * cfg.dim, base + 5),
      wo: detArray(cfg.dim * cfg.nHeads * cfg.headDim, base + 6),
      ...(isMoe
        ? {
            routerWeight: detArray(cfg.nExperts * cfg.dim, base + 7, 0.4),
            expertW1: detArray(cfg.nExperts * cfg.expertDim * cfg.dim, base + 8),
            expertW2: detArray(cfg.nExperts * cfg.dim * cfg.expertDim, base + 9),
            expertW3: detArray(cfg.nExperts * cfg.expertDim * cfg.dim, base + 10),
            sharedW1: detArray(cfg.sharedDim * cfg.dim, base + 11),
            sharedW2: detArray(cfg.dim * cfg.sharedDim, base + 12),
            sharedW3: detArray(cfg.sharedDim * cfg.dim, base + 13),
          }
        : {
            w1: detArray(cfg.denseDim * cfg.dim, base + 14),
            w2: detArray(cfg.dim * cfg.denseDim, base + 15),
            w3: detArray(cfg.denseDim * cfg.dim, base + 16),
          }),
    });
  }
  return {
    embedTokens: detArray(cfg.vocabSize * cfg.dim, 1 + seedOffset, 0.3),
    finalNorm: detArray(cfg.dim, 2 + seedOffset, 0.05).map((v) => 1 + v),
    lmHead: detArray(cfg.vocabSize * cfg.dim, 3 + seedOffset, 0.2),
    layers,
  };
}

function runPythonReference(
  cfg: Llama4ConfigCpu,
  model: Llama4ModelWeightsCpu,
  tokens: number[],
): number[][] {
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
        ...(ly.routerWeight
          ? {
              router_weight: Array.from(ly.routerWeight),
              expert_w1: Array.from(ly.expertW1 ?? []),
              expert_w2: Array.from(ly.expertW2 ?? []),
              expert_w3: Array.from(ly.expertW3 ?? []),
              shared_w1: Array.from(ly.sharedW1 ?? []),
              shared_w2: Array.from(ly.sharedW2 ?? []),
              shared_w3: Array.from(ly.sharedW3 ?? []),
            }
          : {
              w1: Array.from(ly.w1 ?? []),
              w2: Array.from(ly.w2 ?? []),
              w3: Array.from(ly.w3 ?? []),
            }),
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
for idx, ly in enumerate(m["layers"]):
    entry = {
        "att_norm": np.array(ly["att_norm"], dtype=np.float32).reshape(cfg.dim),
        "ffn_norm": np.array(ly["ffn_norm"], dtype=np.float32).reshape(cfg.dim),
        "wq": np.array(ly["wq"], dtype=np.float32).reshape(cfg.n_heads * cfg.head_dim, cfg.dim),
        "wk": np.array(ly["wk"], dtype=np.float32).reshape(cfg.n_kv_heads * cfg.head_dim, cfg.dim),
        "wv": np.array(ly["wv"], dtype=np.float32).reshape(cfg.n_kv_heads * cfg.head_dim, cfg.dim),
        "wo": np.array(ly["wo"], dtype=np.float32).reshape(cfg.dim, cfg.n_heads * cfg.head_dim),
    }
    if cfg.moe_layers[idx]:
        entry.update({
            "router_weight": np.array(ly["router_weight"], dtype=np.float32).reshape(cfg.n_experts, cfg.dim),
            "expert_w1": np.array(ly["expert_w1"], dtype=np.float32).reshape(cfg.n_experts, cfg.expert_dim, cfg.dim),
            "expert_w2": np.array(ly["expert_w2"], dtype=np.float32).reshape(cfg.n_experts, cfg.dim, cfg.expert_dim),
            "expert_w3": np.array(ly["expert_w3"], dtype=np.float32).reshape(cfg.n_experts, cfg.expert_dim, cfg.dim),
            "shared_w1": np.array(ly["shared_w1"], dtype=np.float32).reshape(cfg.shared_dim, cfg.dim),
            "shared_w2": np.array(ly["shared_w2"], dtype=np.float32).reshape(cfg.dim, cfg.shared_dim),
            "shared_w3": np.array(ly["shared_w3"], dtype=np.float32).reshape(cfg.shared_dim, cfg.dim),
        })
    else:
        entry.update({
            "w1": np.array(ly["w1"], dtype=np.float32).reshape(cfg.dense_dim, cfg.dim),
            "w2": np.array(ly["w2"], dtype=np.float32).reshape(cfg.dim, cfg.dense_dim),
            "w3": np.array(ly["w3"], dtype=np.float32).reshape(cfg.dense_dim, cfg.dim),
        })
    layers.append(entry)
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
  return JSON.parse(pyOut);
}

function compareParity(name: string, cfg: Llama4ConfigCpu, tokens: number[], seedOffset: number) {
  const model = buildSyntheticModel(cfg, seedOffset);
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
  const pyOutputs = runPythonReference(cfg, model, tokens);
  let maxDiff = 0;
  for (let step = 0; step < tokens.length; step++) {
    for (let i = 0; i < cfg.vocabSize; i++) {
      const diff = Math.abs(tsOutputs[step][i] - pyOutputs[step][i]);
      if (diff > maxDiff) maxDiff = diff;
    }
  }
  assert.ok(maxDiff < 1e-5, `${name}: TS/WASM vs Python NumPy maxDiff ${maxDiff} >= 1e-5`);
  return { maxDiff, gemvCalls, model, cacheCpu };
}

// 2. Case A: 2-layer sigmoid MoE (RoPE chunked + NoPE global) across 4 chunks (10 steps)
const tokens10 = [1, 4, 9, 2, 7, 11, 0, 5, 13, 3];
const cfgA: Llama4ConfigCpu = {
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
const resA = compareParity("caseA-sigmoid-moe", cfgA, tokens10, 0);

// 3. Case B: 4-layer hybrid Dense+MoE, QK RMSNorm on RoPE, softmax router + normTopkProb
const cfgB: Llama4ConfigCpu = {
  dim: 12,
  nLayers: 4,
  nHeads: 4,
  nKvHeads: 2,
  headDim: 4,
  vocabSize: 16,
  maxSeqLen: 16,
  ropeTheta: 500000,
  rmsNormEps: 1e-5,
  attentionChunkSize: 3,
  nopeLayers: [false, false, true, true],
  useTemperatureTuning: true,
  floorScale: 3.0,
  attnScale: 0.12,
  useQkNorm: true,
  nExperts: 4,
  topK: 2,
  expertDim: 6,
  sharedDim: 6,
  denseDim: 8,
  moeLayers: [false, true, false, true],
  routerAct: "softmax",
  normTopkProb: true,
};
const resB = compareParity("caseB-hybrid-qknorm-softmax", cfgB, tokens10, 20);

// 4. Case C: Chunked Local Attention isolation vs NoPE global visibility
{
  const cache1 = new Llama4KvCacheCpu(cfgA.nLayers, cfgA.maxSeqLen, cfgA.nKvHeads, cfgA.headDim);
  const cache2 = new Llama4KvCacheCpu(cfgA.nLayers, cfgA.maxSeqLen, cfgA.nKvHeads, cfgA.headDim);
  for (let pos = 0; pos < 6; pos++) {
    llama4ForwardStepCpu(tokens10[pos], pos, cfgA, resA.model, cache1);
    llama4ForwardStepCpu(tokens10[pos], pos, cfgA, resA.model, cache2);
  }
  // Mutate strictly prior chunks (pos 0..5) in cache2 before evaluating pos=6 (chunkStart=6)
  for (let l = 0; l < cfgA.nLayers; l++) {
    for (let p = 0; p < 6; p++) {
      for (let h = 0; h < cfgA.nKvHeads; h++) {
        const off = cache2.offset(l, p, h);
        for (let d = 0; d < cfgA.headDim; d++) {
          cache2.k[off + d] += 3.5;
          cache2.v[off + d] -= 2.25;
        }
      }
    }
  }
  const xIn = new Float32Array(resA.model.embedTokens.subarray(tokens10[6] * cfgA.dim, (tokens10[6] + 1) * cfgA.dim));
  const ropeOut1 = llama4LayerForwardStepCpu(xIn, 6, 0, cfgA, resA.model.layers[0], cache1);
  const ropeOut2 = llama4LayerForwardStepCpu(xIn, 6, 0, cfgA, resA.model.layers[0], cache2);
  let ropeDiff = 0;
  for (let i = 0; i < cfgA.dim; i++) ropeDiff = Math.max(ropeDiff, Math.abs(ropeOut1[i] - ropeOut2[i]));
  assert.equal(ropeDiff, 0, `RoPE chunked layer leaked prior-chunk KV state: diff=${ropeDiff}`);

  const nopeOut1 = llama4LayerForwardStepCpu(ropeOut1, 6, 1, cfgA, resA.model.layers[1], cache1);
  const nopeOut2 = llama4LayerForwardStepCpu(ropeOut2, 6, 1, cfgA, resA.model.layers[1], cache2);
  let nopeDiff = 0;
  for (let i = 0; i < cfgA.dim; i++) nopeDiff = Math.max(nopeDiff, Math.abs(nopeOut1[i] - nopeOut2[i]));
  assert.ok(nopeDiff > 1e-4, `NoPE global layer failed to attend to prior chunks: diff=${nopeDiff}`);
}

// 5. Case D: WGSL `llama4_attn` f32 online-softmax reference parity vs CPU two-pass softmax
function wgslOnlineSoftmaxF32(
  q: Float32Array,
  kCache: Float32Array,
  vCache: Float32Array,
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  pos: number,
  chunkSize: number,
  isNope: boolean,
  floorScale: number,
  attnScale: number,
): Float32Array {
  const f32 = Math.fround;
  const out = new Float32Array(nHeads * headDim);
  const group = Math.floor(nHeads / nKvHeads);
  const temp = isNope
    ? f32(f32(Math.log(f32(Math.floor(f32(pos + 1) / floorScale) + 1))) * f32(attnScale) + 1)
    : 1.0;
  const startPos = isNope ? 0 : chunkedAttentionStart(pos, chunkSize);
  const scale = f32(f32(1 / Math.sqrt(headDim)) * temp);
  for (let h = 0; h < nHeads; h++) {
    const kvH = Math.floor(h / group);
    const qBase = h * headDim;
    let maxScore = f32(-3.402823466e38);
    let sumExp = f32(0);
    for (let t = startPos; t <= pos; t++) {
      const kvBase = (t * nKvHeads + kvH) * headDim;
      let dot = f32(0);
      for (let d = 0; d < headDim; d++) {
        dot = f32(dot + f32(q[qBase + d] * kCache[kvBase + d]));
      }
      const score = f32(dot * scale);
      if (score > maxScore) {
        const rescale = maxScore < -1e30 ? f32(0) : f32(Math.exp(f32(maxScore - score)));
        sumExp = f32(f32(sumExp * rescale) + 1);
        for (let d = 0; d < headDim; d++) {
          out[qBase + d] = f32(f32(out[qBase + d] * rescale) + vCache[kvBase + d]);
        }
        maxScore = score;
      } else {
        const w = f32(Math.exp(f32(score - maxScore)));
        sumExp = f32(sumExp + w);
        for (let d = 0; d < headDim; d++) {
          out[qBase + d] = f32(out[qBase + d] + f32(w * vCache[kvBase + d]));
        }
      }
    }
    const invSum = sumExp > 0 ? f32(1 / sumExp) : f32(0);
    for (let d = 0; d < headDim; d++) out[qBase + d] = f32(out[qBase + d] * invSum);
  }
  return out;
}

{
  const nHeads = 4;
  const nKvHeads = 2;
  const headDim = 8;
  const maxPos = 9;
  const kCache = detArray((maxPos + 1) * nKvHeads * headDim, 701, 0.8);
  const vCache = detArray((maxPos + 1) * nKvHeads * headDim, 702, 0.8);
  let maxWgslDiff = 0;
  for (const isNope of [false, true]) {
    for (let pos = 0; pos <= maxPos; pos++) {
      const q = detArray(nHeads * headDim, 800 + pos, 0.8);
      const wgslOut = wgslOnlineSoftmaxF32(q, kCache, vCache, nHeads, nKvHeads, headDim, pos, 3, isNope, 2.0, 0.15);
      // Two-pass FP64 reference
      const start = isNope ? 0 : chunkedAttentionStart(pos, 3);
      const temp = isNope ? nopeTemperatureScale(pos, 2.0, 0.15) : 1.0;
      const scale = (1 / Math.sqrt(headDim)) * temp;
      const group = nHeads / nKvHeads;
      for (let h = 0; h < nHeads; h++) {
        const kvH = Math.floor(h / group);
        const scores: number[] = [];
        let mx = -Infinity;
        for (let t = start; t <= pos; t++) {
          let dot = 0;
          for (let d = 0; d < headDim; d++) {
            dot += q[h * headDim + d] * kCache[(t * nKvHeads + kvH) * headDim + d];
          }
          const s = dot * scale;
          scores.push(s);
          if (s > mx) mx = s;
        }
        let sum = 0;
        const exps = scores.map((s) => {
          const e = Math.exp(s - mx);
          sum += e;
          return e;
        });
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let idx = 0; idx < exps.length; idx++) {
            acc += (exps[idx] / sum) * vCache[((start + idx) * nKvHeads + kvH) * headDim + d];
          }
          maxWgslDiff = Math.max(maxWgslDiff, Math.abs(wgslOut[h * headDim + d] - acc));
        }
      }
    }
  }
  assert.ok(maxWgslDiff < 1e-6, `WGSL online-softmax f32 parity drift too high: ${maxWgslDiff}`);
  console.log(
    `llama4-check: ok (caseA=${resA.maxDiff.toExponential(2)}, caseB=${resB.maxDiff.toExponential(2)}, wgslOnline=${maxWgslDiff.toExponential(2)}, chunkIsolation=0)`,
  );
}
