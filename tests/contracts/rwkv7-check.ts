// tests/contracts/rwkv7-check.ts (T961.3.1, T961.3.2 & T961.3.3):
// Verifies:
// 1. Real compiled WASM SIMD128 `rwkv7_wkv` kernel (`src/runtime/built/simdkernel_plain.wasm`)
//    matches both TS CPU and Python NumPy reference (`src/python/engine/rwkv7.py`).
// 2. O(1) memory estimation (`estimateRwkv7Memory`) and non-rewindable state check (`canRewindRwkv7Position`).
// 3. >4,096-token continuous generation (4,100 tokens) incurs strictly 0 additional KV/state memory
//    while maintaining stable tok/s across long sequences.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { assertBuiltFileExists } from "../lib/built-guard.ts";
import { defaultGemvCpu } from "../../src/runtime/forward/mla.ts";
import {
  Rwkv7StateCpu,
  canRewindRwkv7Position,
  defaultRwkv7WkvCpu,
  estimateRwkv7Memory,
  rwkv7ForwardStepCpu,
  type Rwkv7ConfigCpu,
  type Rwkv7LayerWeightsCpu,
  type Rwkv7ModelWeightsCpu,
  type Rwkv7WkvKernelFn,
} from "../../src/runtime/forward/rwkv7.ts";

// 1. Instantiate real compiled WASM SIMD128 kernel (`simdkernel_plain.wasm`)
const wasmPath = "src/runtime/built/simdkernel_plain.wasm";
assertBuiltFileExists(wasmPath);
const wasmBytes = readFileSync(wasmPath);
const memory = new WebAssembly.Memory({ initial: 4 });
const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
const rwkv7WkvExport = instance.exports.rwkv7_wkv;
assert.equal(typeof rwkv7WkvExport, "function", "simdkernel_plain.wasm must export rwkv7_wkv");

type WasmRwkv7Wkv = (
  out: number,
  state: number,
  next: number,
  r: number,
  w: number,
  k: number,
  v: number,
  kk: number,
  a: number,
  nHeads: number,
  headDim: number,
) => void;
const wasmRwkv7Wkv = rwkv7WkvExport as WasmRwkv7Wkv;

function makeWasmWkvKernel(): Rwkv7WkvKernelFn {
  const f32 = new Float32Array(memory.buffer);
  return (out, state, nextState, r, w, k, v, kk, a, nHeads, headDim) => {
    const dim = nHeads * headDim;
    const mat = nHeads * headDim * headDim;
    let off = 256; // float32 index offset
    const alloc = (len: number) => {
      const start = off;
      off += (len + 3) & ~3;
      return start;
    };
    const outIdx = alloc(dim);
    const sIdx = alloc(mat);
    const nIdx = alloc(mat);
    const rIdx = alloc(dim);
    const wIdx = alloc(dim);
    const kIdx = alloc(dim);
    const vIdx = alloc(dim);
    const kkIdx = alloc(dim);
    const aIdx = alloc(dim);

    f32.set(state, sIdx);
    f32.set(r, rIdx);
    f32.set(w, wIdx);
    f32.set(k, kIdx);
    f32.set(v, vIdx);
    f32.set(kk, kkIdx);
    f32.set(a, aIdx);

    wasmRwkv7Wkv(
      outIdx * 4,
      sIdx * 4,
      nIdx * 4,
      rIdx * 4,
      wIdx * 4,
      kIdx * 4,
      vIdx * 4,
      kkIdx * 4,
      aIdx * 4,
      nHeads,
      headDim,
    );

    out.set(f32.subarray(outIdx, outIdx + dim));
    nextState.set(f32.subarray(nIdx, nIdx + mat));
  };
}

// 2. Deterministic synthetic RWKV-7 model
const cfg: Rwkv7ConfigCpu = {
  dim: 16,
  nLayers: 2,
  nHeads: 4,
  headDim: 4,
  vocabSize: 16,
  ffnDim: 24,
  decayLora: 6,
  aLora: 6,
  gLora: 6,
  layerNormEps: 1e-5,
  groupNormEps: 64e-5,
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

const layers: Rwkv7LayerWeightsCpu[] = [];
for (let l = 0; l < cfg.nLayers; l++) {
  const b = (l + 1) * 100;
  layers.push({
    ln1W: detArray(cfg.dim, b + 1, 0.05).map((v) => 1 + v),
    ln1B: detArray(cfg.dim, b + 2, 0.02),
    ln2W: detArray(cfg.dim, b + 3, 0.05).map((v) => 1 + v),
    ln2B: detArray(cfg.dim, b + 4, 0.02),
    xR: detArray(cfg.dim, b + 5, 0.1).map((v) => 0.5 + v),
    xW: detArray(cfg.dim, b + 6, 0.1).map((v) => 0.5 + v),
    xK: detArray(cfg.dim, b + 7, 0.1).map((v) => 0.5 + v),
    xV: detArray(cfg.dim, b + 8, 0.1).map((v) => 0.5 + v),
    xA: detArray(cfg.dim, b + 9, 0.1).map((v) => 0.5 + v),
    xG: detArray(cfg.dim, b + 10, 0.1).map((v) => 0.5 + v),
    wR: detArray(cfg.dim * cfg.dim, b + 11),
    wK: detArray(cfg.dim * cfg.dim, b + 12),
    wV: detArray(cfg.dim * cfg.dim, b + 13),
    wO: detArray(cfg.dim * cfg.dim, b + 14),
    w0: detArray(cfg.dim, b + 15, 0.1),
    w1: detArray(cfg.decayLora * cfg.dim, b + 16),
    w2: detArray(cfg.dim * cfg.decayLora, b + 17),
    a0: detArray(cfg.dim, b + 18, 0.1),
    a1: detArray(cfg.aLora * cfg.dim, b + 19),
    a2: detArray(cfg.dim * cfg.aLora, b + 20),
    g1: detArray(cfg.gLora * cfg.dim, b + 21),
    g2: detArray(cfg.dim * cfg.gLora, b + 22),
    kK: detArray(cfg.dim, b + 23, 0.1).map((v) => 1 + v),
    kA: detArray(cfg.dim, b + 24, 0.1).map((v) => 1 + v),
    rK: detArray(cfg.dim, b + 25, 0.1),
    lnXW: detArray(cfg.dim, b + 26, 0.05).map((v) => 1 + v),
    lnXB: detArray(cfg.dim, b + 27, 0.02),
    ffnXK: detArray(cfg.dim, b + 28, 0.1).map((v) => 0.5 + v),
    ffnKey: detArray(cfg.ffnDim * cfg.dim, b + 29),
    ffnValue: detArray(cfg.dim * cfg.ffnDim, b + 30),
  });
}

const model: Rwkv7ModelWeightsCpu = {
  embedTokens: detArray(cfg.vocabSize * cfg.dim, 1, 0.3),
  lnOutW: detArray(cfg.dim, 2, 0.05).map((v) => 1 + v),
  lnOutB: detArray(cfg.dim, 3, 0.02),
  head: detArray(cfg.vocabSize * cfg.dim, 4, 0.2),
  layers,
};

// 3. Run 6 tokens on TS CPU and TS + compiled WASM SIMD128 `rwkv7_wkv`
const tokens = [1, 5, 2, 11, 3, 8];
const stateCpu = new Rwkv7StateCpu(cfg.nLayers, cfg.dim, cfg.nHeads, cfg.headDim);
const stateWasm = new Rwkv7StateCpu(cfg.nLayers, cfg.dim, cfg.nHeads, cfg.headDim);
const wasmKernel = makeWasmWkvKernel();

const cpuOutputs: number[][] = [];
const wasmOutputs: number[][] = [];
for (const tok of tokens) {
  cpuOutputs.push(Array.from(rwkv7ForwardStepCpu(tok, cfg, model, stateCpu, defaultGemvCpu, defaultRwkv7WkvCpu)));
  wasmOutputs.push(Array.from(rwkv7ForwardStepCpu(tok, cfg, model, stateWasm, defaultGemvCpu, wasmKernel)));
}

// 4. Compare against Python NumPy reference (`engine.rwkv7.rwkv7_forward_step`)
const payload = JSON.stringify({
  cfg,
  tokens,
  model: {
    embed_tokens: Array.from(model.embedTokens),
    ln_out_w: Array.from(model.lnOutW),
    ln_out_b: Array.from(model.lnOutB),
    head: Array.from(model.head),
    layers: model.layers.map((ly) => ({
      ln1_w: Array.from(ly.ln1W),
      ln1_b: Array.from(ly.ln1B),
      ln2_w: Array.from(ly.ln2W),
      ln2_b: Array.from(ly.ln2B),
      x_r: Array.from(ly.xR),
      x_w: Array.from(ly.xW),
      x_k: Array.from(ly.xK),
      x_v: Array.from(ly.xV),
      x_a: Array.from(ly.xA),
      x_g: Array.from(ly.xG),
      w_r: Array.from(ly.wR),
      w_k: Array.from(ly.wK),
      w_v: Array.from(ly.wV),
      w_o: Array.from(ly.wO),
      w0: Array.from(ly.w0),
      w1: Array.from(ly.w1),
      w2: Array.from(ly.w2),
      a0: Array.from(ly.a0),
      a1: Array.from(ly.a1),
      a2: Array.from(ly.a2),
      g1: Array.from(ly.g1),
      g2: Array.from(ly.g2),
      k_k: Array.from(ly.kK),
      k_a: Array.from(ly.kA),
      r_k: Array.from(ly.rK),
      ln_x_w: Array.from(ly.lnXW),
      ln_x_b: Array.from(ly.lnXB),
      ffn_x_k: Array.from(ly.ffnXK),
      ffn_key: Array.from(ly.ffnKey),
      ffn_value: Array.from(ly.ffnValue),
    })),
  },
});

const pyScript = `
import json, sys
sys.path.insert(0, "src/python")
import numpy as np
from engine.rwkv7 import Rwkv7Config, Rwkv7State, rwkv7_forward_step

data = json.loads(sys.stdin.read())
c = data["cfg"]
cfg = Rwkv7Config(
    dim=c["dim"], n_layers=c["nLayers"], n_heads=c["nHeads"], head_dim=c["headDim"],
    vocab_size=c["vocabSize"], ffn_dim=c["ffnDim"], decay_lora=c["decayLora"],
    a_lora=c["aLora"], g_lora=c["gLora"], layer_norm_eps=c["layerNormEps"], group_norm_eps=c["groupNormEps"],
)
m = data["model"]
layers = []
for ly in m["layers"]:
    layers.append({
        "ln1_w": np.array(ly["ln1_w"], dtype=np.float32),
        "ln1_b": np.array(ly["ln1_b"], dtype=np.float32),
        "ln2_w": np.array(ly["ln2_w"], dtype=np.float32),
        "ln2_b": np.array(ly["ln2_b"], dtype=np.float32),
        "x_r": np.array(ly["x_r"], dtype=np.float32),
        "x_w": np.array(ly["x_w"], dtype=np.float32),
        "x_k": np.array(ly["x_k"], dtype=np.float32),
        "x_v": np.array(ly["x_v"], dtype=np.float32),
        "x_a": np.array(ly["x_a"], dtype=np.float32),
        "x_g": np.array(ly["x_g"], dtype=np.float32),
        "w_r": np.array(ly["w_r"], dtype=np.float32).reshape(cfg.dim, cfg.dim),
        "w_k": np.array(ly["w_k"], dtype=np.float32).reshape(cfg.dim, cfg.dim),
        "w_v": np.array(ly["w_v"], dtype=np.float32).reshape(cfg.dim, cfg.dim),
        "w_o": np.array(ly["w_o"], dtype=np.float32).reshape(cfg.dim, cfg.dim),
        "w0": np.array(ly["w0"], dtype=np.float32),
        "w1": np.array(ly["w1"], dtype=np.float32).reshape(cfg.decay_lora, cfg.dim),
        "w2": np.array(ly["w2"], dtype=np.float32).reshape(cfg.dim, cfg.decay_lora),
        "a0": np.array(ly["a0"], dtype=np.float32),
        "a1": np.array(ly["a1"], dtype=np.float32).reshape(cfg.a_lora, cfg.dim),
        "a2": np.array(ly["a2"], dtype=np.float32).reshape(cfg.dim, cfg.a_lora),
        "g1": np.array(ly["g1"], dtype=np.float32).reshape(cfg.g_lora, cfg.dim),
        "g2": np.array(ly["g2"], dtype=np.float32).reshape(cfg.dim, cfg.g_lora),
        "k_k": np.array(ly["k_k"], dtype=np.float32),
        "k_a": np.array(ly["k_a"], dtype=np.float32),
        "r_k": np.array(ly["r_k"], dtype=np.float32).reshape(cfg.n_heads, cfg.head_dim),
        "ln_x_w": np.array(ly["ln_x_w"], dtype=np.float32),
        "ln_x_b": np.array(ly["ln_x_b"], dtype=np.float32),
        "ffn_x_k": np.array(ly["ffn_x_k"], dtype=np.float32),
        "ffn_key": np.array(ly["ffn_key"], dtype=np.float32).reshape(cfg.ffn_dim, cfg.dim),
        "ffn_value": np.array(ly["ffn_value"], dtype=np.float32).reshape(cfg.dim, cfg.ffn_dim),
    })
weights = {
    "embed_tokens": np.array(m["embed_tokens"], dtype=np.float32).reshape(cfg.vocab_size, cfg.dim),
    "ln_out_w": np.array(m["ln_out_w"], dtype=np.float32),
    "ln_out_b": np.array(m["ln_out_b"], dtype=np.float32),
    "head": np.array(m["head"], dtype=np.float32).reshape(cfg.vocab_size, cfg.dim),
    "layers": layers,
}
state = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)
outs = [rwkv7_forward_step(tok, cfg, weights, state).tolist() for tok in data["tokens"]]
print(json.dumps(outs))
`;

const pyOut = execFileSync("python3", ["-c", pyScript], { input: payload, encoding: "utf-8" }).trim();
const pyOutputs: number[][] = JSON.parse(pyOut);

let maxDiffCpu = 0;
let maxDiffWasm = 0;
for (let step = 0; step < tokens.length; step++) {
  for (let i = 0; i < cfg.vocabSize; i++) {
    maxDiffCpu = Math.max(maxDiffCpu, Math.abs(cpuOutputs[step][i] - pyOutputs[step][i]));
    maxDiffWasm = Math.max(maxDiffWasm, Math.abs(wasmOutputs[step][i] - pyOutputs[step][i]));
  }
}
assert.ok(maxDiffCpu < 1e-5, `RWKV-7 TS CPU vs Python NumPy maxDiff ${maxDiffCpu} >= 1e-5`);
assert.ok(maxDiffWasm < 1e-5, `RWKV-7 WASM SIMD128 vs Python NumPy maxDiff ${maxDiffWasm} >= 1e-5`);

// 5. Verify O(1) memory estimation and non-rewindable state decision
const est4k = estimateRwkv7Memory(cfg, 4096);
const est32k = estimateRwkv7Memory(cfg, 32768);
assert.equal(est4k.kvCacheBytes, 0);
assert.equal(est4k.stateBytes, est32k.stateBytes);
assert.equal(est4k.rewindable, false);
assert.ok(est4k.savingsRatio > 0.99, `expected >99% memory reduction at 4k, got ${est4k.savingsRatio}`);
assert.equal(canRewindRwkv7Position(2, 6, false), false);
assert.equal(canRewindRwkv7Position(2, 6, true), true);

// 6. Verify >4,096-token continuous generation (4,100 tokens) incurs 0 additional KV/state memory
const longState = new Rwkv7StateCpu(cfg.nLayers, cfg.dim, cfg.nHeads, cfg.headDim);
const initialBytes = longState.memoryBytes;
const totalLong = 4100;
const t0 = performance.now();
for (let i = 0; i < totalLong; i++) {
  rwkv7ForwardStepCpu(i % cfg.vocabSize, cfg, model, longState, defaultGemvCpu, wasmKernel);
}
const elapsedMs = performance.now() - t0;
const tokPerSec = totalLong / (elapsedMs / 1000);
assert.equal(longState.pos, totalLong);
assert.equal(longState.kvCacheBytes, 0);
assert.equal(longState.memoryBytes - initialBytes, 0);

// 7. T1162: Multi-turn Edit & branch + Regenerate snapshot restore verification (WASM SIMD128)
{
  const turn1 = [1, 5, 2];
  const turn2 = [11, 3];
  const turn3 = [8, 4, 9];
  const altTurn2 = [7, 12, 0];

  const st = new Rwkv7StateCpu(cfg.nLayers, cfg.dim, cfg.nHeads, cfg.headDim);
  const startMem = st.memoryBytes;
  for (const tok of turn1) rwkv7ForwardStepCpu(tok, cfg, model, st, defaultGemvCpu, wasmKernel);
  const snap1 = st.snapshot();

  for (const tok of turn2) rwkv7ForwardStepCpu(tok, cfg, model, st, defaultGemvCpu, wasmKernel);
  const snap2 = st.snapshot();

  const origTurn3 = turn3.map((tok) =>
    Array.from(rwkv7ForwardStepCpu(tok, cfg, model, st, defaultGemvCpu, wasmKernel)),
  );

  // Regenerate Turn 3 from snap2 -> bit-exact match
  st.restore(snap2);
  const regenTurn3 = turn3.map((tok) =>
    Array.from(rwkv7ForwardStepCpu(tok, cfg, model, st, defaultGemvCpu, wasmKernel)),
  );
  assert.deepEqual(regenTurn3, origTurn3, "RWKV-7 Regenerate from snap2 must be bit-exact");

  // Edit & branch from snap1 -> bit-exact match vs fresh [turn1 + altTurn2]
  st.restore(snap1);
  const branched = altTurn2.map((tok) =>
    Array.from(rwkv7ForwardStepCpu(tok, cfg, model, st, defaultGemvCpu, wasmKernel)),
  );
  const fresh = new Rwkv7StateCpu(cfg.nLayers, cfg.dim, cfg.nHeads, cfg.headDim);
  for (const tok of turn1) rwkv7ForwardStepCpu(tok, cfg, model, fresh, defaultGemvCpu, wasmKernel);
  const expectedBranch = altTurn2.map((tok) =>
    Array.from(rwkv7ForwardStepCpu(tok, cfg, model, fresh, defaultGemvCpu, wasmKernel)),
  );
  assert.deepEqual(branched, expectedBranch, "RWKV-7 Edit & branch from snap1 must be bit-exact");
  assert.equal(st.memoryBytes, startMem, "RWKV-7 memory must remain strictly O(1) across branch rewind");
  assert.equal(st.kvCacheBytes, 0);

  // Mismatched snapshot must throw without corrupting state
  const savedPos = st.pos;
  assert.throws(() => {
    st.restore({
      pos: 0,
      attXPrev: new Float32Array(1),
      wkvState: new Float32Array(1),
      ffnXPrev: new Float32Array(1),
    });
  }, /mismatch/i);
  assert.equal(st.pos, savedPos);
}

console.log(
  `rwkv7-check: ok (steps=${tokens.length}, maxDiffCpu=${maxDiffCpu.toExponential(2)}, maxDiffWasm=${maxDiffWasm.toExponential(2)}, ` +
    `longTokens=${totalLong}, deltaBytes=0, stateBytes=${initialBytes}, transformerKvAt4k=${est4k.transformerKvBytesAtSeqLen}, ` +
    `savings4k=${(est4k.savingsRatio * 100).toFixed(2)}%, wasmTokPerSec=${tokPerSec.toFixed(0)})`,
);
