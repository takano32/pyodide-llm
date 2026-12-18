// tests/unit/forward-classic-ops-check.ts (T3115):
// Verifies numerical parity between src/runtime/forward/ classic ops (ALiBi, ReLU², xIELU,
// pure Post-Norm, non-parametric LayerNorm, and clip_qkv) and Python src/python/engine/classic_ops.py
// / layers.py reference implementations, plus default Pre-Norm/non-ALiBi non-regression.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Layer, Plan } from "../../src/runtime/contracts/plan.ts";
import { attention } from "../../src/runtime/forward/attention.ts";
import {
  alibiBias,
  alibiSlopes,
  clipQkvInPlace,
  layerNormCpu,
  nonParametricLayerNorm,
  postNormResidualInPlace,
  relu2,
  xielu,
} from "../../src/runtime/forward/classic-ops.ts";
import { createEngineLoop } from "../../src/runtime/forward/engineloop.ts";
import { gatedFfn, plainFfn } from "../../src/runtime/forward/ffn.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

type PyRef = {
  slopes8: number[];
  slopes12: number[];
  slopes6Max4: number[];
  biasCausal: (number | null)[];
  biasCausalOffset2: (number | null)[];
  biasNonCausal: number[];
  relu2Out: number[];
  xieluDefault: number[];
  xieluCustom: number[];
  nonParamLn: number[];
  paramLn: number[];
  clipQkvOut: number[];
  alibiAttnOut: number[];
  postNormOut: number[];
  preNormOut: number[];
};

const TEST_X = [-5.0, -1.5, -1e-5, 0.0, 1e-5, 0.75, 2.5, 4.25];
const TEST_LN_W = [1.2, 0.8, 1.5, 0.5, 1.1, 0.9, 1.3, 0.7];
const TEST_LN_B = [0.1, -0.2, 0.05, 0.3, -0.1, 0.2, -0.05, 0.15];
const TEST_QKV = [-12.5, -2.0, -0.5, 0.0, 1.25, 2.0, 5.75, 99.0];

function fetchPythonReference(): PyRef {
  const script = `
import json, math, sys
sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, "src/python"))})
import numpy as np
from engine.classic_ops import alibi_bias, alibi_slopes, relu2, xielu
from engine.layers import layernorm

x = np.array(${JSON.stringify(TEST_X)}, dtype=np.float32)
ln_w = np.array(${JSON.stringify(TEST_LN_W)}, dtype=np.float32)
ln_b = np.array(${JSON.stringify(TEST_LN_B)}, dtype=np.float32)
qkv = np.array(${JSON.stringify(TEST_QKV)}, dtype=np.float32)

def to_json_list(arr):
    return [None if (isinstance(v, float) and math.isinf(v) and v < 0) else float(v) for v in arr.reshape(-1).tolist()]

# ALiBi attention reference: 4 heads, 2 kv_heads, head_size=2, 3 tokens (pos=2)
q_vec = np.array([0.4, -0.2, 0.8, 0.1, -0.5, 0.6, 0.3, -0.7], dtype=np.float32).reshape(2, 2, 2)
k_cache = np.array([
    [[0.2, 0.5], [0.1, -0.3], [0.7, 0.4]],
    [[-0.4, 0.2], [0.6, 0.1], [-0.2, 0.8]],
], dtype=np.float32)
v_cache = np.array([
    [[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]],
    [[-1.0, 0.5], [0.25, 0.75], [0.8, -0.2]],
], dtype=np.float32)
att = (q_vec @ k_cache.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(2))
att = att + alibi_bias(4, 3, causal=True, bias_max=8.0)[:, 2, 0:3].reshape(2, 2, 3)
att = np.exp(att - att.max(axis=-1, keepdims=True))
att /= att.sum(axis=-1, keepdims=True)
alibi_attn_out = (att @ v_cache).reshape(-1).astype(np.float32)

# Pure Post-Norm vs Pre-Norm reference for a single block (dim=4, eps=1e-5)
# sub_attn(v) = 0.5 * v + 0.1, sub_ffn(v) = -0.25 * v + 0.2
x0 = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
w_att = np.array([1.1, 0.9, 1.2, 0.8], dtype=np.float32)
b_att = np.array([0.05, -0.05, 0.1, -0.1], dtype=np.float32)
w_ffn = np.array([0.85, 1.15, 0.95, 1.05], dtype=np.float32)
b_ffn = np.array([-0.02, 0.04, -0.06, 0.08], dtype=np.float32)

# Pure Post-Norm: x = norm(x + attn(x)); x = norm(x + ffn(x))
xp = x0.copy()
xp = layernorm(xp + (np.float32(0.5) * xp + np.float32(0.1)), w_att, b_att, 1e-5)
xp = layernorm(xp + (np.float32(-0.25) * xp + np.float32(0.2)), w_ffn, b_ffn, 1e-5)

# Pre-Norm: xb = norm(x); x = x + attn(xb); xb = norm(x); x = x + ffn(xb)
xr = x0.copy()
xb = layernorm(xr, w_att, b_att, 1e-5)
xr = xr + (np.float32(0.5) * xb + np.float32(0.1))
xb = layernorm(xr, w_ffn, b_ffn, 1e-5)
xr = xr + (np.float32(-0.25) * xb + np.float32(0.2))

print(json.dumps({
    "slopes8": alibi_slopes(8).tolist(),
    "slopes12": alibi_slopes(12).tolist(),
    "slopes6Max4": alibi_slopes(6, bias_max=4.0).tolist(),
    "biasCausal": to_json_list(alibi_bias(4, 4, causal=True)),
    "biasCausalOffset2": to_json_list(alibi_bias(4, 3, causal=True, offset=2)),
    "biasNonCausal": alibi_bias(4, 3, causal=False).reshape(-1).tolist(),
    "relu2Out": relu2(x).tolist(),
    "xieluDefault": xielu(x).tolist(),
    "xieluCustom": xielu(x, alpha_p=1.2, alpha_n=0.4, beta=0.25, eps=-1e-4).tolist(),
    "nonParamLn": layernorm(x, None, None, 1e-5).tolist(),
    "paramLn": layernorm(x, ln_w, ln_b, 1e-5).tolist(),
    "clipQkvOut": np.clip(qkv, np.float32(-2.0), np.float32(2.0)).tolist(),
    "alibiAttnOut": alibi_attn_out.tolist(),
    "postNormOut": xp.tolist(),
    "preNormOut": xr.tolist(),
}))
`;
  const raw = execFileSync(process.env.PYTHON ?? "python3", ["-c", script], {
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    encoding: "utf-8",
  });
  return JSON.parse(raw) as PyRef;
}

function assertCloseArray(actual: ArrayLike<number>, expected: number[], tol: number, label: string): void {
  assert.equal(actual.length, expected.length, `${label}: length mismatch ${actual.length} !== ${expected.length}`);
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert.ok(diff <= tol, `${label}[${i}]: got ${actual[i]}, expected ${expected[i]} (diff=${diff} > ${tol})`);
  }
}

function makeRoom(capacityBytes = 1024 * 1024): Room {
  const buffer = new ArrayBuffer(capacityBytes);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);
  const u16 = new Uint16Array(buffer);
  let cursor = 0;
  return {
    alloc(bytes: number) {
      const aligned = (bytes + 3) & ~3;
      const off = cursor;
      cursor += aligned;
      assert.ok(cursor <= capacityBytes, `room overflow: ${cursor} > ${capacityBytes}`);
      return off;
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
}

const ref = fetchPythonReference();

// ---- 1. ALiBi slopes & bias tensors parity
assertCloseArray(alibiSlopes(8), ref.slopes8, 1e-7, "alibiSlopes(8)");
assertCloseArray(alibiSlopes(12), ref.slopes12, 1e-7, "alibiSlopes(12)");
assertCloseArray(alibiSlopes(6, 4.0), ref.slopes6Max4, 1e-7, "alibiSlopes(6, 4.0)");

{
  const gotCausal = alibiBias(4, 4, { causal: true });
  assert.equal(gotCausal.length, ref.biasCausal.length);
  for (let i = 0; i < gotCausal.length; i++) {
    if (ref.biasCausal[i] === null) {
      assert.equal(gotCausal[i], Number.NEGATIVE_INFINITY, `alibiBias causal[${i}] expected -Infinity`);
    } else {
      assert.ok(Math.abs(gotCausal[i] - (ref.biasCausal[i] as number)) <= 1e-6, `alibiBias causal[${i}]`);
    }
  }
  const gotOffset = alibiBias(4, 3, { causal: true, offset: 2 });
  for (let i = 0; i < gotOffset.length; i++) {
    if (ref.biasCausalOffset2[i] === null) {
      assert.equal(gotOffset[i], Number.NEGATIVE_INFINITY, `alibiBias offset=2[${i}] expected -Infinity`);
    } else {
      assert.ok(Math.abs(gotOffset[i] - (ref.biasCausalOffset2[i] as number)) <= 1e-6, `alibiBias offset=2[${i}]`);
    }
  }
  assertCloseArray(alibiBias(4, 3, { causal: false }), ref.biasNonCausal, 1e-6, "alibiBias(non-causal)");
}

// ---- 2. ReLU² & xIELU direct numerical parity
assertCloseArray(relu2(Float32Array.from(TEST_X)), ref.relu2Out, 1e-6, "relu2");
assertCloseArray(xielu(Float32Array.from(TEST_X)), ref.xieluDefault, 1e-5, "xielu(default)");
assertCloseArray(
  xielu(Float32Array.from(TEST_X), { alphaP: 1.2, alphaN: 0.4, beta: 0.25, eps: -1e-4 }),
  ref.xieluCustom,
  1e-5,
  "xielu(custom)",
);

// ---- 3. Non-parametric & parametric LayerNorm parity (including in-place)
{
  const xArr = Float32Array.from(TEST_X);
  assertCloseArray(nonParametricLayerNorm(xArr, 1e-5), ref.nonParamLn, 1e-5, "nonParametricLayerNorm");
  const inPlace = Float32Array.from(TEST_X);
  layerNormCpu(inPlace, 0, inPlace, 0, inPlace.length, 1e-5, Float32Array.from(TEST_LN_W), 0, Float32Array.from(TEST_LN_B), 0);
  assertCloseArray(inPlace, ref.paramLn, 1e-5, "layerNormCpu(in-place, parametric)");
}

// ---- 4. clip_qkv direct parity
{
  const qkv = Float32Array.from(TEST_QKV);
  clipQkvInPlace(qkv, 0, qkv.length, 2.0);
  assertCloseArray(qkv, ref.clipQkvOut, 1e-7, "clipQkvInPlace");
}

// ---- 5. Wired attention.ts parity for ALiBi + clip_qkv + default phase() non-regression
{
  const room = makeRoom();
  const dim = 8;
  const heads = 4;
  const kvHeads = 2;
  const headSize = 2;
  const seqLen = 4;
  const kvWidth = kvHeads * headSize;
  const S = 128;
  const xb = room.alloc(S);
  const xb2 = room.alloc(S);
  const q = room.alloc(S);
  const kNow = room.alloc(S);
  const vNow = room.alloc(S);
  const att = room.alloc(seqLen * heads * 4);
  const keyCache = room.alloc(seqLen * kvWidth * 4);
  const valCache = room.alloc(seqLen * kvWidth * 4);

  const qVec = Float32Array.from([0.4, -0.2, 0.8, 0.1, -0.5, 0.6, 0.3, -0.7]);
  const kSteps = [
    Float32Array.from([0.2, 0.5, -0.4, 0.2]),
    Float32Array.from([0.1, -0.3, 0.6, 0.1]),
    Float32Array.from([0.7, 0.4, -0.2, 0.8]),
  ];
  const vSteps = [
    Float32Array.from([1.0, 0.0, -1.0, 0.5]),
    Float32Array.from([0.0, 1.0, 0.25, 0.75]),
    Float32Array.from([0.5, -0.5, 0.8, -0.2]),
  ];
  let stepIdx = 0;

  const dummyMat = (name: string): Held => ({ rows: dim, n: dim, kind: "f32", layer: () => [name.charCodeAt(1)] });
  const mats: Record<string, Held> = { wq: dummyMat("wq"), wk: dummyMat("wk"), wv: dummyMat("wv"), wo: dummyMat("wo") };

  const makeCache = () => ({
    half: false,
    capacity: seqLen,
    keys: keyCache,
    values: valCache,
    hold: () => 0,
    ring: () => null,
    index: () => 0,
    row: () => kvWidth * 4,
    offset: () => 0,
    put: (_pos: number, kDst: number, vDst: number, kSrc: number, vSrc: number, width: number) => {
      room.F.copyWithin(kDst / 4, kSrc / 4, kSrc / 4 + width);
      room.F.copyWithin(vDst / 4, vSrc / 4, vSrc / 4 + width);
    },
  });

  const layerFact: Layer = {
    kind: "attention", place: 0, rope: false, window: 0, local: false,
    head: headSize, kv_heads: kvHeads, rotary: 0, wide: false, stack: 0, double: false, ffn: 0, kept: 0, reads: 0,
  };

  let phaseCalls = 0;
  const baseCore = (classic: Core["extensions"]): Core => ({
    plan: { dim, n_heads: heads, n_kv_heads: kvHeads, seq_len: seqLen, widths: { q: dim, kv: kvWidth, linear: null, rotated: [] }, value_norm: false, score_softcap: 0, sparse_attn: null } as unknown as Plan,
    sizes: {} as Sizes,
    eps: 1e-5,
    k: {} as Core["k"],
    room,
    floats: () => 0,
    matrix: (name) => mats[name] ?? null,
    at: { xb, xb2, q, kNow, vNow, gate: 0, att },
    S,
    matmuls: (input: number, _count: number, list: Product[]) => {
      if (list.length === 3) {
        room.F.set(qVec, q / 4);
        room.F.set(kSteps[stepIdx], kNow / 4);
        room.F.set(vSteps[stepIdx], vNow / 4);
      } else {
        // Identity wo: copy attended output xb -> xb2
        room.F.copyWithin(xb2 / 4, input / 4, input / 4 + dim);
      }
    },
    phase: () => {
      phaseCalls++;
    },
    cache: makeCache() as unknown as Core["cache"],
    extensions: classic,
  });

  // 5a. ALiBi enabled: should match Python ALiBi attention output and NOT call phase()
  const alibiLayer = attention.make(baseCore({ classic: { alibi: true } }), 1, [layerFact]).layer(0, layerFact);
  for (stepIdx = 0; stepIdx < 3; stepIdx++) alibiLayer(1, stepIdx);
  assert.equal(phaseCalls, 0, "ALiBi CPU attention should bypass WASM phase()");
  assertCloseArray(room.F.subarray(xb2 / 4, xb2 / 4 + dim), ref.alibiAttnOut, 1e-5, "attention.ts ALiBi output");

  // 5b. clip_qkv enabled: verify q, k, v are clipped before entering cache
  const bigQ = Float32Array.from([10, -10, 1.5, -1.5, 3, -3, 0.5, -0.5]);
  const bigK = Float32Array.from([-5, 5, 1, -1]);
  const bigV = Float32Array.from([8, -8, 0.25, -0.25]);
  const clipCore = baseCore({ classic: { clipQkv: 2.0 } });
  clipCore.matmuls = (_input, _count, list) => {
    if (list.length === 3) {
      room.F.set(bigQ, q / 4);
      room.F.set(bigK, kNow / 4);
      room.F.set(bigV, vNow / 4);
    }
  };
  const clipLayer = attention.make(clipCore, 1, [layerFact]).layer(0, layerFact);
  clipLayer(1, 0);
  assertCloseArray(room.F.subarray(q / 4, q / 4 + dim), [2, -2, 1.5, -1.5, 2, -2, 0.5, -0.5], 1e-7, "attention.ts clip_qkv Q");
  assertCloseArray(room.F.subarray(keyCache / 4, keyCache / 4 + kvWidth), [-2, 2, 1, -1], 1e-7, "attention.ts clip_qkv K");
  assertCloseArray(room.F.subarray(valCache / 4, valCache / 4 + kvWidth), [2, -2, 0.25, -0.25], 1e-7, "attention.ts clip_qkv V");
  assert.equal(phaseCalls, 1, "default (non-ALiBi) attention must still call phase()");
}

// ---- 6. Wired ffn.ts parity for relu2 & xielu in both plainFfn and gatedFfn
{
  const room = makeRoom();
  const dim = TEST_X.length;
  const S = 128;
  const x = room.alloc(S);
  const xb = room.alloc(S);
  const xb2 = room.alloc(S);
  const hb = room.alloc(S);
  const hb2 = room.alloc(S);
  const dummyMat: Held = { rows: dim, n: dim, kind: "f32", layer: () => [0] };

  const makeFfnCore = (activation: "relu2" | "xielu", customXielu = false): Core => ({
    plan: {
      dim,
      hidden_dim: dim,
      activation: "silu",
      layers: [{ double: false, ffn: 0 }],
    } as unknown as Plan,
    sizes: {} as Sizes,
    eps: 1e-5,
    k: {
      add: (dst: number, src: number, n: number) => {
        for (let i = 0; i < n; i++) room.F[dst / 4 + i] = Math.fround(room.F[dst / 4 + i] + room.F[src / 4 + i]);
      },
    } as unknown as Core["k"],
    room,
    floats: () => 0,
    matrix: () => dummyMat,
    at: { x, xb, xb2, hb, hb2 },
    S,
    matmuls: (input: number, _count: number, list: Product[]) => {
      if (list.length === 2) {
        // w1 -> hb = TEST_X, w3 -> hb2 = ones
        room.F.set(TEST_X, hb / 4);
        room.F.fill(1.0, hb2 / 4, hb2 / 4 + dim);
      } else if (list[0][1] === hb) {
        room.F.set(TEST_X, hb / 4);
      } else {
        room.F.copyWithin(xb2 / 4, input / 4, input / 4 + dim);
      }
    },
    phase: () => {},
    cache: {} as Core["cache"],
    extensions: {
      classic: {
        activation,
        xielu: customXielu ? { alphaP: 1.2, alphaN: 0.4, beta: 0.25, eps: -1e-4 } : null,
      },
    },
  });

  // plainFfn relu2
  room.F.fill(0, x / 4, x / 4 + dim);
  plainFfn(makeFfnCore("relu2"))(0, 1);
  assertCloseArray(room.F.subarray(x / 4, x / 4 + dim), ref.relu2Out, 1e-6, "plainFfn(relu2)");

  // plainFfn xielu (default)
  room.F.fill(0, x / 4, x / 4 + dim);
  plainFfn(makeFfnCore("xielu"))(0, 1);
  assertCloseArray(room.F.subarray(x / 4, x / 4 + dim), ref.xieluDefault, 1e-5, "plainFfn(xielu)");

  // gatedFfn xielu (custom) with up = 1s
  room.F.fill(0, x / 4, x / 4 + dim);
  gatedFfn(makeFfnCore("xielu", true))(0, 1);
  assertCloseArray(room.F.subarray(x / 4, x / 4 + dim), ref.xieluCustom, 1e-5, "gatedFfn(xielu custom)");

  // gatedFfn relu2 with up = 1s
  room.F.fill(0, x / 4, x / 4 + dim);
  gatedFfn(makeFfnCore("relu2"))(0, 1);
  assertCloseArray(room.F.subarray(x / 4, x / 4 + dim), ref.relu2Out, 1e-6, "gatedFfn(relu2)");
}

// ---- 7. Wired engineloop.ts parity for Pure Post-Norm vs Pre-Norm & non-parametric LayerNorm
{
  const runLoopCase = (postNorm: boolean, nonParametricLayerNorm = false) => {
    const room = makeRoom();
    const dim = 4;
    const S = 64;
    const x = room.alloc(S);
    const xb = room.alloc(S);
    const xb2 = room.alloc(S);
    const before = room.alloc(S);
    const attW = nonParametricLayerNorm ? 0 : room.alloc(dim * 4);
    const attB = nonParametricLayerNorm ? 0 : room.alloc(dim * 4);
    const ffnW = nonParametricLayerNorm ? 0 : room.alloc(dim * 4);
    const ffnB = nonParametricLayerNorm ? 0 : room.alloc(dim * 4);
    const finalW = room.alloc(dim * 4);
    const finalB = room.alloc(dim * 4);
    if (!nonParametricLayerNorm) {
      room.F.set([1.1, 0.9, 1.2, 0.8], attW / 4);
      room.F.set([0.05, -0.05, 0.1, -0.1], attB / 4);
      room.F.set([0.85, 1.15, 0.95, 1.05], ffnW / 4);
      room.F.set([-0.02, 0.04, -0.06, 0.08], ffnB / 4);
    }
    room.F.fill(1, finalW / 4, finalW / 4 + dim);
    room.F.fill(0, finalB / 4, finalB / 4 + dim);

    const loop = createEngineLoop({
      room,
      views: () => {},
      k: {
        add: (dst: number, src: number, n: number) => {
          for (let i = 0; i < n; i++) room.F[dst / 4 + i] = Math.fround(room.F[dst / 4 + i] + room.F[src / 4 + i]);
        },
      } as unknown as Core["k"],
      phase: () => {},
      cache: { capacity: 16, grow: () => {}, written: () => {}, unfiniteBy: () => false } as unknown as Core["cache"],
      dim,
      D: dim * 4,
      S,
      layers: 1,
      promptLayers: 1,
      vocab: 4,
      eps: 1e-5,
      parallel: false,
      rotated: 0,
      signs: null,
      positions: 0,
      embedRow: (_tok, out) => {
        room.F.set([1.0, -2.0, 0.5, 3.0], out / 4);
      },
      norm: (out, input, w, b) => {
        layerNormCpu(room.F, out / 4, room.F, input / 4, dim, 1e-5, w ? room.F : null, w / 4, b ? room.F : null, b / 4);
      },
      steps: [
        () => {
          // sub_attn(xb) = 0.5 * xb + 0.1
          for (let i = 0; i < dim; i++) room.F[xb2 / 4 + i] = Math.fround(0.5 * room.F[xb / 4 + i] + 0.1);
        },
      ],
      ffn: () => {
        // sub_ffn(xb) = -0.25 * xb + 0.2, added to x
        for (let i = 0; i < dim; i++) {
          room.F[x / 4 + i] = Math.fround(room.F[x / 4 + i] + Math.fround(-0.25 * room.F[xb / 4 + i] + 0.2));
        }
      },
      perLayered: null,
      keeping: [],
      unroundedFirst: false,
      direct: false,
      x, xb, xb2, before, xq: 0, xs: 0, xr: 0, logits: 0, wcls: null,
      attW, attB, attPost: 0, ffnPost: 0, bo: 0, ffnW, ffnB, finalW, finalB,
      layerScale: 0, softcap: 0, channels: [], columns: 0, picked: 0, ownKinds: false,
      notHere: () => new Error("not here"),
      extensions: postNorm || nonParametricLayerNorm ? { classic: { postNorm, nonParametricLayerNorm } } : undefined,
    });

    loop.through([0], 0, false);
    return room.F.slice(x / 4, x / 4 + dim);
  };

  assertCloseArray(runLoopCase(true, false), ref.postNormOut, 1e-5, "engineloop pure Post-Norm");
  assertCloseArray(runLoopCase(false, false), ref.preNormOut, 1e-5, "engineloop default Pre-Norm");

  // Also verify postNormResidualInPlace helper and non-parametric LayerNorm inside engineloop
  const npOut = runLoopCase(false, true);
  assert.ok(npOut.every((v) => Number.isFinite(v)), "engineloop non-parametric LayerNorm must produce finite values");
  const buf = Float32Array.from([1.0, -2.0, 0.5, 3.0, 0.6, -0.9, 0.35, 1.6]);
  postNormResidualInPlace(buf, 0, 4, 4, (off) => {
    layerNormCpu(buf, off, buf, off, 4, 1e-5);
  });
  const mean = (buf[0] + buf[1] + buf[2] + buf[3]) / 4;
  assert.ok(Math.abs(mean) < 1e-5, `postNormResidualInPlace should be zero-mean after non-parametric LN, got ${mean}`);
}

console.log("forward-classic-ops-check: ok (ALiBi, ReLU2, xIELU, Post-Norm, non-parametric LayerNorm, clip_qkv)");
