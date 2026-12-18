// tests/unit/forward-t3140-parity.test.ts (T3140.1):
// Verifies CPU execution dispatch and numerical parity with Python references for:
// - T3140.1.1: mamba2 (engine/mamba2.py), lightning_attn (engine/lightning_attn.py),
//   and cross_attention (engine/seq2seq.py) layer kinds in src/runtime/forward/.
// - T3140.1.2: moeFfn with relu2 and xielu activations in src/runtime/forward/ffn.ts
//   against Python engine/classic_ops.py & modelforward.py.
import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { Layer, Plan } from "../../src/runtime/contracts/plan.ts";
import { crossAttention } from "../../src/runtime/forward/cross-attention.ts";
import { moeFfn } from "../../src/runtime/forward/ffn.ts";
import type { Core, Held, Product, Room } from "../../src/runtime/forward/kinds.ts";
import { LAYER_KINDS } from "../../src/runtime/forward/kinds.ts";
import { lightningAttn, lightningAttnHeadSlopes } from "../../src/runtime/forward/lightning-attn.ts";
import { mamba2 } from "../../src/runtime/forward/mamba2.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

type Mamba2RefCase = {
  xSeq: number[][];
  inProj: number[];
  inProjBias: number[];
  conv1dWeight: number[];
  conv1dWeightHf: number[];
  conv1dBias: number[];
  dtBias: number[];
  aLog: number[];
  skipD: number[];
  normWeight: number[];
  outProj: number[];
  outProjBias: number[];
  stepOuts: number[][];
  prefillOuts: number[][];
};

type LightningRefCase = {
  xSeq: number[][];
  wq: number[];
  wk: number[];
  wv: number[];
  wo: number[];
  bq: number[];
  bk: number[];
  bv: number[];
  bo: number[];
  slopesLayer1: number[];
  stepOuts: number[][];
  prefillOuts: number[][];
};

type CrossAttnRefCase = {
  decSeq: number[][];
  encHidden: number[];
  wq: number[];
  wk: number[];
  wv: number[];
  wo: number[];
  bq: number[];
  bk: number[];
  bv: number[];
  bo: number[];
  encK: number[];
  encV: number[];
  t5Outs: number[][];
  scaledOuts: number[][];
};

type MoeRefCase = {
  x: number[];
  router: number[];
  w1: number[][];
  w2: number[][];
  w3: number[][];
  sharedW1: number[];
  sharedW2: number[];
  sharedW3: number[];
  sharedGate: number[];
  denseW1: number[];
  denseW2: number[];
  denseW3: number[];
  relu2RoutedOut: number[];
  xieluDefaultRoutedOut: number[];
  xieluCustomRoutedOut: number[];
  relu2DenseOut: number[];
  xieluCustomDenseOut: number[];
};

type PyRefBundle = {
  mamba2PostGate: Mamba2RefCase;
  mamba2NormBeforeGate: Mamba2RefCase;
  lightning: LightningRefCase;
  crossAttn: CrossAttnRefCase;
  moe: MoeRefCase;
};

function fetchPythonReference(): PyRefBundle {
  const script = `
import json, math, sys
sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, "src/python"))})
import numpy as np
from engine.mamba2 import Mamba2Config, Mamba2State, mamba2_step, mamba2_prefill
from engine.lightning_attn import (
    LightningAttnState,
    compute_lightning_decay_slopes,
    lightning_attn_step,
    lightning_attn_prefill,
)
from engine.seq2seq import _multi_head_attention, _linear
from engine.classic_ops import relu2, xielu
from engine.moe import topk_route

rng = np.random.default_rng(3140)

def rand_f32(shape, scale=0.3):
    return (rng.standard_normal(shape) * scale).astype(np.float32)

# ---- 1. Mamba-2 SSD reference (d_model=8, n_heads=4, head_dim=2, state_size=4, n_groups=2, conv_kernel=4)
def make_mamba2_case(norm_before_gate: bool):
    cfg = Mamba2Config(
        d_model=8,
        n_heads=4,
        head_dim=2,
        state_size=4,
        n_groups=2,
        conv_kernel=4,
        n_layers=1,
        rms_norm_eps=1e-5,
        norm_before_gate=norm_before_gate,
        chunk_size=2,
        dt_limit=(0.01, 10.0),
    )
    proj_dim = cfg.d_inner + cfg.conv_dim + cfg.n_heads
    in_proj = rand_f32((proj_dim, cfg.d_model), 0.25)
    in_proj_bias = rand_f32((proj_dim,), 0.1)
    conv_w = rand_f32((cfg.conv_kernel, cfg.conv_dim), 0.25)
    conv_w_hf = conv_w.T.copy()  # (conv_dim, conv_kernel)
    conv_b = rand_f32((cfg.conv_dim,), 0.05)
    dt_bias = rand_f32((cfg.n_heads,), 0.2)
    a_log = rand_f32((cfg.n_heads,), 0.3) - np.float32(0.5)
    skip_d = rand_f32((cfg.n_heads,), 0.5)
    norm_w = (np.ones(cfg.d_inner, dtype=np.float32) + rand_f32((cfg.d_inner,), 0.1)).astype(np.float32)
    out_proj = rand_f32((cfg.d_model, cfg.d_inner), 0.25)
    out_proj_bias = rand_f32((cfg.d_model,), 0.05)
    weights = {
        "in_proj": in_proj,
        "in_proj_bias": in_proj_bias,
        "conv1d_weight": conv_w,
        "conv1d_bias": conv_b,
        "dt_bias": dt_bias,
        "A_log": a_log,
        "D": skip_d,
        "norm_weight": norm_w,
        "out_proj": out_proj,
        "out_proj_bias": out_proj_bias,
    }
    x_seq = rand_f32((5, cfg.d_model), 0.8)

    st_step = Mamba2State(cfg)
    step_outs = [mamba2_step(x_seq[t], weights, cfg, st_step, layer_idx=0).tolist() for t in range(x_seq.shape[0])]

    st_pre = Mamba2State(cfg)
    prefill_outs = mamba2_prefill(x_seq, weights, cfg, st_pre, layer_idx=0).tolist()

    return {
        "xSeq": x_seq.tolist(),
        "inProj": in_proj.reshape(-1).tolist(),
        "inProjBias": in_proj_bias.tolist(),
        "conv1dWeight": conv_w.reshape(-1).tolist(),
        "conv1dWeightHf": conv_w_hf.reshape(-1).tolist(),
        "conv1dBias": conv_b.tolist(),
        "dtBias": dt_bias.tolist(),
        "aLog": a_log.tolist(),
        "skipD": skip_d.tolist(),
        "normWeight": norm_w.tolist(),
        "outProj": out_proj.reshape(-1).tolist(),
        "outProjBias": out_proj_bias.tolist(),
        "stepOuts": step_outs,
        "prefillOuts": prefill_outs,
    }

mamba2_post_gate = make_mamba2_case(False)
mamba2_norm_before = make_mamba2_case(True)

# ---- 2. Lightning Attention reference (dim=8, n_heads=4, kv_heads=2, head_dim=2, layer_idx=1, num_layers=4)
l_dim, l_heads, l_kv_heads, l_hd = 8, 4, 2, 2
l_qdim, l_kvdim = l_heads * l_hd, l_kv_heads * l_hd
l_wq = rand_f32((l_qdim, l_dim), 0.3)
l_wk = rand_f32((l_kvdim, l_dim), 0.3)
l_wv = rand_f32((l_kvdim, l_dim), 0.3)
l_wo = rand_f32((l_dim, l_qdim), 0.3)
l_bq = rand_f32((l_qdim,), 0.05)
l_bk = rand_f32((l_kvdim,), 0.05)
l_bv = rand_f32((l_kvdim,), 0.05)
l_bo = rand_f32((l_dim,), 0.05)
l_xseq = rand_f32((4, l_dim), 0.7)
l_slopes = compute_lightning_decay_slopes(l_heads, layer_idx=1, num_layers=4)

l_q_all = (l_xseq @ l_wq.T + l_bq).reshape(4, l_heads, l_hd)
l_k_all = np.repeat((l_xseq @ l_wk.T + l_bk).reshape(4, l_kv_heads, l_hd), l_heads // l_kv_heads, axis=1)
l_v_all = np.repeat((l_xseq @ l_wv.T + l_bv).reshape(4, l_kv_heads, l_hd), l_heads // l_kv_heads, axis=1)

l_st = LightningAttnState.zeros(l_heads, l_hd, l_hd)
l_step_outs = []
for t in range(4):
    o_t, l_st = lightning_attn_step(l_q_all[t], l_k_all[t], l_v_all[t], l_st, l_slopes)
    y_t = l_wo @ o_t.reshape(-1) + l_bo
    l_step_outs.append(y_t.astype(np.float32).tolist())

l_pre_o, _ = lightning_attn_prefill(l_q_all, l_k_all, l_v_all, l_slopes, chunk_size=2)
l_pre_outs = (l_pre_o.reshape(4, l_qdim) @ l_wo.T + l_bo).astype(np.float32).tolist()

lightning_ref = {
    "xSeq": l_xseq.tolist(),
    "wq": l_wq.reshape(-1).tolist(),
    "wk": l_wk.reshape(-1).tolist(),
    "wv": l_wv.reshape(-1).tolist(),
    "wo": l_wo.reshape(-1).tolist(),
    "bq": l_bq.tolist(),
    "bk": l_bk.tolist(),
    "bv": l_bv.tolist(),
    "bo": l_bo.tolist(),
    "slopesLayer1": l_slopes.tolist(),
    "stepOuts": l_step_outs,
    "prefillOuts": l_pre_outs,
}

# ---- 3. Cross-Attention reference (dim=8, n_heads=4, head_dim=2, enc_len=3, dec_len=2)
c_dim, c_heads, c_hd, c_enc_len, c_dec_len = 8, 4, 2, 3, 2
c_wq = rand_f32((c_dim, c_dim), 0.35)
c_wk = rand_f32((c_dim, c_dim), 0.35)
c_wv = rand_f32((c_dim, c_dim), 0.35)
c_wo = rand_f32((c_dim, c_dim), 0.35)
c_bq = rand_f32((c_dim,), 0.05)
c_bk = rand_f32((c_dim,), 0.05)
c_bv = rand_f32((c_dim,), 0.05)
c_bo = rand_f32((c_dim,), 0.05)
c_enc = rand_f32((c_enc_len, c_dim), 0.7)
c_dec = rand_f32((c_dec_len, c_dim), 0.7)

# T5 style (no bias, scale=1.0)
c_q_t5 = _linear(c_dec, c_wq)
c_k_t5 = _linear(c_enc, c_wk)
c_v_t5 = _linear(c_enc, c_wv)
c_att_t5 = _multi_head_attention(c_q_t5, c_k_t5, c_v_t5, c_heads, c_hd, scale=1.0)
c_out_t5 = _linear(c_att_t5, c_wo)

# Standard scaled style (with biases, scale=1/sqrt(head_dim))
c_q_sc = _linear(c_dec, c_wq, c_bq)
c_k_sc = _linear(c_enc, c_wk, c_bk)
c_v_sc = _linear(c_enc, c_wv, c_bv)
c_att_sc = _multi_head_attention(c_q_sc, c_k_sc, c_v_sc, c_heads, c_hd, scale=1.0 / math.sqrt(c_hd))
c_out_sc = _linear(c_att_sc, c_wo, c_bo)

cross_ref = {
    "decSeq": c_dec.tolist(),
    "encHidden": c_enc.reshape(-1).tolist(),
    "wq": c_wq.reshape(-1).tolist(),
    "wk": c_wk.reshape(-1).tolist(),
    "wv": c_wv.reshape(-1).tolist(),
    "wo": c_wo.reshape(-1).tolist(),
    "bq": c_bq.tolist(),
    "bk": c_bk.tolist(),
    "bv": c_bv.tolist(),
    "bo": c_bo.tolist(),
    "encK": c_k_sc.reshape(-1).tolist(),
    "encV": c_v_sc.reshape(-1).tolist(),
    "t5Outs": c_out_t5.tolist(),
    "scaledOuts": c_out_sc.tolist(),
}

# ---- 4. MoE FFN reference with relu2 & xielu (dim=6, experts=4, top_k=2, expert_dim=4, shared=1, shared_dim=4)
m_dim, m_exp, m_topk, m_edim, m_sdim = 6, 4, 2, 4, 4
m_x = rand_f32((m_dim,), 0.8)
m_router = rand_f32((m_exp, m_dim), 0.5)
m_w1 = rand_f32((m_exp, m_edim, m_dim), 0.4)
m_w2 = rand_f32((m_exp, m_dim, m_edim), 0.4)
m_w3 = rand_f32((m_exp, m_edim, m_dim), 0.4)
m_sw1 = rand_f32((m_sdim, m_dim), 0.4)
m_sw2 = rand_f32((m_dim, m_sdim), 0.4)
m_sw3 = rand_f32((m_sdim, m_dim), 0.4)
m_sgate = rand_f32((m_dim,), 0.4)
m_dw1 = rand_f32((m_edim, m_dim), 0.4)
m_dw2 = rand_f32((m_dim, m_edim), 0.4)
m_dw3 = rand_f32((m_edim, m_dim), 0.4)

def run_py_moe(act_fn):
    idx, weights = topk_route(m_x, m_router, top_k=m_topk, norm_topk_prob=True, router_act="softmax")
    out = np.zeros(m_dim, dtype=np.float32)
    for e, w in zip(idx, weights):
        h = act_fn(m_w1[e] @ m_x) * (m_w3[e] @ m_x)
        out += np.float32(w) * (m_w2[e] @ h)
    sh = act_fn(m_sw1 @ m_x) * (m_sw3 @ m_x)
    s_out = m_sw2 @ sh
    g_logit = float(np.dot(m_sgate, m_x))
    g_sig = np.float32(1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, g_logit)))))
    out += g_sig * s_out
    return out.astype(np.float32).tolist()

def run_py_dense(act_fn):
    h = act_fn(m_dw1 @ m_x) * (m_dw3 @ m_x)
    return (m_dw2 @ h).astype(np.float32).tolist()

xielu_custom = lambda v: xielu(v, alpha_p=1.2, alpha_n=0.4, beta=0.25, eps=-1e-4)

moe_ref = {
    "x": m_x.tolist(),
    "router": m_router.reshape(-1).tolist(),
    "w1": [m_w1[e].reshape(-1).tolist() for e in range(m_exp)],
    "w2": [m_w2[e].reshape(-1).tolist() for e in range(m_exp)],
    "w3": [m_w3[e].reshape(-1).tolist() for e in range(m_exp)],
    "sharedW1": m_sw1.reshape(-1).tolist(),
    "sharedW2": m_sw2.reshape(-1).tolist(),
    "sharedW3": m_sw3.reshape(-1).tolist(),
    "sharedGate": m_sgate.tolist(),
    "denseW1": m_dw1.reshape(-1).tolist(),
    "denseW2": m_dw2.reshape(-1).tolist(),
    "denseW3": m_dw3.reshape(-1).tolist(),
    "relu2RoutedOut": run_py_moe(relu2),
    "xieluDefaultRoutedOut": run_py_moe(xielu),
    "xieluCustomRoutedOut": run_py_moe(xielu_custom),
    "relu2DenseOut": run_py_dense(relu2),
    "xieluCustomDenseOut": run_py_dense(xielu_custom),
}

print(json.dumps({
    "mamba2PostGate": mamba2_post_gate,
    "mamba2NormBeforeGate": mamba2_norm_before,
    "lightning": lightning_ref,
    "crossAttn": cross_ref,
    "moe": moe_ref,
}))
`;
  const raw = execFileSync(process.env.PYTHON ?? "python3", ["-c", script], {
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    encoding: "utf-8",
  });
  return JSON.parse(raw) as PyRefBundle;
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
      if (cursor > capacityBytes) throw new Error(`room overflow: ${cursor} > ${capacityBytes}`);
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

function expectCloseArray(actual: ArrayLike<number>, expected: number[], tol: number, label: string): void {
  expect(actual.length, `${label}: length`).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    expect(diff, `${label}[${i}]: got ${actual[i]}, expected ${expected[i]}`).toBeLessThanOrEqual(tol);
  }
}

function makeLayerFact(dim: number, heads: number): Layer {
  return {
    kind: "attention",
    place: 0,
    rope: false,
    window: 0,
    local: false,
    head: dim / heads,
    kv_heads: heads,
    rotary: 0,
    wide: false,
    stack: 0,
    double: false,
    ffn: 0,
    kept: -1,
    reads: 0,
  };
}

function makeBaseCore(
  dim: number,
  heads: number,
  maxTokens: number,
  extensions: Core["extensions"],
  nLayers = 1,
): { core: Core; room: Room; xb: number; xb2: number; S: number } {
  const room = makeRoom();
  const S = dim * 4 * 2;
  const frames = room.alloc(maxTokens * S);
  const xb = frames;
  const xb2 = frames + dim * 4;
  const sizes: Sizes = {
    dim,
    hidden: dim * 2,
    heads,
    kvHeads: heads,
    seqLen: 32,
    kinds: Array.from({ length: nLayers }, () => "attention"),
    widths: { q: dim, kv: dim, linear: null, rotated: [dim] },
    gate: false,
    headGate: false,
    numbers: {},
  };
  const core: Core = {
    plan: { dim, n_layers: nLayers } as Core["plan"],
    sizes,
    eps: 1e-5,
    k: {} as Core["k"],
    room,
    floats: () => 0,
    matrix: () => null,
    at: { xb, xb2 },
    S,
    matmuls: () => {},
    phase: () => {},
    cache: {} as Core["cache"],
    extensions,
  };
  return { core, room, xb, xb2, S };
}

const ref = fetchPythonReference();

describe("T3140.1.1: Mamba-2 CPU dispatch Python parity", () => {
  it("matches Python mamba2_step and mamba2_prefill for both norm_before_gate modes and HF transposed conv weights", () => {
    const cases: readonly [string, Mamba2RefCase, boolean, boolean][] = [
      ["normBeforeGate=false (standard conv)", ref.mamba2PostGate, false, false],
      ["normBeforeGate=false (HF transposed conv)", ref.mamba2PostGate, false, true],
      ["normBeforeGate=true", ref.mamba2NormBeforeGate, true, false],
    ];
    const fact = makeLayerFact(8, 4);

    for (const [label, c, normBeforeGate, transposed] of cases) {
      const ext = {
        mamba2: {
          dModel: 8,
          nHeads: 4,
          headDim: 2,
          stateSize: 4,
          nGroups: 2,
          convKernel: 4,
          rmsNormEps: 1e-5,
          normBeforeGate,
          dtLimit: [0.01, 10.0] as const,
          layers: [
            {
              inProj: Float32Array.from(c.inProj),
              inProjBias: Float32Array.from(c.inProjBias),
              conv1dWeight: Float32Array.from(transposed ? c.conv1dWeightHf : c.conv1dWeight),
              conv1dTransposed: transposed,
              conv1dBias: Float32Array.from(c.conv1dBias),
              dtBias: Float32Array.from(c.dtBias),
              aLog: Float32Array.from(c.aLog),
              skipD: Float32Array.from(c.skipD),
              normWeight: Float32Array.from(c.normWeight),
              outProj: Float32Array.from(c.outProj),
              outProjBias: Float32Array.from(c.outProjBias),
            },
          ],
        },
      };

      // Sequential single-token decode via LAYER_KINDS.mamba2
      const { core, room, xb, xb2, S } = makeBaseCore(8, 4, c.xSeq.length, ext);
      const layers = LAYER_KINDS.mamba2.make(core, 1, [fact]);
      const step = layers.layer(0, fact);

      for (let t = 0; t < c.xSeq.length; t++) {
        room.F.set(c.xSeq[t], xb / 4);
        step(1, t);
        expectCloseArray(room.F.subarray(xb2 / 4, xb2 / 4 + 8), c.stepOuts[t], 1e-5, `${label} step[${t}]`);
      }

      // clear() must reset convState & ssmState; batched prefill must match Python mamba2_prefill
      layers.clear?.();
      for (let t = 0; t < c.xSeq.length; t++) {
        room.F.set(c.xSeq[t], (xb + t * S) / 4);
      }
      step(c.xSeq.length, 0);
      for (let t = 0; t < c.xSeq.length; t++) {
        const yOff = (xb2 + t * S) / 4;
        expectCloseArray(room.F.subarray(yOff, yOff + 8), c.prefillOuts[t], 1e-5, `${label} prefill[${t}]`);
      }
    }
  });

  it("is wired via mamba2 Kind export and validates extension dimensions", () => {
    const { core } = makeBaseCore(8, 4, 2, {
      mamba2: {
        dModel: 16,
        nHeads: 4,
        headDim: 2,
        stateSize: 4,
        layers: [],
      },
    });
    expect(() => mamba2.make(core, 1)).toThrow(/does not match plan\.dim/);
  });
});

describe("T3140.1.1: Lightning Attention CPU dispatch Python parity", () => {
  it("matches Python compute_lightning_decay_slopes, lightning_attn_step, and lightning_attn_prefill", () => {
    const c = ref.lightning;
    const slopes = lightningAttnHeadSlopes(4, { layerIdx: 1, numLayers: 4 });
    expectCloseArray(slopes, c.slopesLayer1, 1e-7, "lightningAttnHeadSlopes(layerIdx=1, numLayers=4)");

    const fact = makeLayerFact(8, 4);
    const { core, room, xb, xb2, S } = makeBaseCore(
      8,
      4,
      c.xSeq.length,
      {
        lightningAttn: {
          nHeads: 4,
          kvHeads: 2,
          headDim: 2,
          numLayers: 4,
          layers: [
            {
              wq: Float32Array.from(c.wq),
              wk: Float32Array.from(c.wk),
              wv: Float32Array.from(c.wv),
              wo: Float32Array.from(c.wo),
              bq: Float32Array.from(c.bq),
              bk: Float32Array.from(c.bk),
              bv: Float32Array.from(c.bv),
              bo: Float32Array.from(c.bo),
              layerIdx: 1,
            },
          ],
        },
      },
      4,
    );

    const layers = LAYER_KINDS.lightning_attn.make(core, 1, [fact]);
    const step = layers.layer(0, fact);

    // Sequential decode parity
    for (let t = 0; t < c.xSeq.length; t++) {
      room.F.set(c.xSeq[t], xb / 4);
      step(1, t);
      expectCloseArray(room.F.subarray(xb2 / 4, xb2 / 4 + 8), c.stepOuts[t], 1e-5, `lightning step[${t}]`);
    }

    // clear() + batched prefill parity
    layers.clear?.();
    for (let t = 0; t < c.xSeq.length; t++) {
      room.F.set(c.xSeq[t], (xb + t * S) / 4);
    }
    step(c.xSeq.length, 0);
    for (let t = 0; t < c.xSeq.length; t++) {
      const yOff = (xb2 + t * S) / 4;
      expectCloseArray(room.F.subarray(yOff, yOff + 8), c.prefillOuts[t], 1e-5, `lightning prefill[${t}]`);
    }
  });

  it("rejects non-divisible nHeads/kvHeads in lightningAttn extension", () => {
    const { core } = makeBaseCore(8, 4, 1, {
      lightningAttn: { nHeads: 4, kvHeads: 3, headDim: 2 },
    });
    expect(() => lightningAttn.make(core, 1)).toThrow(/divisible by kvHeads/);
  });
});

describe("T3140.1.1: Cross-Attention CPU dispatch Python parity", () => {
  it("matches Python seq2seq T5 (scale=1.0, lazy encoderHidden projection) and scaled BART/Marian (with biases and precomputed KV)", () => {
    const c = ref.crossAttn;
    const fact = makeLayerFact(8, 4);

    // 1. T5-style: scale=1.0, lazy projection from encoderHidden via wk/wv
    {
      const { core, room, xb, xb2, S } = makeBaseCore(8, 4, c.decSeq.length, {
        crossAttention: {
          nHeads: 4,
          headDim: 2,
          encLen: 3,
          encoderHidden: Float32Array.from(c.encHidden),
          scale: 1.0,
          layers: [
            {
              wq: Float32Array.from(c.wq),
              wk: Float32Array.from(c.wk),
              wv: Float32Array.from(c.wv),
              wo: Float32Array.from(c.wo),
            },
          ],
        },
      });
      const layers = LAYER_KINDS.cross_attention.make(core, 1, [fact]);
      const step = layers.layer(0, fact);
      for (let t = 0; t < c.decSeq.length; t++) {
        room.F.set(c.decSeq[t], (xb + t * S) / 4);
      }
      step(c.decSeq.length, 0);
      for (let t = 0; t < c.decSeq.length; t++) {
        const yOff = (xb2 + t * S) / 4;
        expectCloseArray(room.F.subarray(yOff, yOff + 8), c.t5Outs[t], 1e-5, `cross_attention T5[${t}]`);
      }

      // clear() resets cached KV and re-projection yields identical outputs
      layers.clear?.();
      step(c.decSeq.length, 0);
      for (let t = 0; t < c.decSeq.length; t++) {
        const yOff = (xb2 + t * S) / 4;
        expectCloseArray(room.F.subarray(yOff, yOff + 8), c.t5Outs[t], 1e-5, `cross_attention T5 after clear[${t}]`);
      }
    }

    // 2. Standard scaled style (1/sqrt(headDim)) with biases & precomputed encK/encV
    {
      const { core, room, xb, xb2 } = makeBaseCore(8, 4, 2, {
        crossAttention: {
          nHeads: 4,
          headDim: 2,
          encLen: 3,
          layers: [
            {
              wq: Float32Array.from(c.wq),
              wo: Float32Array.from(c.wo),
              bq: Float32Array.from(c.bq),
              bo: Float32Array.from(c.bo),
              encK: Float32Array.from(c.encK),
              encV: Float32Array.from(c.encV),
            },
          ],
        },
      });
      const layers = crossAttention.make(core, 1, [fact]);
      const step = layers.layer(0, fact);
      for (let t = 0; t < c.decSeq.length; t++) {
        room.F.set(c.decSeq[t], xb / 4);
        step(1, t);
        expectCloseArray(room.F.subarray(xb2 / 4, xb2 / 4 + 8), c.scaledOuts[t], 1e-5, `cross_attention scaled[${t}]`);
      }
    }

    // 3. encLen=0 produces zeros
    {
      const { core, room, xb, xb2 } = makeBaseCore(8, 4, 1, {
        crossAttention: { nHeads: 4, headDim: 2, encLen: 0 },
      });
      const step = crossAttention.make(core, 1, [fact]).layer(0, fact);
      room.F.set(c.decSeq[0], xb / 4);
      room.F.fill(9, xb2 / 4, xb2 / 4 + 8);
      step(1, 0);
      expectCloseArray(room.F.subarray(xb2 / 4, xb2 / 4 + 8), new Array(8).fill(0), 0, "cross_attention encLen=0");
    }
  });
});

describe("T3140.1.2: moeFfn relu2 and xielu activation Python parity", () => {
  function runMoeCase(opts: {
    planActivation: Plan["activation"];
    classicActivation?: "relu2" | "xielu" | null;
    customXielu?: boolean;
    denseLayer?: boolean;
  }): Float32Array {
    const c = ref.moe;
    const dim = c.x.length;
    const experts = c.w1.length;
    const expertDim = 4;
    const sharedDim = 4;
    const room = makeRoom();
    const S = 128;
    const x = room.alloc(S);
    const xb = room.alloc(S);
    const xb2 = room.alloc(S);
    const hb = room.alloc(S);
    const hb2 = room.alloc(S);
    const moeLogits = room.alloc(S);
    const moeOut = room.alloc(S);
    const routerAddr = room.alloc(experts * dim * 4);
    const sharedGateAddr = room.alloc(dim * 4);
    room.F.set(c.router, routerAddr / 4);
    room.F.set(c.sharedGate, sharedGateAddr / 4);
    room.F.set(c.x, xb / 4);
    room.F.fill(0, x / 4, x / 4 + dim);

    const makeWeightMap = new Map<number, { data: Float32Array[]; rows: number; cols: number }>();
    let nextId = 1;
    const registerMat = (slices: Float32Array[], rows: number, cols: number): Held => {
      const id = nextId++;
      makeWeightMap.set(id, { data: slices, rows, cols });
      return { rows, n: cols, kind: "f32", layer: (l: number) => [id, l] };
    };

    const mats: Record<string, Held> = {
      moe_w1: registerMat(c.w1.map((a) => Float32Array.from(a)), expertDim, dim),
      moe_w2: registerMat(c.w2.map((a) => Float32Array.from(a)), dim, expertDim),
      moe_w3: registerMat(c.w3.map((a) => Float32Array.from(a)), expertDim, dim),
      moe_shared_w1: registerMat([Float32Array.from(c.sharedW1)], sharedDim, dim),
      moe_shared_w2: registerMat([Float32Array.from(c.sharedW2)], dim, sharedDim),
      moe_shared_w3: registerMat([Float32Array.from(c.sharedW3)], sharedDim, dim),
      w1: registerMat([Float32Array.from(c.denseW1)], expertDim, dim),
      w2: registerMat([Float32Array.from(c.denseW2)], dim, expertDim),
      w3: registerMat([Float32Array.from(c.denseW3)], expertDim, dim),
    };

    const core: Core = {
      plan: {
        dim,
        hidden_dim: expertDim,
        activation: opts.planActivation,
        moe: {
          experts,
          top_k: 2,
          shared: 1,
          expert_dim: expertDim,
          shared_dim: sharedDim,
          norm_topk: true,
          router: "softmax",
          dense_layers: opts.denseLayer ? [0] : [],
        },
        layers: [makeLayerFact(dim, 2)],
      } as unknown as Plan,
      sizes: {} as Sizes,
      eps: 1e-5,
      k: {
        add: (dst: number, src: number, n: number) => {
          for (let i = 0; i < n; i++) {
            room.F[dst / 4 + i] = Math.fround(room.F[dst / 4 + i] + room.F[src / 4 + i]);
          }
        },
        mul_mat_vec_f32: (outAddr: number, inAddr: number, wAddr: number, n: number, _row0: number, rows: number) => {
          const inOff = inAddr / 4;
          const wOff = wAddr / 4;
          const outOff = outAddr / 4;
          for (let r = 0; r < rows; r++) {
            let acc = 0;
            for (let j = 0; j < n; j++) acc += room.F[wOff + r * n + j] * room.F[inOff + j];
            room.F[outOff + r] = Math.fround(acc);
          }
        },
      } as unknown as Core["k"],
      room,
      floats: (name) => {
        if (name === "moe_router") return routerAddr;
        if (name === "moe_shared_gate") return sharedGateAddr;
        return 0;
      },
      matrix: (name) => mats[name] ?? null,
      at: { x, xb, xb2, hb, hb2, moeLogits, moeOut },
      S,
      matmuls: (input: number, count: number, list: Product[]) => {
        for (const [held, outAddr, outStride, layerIdx] of list) {
          if (!held) throw new Error("missing held matrix");
          const [id, sliceIdx] = held.layer(layerIdx);
          const entry = makeWeightMap.get(id);
          if (!entry) throw new Error(`unknown matrix id ${id}`);
          const w = entry.data[sliceIdx];
          for (let t = 0; t < count; t++) {
            const inOff = (input + t * S) / 4;
            const outOff = (outAddr + t * outStride) / 4;
            for (let r = 0; r < entry.rows; r++) {
              let acc = 0;
              for (let j = 0; j < entry.cols; j++) acc += w[r * entry.cols + j] * room.F[inOff + j];
              room.F[outOff + r] = Math.fround(acc);
            }
          }
        }
      },
      phase: () => {},
      cache: {} as Core["cache"],
      extensions: opts.classicActivation || opts.customXielu
        ? {
            classic: {
              activation: opts.classicActivation ?? null,
              xielu: opts.customXielu ? { alphaP: 1.2, alphaN: 0.4, beta: 0.25, eps: -1e-4 } : null,
            },
          }
        : undefined,
    };

    const run = moeFfn(core);
    run(0, 1);
    return room.F.slice(x / 4, x / 4 + dim);
  }

  it("matches Python MoE routed + shared expert output with relu2 (plan.activation and classic override)", () => {
    expectCloseArray(runMoeCase({ planActivation: "relu2" }), ref.moe.relu2RoutedOut, 1e-5, "moeFfn(plan relu2)");
    expectCloseArray(
      runMoeCase({ planActivation: "silu", classicActivation: "relu2" }),
      ref.moe.relu2RoutedOut,
      1e-5,
      "moeFfn(classic relu2)",
    );
  });

  it("matches Python MoE routed + shared expert output with xielu (default and custom params)", () => {
    expectCloseArray(runMoeCase({ planActivation: "xielu" }), ref.moe.xieluDefaultRoutedOut, 1e-5, "moeFfn(plan xielu)");
    expectCloseArray(
      runMoeCase({ planActivation: "silu", classicActivation: "xielu" }),
      ref.moe.xieluDefaultRoutedOut,
      1e-5,
      "moeFfn(classic xielu default)",
    );
    expectCloseArray(
      runMoeCase({ planActivation: "xielu", customXielu: true }),
      ref.moe.xieluCustomRoutedOut,
      1e-5,
      "moeFfn(xielu custom)",
    );
  });

  it("matches Python dense_layers dispatch in moeFfn with relu2 and xielu", () => {
    expectCloseArray(
      runMoeCase({ planActivation: "relu2", denseLayer: true }),
      ref.moe.relu2DenseOut,
      1e-5,
      "moeFfn(dense_layers relu2)",
    );
    expectCloseArray(
      runMoeCase({ planActivation: "xielu", customXielu: true, denseLayer: true }),
      ref.moe.xieluCustomDenseOut,
      1e-5,
      "moeFfn(dense_layers xielu custom)",
    );
  });

  it("still rejects unsupported MoE activations", () => {
    expect(() => runMoeCase({ planActivation: "relu" })).toThrow(/no MoE FFN whose activation is "relu"/);
  });
});
