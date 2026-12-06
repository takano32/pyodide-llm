// tests/runtime/moe-forward-check.ts (T836.3.1, T836.3.2):
// End-to-end parity check of CPU Sparse MoE forward (src/runtime/forward/ffn.ts) against Python NumPy reference
// across float32 and int8, with and without shared experts, single-token forward and batched forwardMany.
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { createForward } from "../../src/runtime/forward.ts";
import { built } from "../tree.ts";

type CaseSpec = {
  name: string;
  dtype: "float32" | "int8";
  shared: number;
  shared_dim: number;
  norm_topk: boolean;
  tol: number;
  relative?: boolean;
};

const CASES: CaseSpec[] = [
  { name: "f32-shared", dtype: "float32", shared: 1, shared_dim: 64, norm_topk: true, tol: 1e-4 },
  { name: "f32-no-shared", dtype: "float32", shared: 0, shared_dim: 0, norm_topk: false, tol: 1e-4 },
  { name: "int8-shared", dtype: "int8", shared: 1, shared_dim: 64, norm_topk: true, tol: 0.25, relative: true },
];

const TOKENS = [1, 3, 5, 2, 7];

const pyScript = `
import base64, json, sys
import numpy as np
sys.path.insert(0, "src/python")
sys.path.insert(0, "tests")
sys.path.insert(0, "tests/unit")
from test_moe_forward import make_synthetic_moe_checkpoint
from engine.layout import form_of
from engine.layouts import Dims
from engine.plan import Settings, forward_plan
from llm import Llama

spec = json.loads(sys.argv[1])
tokens = spec["tokens"]
dtype = spec["dtype"]
header, moe, _, ckpt, tok = make_synthetic_moe_checkpoint(
    dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=320, seq_len=16,
    experts=4, top_k=2, shared=spec["shared"], expert_dim=64,
    shared_dim=spec["shared_dim"], norm_topk=spec["norm_topk"], dtype=dtype, seed=42,
)
model = Llama(ckpt, tok, dtype=dtype, moe=moe)
ref_logits = [model.forward(t, pos).tolist() for pos, t in enumerate(tokens)]

dims = Dims(header, form_of({"moe": moe}))
settings = Settings(int8=(dtype != "float32"), kv_start=8, rms_norm_eps=1e-5)
tables = (model.freq_cis_real, model.freq_cis_imag) if dtype != "float32" else None
plan = forward_plan(dims, dtype, lambda o, n: ckpt[o:o+n], settings._replace(tables=tables))
derived_b64 = {k: base64.b64encode(bytes(v)).decode("ascii") for k, v in plan.get("derived", {}).items()}
plan_json = {k: v for k, v in plan.items() if k != "derived"}
print(json.dumps({
    "checkpoint": base64.b64encode(ckpt).decode("ascii"),
    "plan": plan_json,
    "derived": derived_b64,
    "ref_logits": ref_logits,
}))
`;

const plainMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm")));
const relaxedMod = new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm")));

for (const c of CASES) {
  const raw = execFileSync("python3", ["-c", pyScript, JSON.stringify({ ...c, tokens: TOKENS })], {
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  const payload = JSON.parse(raw) as {
    checkpoint: string;
    plan: Record<string, unknown>;
    derived: Record<string, string>;
    ref_logits: number[][];
  };
  const ckptBytes = Buffer.from(payload.checkpoint, "base64");
  const derived: Record<string, Uint8Array> = {};
  for (const [k, v] of Object.entries(payload.derived)) {
    derived[k] = new Uint8Array(Buffer.from(v, "base64"));
  }
  const plan = { ...payload.plan, derived };

  const runEngine = (batched: boolean): number[][] => {
    const base = 16384;
    const pages = Math.ceil((base + ckptBytes.length + 4 * 1024 * 1024) / 65536);
    const memory = new WebAssembly.Memory({ initial: pages, maximum: pages + 64 });
    new Uint8Array(memory.buffer).set(ckptBytes, base);
    const engine = createForward({
      memory,
      base,
      size: ckptBytes.length,
      kernels: { plain: plainMod, relaxed: relaxedMod },
      plan: plan as Parameters<typeof createForward>[0]["plan"],
      oneThread: true,
    });
    const out = new Float32Array(320);
    engine.bind(out);
    if (batched) {
      engine.forwardMany(TOKENS.slice(0, -1), 0);
      engine.forward(TOKENS[TOKENS.length - 1], TOKENS.length - 1, true);
      return [Array.from(out)];
    }
    const results: number[][] = [];
    for (let pos = 0; pos < TOKENS.length; pos++) {
      engine.forward(TOKENS[pos], pos, true);
      results.push(Array.from(out));
    }
    return results;
  };

  const single = runEngine(false);
  const batched = runEngine(true)[0];

  // Compare single-token forward against NumPy at every position
  for (let pos = 0; pos < TOKENS.length; pos++) {
    const got = single[pos];
    const ref = payload.ref_logits[pos];
    if (c.relative) {
      let sqDiff = 0;
      let sqRef = 0;
      for (let i = 0; i < ref.length; i++) {
        const d = got[i] - ref[i];
        sqDiff += d * d;
        sqRef += ref[i] * ref[i];
      }
      const rel = Math.sqrt(sqDiff / Math.max(sqRef, 1e-12));
      if (rel > c.tol) {
        throw new Error(`[${c.name}] pos=${pos}: relative error ${rel} > ${c.tol}`);
      }
    } else {
      let maxDiff = 0;
      for (let i = 0; i < ref.length; i++) {
        const d = Math.abs(got[i] - ref[i]);
        if (d > maxDiff) maxDiff = d;
      }
      if (maxDiff > c.tol) {
        throw new Error(`[${c.name}] pos=${pos}: max diff ${maxDiff} > ${c.tol}`);
      }
    }
  }

  // Compare batched forwardMany last-token logits against single-token last-token logits
  const lastSingle = single[TOKENS.length - 1];
  let batchDiff = 0;
  for (let i = 0; i < lastSingle.length; i++) {
    const d = Math.abs(batched[i] - lastSingle[i]);
    if (d > batchDiff) batchDiff = d;
  }
  const batchTol = c.dtype === "float32" ? 1e-5 : 1e-4;
  if (batchDiff > batchTol) {
    throw new Error(`[${c.name}] forwardMany vs single-token diff ${batchDiff} > ${batchTol}`);
  }
  console.log(`ok ${c.name} (batchDiff=${batchDiff.toExponential(2)})`);
}
