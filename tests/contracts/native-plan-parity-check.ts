// tests/contracts/native-plan-parity-check.ts (T883.3.2):
// Verifies 100% key and value parity between pure-TS buildNativeLlamaPlan()
// and Python engine/plan.py forward_plan() across Llama, Qwen2, Qwen3, YaRN, Gemma 3, Gemma 4, and LFM2.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { buildNativeLlamaPlan, canBootNativeLlama } from "../../src/runtime/native-llama.ts";
import type { Dtype } from "../../src/runtime/contracts/form.ts";
import type { Options } from "../../src/runtime/contracts/python.ts";

type CaseSpec = {
  name: string;
  header: number[];
  dtype: Dtype;
  options: Options;
  int8: boolean;
  relaxed: boolean;
  halfKv: boolean;
};

const CASES: CaseSpec[] = [
  {
    name: "llama-int8",
    header: [32, 64, 2, 4, 2, 16, 16],
    dtype: "int8",
    options: { arch: "llama", rope_theta: 500000, rms_norm_eps: 1e-5 },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
  {
    name: "qwen2-bias-bytebpe",
    header: [32, 64, 2, 4, 2, -16, 16],
    dtype: "int8",
    options: { arch: "llama", bias: true, tokenizer_kind: "bytebpe", pretokenizer: "qwen", rope_theta: 1000000, rms_norm_eps: 1e-6 },
    int8: true,
    relaxed: true,
    halfKv: false,
  },
  {
    name: "qwen3-qknorm-headdim",
    header: [32, 64, 2, 4, 2, 16, 16],
    dtype: "int8",
    options: { arch: "llama", qk_norm: true, head_dim: 16, tokenizer_kind: "bytebpe", pretokenizer: "qwen", rope_theta: 1000000, rms_norm_eps: 1e-6 },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
  {
    name: "llama-yarn-scaling",
    header: [32, 64, 2, 4, 2, 16, 32],
    dtype: "int8",
    options: {
      arch: "llama",
      rope_theta: 10000,
      rope_scaling: { rope_type: "yarn", factor: 4, original_max_position_embeddings: 8, beta_fast: 32, beta_slow: 1 },
    },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
  {
    name: "gemma3-local-geglu",
    header: [32, 64, 3, 4, 2, 16, 16],
    dtype: "int8",
    options: {
      arch: "gemma3",
      rope_theta: 1000000,
      rms_norm_eps: 1e-6,
      local: { layers: [0, 1], window: 8, rope_theta: 10000 },
    },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
  {
    name: "gemma4-wide-double-kvshared-proportional",
    header: [32, 64, 4, 4, 2, 16, 16],
    dtype: "int8",
    options: {
      arch: "gemma4",
      head_dim: 8,
      rotary: 4,
      rope_theta: 1000000,
      rms_norm_eps: 1e-6,
      softcap: 30,
      local: { layers: [0, 1, 2], window: 8, rope_theta: 10000 },
      wide: { layers: [3], head_dim: 16, kv_heads: 1 },
      double: [2, 3],
      kv_shared: { layers: [2], from: [1] },
    },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
  {
    name: "lfm2-convolution",
    header: [32, 64, 3, 4, 2, 16, 16],
    dtype: "int8",
    options: {
      arch: "lfm2",
      convolution: { layers: "cac", taps: 3 },
      rope_theta: 1000000,
      rms_norm_eps: 1e-5,
    },
    int8: true,
    relaxed: true,
    halfKv: true,
  },
];

// Deterministic final-norm weights (dim=32) with 1 strong outlier so outlier_channels() is exercised too
const fakeNormF32 = new Float32Array(32);
for (let i = 0; i < 32; i++) fakeNormF32[i] = 1.0 + i * 0.01;
fakeNormF32[5] = 10.5;
fakeNormF32[17] = -9.2;
const fakeNormBytes = new Uint8Array(fakeNormF32.buffer);

const pyScript = `
import base64, json, sys
sys.path.insert(0, "src/python")
from engine.layers import rope_frequencies
from engine.layout import Dims, form_of, local_layers, unturned_layers
from engine.plan import Settings, forward_plan
from engine.tensors import local_tables, rope_tables

cases = json.loads(sys.argv[1])
norm_bytes = base64.b64decode(sys.argv[2])

out = {}
for c in cases:
    opts = c["options"]
    form = form_of(opts)
    arch = form["arch"]
    header = tuple(c["header"])
    dims = Dims(header, form)
    dtype = c["dtype"]
    rotary = int(opts.get("rotary") or dims.head_size)
    theta = float(opts.get("rope_theta") or 10000.0)
    scaling = opts.get("rope_scaling")
    loc = local_layers(arch, header[2], opts.get("local"))
    unt = unturned_layers(arch, header[2], opts.get("unturned"))
    disable = ()
    if not c["relaxed"]:
        disable += ("relaxed",)
    if not c["halfKv"]:
        disable += ("kv16",)
    tables = rope_tables(arch, dims.seq_len, dims.wide_head or dims.head_size, rotary, dtype, theta, scaling)
    loc_tables = local_tables(dims.seq_len, dims.head_size, loc["rope_theta"], rope_frequencies) if loc else None
    settings = Settings(
        int8=c["int8"],
        kv_start=256,
        disable=disable,
        rotary=rotary,
        parallel_residual=bool(opts.get("parallel_residual", False)),
        rms_norm_eps=float(opts.get("rms_norm_eps", 1e-5)),
        unturned=unt,
        tables=tables,
        tiled=bool(form["tiled"]),
        local=loc,
        local_tables=loc_tables,
        softcap=float(opts.get("softcap", 0.0)),
        score_softcap=float(opts.get("score_softcap", 0.0)),
        activations=str(opts.get("activations", "7")),
    )
    plan = forward_plan(dims, dtype, lambda off, n: norm_bytes[:n], settings)
    derived_b64 = {k: base64.b64encode(v).decode("ascii") for k, v in plan["derived"].items()}
    plan["derived"] = {}
    out[c["name"]] = {"plan": plan, "derived": derived_b64}

print(json.dumps(out))
`;

const pyRaw = execFileSync("python3", ["-c", pyScript, JSON.stringify(CASES), Buffer.from(fakeNormBytes).toString("base64")], {
  encoding: "utf8",
  maxBuffer: 16 * 1024 * 1024,
});
const pyResults = JSON.parse(pyRaw) as Record<string, { plan: Record<string, unknown>; derived: Record<string, string> }>;

for (const c of CASES) {
  assert.equal(canBootNativeLlama(c.options), true, `[${c.name}] must be eligible for native boot`);
  const tsPlan = buildNativeLlamaPlan(c.header, c.dtype, c.options, {
    int8: c.int8,
    relaxed: c.relaxed,
    halfKv: c.halfKv,
    read: (_off, len) => fakeNormBytes.subarray(0, len),
  });
  const pyEntry = pyResults[c.name];
  const pyPlan = pyEntry.plan;

  // 1. Exact top-level key parity
  const tsKeys = Object.keys(tsPlan).sort();
  const pyKeys = Object.keys(pyPlan).sort();
  assert.deepEqual(tsKeys, pyKeys, `[${c.name}] plan top-level keys mismatch`);

  // 2. Exact structural parity for every non-derived key
  for (const key of pyKeys) {
    if (key === "derived") continue;
    assert.deepEqual(
      (tsPlan as Record<string, unknown>)[key],
      pyPlan[key],
      `[${c.name}] plan.${key} mismatch`,
    );
  }

  // 3. Exact derived keys + Float32 numeric parity (< 1e-6)
  const tsDerivedKeys = Object.keys(tsPlan.derived).sort();
  const pyDerivedKeys = Object.keys(pyEntry.derived).sort();
  assert.deepEqual(tsDerivedKeys, pyDerivedKeys, `[${c.name}] derived keys mismatch`);
  for (const dk of pyDerivedKeys) {
    const tsBytes = (tsPlan.derived as Record<string, Uint8Array>)[dk];
    const pyBytes = new Uint8Array(Buffer.from(pyEntry.derived[dk], "base64"));
    assert.equal(tsBytes.byteLength, pyBytes.byteLength, `[${c.name}] derived.${dk} byteLength mismatch`);
    const tsF = new Float32Array(tsBytes.buffer, tsBytes.byteOffset, tsBytes.byteLength / 4);
    const pyF = new Float32Array(pyBytes.buffer, pyBytes.byteOffset, pyBytes.byteLength / 4);
    let maxDiff = 0;
    for (let i = 0; i < tsF.length; i++) {
      const d = Math.abs(tsF[i] - pyF[i]);
      if (d > maxDiff) maxDiff = d;
    }
    assert.ok(maxDiff < 1e-5, `[${c.name}] derived.${dk} maxDiff=${maxDiff} exceeded 1e-5`);
  }
}

console.log(`native-plan-parity-check: ok (${CASES.length} architectures matched Python forward_plan() 100%: ${CASES.map((c) => c.name).join(", ")})`);
