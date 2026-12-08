// tests/contracts/checkpoint-dtype-check.ts (T872.1.1): Verifies exact parity between pure-TS
// checkpointDtype() (src/runtime/checkpoint-dtype.ts) and Python's llm.checkpoint_dtype() across
// all 14 architectures, all 6 dtypes, MoE, Gemma4 wide/double/kv_shared/per_layer, block kinds, and error paths.
//
//   node tests/contracts/checkpoint-dtype-check.ts
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { checkpointDtype, dtypeWeights, externalTensors, placedCheckpoint } from "../../src/runtime/checkpoint-dtype.ts";
import type { Dtype } from "../../src/runtime/contracts/form.ts";

type Case = { name: string; header: number[]; options?: Record<string, unknown> };

const CASES: Case[] = [
  { name: "llama", header: [128, 256, 2, 4, 2, 512, 128] },
  { name: "llama untied + bias + qk_norm + head_dim", header: [128, 256, 2, 4, 2, -512, 128], options: { bias: true, qk_norm: true, head_dim: 64 } },
  { name: "llama moe + shared", header: [128, 256, 2, 4, 2, 512, 128], options: { moe: { experts: 4, top_k: 2, shared: 1, expert_dim: 128, shared_dim: 128 } } },
  { name: "gpt2", header: [128, 256, 2, 4, 4, 512, 128], options: { arch: "gpt2" } },
  { name: "neox", header: [128, 256, 2, 4, 4, 512, 128], options: { arch: "neox" } },
  { name: "qwen35", header: [128, 256, 4, 4, 2, 512, 128], options: { arch: "qwen35", linear: { every: 4, key_heads: 2, value_heads: 4, key_dim: 32, value_dim: 32, conv: 4 } } },
  { name: "lfm2", header: [128, 256, 4, 4, 2, 512, 128], options: { arch: "lfm2", convolution: { layers: "caca", taps: 3 } } },
  { name: "lfm3", header: [128, 256, 4, 4, 2, 512, 128], options: { arch: "lfm3", convolution: { layers: "caca", taps: 3 } } },
  { name: "gemma2", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "gemma2" } },
  { name: "gemma3", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "gemma3" } },
  { name: "gemma4 full", header: [128, 256, 4, 4, 2, 512, 128], options: { arch: "gemma4", head_dim: 32, wide: { layers: [2, 3], head_dim: 64, kv_heads: 1 }, double: [3], kv_shared: { layers: [3], from: [2] }, per_layer: 64 } },
  { name: "spark", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "spark" } },
  { name: "plamo3", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "plamo3" } },
  { name: "bitnet", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "bitnet" } },
  { name: "phi3", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "phi3" } },
  { name: "stablelm", header: [128, 256, 2, 4, 2, 512, 128], options: { arch: "stablelm", bias: true } },
  { name: "blocks kinds (Q4_K + Q2_K)", header: [256, 512, 2, 4, 2, 512, 128], options: { kinds: { wq: "Q4_K", w1: ["Q4_K", "Q2_K"] } } },
];

const pyScript = `
import json, sys
sys.path.insert(0, "src/python")
from engine.checkpoint import checkpoint_dtype, dtype_weights, external_tensors
from engine.dtypes import DTYPES
from engine.layout import file_size, placed, suited, tensor_rows

cases = json.loads(sys.stdin.read())
out = []
for c in cases:
    rows = tensor_rows(c["header"], c.get("options"))
    entries = []
    for dt in DTYPES:
        if dt in ("int6", "ternary", "binary") and not suited(rows, dt):
            continue
        sz = file_size(rows, dt)
        got = checkpoint_dtype(c["header"], sz, c.get("options"))
        pl = [{"name": p.row.name, "offset": p.offset, "size": p.size, "group": p.group, "scales": p.scales} for p in placed(rows, dt)]
        entries.append({"dtype": dt, "size": sz, "got": got, "placed": pl, "ext": external_tensors(c["header"], dt, c.get("options")), "dw": dtype_weights(c["header"], dt, c.get("options"))})
    out.append({"name": c["name"], "entries": entries})
print(json.dumps(out))
`;

const py = spawnSync(process.env.PYTHON || "python3", ["-c", pyScript], {
  input: JSON.stringify(CASES),
  encoding: "utf8",
});
assert.equal(py.status, 0, `Python reference failed: ${py.stderr}`);

const expected = JSON.parse(py.stdout) as Array<{ name: string; entries: Array<{ dtype: string; size: number; got: string; placed: Array<{ name: string; offset: number; size: number; group: number; scales: number }>; ext: Record<string, unknown>; dw: number }> }>;
let checked = 0;
for (let i = 0; i < CASES.length; i++) {
  const c = CASES[i];
  for (const entry of expected[i].entries) {
    const tsGot = checkpointDtype(c.header, entry.size, c.options);
    assert.equal(tsGot, entry.got, `${c.name} (${entry.dtype}, size=${entry.size}): TS=${tsGot} != Python=${entry.got}`);
    const tsPlaced = placedCheckpoint(c.header, entry.dtype as Dtype, c.options).map((p) => ({ name: p.name, offset: p.offset, size: p.size, group: p.group, scales: p.scales }));
    assert.deepEqual(tsPlaced, entry.placed, `${c.name} (${entry.dtype}): placedCheckpoint mismatch`);
    assert.deepEqual(externalTensors(c.header, entry.dtype as Dtype, c.options), entry.ext, `${c.name} (${entry.dtype}): externalTensors mismatch`);
    assert.equal(dtypeWeights(c.header, entry.dtype as Dtype, c.options), entry.dw, `${c.name} (${entry.dtype}): dtypeWeights mismatch`);
    checked++;
  }
}

// Error path checks
assert.throws(() => checkpointDtype([0, 256, 2, 4, 2, 512, 128], 1024), /header makes no sense/);
assert.throws(() => checkpointDtype([128, 256, 2, 4, 2, 512, 128], 12345), /its header asks for/);
assert.throws(() => checkpointDtype([128, 256, 2, 4, 2, 512, 128], 1024, { arch: "unknown-arch" }), /no architecture called/);
assert.throws(() => checkpointDtype([128, 256, 2, 4, 2, 512, 128], 1024, { arch: "qwen35" }), /go together/);
assert.throws(() => checkpointDtype([128, 256, 2, 4, 2, 512, 128], 1024, { arch: "lfm2", convolution: { layers: "ac", taps: 1 } }), /convolution layers/);

console.log(`checkpoint-dtype-check: ok (${checked} architecture/dtype combinations matched Python 1-to-1 + 5 error cases)`);
