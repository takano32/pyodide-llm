// tests/runtime/ergo-residual-check.ts (T845.2.2):
// Verifies CPU Ergo double-RMSNorm + per-dim learned residual gate against Python NumPy reference.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { ergoPerDimResidualAddCpu } from "../../src/runtime/forward/ergo.ts";

const pyScript = `
import json, numpy as np
from engine.ergo_ops import ergo_per_dim_residual_add

rng = np.random.default_rng(77)
dim = 32
residual = rng.standard_normal((dim,), dtype=np.float32)
sub_out = rng.standard_normal((dim,), dtype=np.float32)
norm_out = (1.0 + rng.standard_normal((dim,), dtype=np.float32) * 0.1).astype(np.float32)
gate = rng.standard_normal((dim,), dtype=np.float32)

out_sig = ergo_per_dim_residual_add(residual, sub_out, norm_out, gate, eps=1e-6, use_sigmoid=True)
out_id = ergo_per_dim_residual_add(residual, sub_out, norm_out, gate, eps=1e-6, use_sigmoid=False)
print(json.dumps({
    "dim": dim,
    "residual": residual.tolist(),
    "sub_out": sub_out.tolist(),
    "norm_out": norm_out.tolist(),
    "gate": gate.tolist(),
    "out_sig": out_sig.tolist(),
    "out_id": out_id.tolist(),
}))
`;

const raw = execFileSync("python3", ["-c", pyScript], {
  env: { ...process.env, PYTHONPATH: "src/python" },
  encoding: "utf-8",
});
const ref = JSON.parse(raw);

const outSig = ergoPerDimResidualAddCpu(
  new Float32Array(ref.residual),
  new Float32Array(ref.sub_out),
  new Float32Array(ref.norm_out),
  new Float32Array(ref.gate),
  1e-6,
  true,
);
const outId = ergoPerDimResidualAddCpu(
  new Float32Array(ref.residual),
  new Float32Array(ref.sub_out),
  new Float32Array(ref.norm_out),
  new Float32Array(ref.gate),
  1e-6,
  false,
);

let maxDiff = 0;
for (let i = 0; i < ref.dim; i++) {
  maxDiff = Math.max(maxDiff, Math.abs(outSig[i] - ref.out_sig[i]), Math.abs(outId[i] - ref.out_id[i]));
}
assert.ok(maxDiff < 1e-5, `maxDiff=${maxDiff}`);
console.log(`ergo-residual-check: ok (maxDiff=${maxDiff.toExponential(2)})`);
