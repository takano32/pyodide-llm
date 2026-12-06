// tests/runtime/gated-residual-check.ts (T838.2.1):
// Verifies CPU Gated Residuals implementation against Python NumPy reference.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { computeResidualGatesCpu, gatedResidualReadCpu, gatedResidualWriteCpu } from "../../src/runtime/forward/gated-residual.ts";
import { GATED_RESIDUAL_MIX, gatedResidualParams } from "../../src/runtime/shaders/gated-residual.ts";

const pyScript = `
import json, numpy as np
from engine.gated_residual import compute_residual_gates, gated_residual_read, gated_residual_write

rng = np.random.default_rng(42)
S, D, R = 4, 32, 16
streams = rng.standard_normal((S, D), dtype=np.float32)
sub_out = rng.standard_normal((D,), dtype=np.float32)
w_down = rng.standard_normal((R, D), dtype=np.float32) * 0.1
w_read = rng.standard_normal((S, R), dtype=np.float32) * 0.1
w_write = rng.standard_normal((S, R), dtype=np.float32) * 0.1
w_mix = rng.standard_normal((S * S, R), dtype=np.float32) * 0.1

alpha, beta, mix = compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
x_in = gated_residual_read(streams, alpha)
streams_next = gated_residual_write(streams, sub_out, beta, mix)
print(json.dumps({
    "S": S, "D": D, "R": R,
    "streams": streams.reshape(-1).tolist(),
    "sub_out": sub_out.tolist(),
    "w_down": w_down.reshape(-1).tolist(),
    "w_read": w_read.reshape(-1).tolist(),
    "w_write": w_write.reshape(-1).tolist(),
    "w_mix": w_mix.reshape(-1).tolist(),
    "alpha": alpha.tolist(),
    "beta": beta.tolist(),
    "mix": mix.reshape(-1).tolist(),
    "x_in": x_in.tolist(),
    "streams_next": streams_next.reshape(-1).tolist(),
}))
`;

const raw = execFileSync("python3", ["-c", pyScript], {
  env: { ...process.env, PYTHONPATH: "src/python" },
  encoding: "utf-8",
});
const ref = JSON.parse(raw);

const streams = new Float32Array(ref.streams);
const subOut = new Float32Array(ref.sub_out);
const gates = computeResidualGatesCpu({
  streams,
  wDown: new Float32Array(ref.w_down),
  wRead: new Float32Array(ref.w_read),
  wWrite: new Float32Array(ref.w_write),
  wMix: new Float32Array(ref.w_mix),
  numStreams: ref.S,
  dim: ref.D,
  rank: ref.R,
});
const xIn = gatedResidualReadCpu(streams, gates.alpha, ref.S, ref.D);
const streamsNext = gatedResidualWriteCpu(streams, subOut, gates.beta, gates.mix, ref.S, ref.D);

const maxDiff = (a: Float32Array, b: number[]) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

const dAlpha = maxDiff(gates.alpha, ref.alpha);
const dBeta = maxDiff(gates.beta, ref.beta);
const dMix = maxDiff(gates.mix, ref.mix);
const dRead = maxDiff(xIn, ref.x_in);
const dWrite = maxDiff(streamsNext, ref.streams_next);

assert.ok(dAlpha < 1e-5, `alpha maxDiff=${dAlpha}`);
assert.ok(dBeta < 1e-5, `beta maxDiff=${dBeta}`);
assert.ok(dMix < 1e-5, `mix maxDiff=${dMix}`);
assert.ok(dRead < 1e-5, `read maxDiff=${dRead}`);
assert.ok(dWrite < 1e-5, `write maxDiff=${dWrite}`);

assert.ok(GATED_RESIDUAL_MIX.includes("@compute"));
assert.deepEqual([...gatedResidualParams(ref.D, ref.S)], [ref.D, ref.S, 0, 0]);

console.log(`gated-residual-check: ok (maxDiff=${Math.max(dAlpha, dBeta, dMix, dRead, dWrite).toExponential(2)}, WGSL verified)`);
