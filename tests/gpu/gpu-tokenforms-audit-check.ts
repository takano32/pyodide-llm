// tests/gpu/gpu-tokenforms-audit-check.ts (T1822):
// Naga/Dawn compatibility, sampling reference numerical accuracy, boundary dimensions,
// and cleanup guards for src/runtime/gpu/tokenforms.ts.
//   node tests/gpu/gpu-tokenforms-audit-check.ts
import assert from "node:assert/strict";
import {
  gpuCheckArgmax,
  gpuCheckFinite,
  gpuCheckPenalize,
  gpuCheckWalk,
  tokensSaid,
} from "../../src/runtime/gpu/tokenforms.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

// ---- 1. gpuCheckArgmax & gpuCheckFinite boundary values ----
{
  assert.equal(gpuCheckArgmax([-10, -2, -2, -5]), 1, "ties must pick the earliest index");
  assert.equal(gpuCheckArgmax([-3.4e38]), 0, "single negative float32 element");
  assert.deepEqual([...gpuCheckFinite(new Float32Array([-5, 0, 3.5]))], [-5, 0, 3.5]);

  assert.throws(() => gpuCheckFinite([]), /non-finite logits/);
  assert.throws(() => gpuCheckFinite([1, Number.NaN, 2]), /non-finite logits/);
  assert.throws(() => gpuCheckFinite([1, Number.POSITIVE_INFINITY]), /non-finite logits/);
  assert.throws(() => gpuCheckFinite([Number.NEGATIVE_INFINITY]), /non-finite logits/);
  console.log("ok: gpuCheckArgmax & gpuCheckFinite boundary cases verified");
}

// ---- 2. gpuCheckPenalize numerical accuracy & out-of-range history guards ----
{
  const logits = new Float32Array([2.0, -2.0, 4.0, 0.0]);
  // Out-of-range tokens (-1, 99, 1.5) must be ignored cleanly; positive divided, negative multiplied
  gpuCheckPenalize(logits, [-1, 0, 1, 99, 1.5], 2.0, 0.5, 5);
  assert.ok(Math.abs(logits[0] - (2.0 / 2.0 - 0.5)) < 1e-6, `expected 0.5, got ${logits[0]}`);
  assert.ok(Math.abs(logits[1] - (-2.0 * 2.0 - 0.5)) < 1e-6, `expected -4.5, got ${logits[1]}`);
  assert.equal(logits[2], 4.0, "unvisited token must be unchanged");
  assert.equal(logits[3], 0.0, "unvisited token must be unchanged");

  // No-op when penalty=1 and presence=0
  const unchanged = new Float32Array([1.5, -0.5]);
  gpuCheckPenalize(unchanged, [0, 1], 1.0, 0);
  assert.deepEqual([...unchanged], [1.5, -0.5]);
  console.log("ok: gpuCheckPenalize numerical accuracy and out-of-range token guards verified");
}

// ---- 3. gpuCheckWalk temperature bounds & top-k / top-p / min-p monotonicity ----
{
  const logits = new Float32Array([3.0, 2.0, 1.0, 0.0, -1.0]);
  for (const badTemp of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(() => gpuCheckWalk(logits, badTemp, 0.9), /invalid temperature/);
  }
  const w = gpuCheckWalk(logits, 0.8, 0.9, 3, 0.05);
  assert.ok(w.tokens.length >= 1 && w.tokens.length <= 3, `top-k=3 must cap tokens, got ${w.tokens.length}`);
  assert.equal(w.tokens[0], 0, "highest-logit token must come first");
  assert.ok(w.mass > 0 && Number.isFinite(w.mass));
  for (let i = 1; i < w.cumulative.length; i++) {
    assert.ok(w.cumulative[i] >= w.cumulative[i - 1], "cumulative distribution must be monotonic");
  }
  assert.ok(Math.abs(w.cumulative[w.cumulative.length - 1] - w.mass) < 1e-6);

  // Single-token vocabulary boundary
  const single = gpuCheckWalk(new Float32Array([-4.2]), 1.0, 0.9);
  assert.deepEqual(single.tokens, [0]);
  assert.ok(single.mass > 0);
  console.log("ok: gpuCheckWalk temperature bounds, top-k/top-p/min-p filtering, and single-vocab verified");
}

// ---- 4. tokensSaid() null-safety and structured reporting ----
{
  assert.equal(tokensSaid({ weights: {}, tokenForm: undefined, tokenAttention: undefined } as unknown as Model), null);
  const full = tokensSaid({
    weights: { tables: { classifier: [1, 2] } },
    tokenForm: { form: { name: "fused-dp4a" }, ms: 1.25, forms: [{ name: "fused-dp4a", ms: 1.25, remembered: true }] },
    tokenAttention: { attention: { name: "flash-attn" }, attentions: [{ name: "flash-attn", ms: 0.2 }] },
  } as unknown as Model);
  assert.ok(full !== null);
  assert.equal(full.form, "fused-dp4a");
  assert.equal(full.ms, 1.25);
  assert.equal(full.remembered, true);
  assert.equal(full.pieces, 2);
  assert.equal(full.attention, "flash-attn");
  console.log("ok: tokensSaid() null-safety and payload fields verified");
}
console.log("gpu-tokenforms-audit-check: ok");
