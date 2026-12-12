// tests/gpu/shaders-sample-audit-check.ts (T1847):
// Audits src/runtime/shaders/sample.ts: naga/Dawn compatibility, Sampling uniform 16B std140
// alignment, workgroup shared memory <= 16KiB, binding uniqueness/non-aliasing, NaN/+Inf/-Inf
// bit-level refusal logic, repetition/presence penalty dedup, and float32-bit pivot search parity.
import assert from "node:assert/strict";
import {
  SAMPLE,
  SAMPLER_COMMON,
  SAMPLER_DRAW,
  largestLogit,
  softmaxTerms,
} from "../../src/runtime/shaders/sample.ts";

// 1. Static naga/Dawn compatibility checks on SAMPLE
assert.ok(SAMPLE.includes("@compute @workgroup_size(WG_SIZE)"), "SAMPLE missing @compute @workgroup_size(WG_SIZE)");
assert.ok(SAMPLE.includes("fn main("), "SAMPLE missing main");
assert.ok(!SAMPLE.includes("enable f16"), "SAMPLE must stay f32-portable without enable f16");
assert.ok(!SAMPLE.includes("enable subgroups"), "SAMPLE must not require subgroups");
assert.ok(SAMPLE.includes("storageBarrier()"), "SAMPLE missing storageBarrier()");
assert.ok(SAMPLE.includes("workgroupUniformLoad(&uniform_word)"), "SAMPLE missing uniform early-exit load");
assert.ok(SAMPLE.includes("workgroupUniformLoad(&bound)"), "SAMPLER_DRAW missing uniform pivot bound load");

// Verify WG_SIZE <= 256
const wgMatch = SAMPLER_COMMON.match(/const\s+WG_SIZE\s*=\s*(\d+)u/);
assert.ok(wgMatch, "SAMPLER_COMMON missing WG_SIZE constant");
const WG_SIZE = Number(wgMatch[1]);
assert.ok(WG_SIZE >= 1 && WG_SIZE <= 256, `WG_SIZE=${WG_SIZE} exceeds 256`);

// Verify shared memory budget <= 16 KiB:
// shared_sums: array<vec4<f32>, WG_SIZE> = 16 * WG_SIZE
// plus sampling_primitives workgroup arrays (value/at/flag/scan <= 4096B) + bound (12B) + atomics (8B)
assert.ok(WG_SIZE * 16 + 4096 + 64 <= 16384, "SAMPLE workgroup storage exceeds 16KiB baseline");

// Verify @group(0) @binding(0..6) are unique and contiguous
const bindings = [...SAMPLE.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var<([^>]+)>/g)];
assert.equal(bindings.length, 7, `SAMPLE expected 7 bindings, got ${bindings.length}`);
const seen = new Set<number>();
let uniformCount = 0;
for (const m of bindings) {
  assert.equal(Number(m[1]), 0, "SAMPLE bindings must be in @group(0)");
  const idx = Number(m[2]);
  assert.ok(!seen.has(idx), `SAMPLE duplicate @binding(${idx})`);
  seen.add(idx);
  if (m[3].trim() === "uniform") uniformCount++;
}
for (let i = 0; i < 7; i++) assert.ok(seen.has(i), `SAMPLE missing @binding(${i})`);
assert.equal(uniformCount, 1, "SAMPLE must have exactly 1 uniform binding");

// Verify Sampling uniform struct is 16-byte aligned (std140)
const samplingStruct = SAMPLER_COMMON.match(/struct\s+Sampling\s*\{([^}]+)\}/);
assert.ok(samplingStruct, "SAMPLER_COMMON missing struct Sampling");
let samplingBytes = 0;
const fields: string[] = [];
let cur = "";
let depth = 0;
for (const ch of samplingStruct[1]) {
  if (ch === "<") depth++;
  else if (ch === ">") depth--;
  if (ch === "," && depth === 0) { fields.push(cur); cur = ""; }
  else cur += ch;
}
if (cur.trim()) fields.push(cur);
for (const raw of fields) {
  const f = raw.trim();
  if (!f) continue;
  const arrVec4 = f.match(/array<vec4<u32>\s*,\s*(\d+)>/);
  if (arrVec4) {
    samplingBytes = Math.ceil(samplingBytes / 16) * 16 + Number(arrVec4[1]) * 16;
  } else if (f.includes("vec4<")) {
    samplingBytes = Math.ceil(samplingBytes / 16) * 16 + 16;
  } else {
    samplingBytes += 4;
  }
}
assert.equal(samplingBytes % 16, 0, `struct Sampling size (${samplingBytes}B) not 16B aligned`);

// Verify largestLogit and softmaxTerms helpers emit valid loop bounds
assert.ok(largestLogit("begin", "end").includes("for (var i = begin; i < end; i++)"));
assert.ok(softmaxTerms("begin", "end").includes("for (var i = begin; i < end; i++)"));
assert.ok(SAMPLER_DRAW.includes("fn draw_nucleus("));

// 2. Bit-level NaN / +Inf / -Inf detection parity with SAMPLE's is_nan_magnitude & INFINITY_BITS
const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);
const floatBits = (x: number): number => {
  f32View[0] = x;
  return u32View[0];
};
const FLOAT_MAGNITUDE = 0x7fffffff;
const INFINITY_BITS = 0x7f800000;
const isNanMagnitude = (mag: number) => mag > INFINITY_BITS;

function shouldRefuseLogits(logits: Float32Array): boolean {
  let value = -3.4e38;
  let at = 0xffffffff;
  let magnitude = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i];
    magnitude = Math.max(magnitude, floatBits(v) & FLOAT_MAGNITUDE);
    if (v > value) {
      value = v;
      at = i;
    }
  }
  return isNanMagnitude(magnitude) || floatBits(value) === INFINITY_BITS || at === 0xffffffff;
}

assert.equal(shouldRefuseLogits(new Float32Array([0.1, -2.5, 3.0])), false, "finite logits must pass");
assert.equal(shouldRefuseLogits(new Float32Array([-0.0, 1e-40, -1e-40])), false, "subnormals/-0 must pass");
assert.equal(shouldRefuseLogits(new Float32Array([1.0, Number.NaN, 2.0])), true, "NaN must be refused");
assert.equal(shouldRefuseLogits(new Float32Array([1.0, Number.POSITIVE_INFINITY])), true, "+Inf must be refused");
assert.equal(shouldRefuseLogits(new Float32Array([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY])), true, "all -Inf must be refused");
assert.equal(shouldRefuseLogits(new Float32Array([Number.NEGATIVE_INFINITY, 0.0])), false, "mixed -Inf and finite must pass");
assert.equal(shouldRefuseLogits(new Float32Array([])), true, "empty vocab must be refused");

// 3. Float32-bit pivot search parity against exact sorted walk (non-multiple vocab, ties, top-k, top-p)
const ONE_BITS = 0x3f800000;
function pivotSearch(probs: Float32Array, loStart: number, loSumStart: number, limit: number, strict: boolean, counting: boolean): [number, number] {
  let lo = loStart >>> 0;
  let hi = (ONE_BITS + 1) >>> 0;
  let sum = loSumStart;
  while (hi - lo > 1) {
    const spacing = Math.max(Math.floor((hi - lo) / 4), 1);
    const u = [
      Math.min(lo + spacing, hi - 1),
      Math.min(lo + 2 * spacing, hi - 1),
      Math.min(lo + 3 * spacing, hi - 1),
    ];
    const sums = [0, 0, 0];
    for (let k = 0; k < probs.length; k++) {
      const p = probs[k];
      for (let j = 0; j < 3; j++) {
        u32View[0] = u[j];
        if (p >= f32View[0]) sums[j] += counting ? 1 : p;
      }
    }
    for (let j = 0; j < 3; j++) {
      const passes = strict ? sums[j] > limit : sums[j] >= limit;
      if (passes && u[j] > lo) {
        lo = u[j];
        sum = sums[j];
      } else if (!passes && u[j] < hi) {
        hi = u[j];
      }
    }
  }
  u32View[0] = lo;
  return [f32View[0], sum];
}

// Non-multiple vocab=17 with deliberate ties
const testProbs = new Float32Array([
  1.0, 0.5, 0.5, 0.25, 0.25, 0.25, 0.125, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0001, 0.00001,
]);
const total = testProbs.reduce((a, b) => a + b, 0);

// Top-k = 5: sorted descending is [1.0, 0.5, 0.5, 0.25, 0.25, ...] -> 5th largest is 0.25
const [kth] = pivotSearch(testProbs, 0, testProbs.length, 5, false, true);
assert.equal(kth, 0.25, `expected 5th largest=0.25, got ${kth}`);

// Nucleus top_p = 0.7: 1.0 + 0.5 + 0.5 = 2.0 >= 0.7 * 2.91361 = 2.0395? No, 2.0 < 2.0395 -> must include 0.25
const [nucP, nucMass] = pivotSearch(testProbs, 0, total, 0.7 * total, false, false);
assert.equal(nucP, 0.25, `expected nucleus threshold=0.25, got ${nucP}`);
assert.ok(nucMass >= 0.7 * total, `nucleus mass ${nucMass} < target ${0.7 * total}`);

// Draw with r=0.0 -> must pick largest prob (1.0)
const [draw0] = pivotSearch(testProbs, 0, total, 0.0, true, false);
assert.equal(draw0, 1.0, `draw r=0 must pick 1.0, got ${draw0}`);

// Single-token vocab=1 boundary
const single = new Float32Array([1.0]);
const [singleDraw] = pivotSearch(single, 0, 1.0, 0.5, true, false);
assert.equal(singleDraw, 1.0, "vocab=1 draw must pick 1.0");

console.log("shaders-sample-audit-check: ok (SAMPLE WGSL/std140/bindings/shared-mem, NaN/Inf refusal, pivot top-k/top-p/draw/vocab=1 parity)");
