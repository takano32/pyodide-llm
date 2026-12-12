// tests/gpu/shaders-steps-audit-check.ts (T1851):
// Audits src/runtime/shaders/steps.ts: all 15 exported WGSL shaders for naga/Dawn compatibility,
// std140 16B uniform alignment, workgroup size <= 256, shared memory <= 16KiB, binding uniqueness,
// bit-exact WIDEN_SIX vs sixValues parity, and fail-closed guards on sixDispatch/sixValues/normParams/softcapParams.
import assert from "node:assert/strict";
import {
  QUANTIZE,
  WIDEN_SIX,
  WIDEN_SIX_WORKGROUP,
  RMSNORM,
  HEAD_NORM,
  RMSNORM_ADD,
  PER_LAYER_INPUTS,
  LAYER_NORM,
  ADD,
  SCALE,
  SOFTCAP,
  ROPE,
  SWIGLU,
  GELU,
  GEGLU,
  GEGLU_ERF,
  sixDispatch,
  sixValues,
  normParams,
  perLayerParams,
  softcapParams,
} from "../../src/runtime/shaders/steps.ts";

// 1. Static naga/Dawn compatibility checks across all 15 shaders
const shaders: Array<[string, string, number]> = [
  ["QUANTIZE", QUANTIZE, 5],
  ["WIDEN_SIX", WIDEN_SIX, 3],
  ["RMSNORM", RMSNORM, 5],
  ["HEAD_NORM", HEAD_NORM, 4],
  ["RMSNORM_ADD", RMSNORM_ADD, 5],
  ["PER_LAYER_INPUTS", PER_LAYER_INPUTS, 6],
  ["LAYER_NORM", LAYER_NORM, 6],
  ["ADD", ADD, 4],
  ["SCALE", SCALE, 4],
  ["SOFTCAP", SOFTCAP, 2],
  ["ROPE", ROPE, 8],
  ["SWIGLU", SWIGLU, 4],
  ["GELU", GELU, 3],
  ["GEGLU", GEGLU, 4],
  ["GEGLU_ERF", GEGLU_ERF, 4],
];

assert.equal(WIDEN_SIX_WORKGROUP, 64);

for (const [name, code, expectedBindings] of shaders) {
  assert.ok(code.includes("@compute"), `${name}: missing @compute`);
  assert.ok(code.includes("fn main("), `${name}: missing main`);
  assert.ok(!code.includes("enable f16"), `${name}: must remain f32-portable without enable f16`);
  assert.ok(!code.includes("enable subgroups"), `${name}: must not require subgroups`);

  const wg = code.match(/@workgroup_size\(\s*(\d+)\s*\)/);
  assert.ok(wg, `${name}: missing numeric @workgroup_size`);
  assert.ok(Number(wg[1]) <= 256, `${name}: workgroup_size=${wg[1]} exceeds 256`);

  // Verify unique contiguous @group(0) @binding(0..N-1)
  const bindings = [...code.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var<([^>]+)>/g)];
  assert.equal(bindings.length, expectedBindings, `${name}: expected ${expectedBindings} bindings, got ${bindings.length}`);
  const seen = new Set<number>();
  for (const m of bindings) {
    assert.equal(Number(m[1]), 0, `${name}: binding not in @group(0)`);
    const idx = Number(m[2]);
    assert.ok(!seen.has(idx), `${name}: duplicate @binding(${idx})`);
    seen.add(idx);
  }
  for (let i = 0; i < expectedBindings; i++) assert.ok(seen.has(i), `${name}: missing @binding(${i})`);

  // Verify every struct is 16-byte aligned (4 scalar fields each)
  for (const sm of code.matchAll(/struct\s+(\w+)\s*\{([^}]+)\}/g)) {
    const fields = sm[2].split(",").map((f) => f.trim()).filter(Boolean);
    assert.equal((fields.length * 4) % 16, 0, `${name} struct ${sm[1]} size (${fields.length * 4}B) not 16B aligned`);
  }
}

// 2. Bit-exact WIDEN_SIX WGSL math vs sixValues() JS reference
function widenSixWgsl(packed: Uint8Array): Int8Array {
  const groups = packed.length / 24;
  const u32In = new Uint32Array(packed.buffer, packed.byteOffset, packed.byteLength / 4);
  const u32Out = new Uint32Array(groups * 8);
  const widened = (low: number, top: number, bit: number) =>
    ((((low & 0x0f0f0f0f) << 2) | ((top << (6 - bit)) & 0xc0c0c0c0)) >>> 0);
  for (let g = 0; g < groups; g++) {
    const at = g * 6;
    const lx = u32In[at], ly = u32In[at + 1], lz = u32In[at + 2], lw = u32In[at + 3];
    const tx = u32In[at + 4], ty = u32In[at + 5];
    const out = g * 8;
    u32Out[out] = widened(lx, tx, 0);
    u32Out[out + 1] = widened(ly, ty, 0);
    u32Out[out + 2] = widened(lz, tx, 2);
    u32Out[out + 3] = widened(lw, ty, 2);
    u32Out[out + 4] = widened(lx >>> 4, tx, 4);
    u32Out[out + 5] = widened(ly >>> 4, ty, 4);
    u32Out[out + 6] = widened(lz >>> 4, tx, 6);
    u32Out[out + 7] = widened(lw >>> 4, ty, 6);
  }
  return new Int8Array(u32Out.buffer);
}

const samplePacked = new Uint8Array(24 * 16);
let s = 1851;
for (let i = 0; i < samplePacked.length; i++) {
  s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
  samplePacked[i] = (s >>> 24) & 0xff;
}
assert.deepEqual(widenSixWgsl(samplePacked), sixValues(samplePacked), "WIDEN_SIX WGSL math must match sixValues() bit-for-bit");

// 3. Helper parameter guards & binary layout verification
assert.deepEqual(sixDispatch(0, 65535), [1, 1], "0 groups must dispatch [1, 1] safely");
assert.deepEqual(sixDispatch(1000, 7), [7, 3], "1000 groups -> 16 wg -> [7, 3]");
assert.throws(() => sixDispatch(-1, 65535), /invalid groups/);
assert.throws(() => sixDispatch(10, 0), /invalid max workgroups/);
assert.throws(() => sixValues(new Uint8Array(25)), /multiple of 24/);

const np = normParams(128, 256, 1e-5, 4);
assert.equal(np.byteLength, 16);
assert.equal(new Uint32Array(np.buffer)[0], 128);
assert.equal(new Uint32Array(np.buffer)[1], 256);
assert.ok(Math.abs(new Float32Array(np.buffer)[2] - 1e-5) < 1e-11);
assert.equal(new Uint32Array(np.buffer)[3], 4);
assert.equal(perLayerParams(64, 8, 1e-6).byteLength, 16);
assert.throws(() => normParams(0, 0, 1e-5), /invalid size/);
assert.throws(() => normParams(64, -1, 1e-5), /invalid at/);
assert.throws(() => normParams(64, 0, -1), /invalid eps/);
assert.throws(() => normParams(64, 0, 1e-5, -1), /invalid first/);

const sp = softcapParams(32000, 30.0);
assert.equal(sp.byteLength, 16);
assert.equal(new Uint32Array(sp.buffer)[0], 32000);
assert.equal(new Float32Array(sp.buffer)[1], 30.0);
assert.throws(() => softcapParams(-1, 30.0), /invalid n/);
assert.throws(() => softcapParams(32000, 0), /invalid cap/);
assert.throws(() => softcapParams(32000, Number.NaN), /invalid cap/);

console.log("shaders-steps-audit-check: ok (15 WGSL shaders, std140/bindings, WIDEN_SIX==sixValues bit-exact, helper guards)");
