// tests/gpu/gpu-tokens-audit-check.ts (T1824):
// Naga/Dawn WGSL codegen audit, candidate filtering, 8-byte readback alignment,
// and boundary dimension guards for src/runtime/gpu/tokens.ts.
//   node tests/gpu/gpu-tokens-audit-check.ts
import assert from "node:assert/strict";
import {
  idsBytesOf,
  tokenBuffers,
  tokenCandidates,
  tokenCodes,
} from "../../src/runtime/gpu/tokens.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";
import type { TokenRole } from "../../src/runtime/gpu/tokens.ts";
import type { GpuPacking } from "../../src/runtime/contracts/gpu/protocol.ts";

// ---- 1. idsBytesOf() 8-byte mapped-range alignment & invalid input guards ----
{
  assert.equal(idsBytesOf(0), 0);
  assert.equal(idsBytesOf(1), 8);
  assert.equal(idsBytesOf(2), 8);
  assert.equal(idsBytesOf(3), 16);
  assert.equal(idsBytesOf(4), 16);
  assert.equal(idsBytesOf(15), 64);
  assert.equal(idsBytesOf(16), 64);
  for (let k = 0; k <= 32; k++) {
    const b = idsBytesOf(k);
    assert.equal(b % 8, 0, `idsBytesOf(${k})=${b} must be 8-byte aligned`);
    assert.ok(b >= k * 4, `idsBytesOf(${k})=${b} must fit ${k * 4} bytes`);
  }
  for (const bad of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(() => idsBytesOf(bad), /idsBytesOf: invalid step count/);
  }
  console.log("ok: idsBytesOf() 8-byte alignment and invalid input guards verified");
}

// ---- 2. tokenCandidates() feature & architecture matrix ----
{
  const makeModel = (opts: { subgroups?: boolean; packed?: boolean; own?: Model["own"]; layerNorm?: boolean; rotated?: boolean }) =>
    ({
      features: { subgroups: Boolean(opts.subgroups), packed: Boolean(opts.packed), half: false, shuffles: false },
      own: opts.own ?? null,
      plan: { layerNorm: Boolean(opts.layerNorm), rotated: opts.rotated ? { block: 32, signs: [] } : null },
    }) as unknown as Model;

  // Baseline (no subgroups, no DP4A, int8) -> only llama.cpp fused
  assert.equal(tokenCandidates(makeModel({})).length, 1);
  // Full features (subgroups + DP4A, int8) -> all 4 forms
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: true })).length, 4);
  // LayerNorm + DP4A -> excludes fused NORM_QUANTIZE (only normApart DP4A + 2 float forms = 3)
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: true, layerNorm: true })).length, 3);
  // Rotated basis -> only DP4A with normApart (1 form with packed, 0 without packed)
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: true, rotated: true })).length, 1);
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: false, rotated: true })).length, 0);
  // Block/ternary own shaders -> DP4A forms only (2 with packed, 0 without)
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: true, own: "blocks" })).length, 2);
  assert.equal(tokenCandidates(makeModel({ subgroups: true, packed: false, own: "ternary" })).length, 0);
  console.log("ok: tokenCandidates() feature & architecture filtering matrix verified");
}

// ---- 3. tokenCodes() naga/Dawn WGSL audit across roles & packings ----
{
  const roles = new Map<TokenRole, Set<GpuPacking>>([
    ["qkv", new Set<GpuPacking>(["int8", "Q4_K"])],
    ["add", new Set<GpuPacking>(["int8"])],
    ["glu", new Set<GpuPacking>(["int8", "ternary"])],
    ["classifier", new Set<GpuPacking>(["int8", "Q6_K"])],
    ["write", new Set<GpuPacking>(["int8"])],
    ["mix", new Set<GpuPacking>(["int8"])],
  ]);

  const shape = { apart: false, gated: true, up: false, glu: "swiglu" as const, layerNorm: false, floatHead: false, roles };
  for (const cand of [
    { name: "f32", dp4a: false, subgroups: false },
    { name: "f32-sg", dp4a: false, subgroups: true },
    { name: "dp4a", dp4a: true, subgroups: false },
    { name: "dp4a-apart", dp4a: true, subgroups: false, normApart: true },
  ]) {
    const entries = tokenCodes(cand, shape);
    const keys = entries.map(([k]) => k);
    assert.equal(new Set(keys).size, keys.length, `duplicate keys in tokenCodes for ${cand.name}`);
    for (const [key, wgsl] of entries) {
      assert.ok(wgsl.includes("@compute") && wgsl.includes("@workgroup_size"), `${cand.name}/${key} missing @compute/@workgroup_size`);
    }
    if (cand.dp4a) {
      assert.ok(keys.includes("qkv:Q4_K"), "DP4A must include Q4_K block variant");
      assert.ok(keys.includes("glu:ternary"), "DP4A must include ternary variant");
      assert.ok(keys.includes("classifier:Q6_K"), "DP4A must include Q6_K classifier variant");
      assert.equal(keys.includes("normQuantize"), !cand.normApart, "normQuantize present iff !normApart");
    } else {
      assert.ok(!keys.some((k) => k.includes(":")), "non-DP4A must not emit block/ternary variants");
    }
  }
  console.log("ok: tokenCodes() WGSL generation & role/packing dispatch keys verified");
}

// ---- 4. tokenBuffers() boundary dimension guards ----
{
  const baseModel = {
    plan: { tokens: null },
    weights: { tables: null },
  } as unknown as Model;
  await assert.rejects(tokenBuffers(baseModel), /missing tokens plan/);

  const noTables = {
    plan: { tokens: { most: 4, classifier: { rows: 32, n: 64, packing: "int8" } } },
    weights: { tables: null },
  } as unknown as Model;
  await assert.rejects(tokenBuffers(noTables), /missing weight tables/);

  const badMost = {
    plan: { tokens: { most: 0, classifier: { rows: 32, n: 64, packing: "int8" } }, kinds: [], direct: true },
    weights: { tables: { embedding: [], classifier: [] } },
    block: { stateBytes: 0 },
  } as unknown as Model;
  await assert.rejects(tokenBuffers(badMost), /tokenBuffers: invalid step count/);

  const badVocab = {
    plan: { tokens: { most: 4, classifier: { rows: 0, n: 64, packing: "int8" } }, kinds: [], direct: true },
    weights: { tables: { embedding: [], classifier: [] } },
    block: { stateBytes: 0 },
  } as unknown as Model;
  await assert.rejects(tokenBuffers(badVocab), /tokenBuffers: invalid vocab size/);
  console.log("ok: tokenBuffers() boundary dimension & missing-plan guards verified");
}
console.log("gpu-tokens-audit-check: ok");
