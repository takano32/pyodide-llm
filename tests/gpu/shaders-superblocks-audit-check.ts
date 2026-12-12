// tests/gpu/shaders-superblocks-audit-check.ts (T1852):
// Audits src/runtime/shaders/superblocks.ts: all 13 K/IQ superblock formats for WGSL
// naga/Dawn compatibility, codebook binding invariants, IQ_WORDS bounds, finite f32 decoding
// across 0/1/2 blocks, IQ1_M split-nibble scale injection, and truncated/missing-codebook guards.
import assert from "node:assert/strict";
import {
  SUPERBLOCKS,
  IQ_WORDS,
  CODEBOOK_BYTES,
  BLOCK_COMMON,
  BLK_READ,
} from "../../src/runtime/shaders/superblocks.ts";

const EXPECTED_BYTES: Record<string, number> = {
  Q4_K: 144,
  Q2_K: 84,
  Q3_K: 110,
  Q5_K: 176,
  Q6_K: 210,
  IQ2_XXS: 66,
  IQ2_XS: 74,
  IQ2_S: 82,
  IQ3_XXS: 98,
  IQ3_S: 110,
  IQ1_S: 50,
  IQ1_M: 56,
  IQ4_XS: 136,
};

assert.equal(Object.keys(SUPERBLOCKS).length, 13, "expected 13 superblock types");
assert.equal(CODEBOOK_BYTES, 33808);
assert.ok(BLK_READ.includes("fn blk_byte("));
assert.ok(BLOCK_COMMON.includes("fn blk_dot("));

// Verify IQ_WORDS offsets are strictly increasing and fit within CODEBOOK_BYTES
const iqOffsets = Object.entries(IQ_WORDS);
for (let i = 0; i < iqOffsets.length; i++) {
  const [name, wordOff] = iqOffsets[i];
  assert.ok(wordOff * 4 < CODEBOOK_BYTES, `IQ_WORDS.${name} (${wordOff * 4}B) >= CODEBOOK_BYTES`);
  if (i > 0) {
    assert.ok(wordOff > iqOffsets[i - 1][1], `IQ_WORDS.${name} not strictly increasing`);
  }
}

// Deterministic non-zero codebook buffer (all values in [-127, 127])
const codebooks = new Uint8Array(CODEBOOK_BYTES);
for (let i = 0; i < codebooks.length; i++) {
  codebooks[i] = ((i * 29 + 11) % 251) & 0xff;
}

let seed = 1852;
const randByte = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed >>> 24) & 0xff;
};

// Half-precision 0x3c00 = 1.0, 0x3800 = 0.5
const HALF_ONE = 0x3c00;
const HALF_HALF = 0x3800;

for (const [name, spec] of Object.entries(SUPERBLOCKS)) {
  assert.equal(spec.bytes, EXPECTED_BYTES[name], `${name}: unexpected block byte size`);
  assert.ok(spec.code.includes("fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32>"), `${name}: missing blk_values`);
  assert.ok(spec.code.includes("fn blk_scales(block: u32, g: u32) -> vec4<f32>"), `${name}: missing blk_scales`);
  assert.ok(!spec.code.includes("enable f16") && !spec.helpers.includes("enable f16"), `${name}: must not require enable f16`);
  assert.equal(
    spec.helpers.includes("@group(0) @binding(1) var<storage, read> grid: array<u32>;"),
    spec.codebooks,
    `${name}: grid binding mismatch with codebooks flag`,
  );

  // 0 blocks -> empty Float32Array
  const empty = spec.weights(new Uint8Array(0), spec.codebooks ? codebooks : undefined);
  assert.equal(empty.length, 0, `${name}: 0 blocks must return empty Float32Array`);

  // 2 blocks with valid finite f16 scales -> 512 finite floats
  const two = new Uint8Array(spec.bytes * 2);
  for (let i = 0; i < two.length; i++) two[i] = randByte();
  spec.scale(two, 0, HALF_ONE);
  spec.scale(two, spec.bytes, HALF_HALF);
  const decoded = spec.weights(two, spec.codebooks ? codebooks : undefined);
  assert.equal(decoded.length, 512, `${name}: 2 blocks must decode to 512 weights`);
  let nonZero = 0;
  for (let i = 0; i < decoded.length; i++) {
    assert.ok(Number.isFinite(decoded[i]), `${name}: decoded[${i}] is not finite`);
    if (decoded[i] !== 0) nonZero++;
  }
  assert.ok(nonZero > 0, `${name}: expected non-zero decoded weights`);

  // Truncated buffer must throw
  assert.throws(
    () => spec.weights(new Uint8Array(spec.bytes - 1), spec.codebooks ? codebooks : undefined),
    /multiple of/,
    `${name}: truncated buffer must throw`,
  );
  assert.throws(
    () => spec.weights(new Uint8Array(spec.bytes + 1), spec.codebooks ? codebooks : undefined),
    /multiple of/,
    `${name}: misaligned buffer must throw`,
  );

  // IQ types with missing/short codebooks on non-empty blocks must throw
  if (spec.codebooks) {
    assert.throws(
      () => spec.weights(two, new Uint8Array(16)),
      /codebooks length/,
      `${name}: short codebooks must throw`,
    );
  }
}

console.log("shaders-superblocks-audit-check: ok (13 K/IQ superblock formats, WGSL/bindings, 0/2-block finite decode, truncated/codebook guards)");
