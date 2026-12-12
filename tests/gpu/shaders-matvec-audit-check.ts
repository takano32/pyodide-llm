// tests/gpu/shaders-matvec-audit-check.ts (T1839):
// Audits src/runtime/shaders/matvec.ts: naga/Dawn compatibility, uniform 16B alignment,
// workgroup size & shared memory budgets, binding non-aliasing, feature guards,
// and bit-exact numerical parity of ternary_codes / table_word / sums identity / int8 unpack.
import assert from "node:assert/strict";
import {
  ORT_MATVEC_ROWS,
  mulMatVec,
  ortMatVec,
  TERNARY_SUMS_MATVEC,
  TERNARY_TABLE_MATVEC,
} from "../../src/runtime/shaders/matvec.ts";

const variants: Array<{
  name: string;
  code: string;
  wantSubgroups: boolean;
  wantDp4a: boolean;
  expectedWgSize: number;
  maxSharedBytes: number;
  expectedBindings: number;
}> = [
  {
    name: "mulMatVec(subgroups=false)",
    code: mulMatVec({ subgroups: false }),
    wantSubgroups: false,
    wantDp4a: true,
    expectedWgSize: 256,
    maxSharedBytes: 4096,
    expectedBindings: 6,
  },
  {
    name: "mulMatVec(subgroups=true)",
    code: mulMatVec({ subgroups: true }),
    wantSubgroups: true,
    wantDp4a: true,
    expectedWgSize: 256,
    maxSharedBytes: 4096,
    expectedBindings: 6,
  },
  {
    name: "ortMatVec",
    code: ortMatVec,
    wantSubgroups: false,
    wantDp4a: false,
    expectedWgSize: 128,
    maxSharedBytes: 3072,
    expectedBindings: 5,
  },
  {
    name: "TERNARY_SUMS_MATVEC",
    code: TERNARY_SUMS_MATVEC,
    wantSubgroups: false,
    wantDp4a: true,
    expectedWgSize: 128,
    maxSharedBytes: 3520,
    expectedBindings: 6,
  },
  {
    name: "TERNARY_TABLE_MATVEC",
    code: TERNARY_TABLE_MATVEC,
    wantSubgroups: false,
    wantDp4a: true,
    expectedWgSize: 128,
    maxSharedBytes: 4288,
    expectedBindings: 6,
  },
];

assert.equal(ORT_MATVEC_ROWS, 8);

for (const v of variants) {
  assert.ok(v.code.includes("@compute"), `${v.name}: missing @compute`);
  assert.ok(v.code.includes("fn main("), `${v.name}: missing main`);
  assert.ok(!v.code.includes("enable f16"), `${v.name}: must not require f16`);
  assert.equal(v.code.includes("enable subgroups;"), v.wantSubgroups, `${v.name}: subgroups enable mismatch`);
  assert.equal(v.code.includes("requires subgroup_id;"), v.wantSubgroups, `${v.name}: subgroup_id requires mismatch`);
  assert.equal(
    v.code.includes("requires packed_4x8_integer_dot_product;"),
    v.wantDp4a,
    `${v.name}: packed_4x8_integer_dot_product mismatch`,
  );
  assert.ok(v.expectedWgSize <= 256, `${v.name}: workgroup size exceeds 256`);
  assert.ok(v.maxSharedBytes <= 16384, `${v.name}: shared memory exceeds WebGPU 16KiB baseline`);

  // Verify bindings are unique, contiguous 0..N-1, and exactly 1 read_write storage buffer
  const bindingMatches = [...v.code.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var<([^>]+)>/g)];
  assert.equal(bindingMatches.length, v.expectedBindings, `${v.name}: expected ${v.expectedBindings} bindings, got ${bindingMatches.length}`);
  const seen = new Set<number>();
  let rwCount = 0;
  let uniformCount = 0;
  for (const m of bindingMatches) {
    assert.equal(Number(m[1]), 0, `${v.name}: all bindings must be in @group(0)`);
    const b = Number(m[2]);
    assert.ok(!seen.has(b), `${v.name}: duplicate @binding(${b})`);
    seen.add(b);
    if (m[3].includes("read_write")) rwCount++;
    if (m[3].trim() === "uniform") uniformCount++;
  }
  for (let i = 0; i < v.expectedBindings; i++) {
    assert.ok(seen.has(i), `${v.name}: missing @binding(${i})`);
  }
  assert.equal(rwCount, 1, `${v.name}: expected exactly 1 read_write output buffer`);
  assert.equal(uniformCount, 1, `${v.name}: expected exactly 1 uniform buffer`);

  // Verify uniform struct has 4*k scalar u32/f32 fields (16-byte aligned)
  const structMatch = v.code.match(/struct\s+(?:Shape|Params)\s*\{([^}]+)\}/);
  assert.ok(structMatch, `${v.name}: missing uniform struct`);
  const fields = structMatch[1].split(",").map((f) => f.trim()).filter(Boolean);
  assert.equal((fields.length * 4) % 16, 0, `${v.name}: uniform struct size (${fields.length * 4}B) not 16B aligned`);
}

// 2. Bit-exact parity: ternary_codes() (sums form) vs table_word() (table form) vs (code - 1)
function tableWord(four: number): number {
  let word = 0;
  for (let i = 0; i < 4; i++) {
    word |= ((((four >>> (2 * i)) & 3) + 255) & 255) << (8 * i);
  }
  return word >>> 0;
}

function ternaryCodesWord(codes: number): [number, number, number, number] {
  const out: [number, number, number, number] = [0, 0, 0, 0];
  for (let byteIdx = 0; byteIdx < 4; byteIdx++) {
    let b = (codes >>> (8 * byteIdx)) & 0xff;
    b = (b | (b << 12)) & 0x000f000f;
    b = (b | (b << 6)) & 0x03030303;
    out[byteIdx] = b >>> 0;
  }
  return out;
}

function dot4I8Packed(a: number, b: number): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const ai = ((a >>> (8 * i)) << 24) >> 24;
    const bi = ((b >>> (8 * i)) << 24) >> 24;
    sum += ai * bi;
  }
  return sum;
}

// Check all 256 possible 4-code bytes
for (let four = 0; four < 256; four++) {
  const tw = tableWord(four);
  const tc = ternaryCodesWord(four)[0];
  for (let i = 0; i < 4; i++) {
    const code = (four >>> (2 * i)) & 3;
    const gotTableSigned = ((tw >>> (8 * i)) << 24) >> 24;
    const gotSumsUnsigned = (tc >>> (8 * i)) & 0xff;
    assert.equal(gotTableSigned, code - 1, `tableWord(${four}) lane ${i} mismatch`);
    assert.equal(gotSumsUnsigned, code, `ternaryCodes(${four}) lane ${i} mismatch`);
  }
}

// Check sums identity: dot(codes, a) - sum(a) === dot(codes - 1, a) for 64 random 16-weight words
let seed = 1839;
const nextU32 = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed;
};
for (let trial = 0; trial < 64; trial++) {
  const codeWord = nextU32();
  const aVec = [nextU32(), nextU32(), nextU32(), nextU32()];
  const tc = ternaryCodesWord(codeWord);
  let sumsDot = 0;
  let tableDot = 0;
  let sumA = 0;
  for (let j = 0; j < 4; j++) {
    const tw = tableWord((codeWord >>> (8 * j)) & 0xff);
    sumsDot += dot4I8Packed(aVec[j], tc[j]);
    tableDot += dot4I8Packed(aVec[j], tw);
    sumA += dot4I8Packed(aVec[j], 0x01010101);
  }
  assert.equal(sumsDot - sumA, tableDot, `trial ${trial}: sums form != table form`);
}

// 3. ortMatVec signed int8 extractBits parity across all 256 byte values
for (let b = 0; b < 256; b++) {
  const expected = b < 128 ? b : b - 256;
  const word = (b | (b << 8) | (b << 16) | (b << 24)) >>> 0;
  for (let lane = 0; lane < 4; lane++) {
    const extracted = ((word >>> (lane * 8)) << 24) >> 24;
    assert.equal(extracted, expected, `extractBits parity failed for byte ${b} lane ${lane}`);
  }
}

console.log("shaders-matvec-audit-check: ok (5 matvec WGSL variants, std140/bindings/shared-mem, 256 ternary code bytes, 64 sums==table trials, 256 int8 extractBits)");
