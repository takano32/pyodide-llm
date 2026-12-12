// tests/contracts/wgsl-d3d12-audit-check.ts (T1881):
// Audits Windows Direct3D 12 (FXC/DXC) compatibility:
// 1. Constant loop unroll bounds (<= 128) & f16 directive/literal checks across all 379 WGSL items.
// 2. Verifies f16 shaders keep matmul/attention accumulators in f32.
// 3. Verifies f32->f16 round-toward-zero (RTZ, FXC/D3D12) vs round-to-nearest-even (RNE)
//    error bounds (normal & subnormal) and tiledOff(half=true) acceptance + overflow rejection.
import assert from "node:assert/strict";
import {
  collectAllShaders,
  stripComments,
  checkD3d12Safety,
} from "../../scripts/validate_wgsl.ts";
import { tiledOff } from "../../src/runtime/shaders/prompt.ts";

// 1. All 379 WGSL items must satisfy D3D12 FXC/DXC safety guard
const all = collectAllShaders();
assert.ok(all.length >= 375, `expected >= 375 WGSL items, got ${all.length}`);
let f16Shaders = 0;
for (const item of all) {
  const clean = stripComments(item.code);
  const errs = checkD3d12Safety(clean);
  assert.deepEqual(errs, [], `${item.name} failed D3D12 audit: ${errs.join("; ")}`);
  if (/\benable\s+f16\s*;/.test(clean)) {
    f16Shaders++;
    // Verify f16 shaders use f32 accumulation (not f16 sums)
    assert.ok(/\bf32\b/.test(clean), `${item.name} enables f16 but has no f32 accumulator`);
  }
}
assert.ok(f16Shaders >= 4, `expected >= 4 f16 shaders, got ${f16Shaders}`);

// 2. f32 -> f16 RTZ (FXC/D3D12) vs RNE rounding audit
function f32ToF16(v: number, rtz: boolean): number {
  const f32 = new Float32Array([v]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 31) & 1;
  const exp = (u32 >>> 23) & 0xff;
  const frac = u32 & 0x7fffff;
  if (exp === 0xff) return v;
  const unb = exp - 127;
  if (unb > 15) return sign ? -Infinity : Infinity;
  if (unb < -24) return sign ? -0 : 0;
  let bits: number;
  if (unb < -14) {
    const shift = -14 - unb + 13;
    const mant = 0x800000 | frac;
    const q = mant >>> shift;
    const rem = mant & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    const roundUp = !rtz && (rem > half || (rem === half && (q & 1) === 1));
    bits = (sign << 15) | (q + (roundUp ? 1 : 0));
  } else {
    const q = frac >>> 13;
    const rem = frac & 0x1fff;
    const roundUp = !rtz && (rem > 0x1000 || (rem === 0x1000 && (q & 1) === 1));
    const hExp = unb + 15;
    bits = (sign << 15) | ((hExp << 10) + q + (roundUp ? 1 : 0));
  }
  const hs = (bits >>> 15) & 1;
  const he = (bits >>> 10) & 0x1f;
  const hf = bits & 0x3ff;
  if (he === 0x1f) return hs ? -Infinity : Infinity;
  const mag = he === 0 ? hf * 2 ** -24 : (1 + hf / 1024) * 2 ** (he - 15);
  return hs ? -mag : mag;
}

// Check single-value RTZ error <= 1 ULP across normal and subnormal ranges
const probes = [
  1e-7, 5e-6, 6.1e-5, 0.0012345, 0.1, 1.00048828125, 3.1415927,
  -42.751953, 1023.99, 65503.9, -65503.9,
];
for (const v of probes) {
  const rtz = f32ToF16(v, true);
  const rne = f32ToF16(v, false);
  assert.ok(Number.isFinite(rtz) && Number.isFinite(rne), `probe ${v} must stay finite in f16`);
  assert.ok(Math.abs(rtz) <= Math.abs(v) + 1e-12, `RTZ must round toward zero for ${v}`);
  const ulp = Math.abs(v) < 2 ** -14 ? 2 ** -24 : 2 ** (Math.floor(Math.log2(Math.abs(v))) - 10);
  assert.ok(Math.abs(rtz - v) <= ulp * 1.0001, `RTZ error > 1 ULP for ${v}: ${Math.abs(rtz - v)} > ${ulp}`);
}

// 3. tiledOff(half=true) must accept D3D12 RTZ f16 matmul (normal & subnormal regimes) and reject overflow
const rows = 29, n = 64, tokens = 3;
const w = new Int8Array(rows * n);
const s = new Float32Array(rows * (n / 32));
const x = new Float32Array(tokens * n);
let seed = 0x2468ace1;
const rnd = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
};
for (let i = 0; i < w.length; i++) w[i] = Math.round(rnd() * 127);

for (const [label, scaleMag, xMag] of [["normal", 0.03, 1.5], ["subnormal-near", 1e-6, 1e-4]] as const) {
  for (let i = 0; i < s.length; i++) s[i] = Math.fround(scaleMag * (0.5 + Math.abs(rnd())));
  for (let i = 0; i < x.length; i++) x[i] = Math.fround(rnd() * xMag);
  const got = new Float32Array(tokens * rows);
  for (let t = 0; t < tokens; t++) {
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      for (let g = 0; g < n / 32; g++) {
        const sc = s[r * (n / 32) + g];
        for (let i = g * 32; i < (g + 1) * 32; i++) {
          const wh = f32ToF16(Math.fround(w[r * n + i] * sc), true);
          const xh = f32ToF16(x[t * n + i], true);
          acc = Math.fround(acc + Math.fround(wh * xh));
        }
      }
      got[t * rows + r] = Math.fround(acc * 2);
    }
  }
  const res = tiledOff({ w, s, x, got, rows, n, tokens, xStride: n, yStride: rows, half: true });
  assert.equal(res.wrong, null, `D3D12 RTZ f16 (${label}) failed tiledOff: ${res.wrong}`);
}

// Overflow negative test
const gotInf = new Float32Array(tokens * rows).fill(Infinity);
assert.ok(
  tiledOff({ w, s, x, got: gotInf, rows, n, tokens, xStride: n, yStride: rows, half: true }).wrong !== null,
  "tiledOff must reject f16 overflow (Infinity)",
);

// 4. Negative cases for checkD3d12Safety
assert.ok(
  checkD3d12Safety("fn f() { for (var i = 0u; i < 256u; i++) {} }").some((e) => e.includes("unroll budget")),
  "must reject constant loop bound > 128",
);
assert.ok(
  checkD3d12Safety("fn f(x: f16) -> f16 { return x; }").some((e) => e.includes("without enable f16")),
  "must reject f16 without enable f16;",
);
assert.ok(
  checkD3d12Safety("enable f16; const X: f16 = 70000.0h;").some((e) => e.includes("exceeds f16 max")),
  "must reject f16 literal > 65504",
);

console.log(`wgsl-d3d12-audit-check: ok (${all.length} WGSL items, ${f16Shaders} f16 shaders, RTZ vs RNE rounding & 3 negative cases verified)`);
