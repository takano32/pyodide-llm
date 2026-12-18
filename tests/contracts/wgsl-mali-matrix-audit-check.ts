// tests/contracts/wgsl-mali-matrix-audit-check.ts (T1879):
// Audits Android Arm Mali GPU (Xiaomi 13T Pro / Valhall & Immortalis, subgroup size 16)
// across all 8 combinations of { half (f16), subgroups, packed (dp4a) }:
// promptForms, flashTile, flashVec/flashVecReduce, fusedMatVec/fusedDp4aMatVec,
// WGSL static validation (std140, aliasing, Metal/mobile limits), feature gating,
// and numerical parity across f32, f16, and DP4A paths on non-multiple dimensions.
import assert from "node:assert/strict";
import { type ShaderItem, validateStaticBatch } from "./wgsl-validator-bridge.ts";
import { devicePromptForms, type Features, type Made } from "../../src/runtime/shaders/key.ts";
import { quantizedLikeCpu, tiledOff, type Own } from "../../src/runtime/shaders/prompt.ts";
import {
  flashShape,
  flashTile,
  tokenAttentionData,
  tokenAttentionOff,
  promptAttentionData,
  promptAttentionOff,
} from "../../src/runtime/shaders/attention.ts";
import {
  flashVec,
  flashVecReduce,
  flashVecShape,
  flashVecSplits,
} from "../../src/runtime/shaders/attentionvec.ts";
import { fusedMatVec, FUSED_INPUTS, FUSED_OUTPUTS } from "../../src/runtime/shaders/fused.ts";
import { fusedDp4aMatVec } from "../../src/runtime/shaders/fuseddp4a.ts";
import { BLOCK_PACKINGS } from "../../src/runtime/shaders/common.ts";

const MALI_PROFILES: { name: string; limits: Made["limits"]; subgroupMin: number; subgroupMax: number }[] = [
  {
    name: "Mali-G715 (Xiaomi 13T Pro, 32KiB)",
    limits: {
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
    },
    subgroupMin: 16,
    subgroupMax: 16,
  },
  {
    name: "Mali-G610 (16KiB baseline)",
    limits: {
      maxComputeWorkgroupStorageSize: 16384,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
    },
    subgroupMin: 16,
    subgroupMax: 16,
  },
];

const pendingWgsl: ShaderItem[] = [];
let checkedShaders = 0;

function assertWgslValid(name: string, code: string) {
  pendingWgsl.push({ name, kind: "shader", code });
  checkedShaders++;
}

// 1. All 8 combinations of { half, subgroups, packed } (+ shuffles-only split) on Mali profiles
const featureMatrix: Features[] = [];
for (const half of [false, true]) {
  for (const subgroups of [false, true]) {
    for (const packed of [false, true]) {
      featureMatrix.push({ half, shuffles: subgroups, subgroups, packed });
    }
  }
}
// Also include partial subgroup support (device subgroups without WGSL subgroup_id)
featureMatrix.push({ half: true, shuffles: true, subgroups: false, packed: true });

for (const profile of MALI_PROFILES) {
  for (const features of featureMatrix) {
    const tag = `${profile.name} [f16=${+features.half},shuf=${+features.shuffles},sg=${+features.subgroups},dp4a=${+features.packed}]`;

    for (const own of [null, "ternary", "blocks"] as Own[]) {
      const forms = devicePromptForms(features, profile.limits, own);
      const runnable = forms.filter((f) => !f.none);

      if (own === null) {
        assert.ok(runnable.length >= 1, `${tag} must have >=1 runnable prompt form for own=null`);
      } else if (features.packed) {
        assert.ok(runnable.length >= 1, `${tag} own=${own} must have >=1 runnable DP4A form when packed=true`);
      } else {
        assert.equal(runnable.length, 0, `${tag} own=${own} must disable DP4A forms when packed=false`);
      }

      for (const form of runnable) {
        if (!features.half) {
          assert.ok(!form.code.includes("enable f16;"), `${tag} ${form.name} must not require f16`);
        }
        if (!features.shuffles) {
          assert.ok(!form.code.includes("enable subgroups;"), `${tag} ${form.name} must not require subgroups`);
        }
        if (!features.packed) {
          assert.ok(!form.code.includes("dot4I8Packed"), `${tag} ${form.name} must not use dot4I8Packed`);
        }
        if (form.constants) {
          const inv = form.constants.WORKGROUP_SIZE_M * form.constants.WORKGROUP_SIZE_N;
          assert.ok(inv <= profile.limits.maxComputeInvocationsPerWorkgroup, `${tag} ${form.name} inv ${inv} > limit`);
        }
        assertWgslValid(`${tag} ${form.name}`, form.code);
      }
    }
  }
}

// 2. Flash attention (prompt flashTile & decode flashVec/flashVecReduce) under Mali subgroup size 16
for (const profile of MALI_PROFILES) {
  const threads = Math.min(profile.limits.maxComputeInvocationsPerWorkgroup, profile.limits.maxComputeWorkgroupSizeX);
  for (const headSize of [64, 96, 128, 256]) {
    for (const subgroups of [false, true]) {
      for (const half of [false, true]) {
        const shape = flashShape({
          headSize,
          half,
          subgroups,
          memory: profile.limits.maxComputeWorkgroupStorageSize,
          threads,
          subgroupMin: profile.subgroupMin,
          subgroupMax: profile.subgroupMax,
        });
        if (!shape.none) {
          const code = flashTile(shape);
          if (!half) assert.ok(!code.includes("enable f16;"), `flashTile(half=false) must not enable f16`);
          if (!subgroups) assert.ok(!code.includes("enable subgroups;"), `flashTile(subgroups=false) must not enable subgroups`);
          assertWgslValid(`flashTile(${profile.name}, d=${headSize}, f16=${+half}, sg=${+subgroups})`, code);
        }
      }

      const vec = flashVecShape({
        headSize,
        subgroups,
        threads,
        subgroupMin: profile.subgroupMin,
        subgroupMax: profile.subgroupMax,
      });
      assert.equal(vec.none, undefined, `flashVecShape(${profile.name}, d=${headSize}, sg=${+subgroups}) unexpected none=${vec.none}`);
      assert.ok(vec.wgSize <= threads, `flashVec wgSize ${vec.wgSize} > ${threads}`);
      assert.ok(vec.reduceSize <= threads, `flashVec reduceSize ${vec.reduceSize} > ${threads}`);
      assert.equal((headSize / 4) % vec.dSplit, 0, `dSplit ${vec.dSplit} must divide headSize/4 (${headSize / 4})`);
      assert.equal(vec.splits, subgroups ? 16 : 32, `Mali splits mismatch for sg=${subgroups}`);
      for (const positions of [1, 17, 65, 257, 1025, 4096]) {
        const nwg = flashVecSplits(vec, positions);
        assert.ok(nwg >= 1 && nwg <= vec.splits, `invalid nwg=${nwg} for positions=${positions}`);
      }
      assertWgslValid(`flashVec(d=${headSize}, sg=${+subgroups})`, flashVec(vec));
      assertWgslValid(`flashVecReduce(d=${headSize}, sg=${+subgroups})`, flashVecReduce(vec));
    }
  }
}

// 3. Fused matvec & DP4A matvec combinations
for (const subgroups of [false, true]) {
  for (const input of FUSED_INPUTS) {
    for (const output of FUSED_OUTPUTS) {
      const code = fusedMatVec({ input, output, subgroups });
      if (!subgroups) assert.ok(!code.includes("enable subgroups;"), "fusedMatVec(sg=false) must not enable subgroups");
      assertWgslValid(`fusedMatVec(${input},${output},sg=${+subgroups})`, code);
    }
  }
}
for (const weights of ["int8", "ternary", ...BLOCK_PACKINGS] as const) {
  for (const output of FUSED_OUTPUTS) {
    assertWgslValid(`fusedDp4aMatVec(${weights},${output})`, fusedDp4aMatVec({ output, weights }));
  }
}

// 4. Numerical parity across f32, f16 (RN + RTZ), and DP4A int8 quantized paths on non-multiple dims
function f32ToF16(v: number, rtz: boolean): number {
  const f32 = new Float32Array([v]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 31) & 1;
  const exp = (u32 >>> 23) & 0xff;
  const frac = u32 & 0x7fffff;
  if (exp === 0xff) return v;
  const unb = exp - 127;
  if (unb > 15) return sign ? -65504 : 65504;
  if (unb < -24) return sign ? -0 : 0;
  let bits: number;
  if (unb < -14) {
    const shift = -14 - unb + 13;
    const mant = (0x800000 | frac);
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
  const mag = he === 0 ? hf * 2 ** -24 : (1 + hf / 1024) * 2 ** (he - 15);
  return hs ? -mag : mag;
}

const rows = 37, n = 96, tokens = 5, xStride = n, yStride = rows;
const w = new Int8Array(rows * n);
const s = new Float32Array(rows * (n / 32));
const x = new Float32Array(tokens * xStride);
let seed = 0x13579bdf;
const nextRand = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
};
for (let i = 0; i < w.length; i++) w[i] = Math.round(nextRand() * 120);
for (let i = 0; i < s.length; i++) s[i] = Math.fround(0.01 + Math.abs(nextRand()) * 0.05);
for (let i = 0; i < x.length; i++) x[i] = Math.fround(nextRand() * 2.5);

// 4a. f32 path
const gotF32 = new Float32Array(tokens * yStride);
for (let t = 0; t < tokens; t++) {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let g = 0; g < n / 32; g++) {
      const sc = s[r * (n / 32) + g];
      for (let i = g * 32; i < (g + 1) * 32; i++) {
        acc = Math.fround(acc + Math.fround(w[r * n + i] * sc) * x[t * xStride + i]);
      }
    }
    gotF32[t * yStride + r] = Math.fround(acc * 2);
  }
}
const resF32 = tiledOff({ w, s, x, got: gotF32, rows, n, tokens, xStride, yStride, half: false });
assert.equal(resF32.wrong, null, `f32 path parity failed: ${resF32.wrong}`);

// 4b. f16 path (both round-to-nearest-even and round-toward-zero)
for (const rtz of [false, true]) {
  const gotF16 = new Float32Array(tokens * yStride);
  for (let t = 0; t < tokens; t++) {
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      for (let g = 0; g < n / 32; g++) {
        const sc = s[r * (n / 32) + g];
        for (let i = g * 32; i < (g + 1) * 32; i++) {
          const wh = f32ToF16(Math.fround(w[r * n + i] * sc), rtz);
          const xh = f32ToF16(x[t * xStride + i], rtz);
          acc = Math.fround(acc + Math.fround(wh * xh));
        }
      }
      gotF16[t * yStride + r] = Math.fround(acc * 2);
    }
  }
  const resF16 = tiledOff({ w, s, x, got: gotF16, rows, n, tokens, xStride, yStride, half: true });
  assert.equal(resF16.wrong, null, `f16 (rtz=${rtz}) path parity failed: ${resF16.wrong}`);
}

// 4c. DP4A int8 quantized path
const xq = new Int8Array(tokens * xStride);
const xs = new Float32Array(tokens * (xStride / 32));
for (let t = 0; t < tokens; t++) {
  const q = quantizedLikeCpu(x.subarray(t * xStride, t * xStride + n));
  xq.set(q.xq, t * xStride);
  xs.set(q.xs, t * (xStride / 32));
}
const gotDp4a = new Float32Array(tokens * yStride);
for (let t = 0; t < tokens; t++) {
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let g = 0; g < n / 32; g++) {
      let dot = 0;
      for (let i = g * 32; i < (g + 1) * 32; i++) {
        dot += w[r * n + i] * xq[t * xStride + i];
      }
      acc = Math.fround(acc + dot * s[r * (n / 32) + g] * xs[t * (xStride / 32) + g]);
    }
    gotDp4a[t * yStride + r] = Math.fround(acc * 2);
  }
}
const resDp4a = tiledOff({ w, s, x, got: gotDp4a, quantized: { xq, xs }, rows, n, tokens, xStride, yStride, half: false });
assert.equal(resDp4a.wrong, null, `DP4A path parity failed: ${resDp4a.wrong}`);

// 4d. Negative check: NaN in output must be caught by tiledOff
const gotNan = new Float32Array(gotF32);
gotNan[3] = Number.NaN;
assert.ok(tiledOff({ w, s, x, got: gotNan, rows, n, tokens, xStride, yStride, half: false }).wrong !== null, "tiledOff must catch NaN");

// 5. Attention reference parity checks (non-multiple positions & tokens)
const tokCfg = { heads: 4, kvHeads: 2, size: 64, positions: 19 };
const tokData = tokenAttentionData(tokCfg);
const tokRef = new Float32Array(tokCfg.heads * tokCfg.size);
const scale = 1 / Math.sqrt(tokCfg.size);
const halfToF32 = (u16: number) => {
  const sgn = (u16 >>> 15) & 1, e = (u16 >>> 10) & 0x1f, f = u16 & 0x3ff;
  const m = e === 0 ? f * 2 ** -24 : (1 + f / 1024) * 2 ** (e - 15);
  return sgn ? -m : m;
};
for (let h = 0; h < tokCfg.heads; h++) {
  const kvh = Math.floor((h * tokCfg.kvHeads) / tokCfg.heads);
  const scores = new Float64Array(tokCfg.positions);
  let maxS = -Infinity;
  for (let p = 0; p < tokCfg.positions; p++) {
    let dot = 0;
    for (let d = 0; d < tokCfg.size; d++) {
      const kv = halfToF32(tokData.keys[(p * tokCfg.kvHeads + kvh) * tokCfg.size + d]);
      dot += tokData.q[h * tokCfg.size + d] * kv;
    }
    scores[p] = dot * scale;
    if (scores[p] > maxS) maxS = scores[p];
  }
  let sum = 0;
  for (let p = 0; p < tokCfg.positions; p++) {
    scores[p] = Math.exp(scores[p] - maxS);
    sum += scores[p];
  }
  for (let d = 0; d < tokCfg.size; d++) {
    let acc = 0;
    for (let p = 0; p < tokCfg.positions; p++) {
      const vv = halfToF32(tokData.values[(p * tokCfg.kvHeads + kvh) * tokCfg.size + d]);
      acc += (scores[p] / sum) * vv;
    }
    tokRef[h * tokCfg.size + d] = acc;
  }
}
const tokErr = tokenAttentionOff(tokRef, tokData, tokCfg);
assert.ok(tokErr < 1e-5, `tokenAttentionOff parity error too high: ${tokErr}`);

const promptCfg = { heads: 4, kvHeads: 2, size: 64, tokens: 5, pos: 13 };
const promptData = promptAttentionData(promptCfg);
const promptRef = new Float32Array(promptCfg.tokens * promptCfg.heads * promptCfg.size);
for (let t = 0; t < promptCfg.tokens; t++) {
  const limit = promptCfg.pos + t + 1;
  for (let h = 0; h < promptCfg.heads; h++) {
    const kvh = Math.floor((h * promptCfg.kvHeads) / promptCfg.heads);
    const scores = new Float64Array(limit);
    let maxS = -Infinity;
    for (let p = 0; p < limit; p++) {
      let dot = 0;
      for (let d = 0; d < promptCfg.size; d++) {
        const kv = halfToF32(promptData.keys[(p * promptCfg.kvHeads + kvh) * promptCfg.size + d]);
        dot += promptData.q[(t * promptCfg.heads + h) * promptCfg.size + d] * kv;
      }
      scores[p] = dot * scale;
      if (scores[p] > maxS) maxS = scores[p];
    }
    let sum = 0;
    for (let p = 0; p < limit; p++) {
      scores[p] = Math.exp(scores[p] - maxS);
      sum += scores[p];
    }
    for (let d = 0; d < promptCfg.size; d++) {
      let acc = 0;
      for (let p = 0; p < limit; p++) {
        const vv = halfToF32(promptData.values[(p * promptCfg.kvHeads + kvh) * promptCfg.size + d]);
        acc += (scores[p] / sum) * vv;
      }
      promptRef[(t * promptCfg.heads + h) * promptCfg.size + d] = acc;
    }
  }
}
const promptErr = promptAttentionOff(promptRef, promptData, promptCfg);
assert.ok(promptErr < 1e-5, `promptAttentionOff parity error too high: ${promptErr}`);

const batchErrors = validateStaticBatch(pendingWgsl);
assert.deepEqual(batchErrors, [], `Mali matrix static WGSL validation failed: ${JSON.stringify(batchErrors.slice(0, 5))}`);

console.log(`wgsl-mali-matrix-audit-check: ok (${featureMatrix.length} feature combos x ${MALI_PROFILES.length} Mali profiles, ${checkedShaders} WGSL validations, f32/f16/dp4a & attention parity verified)`);
