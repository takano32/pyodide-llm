// tests/kernels/stateful-drift-check.ts (T1092):
// Verifies 2048-step long-sequence numerical stability, bounded state norms, Float64 reference drift,
// and 32-bit vs 64-bit WASM bit-exact parity for all stateful kernels in kernels/kernel/stateful.ts:
//   - rwkv7_wkv (RWKV-7 Generalized Delta Rule)
//   - delta_rule (Qwen3.5 Gated DeltaNet)
//   - convolve & short_conv (Causal Conv1d + SiLU / LFM2 gated short conv)
//
//   node tests/kernels/stateful-drift-check.ts

import assert from "node:assert/strict";
import fs from "node:fs";
import { built } from "../tree.ts";
import { addressed } from "../../src/runtime/jobs.ts";

const STEPS = 2048;

function makePrng(seedInit: number): () => number {
  let s = seedInit >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s >>> 8) / 16777216) * 2 - 1;
  };
}

function loadKernel(filename: string, wide: boolean) {
  const memory = wide
    ? new WebAssembly.Memory({ initial: 16n, maximum: 32n, address: "i64" })
    : new WebAssembly.Memory({ initial: 16, maximum: 32 });
  const mod = new WebAssembly.Module(fs.readFileSync(built(filename)));
  const inst = new WebAssembly.Instance(mod, { env: { memory } });
  const k = addressed(inst.exports, wide, false);
  return { memory, F: new Float32Array(memory.buffer), k };
}

function runRwkv7(wide: boolean) {
  const { F, k } = loadKernel(wide ? "simdkernel_plain64.wasm" : "simdkernel_plain.wasm", wide);
  const rand = makePrng(0x7001);
  const nHeads = 2;
  const hd = 17; // intentionally non-multiple-of-4 to cover SIMD + scalar tail
  const stateLen = nHeads * hd * hd;
  const vecLen = nHeads * hd;

  const stateA = 4096;
  const stateB = stateA + stateLen * 4 + 64;
  const outOff = stateB + stateLen * 4 + 64;
  const rOff = outOff + vecLen * 4 + 64;
  const wOff = rOff + vecLen * 4 + 64;
  const kOff = wOff + vecLen * 4 + 64;
  const vOff = kOff + vecLen * 4 + 64;
  const kkOff = vOff + vecLen * 4 + 64;
  const aOff = kkOff + vecLen * 4 + 64;

  F.fill(0, stateA / 4, stateA / 4 + stateLen);
  const refState = new Float64Array(stateLen);
  const refNext = new Float64Array(stateLen);
  const refOut = new Float64Array(vecLen);

  let curState = stateA;
  let nxtState = stateB;
  let maxOutDrift = 0;
  let maxStateDrift = 0;
  let peakStateNorm = 0;

  for (let step = 0; step < STEPS; step++) {
    for (let h = 0; h < nHeads; h++) {
      let kkNorm2 = 0;
      for (let j = 0; j < hd; j++) {
        const idx = h * hd + j;
        const kkVal = rand();
        kkNorm2 += kkVal * kkVal;
        F[rOff / 4 + idx] = rand() * 0.5;
        F[wOff / 4 + idx] = 0.85 + (rand() * 0.5 + 0.5) * 0.12;
        F[kOff / 4 + idx] = rand() * 0.3;
        F[vOff / 4 + idx] = rand() * 0.3;
        F[kkOff / 4 + idx] = kkVal;
        F[aOff / 4 + idx] = 0.05 + (rand() * 0.5 + 0.5) * 0.25;
      }
      const invNorm = 1 / Math.sqrt(kkNorm2 + 1e-8);
      for (let j = 0; j < hd; j++) {
        F[kkOff / 4 + h * hd + j] *= invNorm;
      }
    }

    k.rwkv7_wkv(outOff, curState, nxtState, rOff, wOff, kOff, vOff, kkOff, aOff, nHeads, hd);

    // Float64 reference step
    for (let h = 0; h < nHeads; h++) {
      const mBase = h * hd * hd;
      const vBase = h * hd;
      for (let i = 0; i < hd; i++) {
        let sa = 0;
        for (let j = 0; j < hd; j++) sa += refState[mBase + i * hd + j] * F[kkOff / 4 + vBase + j];
        const vi = F[vOff / 4 + vBase + i];
        let yi = 0;
        for (let j = 0; j < hd; j++) {
          const sNew =
            refState[mBase + i * hd + j] * F[wOff / 4 + vBase + j] -
            sa * (F[kkOff / 4 + vBase + j] * F[aOff / 4 + vBase + j]) +
            vi * F[kOff / 4 + vBase + j];
          refNext[mBase + i * hd + j] = sNew;
          yi += sNew * F[rOff / 4 + vBase + j];
        }
        refOut[vBase + i] = yi;
      }
    }
    refState.set(refNext);

    let norm2 = 0;
    for (let i = 0; i < vecLen; i++) {
      const got = F[outOff / 4 + i];
      assert.ok(Number.isFinite(got), `rwkv7_wkv non-finite out at step ${step}`);
      const d = Math.abs(got - refOut[i]);
      if (d > maxOutDrift) maxOutDrift = d;
    }
    for (let i = 0; i < stateLen; i++) {
      const got = F[nxtState / 4 + i];
      assert.ok(Number.isFinite(got), `rwkv7_wkv non-finite state at step ${step}`);
      norm2 += got * got;
      const d = Math.abs(got - refState[i]);
      if (d > maxStateDrift) maxStateDrift = d;
    }
    const norm = Math.sqrt(norm2);
    if (norm > peakStateNorm) peakStateNorm = norm;

    const tmp = curState;
    curState = nxtState;
    nxtState = tmp;
  }

  const finalOut = new Float32Array(F.subarray(outOff / 4, outOff / 4 + vecLen));
  return { maxOutDrift, maxStateDrift, peakStateNorm, finalOut };
}

function runDeltaRule(wide: boolean) {
  const { F, k } = loadKernel(wide ? "simdkernel_plain64.wasm" : "simdkernel_plain.wasm", wide);
  const rand = makePrng(0x7002);
  const kh = 2;
  const vh = 4;
  const kd = 16;
  const vd = 17; // non-multiple-of-4 tail
  const stateLen = vh * kd * vd;
  const outLen = vh * vd;
  const cLen = 2 * kh * kd + vh * vd;
  const workLen = 2 * vh + vh * vd;

  const stateA = 4096;
  const stateB = stateA + stateLen * 4 + 64;
  const outOff = stateB + stateLen * 4 + 64;
  const cOff = outOff + outLen * 4 + 64;
  const workOff = cOff + cLen * 4 + 64;

  F.fill(0, stateA / 4, stateA / 4 + stateLen);
  const refState = new Float64Array(stateLen);
  const refNext = new Float64Array(stateLen);
  const refOut = new Float64Array(outLen);

  let curState = stateA;
  let nxtState = stateB;
  let maxOutDrift = 0;
  let maxStateDrift = 0;
  let peakStateNorm = 0;

  for (let step = 0; step < STEPS; step++) {
    // q and k normalized per key head
    for (let h = 0; h < kh; h++) {
      let q2 = 0, k2 = 0;
      for (let i = 0; i < kd; i++) {
        const qv = rand(), kv = rand();
        q2 += qv * qv;
        k2 += kv * kv;
        F[cOff / 4 + h * kd + i] = qv;
        F[cOff / 4 + (kh + h) * kd + i] = kv;
      }
      const iq = 1 / Math.sqrt(q2 + 1e-8), ik = 1 / Math.sqrt(k2 + 1e-8);
      for (let i = 0; i < kd; i++) {
        F[cOff / 4 + h * kd + i] *= iq;
        F[cOff / 4 + (kh + h) * kd + i] *= ik;
      }
    }
    const vStart = 2 * kh * kd;
    for (let i = 0; i < vh * vd; i++) F[cOff / 4 + vStart + i] = rand() * 0.4;
    for (let h = 0; h < vh; h++) {
      F[workOff / 4 + h] = 0.05 + (rand() * 0.5 + 0.5) * 0.25; // beta
      F[workOff / 4 + vh + h] = 0.85 + (rand() * 0.5 + 0.5) * 0.12; // decay
    }

    k.delta_rule(outOff, curState, nxtState, cOff, workOff, kh, kd, vd, vh, 0, vh);

    const each = vh / kh;
    for (let h = 0; h < vh; h++) {
      const key = Math.floor(h / each);
      const qBase = key * kd;
      const kBase = (kh + key) * kd;
      const vBase = vStart + h * vd;
      const sBase = h * kd * vd;
      const beta = F[workOff / 4 + h];
      const decay = F[workOff / 4 + vh + h];
      const delta = new Float64Array(vd);
      for (let i = 0; i < kd; i++) {
        const ki = F[cOff / 4 + kBase + i];
        for (let j = 0; j < vd; j++) delta[j] += ki * (refState[sBase + i * vd + j] * decay);
      }
      for (let j = 0; j < vd; j++) delta[j] = (F[cOff / 4 + vBase + j] - delta[j]) * beta;
      for (let j = 0; j < vd; j++) refOut[h * vd + j] = 0;
      for (let i = 0; i < kd; i++) {
        const ki = F[cOff / 4 + kBase + i];
        const qi = F[cOff / 4 + qBase + i];
        for (let j = 0; j < vd; j++) {
          const sNew = refState[sBase + i * vd + j] * decay + ki * delta[j];
          refNext[sBase + i * vd + j] = sNew;
          refOut[h * vd + j] += qi * sNew;
        }
      }
    }
    refState.set(refNext);

    let norm2 = 0;
    for (let i = 0; i < outLen; i++) {
      const got = F[outOff / 4 + i];
      assert.ok(Number.isFinite(got), `delta_rule non-finite out at step ${step}`);
      const d = Math.abs(got - refOut[i]);
      if (d > maxOutDrift) maxOutDrift = d;
    }
    for (let i = 0; i < stateLen; i++) {
      const got = F[nxtState / 4 + i];
      assert.ok(Number.isFinite(got), `delta_rule non-finite state at step ${step}`);
      norm2 += got * got;
      const d = Math.abs(got - refState[i]);
      if (d > maxStateDrift) maxStateDrift = d;
    }
    const norm = Math.sqrt(norm2);
    if (norm > peakStateNorm) peakStateNorm = norm;

    const tmp = curState;
    curState = nxtState;
    nxtState = tmp;
  }

  const finalOut = new Float32Array(F.subarray(outOff / 4, outOff / 4 + outLen));
  return { maxOutDrift, maxStateDrift, peakStateNorm, finalOut };
}

function runConv1d(wide: boolean) {
  const { F, k } = loadKernel(wide ? "simdkernel_plain64.wasm" : "simdkernel_plain.wasm", wide);
  const rand = makePrng(0x7003);
  const n = 19; // non-multiple-of-4 tail
  const count = 4;
  const tapsOff = 4096;
  const rowsConvOff = tapsOff + count * n * 4 + 64;
  const rowsShortOff = rowsConvOff + count * n * 4 + 64;
  const bOff = rowsShortOff + count * n * 4 + 64;
  const outConvOff = bOff + 3 * n * 4 + 64;
  const outShortOff = outConvOff + n * 4 + 64;

  for (let i = 0; i < count * n; i++) F[tapsOff / 4 + i] = rand() * 0.5;
  F.fill(0, rowsConvOff / 4, rowsConvOff / 4 + count * n);
  F.fill(0, rowsShortOff / 4, rowsShortOff / 4 + count * n);

  const refRowsConv = new Float64Array(count * n);
  const refRowsShort = new Float64Array(count * n);
  let maxConvDrift = 0;
  let maxShortDrift = 0;

  for (let step = 0; step < STEPS; step++) {
    // Shift rolling state window by 1 row
    for (let r = 0; r < count - 1; r++) {
      for (let c = 0; c < n; c++) {
        F[rowsConvOff / 4 + r * n + c] = F[rowsConvOff / 4 + (r + 1) * n + c];
        F[rowsShortOff / 4 + r * n + c] = F[rowsShortOff / 4 + (r + 1) * n + c];
        refRowsConv[r * n + c] = refRowsConv[(r + 1) * n + c];
        refRowsShort[r * n + c] = refRowsShort[(r + 1) * n + c];
      }
    }
    for (let c = 0; c < n; c++) {
      const xNew = rand();
      F[rowsConvOff / 4 + (count - 1) * n + c] = xNew;
      refRowsConv[(count - 1) * n + c] = xNew;
      const bVal = rand(), gateVal = rand(), zVal = rand();
      F[bOff / 4 + c] = bVal;
      F[bOff / 4 + n + c] = gateVal;
      F[bOff / 4 + 2 * n + c] = zVal;
      refRowsShort[(count - 1) * n + c] = bVal * zVal;
    }

    k.convolve(outConvOff, tapsOff, rowsConvOff, n, count);
    k.short_conv(outShortOff, tapsOff, rowsShortOff, bOff, n, count);

    for (let c = 0; c < n; c++) {
      let accC = 0, accS = 0;
      for (let r = 0; r < count; r++) {
        const tap = F[tapsOff / 4 + r * n + c];
        accC += tap * refRowsConv[r * n + c];
        accS += tap * refRowsShort[r * n + c];
      }
      const refC = accC / (1 + Math.exp(-accC));
      const refS = F[bOff / 4 + n + c] * accS;
      const gotC = F[outConvOff / 4 + c];
      const gotS = F[outShortOff / 4 + c];
      assert.ok(Number.isFinite(gotC), `convolve non-finite at step ${step}`);
      assert.ok(Number.isFinite(gotS), `short_conv non-finite at step ${step}`);
      const dC = Math.abs(gotC - refC);
      const dS = Math.abs(gotS - refS);
      if (dC > maxConvDrift) maxConvDrift = dC;
      if (dS > maxShortDrift) maxShortDrift = dS;
    }
  }

  const finalConv = new Float32Array(F.subarray(outConvOff / 4, outConvOff / 4 + n));
  const finalShort = new Float32Array(F.subarray(outShortOff / 4, outShortOff / 4 + n));
  return { maxConvDrift, maxShortDrift, finalConv, finalShort };
}

const rwkv32 = runRwkv7(false);
const rwkv64 = runRwkv7(true);
assert.ok(rwkv32.maxOutDrift < 5e-5, `rwkv7_wkv out drift too high: ${rwkv32.maxOutDrift}`);
assert.ok(rwkv32.maxStateDrift < 5e-5, `rwkv7_wkv state drift too high: ${rwkv32.maxStateDrift}`);
assert.ok(rwkv32.peakStateNorm < 100, `rwkv7_wkv state diverged: ${rwkv32.peakStateNorm}`);
assert.deepEqual(rwkv32.finalOut, rwkv64.finalOut, "rwkv7_wkv 32-bit vs 64-bit mismatch");

const delta32 = runDeltaRule(false);
const delta64 = runDeltaRule(true);
assert.ok(delta32.maxOutDrift < 5e-5, `delta_rule out drift too high: ${delta32.maxOutDrift}`);
assert.ok(delta32.maxStateDrift < 5e-5, `delta_rule state drift too high: ${delta32.maxStateDrift}`);
assert.ok(delta32.peakStateNorm < 100, `delta_rule state diverged: ${delta32.peakStateNorm}`);
assert.deepEqual(delta32.finalOut, delta64.finalOut, "delta_rule 32-bit vs 64-bit mismatch");

const conv32 = runConv1d(false);
const conv64 = runConv1d(true);
assert.ok(conv32.maxConvDrift < 2e-5, `convolve drift too high: ${conv32.maxConvDrift}`);
assert.ok(conv32.maxShortDrift < 2e-5, `short_conv drift too high: ${conv32.maxShortDrift}`);
assert.deepEqual(conv32.finalConv, conv64.finalConv, "convolve 32-bit vs 64-bit mismatch");
assert.deepEqual(conv32.finalShort, conv64.finalShort, "short_conv 32-bit vs 64-bit mismatch");

console.log(
  `stateful-drift-check: ok (${STEPS} steps, 32+64bit parity; ` +
  `rwkv7 out=${rwkv32.maxOutDrift.toExponential(2)} state=${rwkv32.maxStateDrift.toExponential(2)} norm=${rwkv32.peakStateNorm.toFixed(2)}; ` +
  `delta out=${delta32.maxOutDrift.toExponential(2)} state=${delta32.maxStateDrift.toExponential(2)} norm=${delta32.peakStateNorm.toFixed(2)}; ` +
  `conv=${conv32.maxConvDrift.toExponential(2)} short_conv=${conv32.maxShortDrift.toExponential(2)})`,
);
