// tests/unit/forward-new-kinds-check.ts (T3114):
// Verifies registration, Kind interface contracts (frame, state, make, clear),
// and synthetic step / state persistence for mamba2, lightning_attn, and cross_attention.
import assert from "node:assert/strict";
import { LAYER_KINDS } from "../../src/runtime/forward/kinds.ts";
import type { Core, Room } from "../../src/runtime/forward/kinds.ts";
import type { Layer } from "../../src/runtime/contracts/plan.ts";
import type { Sizes } from "../../src/runtime/forward/sizes.ts";
import {
  DEFAULT_MAMBA2_STATE_DIM,
  createMamba2State,
  mamba2Step,
  resetMamba2State,
} from "../../src/runtime/forward/mamba2.ts";
import {
  createLightningAttnState,
  lightningAttnHeadSlopes,
  lightningAttnStep,
  resetLightningAttnState,
} from "../../src/runtime/forward/lightning-attn.ts";
import {
  DEFAULT_CROSS_ATTN_MAX_ENC_LEN,
  createCrossAttentionState,
  crossAttentionStep,
  resetCrossAttentionState,
  setCrossAttentionEncoderKv,
} from "../../src/runtime/forward/cross-attention.ts";

function makeSyntheticRoom(capacityBytes: number): { room: Room; buffer: ArrayBuffer } {
  const buffer = new ArrayBuffer(capacityBytes);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);
  const u16 = new Uint16Array(buffer);
  let cursor = 0;
  const room: Room = {
    alloc(bytes: number) {
      const aligned = (bytes + 3) & ~3;
      const offset = cursor;
      cursor += aligned;
      assert.ok(cursor <= capacityBytes, `synthetic room overflow: ${cursor} > ${capacityBytes}`);
      return offset;
    },
    get F() {
      return f32;
    },
    get U() {
      return u8;
    },
    get H() {
      return u16;
    },
  };
  return { room, buffer };
}

function makeSyntheticCore(dim: number, heads: number, layersCount: number) {
  const sizes: Sizes = {
    dim,
    hidden: dim * 2,
    heads,
    kvHeads: heads,
    seqLen: 32,
    kinds: Array.from({ length: layersCount }, () => "attention"),
    widths: { q: dim, kv: dim, linear: null, rotated: [dim] },
    gate: false,
    headGate: false,
    numbers: {},
  };
  const { room } = makeSyntheticRoom(1024 * 1024);
  const xb = room.alloc(dim * 4 * 4);
  const xb2 = room.alloc(dim * 4 * 4);
  const core = {
    plan: { dim } as Core["plan"],
    sizes,
    eps: 1e-5,
    k: {} as Core["k"],
    room,
    floats: () => 0,
    matrix: () => null,
    at: { xb, xb2 },
    S: dim * 4,
    matmuls: () => {},
    phase: () => {},
    cache: {} as Core["cache"],
  } satisfies Core;
  const dummyLayer: Layer = {
    kind: "attention",
    place: 0,
    rope: false,
    window: 0,
    local: false,
    head: dim / heads,
    kv_heads: heads,
    rotary: 0,
    wide: false,
    stack: 0,
    double: false,
    ffn: 0,
    kept: -1,
    reads: 0,
  };
  return { core, sizes, room, xb, xb2, dummyLayer };
}

// ---- 1. Registration & ordering in LAYER_KINDS
assert.deepEqual(
  Object.keys(LAYER_KINDS),
  ["attention", "linear", "convolution", "mamba2", "lightning_attn", "cross_attention"],
  "LAYER_KINDS must keep original kinds first and append mamba2, lightning_attn, cross_attention",
);

// ---- 2. mamba2: synthetic step & state persistence + Kind contract
{
  const state = createMamba2State({ dim: 8, nHeads: 2, headDim: 4, stateDim: 4 });
  const x1 = Float32Array.from([1, 0, -1, 0.5, 0.25, -0.5, 1, 2]);
  const x2 = Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0]);
  const b = Float32Array.from([1, 0.5, -0.5, 0.25]);
  const c = Float32Array.from([0.5, 1, 0.25, -0.5]);
  const y1 = new Float32Array(8);
  const y2 = new Float32Array(8);

  mamba2Step(state, x1, b, c, y1);
  assert.equal(state.position, 1);
  assert.ok(state.h.some((v) => v !== 0), "mamba2 recurrent state must update after step 1");

  // With zero input on step 2, output must be non-zero due to decayed persisted state
  mamba2Step(state, x2, b, c, y2);
  assert.equal(state.position, 2);
  assert.ok(y2.some((v) => Math.abs(v) > 1e-6), "mamba2 step 2 must reflect persisted state even on zero input");
  const expectedDecay = Math.exp(-0.25);
  for (let i = 0; i < 8; i++) {
    assert.ok(
      Math.abs(y2[i] - y1[i] * expectedDecay) < 1e-5,
      `mamba2 channel ${i}: expected decayed carryover ${y1[i] * expectedDecay}, got ${y2[i]}`,
    );
  }

  resetMamba2State(state);
  assert.equal(state.position, 0);
  assert.ok(state.h.every((v) => v === 0), "mamba2 clear must zero recurrent state");

  // Kind contract via LAYER_KINDS.mamba2
  const { core, sizes, room, xb, xb2, dummyLayer } = makeSyntheticCore(8, 2, 2);
  const kind = LAYER_KINDS.mamba2;
  const frame = kind.frame(sizes);
  assert.equal(frame.arrays[0][0], "mamba2_proj");
  const stateBytes = kind.state?.(sizes, 2);
  assert.deepEqual(stateBytes, [2 * 8 * DEFAULT_MAMBA2_STATE_DIM * 4]);

  const layers = kind.make(core, 2);
  assert.equal(typeof layers.clear, "function");
  const step0 = layers.layer(0, dummyLayer);

  room.F.set(x1, xb / 4);
  step0(1, 0);
  const firstOut = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.ok(firstOut.some((v) => Math.abs(v) > 1e-6));

  room.F.set(x2, xb / 4);
  step0(1, 1);
  const secondOut = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.ok(secondOut.some((v) => Math.abs(v) > 1e-6), "mamba2 Kind step must persist state in room memory");

  layers.clear?.();
  room.F.set(x2, xb / 4);
  step0(1, 0);
  const afterClear = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.ok(afterClear.every((v) => v === 0), "mamba2 Kind clear() must reset room state to zero");
}

// ---- 3. lightning_attn: synthetic step & state persistence + Kind contract
{
  const slopes = lightningAttnHeadSlopes(2);
  assert.equal(slopes.length, 2);
  assert.ok(slopes[0] > 0 && slopes[1] > 0 && slopes[0] > slopes[1]);

  const state = createLightningAttnState({ dim: 8, nHeads: 2, headDim: 4, slopes });
  const q = Float32Array.from([1, 0.5, 0, -0.5, 0.5, 1, -0.5, 0]);
  const k = Float32Array.from([1, 0, 1, 0, 0, 1, 0, 1]);
  const v = Float32Array.from([2, 1, 0, -1, 1, 2, -1, 0]);
  const zero = new Float32Array(8);
  const y1 = new Float32Array(8);
  const y2 = new Float32Array(8);

  lightningAttnStep(state, q, k, v, y1);
  assert.equal(state.position, 1);
  assert.ok(state.kv.some((val) => val !== 0), "lightning_attn KV state must update after step 1");

  // Step 2 with zero K/V should output decayed state readout
  lightningAttnStep(state, q, zero, zero, y2);
  assert.equal(state.position, 2);
  assert.ok(y2.some((val) => Math.abs(val) > 1e-6), "lightning_attn step 2 must reflect persisted KV state");
  for (let h = 0; h < 2; h++) {
    const decay = Math.exp(-slopes[h]);
    for (let d = 0; d < 4; d++) {
      const i = h * 4 + d;
      assert.ok(
        Math.abs(y2[i] - y1[i] * decay) < 1e-5,
        `lightning_attn head ${h} dim ${d}: expected ${y1[i] * decay}, got ${y2[i]}`,
      );
    }
  }

  resetLightningAttnState(state);
  assert.equal(state.position, 0);
  assert.ok(state.kv.every((val) => val === 0));

  // Kind contract via LAYER_KINDS.lightning_attn
  const { core, sizes, room, xb, xb2, dummyLayer } = makeSyntheticCore(8, 2, 2);
  const kind = LAYER_KINDS.lightning_attn;
  assert.equal(kind.frame(sizes).arrays[0][0], "lightning_attn_qkv");
  assert.deepEqual(kind.state?.(sizes, 2), [2 * 2 * 4 * 4 * 4]);

  const layers = kind.make(core, 2);
  const step0 = layers.layer(0, dummyLayer);
  room.F.set(q, xb / 4);
  step0(1, 0);
  const out1 = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.ok(out1.some((val) => Math.abs(val) > 1e-6));

  room.F.set(q, xb / 4);
  step0(1, 1);
  const out2 = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.notDeepEqual(out2, out1, "lightning_attn Kind state must persist and accumulate across steps");

  layers.clear?.();
  room.F.set(q, xb / 4);
  step0(1, 0);
  const outReset = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.deepEqual(outReset, out1, "lightning_attn Kind clear() must restore initial state");
}

// ---- 4. cross_attention: synthetic step & encoder KV persistence + Kind contract
{
  const state = createCrossAttentionState({ dim: 8, nHeads: 2, headDim: 4, maxEncLen: 4 });
  const encK = Float32Array.from([
    1, 0, 0, 0, 1, 0, 0, 0, // token 0
    0, 1, 0, 0, 0, 1, 0, 0, // token 1
  ]);
  const encV = Float32Array.from([
    10, 0, 0, 0, 20, 0, 0, 0, // token 0
    0, 10, 0, 0, 0, 20, 0, 0, // token 1
  ]);
  setCrossAttentionEncoderKv(state, encK, encV, 2);

  const qA = Float32Array.from([4, 0, 0, 0, 4, 0, 0, 0]);
  const qB = Float32Array.from([0, 4, 0, 0, 0, 4, 0, 0]);
  const outA = new Float32Array(8);
  const outB = new Float32Array(8);

  crossAttentionStep(state, qA, outA);
  crossAttentionStep(state, qB, outB);
  assert.equal(state.decoderSteps, 2);
  assert.ok(outA[0] > outA[1], "query A should attend predominantly to encoder token 0");
  assert.ok(outB[1] > outB[0], "query B should attend predominantly to encoder token 1");
  assert.ok(outA[4] > outA[5], "head 1 query A should attend predominantly to encoder token 0");

  resetCrossAttentionState(state);
  assert.equal(state.encLen, 0);
  assert.equal(state.decoderSteps, 0);
  const outZero = new Float32Array(8);
  crossAttentionStep(state, qA, outZero);
  assert.ok(outZero.every((v) => v === 0), "cross_attention output after clear must be zero");

  // Kind contract via LAYER_KINDS.cross_attention
  const { core, sizes, room, xb, xb2, dummyLayer } = makeSyntheticCore(8, 2, 2);
  const kind = LAYER_KINDS.cross_attention;
  assert.equal(kind.frame(sizes).arrays[0][0], "cross_attn_q");
  assert.deepEqual(kind.state?.(sizes, 2), [2 * 2 * DEFAULT_CROSS_ATTN_MAX_ENC_LEN * 8 * 4]);

  const layers = kind.make(core, 2);
  const step0 = layers.layer(0, dummyLayer);
  room.F.set(qA, xb / 4);
  step0(1, 0);
  const emptyOut = room.F.slice(xb2 / 4, xb2 / 4 + 8);
  assert.ok(emptyOut.every((v) => v === 0), "cross_attention Kind with zeroed encoder KV produces zeros");
  assert.equal(typeof layers.clear, "function");
  layers.clear?.();
}

console.log("forward-new-kinds-check: ok (mamba2, lightning_attn, cross_attention)");
