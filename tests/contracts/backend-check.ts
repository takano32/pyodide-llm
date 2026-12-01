// tests/contracts/backend-check.ts (T171): verifies the forward-level ForwardBackend boundary (CPU WASM backend and GPU
// backend side-by-side with the same entry points: forward, forwardMany, bind, release, keysAndValues, places).
import assert from "node:assert/strict";
import { BATCH } from "../../src/runtime/jobs.ts";
import { cpuBackend, firstTimer, gpuBackend } from "../../src/runtime/forward/backend.ts";
import type { ForwardBackend, GpuSideAdapter } from "../../src/runtime/forward/backend.ts";

const calls: Array<{ tokens: number[]; pos: number; needLogits: boolean }> = [];
let stopped = 0;
let destroyed = 0;
const rawLogits = new Float32Array([1.5, -2.25, 3.75]);
const cpuKv = { keys: new Float32Array([1, 2]), values: new Float32Array([3, 4]) };
const gpuKv = { keys: new Float32Array([5, 6]), values: new Float32Array([7, 8]) };
const cachePlaces = [{ keys: 128, values: 256, ring: 0, row: 64 }];

let now = 10;
const clock = () => (now += 5);
const timerLog: string[] = [];
const t1 = {
  began(needLogits: boolean) { timerLog.push(`t1.began(${needLogits})`); return needLogits && calls.length === 0; },
  ended(ms: number) { timerLog.push(`t1.ended(${ms})`); },
};
const t2 = {
  began(needLogits: boolean) { timerLog.push(`t2.began(${needLogits})`); return needLogits; },
  ended(ms: number) { timerLog.push(`t2.ended(${ms})`); },
};

const cpu: ForwardBackend = cpuBackend({
  run(tokens, pos, needLogits) {
    calls.push({ tokens, pos, needLogits });
  },
  logits: () => rawLogits,
  keysAndValues: () => cpuKv,
  places: () => cachePlaces,
  stopThreads: () => { stopped += 1; },
  clock,
  timer: firstTimer(t1, t2),
});

assert.equal(cpu.kind, "cpu");
assert.deepEqual(cpu.places(), cachePlaces);
assert.equal(cpu.keysAndValues(0, 1), cpuKv);

// Unbound forward returns undefined and still runs + times t1
assert.equal(cpu.forward(42, 0, true), undefined);
assert.deepEqual(calls.at(-1), { tokens: [42], pos: 0, needLogits: true });
assert.deepEqual(timerLog, ["t1.began(true)", "t1.ended(5)"]);

// Bind a Float32Array with PyProxy-like destroy hook
const target = Object.assign(new Float32Array(3), { destroy() { destroyed += 1; } });
cpu.bind(target);
assert.equal(cpu.forward(43, 1, true), 0);
assert.deepEqual([...target], [...rawLogits]);
assert.deepEqual(timerLog.slice(2), ["t1.began(true)", "t2.began(true)", "t2.ended(5)"]);

// forwardMany chunks strictly by BATCH with needLogits=false
const many = Array.from({ length: BATCH + 3 }, (_, i) => i + 10);
calls.length = 0;
cpu.forwardMany(many, 5);
assert.equal(calls.length, 2);
assert.deepEqual(calls[0], { tokens: many.slice(0, BATCH), pos: 5, needLogits: false });
assert.deepEqual(calls[1], { tokens: many.slice(BATCH), pos: 5 + BATCH, needLogits: false });

// GPU backend wraps the exact same ForwardBackend interface
const gpuPrompts: Array<{ list: number[]; pos: number }> = [];
let gpuReleased = 0;
const gpuAdapter: GpuSideAdapter = {
  prompt(list, pos) { gpuPrompts.push({ list, pos }); },
  tokenBlock: () => 16,
  keysAndValues: () => gpuKv,
  release: async () => { gpuReleased += 1; return true; },
};

const hybrid: ForwardBackend = gpuBackend({ cpu, gpu: gpuAdapter, direct: false });
assert.equal(hybrid.kind, "gpu");
assert.equal(hybrid.forward(44, 2, true), 16);
hybrid.forwardMany({ toJs: () => [7, 8, 9], *[Symbol.iterator]() { yield* [7, 8, 9]; } }, 3);
assert.deepEqual(gpuPrompts, [{ list: [7, 8, 9], pos: 3 }]);
assert.equal(hybrid.keysAndValues(0, 1), cpuKv);
assert.deepEqual(hybrid.places(), cachePlaces);

const directGpu: ForwardBackend = gpuBackend({ cpu, gpu: gpuAdapter, direct: true });
assert.equal(directGpu.keysAndValues(0, 1), gpuKv);

assert.equal(await hybrid.release(), true);
assert.equal(destroyed, 1);
assert.equal(stopped, 1);
assert.equal(gpuReleased, 1);

console.log("backend-check: CPU and GPU ForwardBackend contracts verified");
