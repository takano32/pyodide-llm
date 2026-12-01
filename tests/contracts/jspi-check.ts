import assert from "node:assert/strict";
import { hasJspi, syncBridgeMode, wrapPromising, wrapSuspending } from "../../src/runtime/jspi.ts";

// Without JSPI
const noJspi = {} as typeof WebAssembly;
assert.equal(hasJspi(noJspi), false);
assert.equal(syncBridgeMode(true, noJspi), "atomics");
assert.equal(syncBridgeMode(false, noJspi), "none");
assert.throws(() => wrapSuspending(async () => 1, noJspi), /not available/);
assert.throws(() => wrapPromising(() => 1, noJspi), /not available/);

// With stand-in JSPI
class FakeSuspending {
  fn: (...args: unknown[]) => Promise<unknown>;
  constructor(fn: (...args: unknown[]) => Promise<unknown>) {
    this.fn = fn;
  }
}
const fakeWasm = {
  Suspending: FakeSuspending,
  promising: <Args extends unknown[], R>(fn: (...args: Args) => R) => async (...args: Args) => fn(...args),
} as unknown as typeof WebAssembly;

assert.equal(hasJspi(fakeWasm), true);
assert.equal(syncBridgeMode(false, fakeWasm), "jspi");
assert.equal(syncBridgeMode(true, fakeWasm), "atomics");
const wrapped = wrapSuspending(async (x: number) => x + 1, fakeWasm);
assert.ok(wrapped instanceof FakeSuspending);
const promised = wrapPromising((x: number) => x * 2, fakeWasm);
assert.equal(await promised(21), 42);
console.log("jspi-check: ok");
