import { describe, expect, it } from "vitest";
import {
  hasJspi,
  type PromisingFn,
  syncBridgeMode,
  type WasmWithJspi,
  wrapPromising,
  wrapSuspending,
} from "../../src/runtime/jspi.ts";

function isWasmWithJspi(value: Record<string, unknown>): value is WasmWithJspi {
  return typeof value === "object" && value !== null;
}

function makeFakeWasm(overrides?: {
  onSuspending?: (fn: (...args: unknown[]) => Promise<unknown>) => void;
  promising?: PromisingFn;
}): {
  wasm: WasmWithJspi;
  receivedSuspending: ((...args: unknown[]) => Promise<unknown>)[];
} {
  const receivedSuspending: ((...args: unknown[]) => Promise<unknown>)[] = [];

  function FakeSuspending(this: unknown, fn: (...args: unknown[]) => Promise<unknown>) {
    receivedSuspending.push(fn);
    overrides?.onSuspending?.(fn);
    const wrapped = (...args: unknown[]) => fn(...args);
    return wrapped;
  }

  const promising: PromisingFn =
    overrides?.promising ??
    (<Args extends unknown[], Result>(fn: (...args: Args) => Result) =>
      async (...args: Args): Promise<Result> =>
        fn(...args));

  const record: Record<string, unknown> = {
    Suspending: FakeSuspending,
    promising,
  };
  if (!isWasmWithJspi(record)) throw new Error("invalid fake wasm");
  return { wasm: record, receivedSuspending };
}

describe("runtime/jspi.ts", () => {
  it("hasJspi detects full, partial, null, malformed, and default WebAssembly objects", () => {
    const { wasm } = makeFakeWasm();
    expect(hasJspi(wasm)).toBe(true);
    expect(hasJspi({})).toBe(false);
    expect(hasJspi(null)).toBe(false);
    expect(hasJspi({ Suspending: wasm.Suspending })).toBe(false);
    expect(hasJspi({ promising: wasm.promising })).toBe(false);

    // Non-function properties must return false
    const badRecord: Record<string, unknown> = { Suspending: {}, promising: "yes" };
    expect(isWasmWithJspi(badRecord)).toBe(true);
    if (isWasmWithJspi(badRecord)) {
      expect(hasJspi(badRecord)).toBe(false);
    }

    // Default global WebAssembly check returns a boolean consistent with runtime globals
    const expectedGlobal =
      typeof Reflect.get(WebAssembly, "Suspending") === "function" &&
      typeof Reflect.get(WebAssembly, "promising") === "function";
    expect(hasJspi()).toBe(expectedGlobal);
  });

  it("wrapSuspending wraps async functions when JSPI is available and rejects invalid/missing inputs", () => {
    const { wasm, receivedSuspending } = makeFakeWasm();
    const asyncFn = async (a: number, b: number) => a + b;
    const wrapped = wrapSuspending(asyncFn, wasm);
    expect(typeof wrapped).toBe("function");
    expect(receivedSuspending).toEqual([asyncFn]);

    // Missing or partial JSPI
    expect(() => wrapSuspending(asyncFn, {})).toThrow(/not available/);
    expect(() => wrapSuspending(asyncFn, null)).toThrow(/not available/);
    expect(() => wrapSuspending(asyncFn, { Suspending: wasm.Suspending })).toThrow(/not available/);
    expect(() => wrapSuspending(asyncFn, { promising: wasm.promising })).toThrow(/not available/);

    // Non-function input guarded explicitly at runtime
    expect(() => Reflect.apply(wrapSuspending, undefined, ["not-a-fn", wasm])).toThrow(
      "wrapSuspending: expected a function.",
    );

    // Constructor error propagates cleanly
    const { wasm: failingWasm } = makeFakeWasm({
      onSuspending: () => {
        throw new Error("suspending ctor failed");
      },
    });
    expect(() => wrapSuspending(asyncFn, failingWasm)).toThrow("suspending ctor failed");
  });

  it("wrapPromising wraps sync functions into Promises and validates inputs and return value", async () => {
    const { wasm } = makeFakeWasm();
    const add = (a: number, b: number) => a + b;
    const promised = wrapPromising(add, wasm);
    await expect(promised(19, 23)).resolves.toBe(42);

    const throwing = () => {
      throw new Error("wasm trap");
    };
    const promisedThrow = wrapPromising(throwing, wasm);
    await expect(promisedThrow()).rejects.toThrow("wasm trap");

    // Missing or partial JSPI
    expect(() => wrapPromising(add, {})).toThrow(/not available/);
    expect(() => wrapPromising(add, null)).toThrow(/not available/);
    expect(() => wrapPromising(add, { Suspending: wasm.Suspending })).toThrow(/not available/);
    expect(() => wrapPromising(add, { promising: wasm.promising })).toThrow(/not available/);

    // Non-function input guarded explicitly at runtime
    expect(() => Reflect.apply(wrapPromising, undefined, [123, wasm])).toThrow("wrapPromising: expected a function.");

    // Broken promising() that returns a non-function throws an explicit Error
    const brokenRecord: Record<string, unknown> = {
      Suspending: wasm.Suspending,
      promising: () => null,
    };
    if (isWasmWithJspi(brokenRecord)) {
      expect(() => wrapPromising(add, brokenRecord)).toThrow(
        "wrapPromising: WebAssembly.promising did not return a function.",
      );
    }
  });

  it("syncBridgeMode prefers atomics when isolated, then jspi, else none", () => {
    const { wasm } = makeFakeWasm();
    expect(syncBridgeMode(true, wasm)).toBe("atomics");
    expect(syncBridgeMode(true, {})).toBe("atomics");
    expect(syncBridgeMode(true, null)).toBe("atomics");

    expect(syncBridgeMode(false, wasm)).toBe("jspi");
    expect(syncBridgeMode(false, {})).toBe("none");
    expect(syncBridgeMode(false, null)).toBe("none");
    expect(syncBridgeMode(false, { Suspending: wasm.Suspending })).toBe("none");
    expect(syncBridgeMode(false, { promising: wasm.promising })).toBe("none");
  });
});
