// tests/unit/runtime-jspi-t3140.test.ts (T3140.2.3):
// Unit tests for JSPI capability detection, browser support matrix, integration decision,
// and both JSPI-available and fallback paths in src/runtime/jspi.ts.
import { describe, expect, it } from "vitest";
import {
  hasJspi,
  inspectJspiCapability,
  JSPI_BROWSER_SUPPORT,
  type PromisingFn,
  syncBridgeMode,
  type WasmWithJspi,
  wrapPromising,
  wrapPromisingWithFallback,
  wrapSuspending,
} from "../../src/runtime/jspi.ts";

function isWasmWithJspi(value: Record<string, unknown>): value is WasmWithJspi {
  return typeof value === "object" && value !== null;
}

function makeFakeJspiWasm(overrides?: {
  onPromisingCall?: () => void;
  promising?: PromisingFn;
}): {
  wasm: WasmWithJspi;
  suspendingCalls: number;
  promisingCalls: number;
} {
  const state = { suspendingCalls: 0, promisingCalls: 0 };

  function FakeSuspending(this: unknown, fn: (...args: unknown[]) => Promise<unknown>) {
    state.suspendingCalls += 1;
    return (...args: unknown[]) => fn(...args);
  }

  const promising: PromisingFn =
    overrides?.promising ??
    (<Args extends unknown[], Result>(fn: (...args: Args) => Result) => {
      state.promisingCalls += 1;
      overrides?.onPromisingCall?.();
      return async (...args: Args): Promise<Result> => fn(...args);
    });

  const record: Record<string, unknown> = {
    Suspending: FakeSuspending,
    promising,
  };
  if (!isWasmWithJspi(record)) throw new Error("invalid fake wasm");
  return {
    wasm: record,
    get suspendingCalls() {
      return state.suspendingCalls;
    },
    get promisingCalls() {
      return state.promisingCalls;
    },
  };
}

describe("T3140.2.3 runtime/jspi.ts capability & fallback paths", () => {
  it("documents current Chrome, Firefox, and Safari JSPI support status", () => {
    expect(JSPI_BROWSER_SUPPORT.chrome.status).toBe("shipped");
    expect(JSPI_BROWSER_SUPPORT.chrome.notes).toMatch(/Chrome 137/i);
    expect(JSPI_BROWSER_SUPPORT.firefox.status).toBe("behind-flag");
    expect(JSPI_BROWSER_SUPPORT.firefox.notes).toMatch(/wasm_js_promise_integration/);
    expect(JSPI_BROWSER_SUPPORT.safari.status).toBe("unsupported");
    expect(JSPI_BROWSER_SUPPORT.safari.notes).toMatch(/Safari|WebKit/i);
  });

  it("inspectJspiCapability returns atomics on isolated pages regardless of JSPI availability", () => {
    const { wasm } = makeFakeJspiWasm();
    const withJspi = inspectJspiCapability(true, wasm);
    expect(withJspi.mode).toBe("atomics");
    expect(withJspi.isolated).toBe(true);
    expect(withJspi.jspiAvailable).toBe(true);
    expect(withJspi.reason).toMatch(/Atomics\.wait/);

    const withoutJspi = inspectJspiCapability(true, {});
    expect(withoutJspi.mode).toBe("atomics");
    expect(withoutJspi.isolated).toBe(true);
    expect(withoutJspi.jspiAvailable).toBe(false);
    expect(withoutJspi.reason).toMatch(/Atomics\.wait/);
  });

  it("inspectJspiCapability selects jspi when non-isolated and JSPI is present, else none fallback", () => {
    const { wasm } = makeFakeJspiWasm();
    const jspiDecision = inspectJspiCapability(false, wasm);
    expect(jspiDecision.mode).toBe("jspi");
    expect(jspiDecision.isolated).toBe(false);
    expect(jspiDecision.jspiAvailable).toBe(true);
    expect(jspiDecision.reason).toMatch(/Suspending\/promising/);

    const fallbackDecision = inspectJspiCapability(false, {});
    expect(fallbackDecision.mode).toBe("none");
    expect(fallbackDecision.isolated).toBe(false);
    expect(fallbackDecision.jspiAvailable).toBe(false);
    expect(fallbackDecision.reason).toMatch(/async JS/i);

    // Partial JSPI (only one of Suspending or promising) must take fallback path
    expect(inspectJspiCapability(false, { Suspending: wasm.Suspending }).mode).toBe("none");
    expect(inspectJspiCapability(false, { promising: wasm.promising }).mode).toBe("none");
    expect(inspectJspiCapability(false, null).mode).toBe("none");
  });

  it("wrapPromisingWithFallback uses WebAssembly.promising when available and async JS fallback otherwise", async () => {
    const fake = makeFakeJspiWasm();
    const compute = (x: number, y: number) => x * 10 + y;

    // JSPI-available path
    const bridged = wrapPromisingWithFallback(compute, fake.wasm);
    expect(bridged.usedJspi).toBe(true);
    expect(fake.promisingCalls).toBe(1);
    await expect(bridged.call(4, 2)).resolves.toBe(42);

    // Fallback path (no JSPI, e.g., non-isolated Safari)
    const fallback = wrapPromisingWithFallback(compute, {});
    expect(fallback.usedJspi).toBe(false);
    await expect(fallback.call(4, 2)).resolves.toBe(42);

    // Fallback path propagates synchronous throws as rejected Promises
    const throwingFallback = wrapPromisingWithFallback(() => {
      throw new Error("sync failure");
    }, null);
    expect(throwingFallback.usedJspi).toBe(false);
    await expect(throwingFallback.call()).rejects.toThrow("sync failure");

    // Runtime guard for non-function inputs
    expect(() => Reflect.apply(wrapPromisingWithFallback, undefined, ["not-a-fn", fake.wasm])).toThrow(
      "wrapPromisingWithFallback: expected a function.",
    );
  });

  it("maintains strict error behavior on wrapSuspending and wrapPromising across JSPI and fallback environments", async () => {
    const fake = makeFakeJspiWasm();
    expect(hasJspi(fake.wasm)).toBe(true);
    expect(syncBridgeMode(false, fake.wasm)).toBe("jspi");

    const suspending = wrapSuspending(async (v: number) => v + 1, fake.wasm);
    expect(typeof suspending).toBe("function");
    expect(fake.suspendingCalls).toBe(1);

    const promising = wrapPromising((v: number) => v * 3, fake.wasm);
    await expect(promising(7)).resolves.toBe(21);

    // Missing JSPI rejects direct wrapping with clear message
    expect(() => wrapSuspending(async (v: number) => v, {})).toThrow(/not available/);
    expect(() => wrapPromising((v: number) => v, {})).toThrow(/not available/);
  });
});
