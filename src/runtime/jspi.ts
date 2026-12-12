// src/runtime/jspi.ts (T102): WebAssembly JS Promise Integration (JSPI) feature detection and bridge.
// Allows synchronous WASM/Pyodide call stacks to suspend on JS Promises (e.g. WebGPU mapAsync or fetch)
// when running without SharedArrayBuffer / Atomics.wait (non-isolated pages).

export type SuspendingCtor = new <Args extends unknown[], Result>(
  fn: (...args: Args) => Promise<Result>,
) => (...args: Args) => Result;
export type PromisingFn = <Args extends unknown[], Result>(
  fn: (...args: Args) => Result,
) => (...args: Args) => Promise<Result>;

export type WasmWithJspi = {
  compile?: typeof WebAssembly.compile;
  Suspending?: SuspendingCtor;
  promising?: PromisingFn;
};

export type SyncBridgeMode = "atomics" | "jspi" | "none";

function defaultWasm(): WasmWithJspi | undefined {
  return typeof WebAssembly !== "undefined" ? WebAssembly : undefined;
}

/** True when the current JS engine exposes WebAssembly.Suspending and WebAssembly.promising. */
export function hasJspi(wasm: WasmWithJspi | null | undefined = defaultWasm()): boolean {
  return (
    wasm !== null &&
    typeof wasm === "object" &&
    typeof wasm.Suspending === "function" &&
    typeof wasm.promising === "function"
  );
}

/** Wrap an async JS function so a WASM import can call it synchronously via JSPI. */
export function wrapSuspending<Args extends unknown[], Result>(
  fn: (...args: Args) => Promise<Result>,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): (...args: Args) => Result {
  if (typeof fn !== "function") {
    throw new Error("wrapSuspending: expected a function.");
  }
  if (!hasJspi(wasm) || !wasm?.Suspending) {
    throw new Error("WebAssembly JSPI (Suspending/promising) is not available in this browser.");
  }
  return new wasm.Suspending(fn);
}

/** Wrap a WASM export that may suspend so JS callers receive a Promise. */
export function wrapPromising<Args extends unknown[], Result>(
  fn: (...args: Args) => Result,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): (...args: Args) => Promise<Result> {
  if (typeof fn !== "function") {
    throw new Error("wrapPromising: expected a function.");
  }
  if (!hasJspi(wasm) || !wasm?.promising) {
    throw new Error("WebAssembly JSPI (Suspending/promising) is not available in this browser.");
  }
  const wrapped = wasm.promising(fn);
  if (typeof wrapped !== "function") {
    throw new Error("wrapPromising: WebAssembly.promising did not return a function.");
  }
  return wrapped;
}

/** Choose synchronization mode for async GPU/IO waits: Atomics.wait when isolated, else JSPI when available. */
export function syncBridgeMode(
  isolated: boolean,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): SyncBridgeMode {
  if (isolated) return "atomics";
  return hasJspi(wasm) ? "jspi" : "none";
}
