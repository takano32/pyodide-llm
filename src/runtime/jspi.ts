// src/runtime/jspi.ts (T102): WebAssembly JS Promise Integration (JSPI) feature detection and bridge.
// Allows synchronous WASM/Pyodide call stacks to suspend on JS Promises (e.g. WebGPU mapAsync or fetch)
// when running without SharedArrayBuffer / Atomics.wait (non-isolated pages).

type SuspendingCtor = new <Args extends unknown[], Result>(fn: (...args: Args) => Promise<Result>) => (...args: Args) => Result;
type PromisingFn = <Args extends unknown[], Result>(fn: (...args: Args) => Result) => (...args: Args) => Promise<Result>;

type WasmWithJspi = {
  compile?: typeof WebAssembly.compile;
  Suspending?: SuspendingCtor;
  promising?: PromisingFn;
};

/** True when the current JS engine exposes WebAssembly.Suspending and WebAssembly.promising. */
export function hasJspi(wasm: WasmWithJspi = WebAssembly): boolean {
  return typeof wasm?.Suspending === "function" && typeof wasm?.promising === "function";
}

/** Wrap an async JS function so a WASM import can call it synchronously via JSPI. */
export function wrapSuspending<Args extends unknown[], Result>(
  fn: (...args: Args) => Promise<Result>,
  wasm: WasmWithJspi = WebAssembly,
): (...args: Args) => Result {
  if (!wasm.Suspending || typeof wasm.promising !== "function") {
    throw new Error("WebAssembly JSPI (Suspending/promising) is not available in this browser.");
  }
  return new wasm.Suspending(fn);
}

/** Wrap a WASM export that may suspend so JS callers receive a Promise. */
export function wrapPromising<Args extends unknown[], Result>(
  fn: (...args: Args) => Result,
  wasm: WasmWithJspi = WebAssembly,
): (...args: Args) => Promise<Result> {
  if (typeof wasm.Suspending !== "function" || !wasm.promising) {
    throw new Error("WebAssembly JSPI (Suspending/promising) is not available in this browser.");
  }
  return wasm.promising(fn);
}

/** Choose synchronization mode for async GPU/IO waits: Atomics.wait when isolated, else JSPI when available. */
export function syncBridgeMode(isolated: boolean, wasm: WasmWithJspi = WebAssembly): "atomics" | "jspi" | "none" {
  if (isolated) return "atomics";
  return hasJspi(wasm) ? "jspi" : "none";
}
