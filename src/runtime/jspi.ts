// src/runtime/jspi.ts (T102, T701, T3140.2.3): WebAssembly JS Promise Integration (JSPI)
// feature detection, browser capability matrix, and progressive-enhancement bridge.
//
// Browser JSPI status (as of 2026):
//   - Chrome / Chromium: Shipped by default since Chrome 137 (WebAssembly.Suspending + WebAssembly.promising).
//   - Firefox / Gecko:   Implemented behind `javascript.options.wasm_js_promise_integration` (Nightly / rollout).
//   - Safari / WebKit:   Not shipped in stable Safari (tracked in WebKit / JSC).
//
// Integration decision (T701 / T3140.2.3):
//   Keep JSPI as an optional progressive-enhancement bridge, never a hard runtime requirement:
//   1. Prefer `atomics` (SharedArrayBuffer + Atomics.wait) whenever the page is cross-origin isolated
//      (COOP/COEP), since it works uniformly across Chrome, Firefox, and Safari with zero stack-switching cost.
//   2. Use `jspi` on non-isolated pages when both `WebAssembly.Suspending` and `WebAssembly.promising`
//      are present, allowing synchronous WASM/Pyodide call stacks to suspend on async WebGPU `mapAsync` / `fetch`.
//   3. Fall back cleanly to `none` (async JS orchestration without synchronous WASM suspension) on
//      non-isolated browsers lacking JSPI (e.g. non-isolated Safari or Firefox without the flag).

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

export type JspiBrowserStatus = "shipped" | "behind-flag" | "unsupported";

export type JspiBrowserEntry = {
  readonly status: JspiBrowserStatus;
  readonly notes: string;
};

export type JspiIntegrationDecision = {
  readonly mode: SyncBridgeMode;
  readonly jspiAvailable: boolean;
  readonly isolated: boolean;
  readonly reason: string;
};

export type PromisingBridgeResult<Args extends unknown[], Result> = {
  readonly usedJspi: boolean;
  readonly call: (...args: Args) => Promise<Result>;
};

/** Current browser support snapshot used to guide progressive-enhancement fallbacks (T3140.2.3). */
export const JSPI_BROWSER_SUPPORT: Readonly<Record<"chrome" | "firefox" | "safari", JspiBrowserEntry>> = {
  chrome: {
    status: "shipped",
    notes: "Enabled by default since Chrome 137 (WebAssembly.Suspending and WebAssembly.promising).",
  },
  firefox: {
    status: "behind-flag",
    notes: "Available behind javascript.options.wasm_js_promise_integration; progressive rollout in Gecko.",
  },
  safari: {
    status: "unsupported",
    notes: "Not yet shipped in stable Safari/WebKit; relies on COOP/COEP atomics or async JS fallback.",
  },
};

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

/**
 * Wrap a WASM/sync export with WebAssembly.promising when JSPI is available,
 * otherwise return an async JS fallback wrapper so callers always receive a Promise.
 */
export function wrapPromisingWithFallback<Args extends unknown[], Result>(
  fn: (...args: Args) => Result,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): PromisingBridgeResult<Args, Result> {
  if (typeof fn !== "function") {
    throw new Error("wrapPromisingWithFallback: expected a function.");
  }
  if (hasJspi(wasm)) {
    return {
      usedJspi: true,
      call: wrapPromising(fn, wasm),
    };
  }
  return {
    usedJspi: false,
    call: async (...args: Args): Promise<Result> => fn(...args),
  };
}

/** Choose synchronization mode for async GPU/IO waits: Atomics.wait when isolated, else JSPI when available. */
export function syncBridgeMode(
  isolated: boolean,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): SyncBridgeMode {
  if (isolated) return "atomics";
  return hasJspi(wasm) ? "jspi" : "none";
}

/** Inspect browser JSPI capability and return the explicit runtime integration decision. */
export function inspectJspiCapability(
  isolated: boolean,
  wasm: WasmWithJspi | null | undefined = defaultWasm(),
): JspiIntegrationDecision {
  const jspiAvailable = hasJspi(wasm);
  const mode = syncBridgeMode(isolated, wasm);
  if (mode === "atomics") {
    return {
      mode,
      jspiAvailable,
      isolated,
      reason: "Cross-origin isolated page: using SharedArrayBuffer + Atomics.wait across all browsers.",
    };
  }
  if (mode === "jspi") {
    return {
      mode,
      jspiAvailable,
      isolated,
      reason: "Non-isolated page with JSPI available: using WebAssembly.Suspending/promising bridge.",
    };
  }
  return {
    mode,
    jspiAvailable,
    isolated,
    reason: "Non-isolated page without JSPI: falling back to pure async JS orchestration.",
  };
}
