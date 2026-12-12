// tests/unit/browser-compat-wasm64.test.ts (T2778):
// Cross-browser compatibility tests for WASM64 (memory64) binary loading & 4 GiB boundary checks.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  checkWasm32HeapFit,
  checkWasm64MemoryPressure,
  memory64,
  needsWide,
  pastWide,
  WASM32_HEAP_LIMIT_4G,
} from "../../src/runtime/forward/memory.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser WASM64 (memory64) load & 4 GiB boundary (T2778)", () => {
  it("memory64() succeeds on Node 26 V8 and built 64-bit kernel binaries validate cleanly", () => {
    expect(memory64()).toBe(true);
    for (const wasmName of [
      "simdkernel_plain64.wasm",
      "simdkernel_shared64.wasm",
      "blockkernel_plain64.wasm",
      "blockkernel_shared64.wasm",
    ]) {
      const bytes = fs.readFileSync(path.join(ROOT, "src/runtime/built", wasmName));
      expect(WebAssembly.validate(bytes), `${wasmName} failed WebAssembly.validate`).toBe(true);
    }
  });

  it("enforces exact 4 GiB 32-bit boundary and 16 GiB 64-bit ceiling", () => {
    expect(needsWide(WASM32_HEAP_LIMIT_4G - 1024 * 1024, 0)).toBe(false);
    expect(needsWide(WASM32_HEAP_LIMIT_4G, 1)).toBe(true);
    expect(pastWide(WASM32_HEAP_LIMIT_4G * 2, 0)).toBe(false);
    expect(pastWide(WASM32_HEAP_LIMIT_4G * 5, 0)).toBe(true);

    const fit = checkWasm32HeapFit(WASM32_HEAP_LIMIT_4G, 1024, { hasMemory64: false });
    expect(fit.status).toBe("exceeds_limit");
    expect(fit.fits).toBe(false);

    // 4 GiB+ on 8 GiB RAM (50% < 65% warn) is safe; 6 GiB on 8 GiB RAM (75%) warns;
    // unreported deviceMemory (Firefox/WebKit) > 4 GiB warns; >16 GiB exceeds_limit.
    expect(checkWasm64MemoryPressure(WASM32_HEAP_LIMIT_4G + 1024 * 1024, 0, { deviceMemoryGiB: 8 }).level).toBe("safe");
    expect(checkWasm64MemoryPressure(WASM32_HEAP_LIMIT_4G * 1.5, 0, { deviceMemoryGiB: 8 }).level).toBe("warn");
    expect(checkWasm64MemoryPressure(WASM32_HEAP_LIMIT_4G + 1024 * 1024, 0, { deviceMemoryGiB: null }).level).toBe(
      "warn",
    );
    expect(checkWasm64MemoryPressure(WASM32_HEAP_LIMIT_4G * 5, 0, { deviceMemoryGiB: 32 }).level).toBe(
      "exceeds_limit",
    );
  });
});
