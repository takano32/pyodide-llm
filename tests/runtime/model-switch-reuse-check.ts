// tests/runtime/model-switch-reuse-check.ts (T1341): Verify Pyodide/WASM kernel
// re-initialization skipping and tokenizer reuse when switching between compatible models.
import assert from "node:assert/strict";
import { TokenizerBytesCache, planModelSwitchReuse } from "../../src/runtime/worker/reuse.ts";

// 1. Cold start initializes everything
const cold = planModelSwitchReuse(null, {
  pyodideLoaded: false,
  kernelsCompiled: false,
  backend: "cpu",
  shared: true,
  wide: false,
  memoryMaxBytes: 1_500_000_000,
  requiredBytes: 400_000_000,
  tokenizerKey: "Qwen/Qwen2.5-0.5B@main",
});
assert.equal(cold.skipPyodideInit, false);
assert.equal(cold.skipWasmKernelCompile, false);
assert.equal(cold.skipWasmMemoryAlloc, false);
assert.equal(cold.skipTokenizerReload, false);

// 2. Switching to same-family quantization (same tokenizer, same backend, fits in pooled memory)
const warmSame = planModelSwitchReuse(
  {
    pyodideLoaded: true,
    kernelsCompiled: true,
    backend: "webgpu",
    shared: true,
    wide: false,
    memoryMaxBytes: 2_000_000_000,
    requiredBytes: 600_000_000,
    tokenizerKey: "Qwen/Qwen2.5-0.5B@main",
  },
  {
    pyodideLoaded: true,
    kernelsCompiled: true,
    backend: "webgpu",
    shared: true,
    wide: false,
    memoryMaxBytes: 2_000_000_000,
    requiredBytes: 900_000_000,
    tokenizerKey: "Qwen/Qwen2.5-0.5B@main",
  },
);
assert.equal(warmSame.skipPyodideInit, true);
assert.equal(warmSame.skipWasmKernelCompile, true);
assert.equal(warmSame.skipWasmMemoryAlloc, true);
assert.equal(warmSame.skipTokenizerReload, true);

// 3. Switching to a larger model (> memoryMaxBytes) with a different tokenizer
// still skips Pyodide and WASM kernel compilation, but reallocates WASM memory and reloads tokenizer
const warmLarger = planModelSwitchReuse(
  {
    pyodideLoaded: true,
    kernelsCompiled: true,
    backend: "cpu",
    shared: true,
    wide: false,
    memoryMaxBytes: 1_000_000_000,
    requiredBytes: 500_000_000,
    tokenizerKey: "Qwen/Qwen2.5-0.5B@main",
  },
  {
    pyodideLoaded: true,
    kernelsCompiled: true,
    backend: "cpu",
    shared: true,
    wide: true,
    memoryMaxBytes: 1_000_000_000,
    requiredBytes: 2_500_000_000,
    tokenizerKey: "meta-llama/Llama-3.2-3B@main",
  },
);
assert.equal(warmLarger.skipPyodideInit, true);
assert.equal(warmLarger.skipWasmKernelCompile, true);
assert.equal(warmLarger.skipWasmMemoryAlloc, false);
assert.equal(warmLarger.skipTokenizerReload, false);

// 4. TokenizerBytesCache hit + LRU eviction
const cache = new TokenizerBytesCache(2, 4096);
const tokA = new Uint8Array(1024).fill(1);
const tokB = new Uint8Array(1024).fill(2);
const tokC = new Uint8Array(1024).fill(3);
assert.equal(cache.set("tok-a", tokA), true);
assert.equal(cache.set("tok-b", tokB), true);
assert.strictEqual(cache.get("tok-a"), tokA, "touching tok-a promotes it to MRU");
assert.equal(cache.set("tok-c", tokC), true);
assert.equal(cache.get("tok-b"), undefined, "LRU tok-b evicted");
assert.strictEqual(cache.get("tok-a"), tokA);
assert.strictEqual(cache.get("tok-c"), tokC);
assert.equal(cache.bytes(), 2048);

console.log("model-switch-reuse-check: ok");
