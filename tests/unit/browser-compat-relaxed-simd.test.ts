// tests/unit/browser-compat-relaxed-simd.test.ts (T2779):
// Cross-browser compatibility tests for WASM Relaxed SIMD detection & standard SIMD fallback.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { compileBlocks, compileKernels } from "../../src/runtime/forward.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const BUILT = path.join(ROOT, "src/runtime/built");

describe("Cross-browser WASM Relaxed SIMD detection & fallback (T2779)", () => {
  it("compiles both plain SIMD and relaxed SIMD kernels on V8/Chromium", () => {
    const plain = fs.readFileSync(path.join(BUILT, "simdkernel_plain.wasm"));
    const relaxed = fs.readFileSync(path.join(BUILT, "simdkernel_relaxed_plain.wasm"));
    const compiled = compileKernels(plain, relaxed, false);
    expect(compiled.plain).toBeInstanceOf(WebAssembly.Module);
    expect(compiled.relaxed).toBeInstanceOf(WebAssembly.Module);
    expect(compiled.wide).toBe(false);

    const bPlain = fs.readFileSync(path.join(BUILT, "blockkernel_plain.wasm"));
    const bRelaxed = fs.readFileSync(path.join(BUILT, "blockkernel_relaxed_plain.wasm"));
    const blocks = compileBlocks(bPlain, bRelaxed);
    expect(blocks.plain).toBeInstanceOf(WebAssembly.Module);
    expect(blocks.relaxed).toBeInstanceOf(WebAssembly.Module);
  });

  it("falls back cleanly to standard SIMD (relaxed: null) when relaxed module fails to compile (WebKit/Safari)", () => {
    const plain = fs.readFileSync(path.join(BUILT, "simdkernel_plain.wasm"));
    // Simulate a browser without Relaxed SIMD throwing WebAssembly.CompileError on relaxed bytes.
    const invalidRelaxed = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0xff]);
    const compiled = compileKernels(plain, invalidRelaxed, false);
    expect(compiled.plain).toBeInstanceOf(WebAssembly.Module);
    expect(compiled.relaxed).toBeNull();

    const omitted = compileKernels(plain, null, false);
    expect(omitted.plain).toBeInstanceOf(WebAssembly.Module);
    expect(omitted.relaxed).toBeNull();

    const bPlain = fs.readFileSync(path.join(BUILT, "blockkernel_plain.wasm"));
    const blocksFallback = compileBlocks(bPlain, invalidRelaxed);
    expect(blocksFallback.plain).toBeInstanceOf(WebAssembly.Module);
    expect(blocksFallback.relaxed).toBeNull();
  });
});
