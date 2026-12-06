// tests/gpu/ergo-residual-shader-check.ts (T845.2.3):
// Validates Ergo per-dim residual gate WGSL shader and uniform parameter layout.
import assert from "node:assert/strict";
import { ERGO_PER_DIM_RESIDUAL, ergoResidualParams } from "../../src/runtime/shaders/gated-residual.ts";

assert.ok(ERGO_PER_DIM_RESIDUAL.includes("@compute"), "ERGO_PER_DIM_RESIDUAL must define @compute");
assert.ok(ERGO_PER_DIM_RESIDUAL.includes("er_gate"), "ERGO_PER_DIM_RESIDUAL must bind er_gate");
const buf = ergoResidualParams(2048, 1e-6, true);
assert.equal(buf.byteLength, 16);
const u32 = new Uint32Array(buf.buffer, buf.byteOffset, 4);
const f32 = new Float32Array(buf.buffer, buf.byteOffset, 4);
assert.equal(u32[0], 2048);
assert.equal(u32[1], 1);
assert.ok(Math.abs(f32[2] - 1e-6) < 1e-10);
console.log("ergo-residual-shader-check: ok");
