// tests/gpu/gated-residual-shader-check.ts (T838.2.2):
// Validates Gated Residuals WGSL shader and uniform parameter layout.
import assert from "node:assert/strict";
import { GATED_RESIDUAL_MIX, gatedResidualParams } from "../../src/runtime/shaders/gated-residual.ts";

assert.ok(GATED_RESIDUAL_MIX.includes("@compute"), "GATED_RESIDUAL_MIX must define @compute");
assert.ok(GATED_RESIDUAL_MIX.includes("gr_streams_out"), "GATED_RESIDUAL_MIX must write gr_streams_out");
assert.deepEqual([...gatedResidualParams(2048, 4)], [2048, 4, 0, 0]);
console.log("gated-residual-shader-check: ok");
