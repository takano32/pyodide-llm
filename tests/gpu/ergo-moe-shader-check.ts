// tests/gpu/ergo-moe-shader-check.ts (T845.1.4):
// Validates Ergo Sigmoid MoE WGSL shader and uniform parameter layout.
import assert from "node:assert/strict";
import { ERGO_MOE_ROUTER_TOPK, ergoMoeRouterParams } from "../../src/runtime/shaders/moe.ts";

assert.ok(ERGO_MOE_ROUTER_TOPK.includes("@compute"), "ERGO_MOE_ROUTER_TOPK must define @compute");
assert.ok(ERGO_MOE_ROUTER_TOPK.includes("em_bias"), "ERGO_MOE_ROUTER_TOPK must bind em_bias");
assert.ok(ERGO_MOE_ROUTER_TOPK.includes("scaling_factor"), "ERGO_MOE_ROUTER_TOPK must apply scaling_factor");

const buf = ergoMoeRouterParams(1024, 256, 8, true, 0, 1024, 1, true, 2.5);
assert.equal(buf.byteLength, 48);
const u32 = new Uint32Array(buf.buffer, buf.byteOffset, 12);
const f32 = new Float32Array(buf.buffer, buf.byteOffset, 12);
assert.equal(u32[0], 1024);
assert.equal(u32[1], 256);
assert.equal(u32[2], 8);
assert.equal(u32[3], 1);
assert.equal(u32[7], 1);
assert.equal(f32[8], 2.5);
console.log("ergo-moe-shader-check: ok");
