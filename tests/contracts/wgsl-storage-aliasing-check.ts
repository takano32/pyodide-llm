// tests/contracts/wgsl-storage-aliasing-check.ts (T1877):
// Verifies automatic storage buffer read/write aliasing detection across all generated WGSL
// shaders and .wgsl modules, plus bind-group aliasing detection and negative regression cases.
import assert from "node:assert/strict";
import {
  collectAllShaders,
  stripComments,
  checkStorageAliasing,
  detectBindGroupStorageAliasing,
} from "../../scripts/validate_wgsl.ts";
import { RMSNORM } from "../../src/runtime/shaders/steps.ts";

// 1. All repository shaders and .wgsl modules must pass with 0 storage aliasing errors
const all = collectAllShaders();
assert.ok(all.length >= 370, `expected >= 370 WGSL items, got ${all.length}`);
for (const item of all) {
  const errs = checkStorageAliasing(stripComments(item.code));
  assert.deepEqual(errs, [], `${item.name} failed storage aliasing check: ${errs.join("; ")}`);
}

// 2. Static WGSL negative cases
const badWriteMode = checkStorageAliasing(`
  @group(0) @binding(0) var<storage, write> dst: array<f32>;
`);
assert.ok(badWriteMode.some((e) => e.includes("invalid access mode 'write'")), `expected invalid access mode, got ${badWriteMode}`);

const badReadWrite = checkStorageAliasing(`
  @group(0) @binding(0) var<storage, read> src: array<f32>;
  @compute @workgroup_size(64) fn main() { src[0] = 1.0; }
`);
assert.ok(badReadWrite.some((e) => e.includes("read-only storage buffer 'src' is written to")), `expected read-only write error, got ${badReadWrite}`);

const badReadAtomic = checkStorageAliasing(`
  @group(0) @binding(0) var<storage, read> counter: array<atomic<u32>>;
  @compute @workgroup_size(64) fn main() { atomicAdd(&counter[0], 1u); }
`);
assert.ok(badReadAtomic.some((e) => e.includes("mutated via atomic operation")), `expected atomic write error, got ${badReadAtomic}`);

const badSlotAlias = checkStorageAliasing(`
  @group(0) @binding(0) var<storage, read> a: array<f32>;
  @group(0) @binding(0) var<storage, read_write> b: array<f32>;
`);
assert.ok(badSlotAlias.some((e) => e.includes("aliases read and read_write")), `expected slot alias error, got ${badSlotAlias}`);

// 3. Bind-group runtime aliasing detector on real RMSNORM shader:
// binding 0: read (x), binding 1: read (weight), binding 2: read_write (out)
const bufA = { id: "A" };
const bufB = { id: "B" };
const bufC = { id: "C" };

// Legal: distinct buffers
assert.deepEqual(detectBindGroupStorageAliasing(RMSNORM, [bufA, bufB, bufC]), []);
// Legal: same buffer bound to two read-only bindings (0 and 1)
assert.deepEqual(detectBindGroupStorageAliasing(RMSNORM, [bufA, bufA, bufC]), []);
// Illegal: same buffer bound to read (0) and read_write (2)
const aliasDirect = detectBindGroupStorageAliasing(RMSNORM, [bufA, bufB, bufA]);
assert.ok(aliasDirect.some((e) => e.includes("aliased between read bindings [0] and read_write bindings [2]")));
// Illegal: subrange { buffer } aliasing same underlying GPUBuffer
const aliasSubrange = detectBindGroupStorageAliasing(RMSNORM, [{ buffer: bufA, offset: 0, size: 64 }, bufB, { buffer: bufA, offset: 256, size: 64 }]);
assert.ok(aliasSubrange.some((e) => e.includes("aliased between read bindings [0] and read_write bindings [2]")));

// Illegal: same buffer bound to two read_write bindings
const dualRwShader = `
  @group(0) @binding(0) var<storage, read_write> out0: array<f32>;
  @group(0) @binding(1) var<storage, read_write> out1: array<f32>;
`;
const aliasDualRw = detectBindGroupStorageAliasing(dualRwShader, [bufA, bufA]);
assert.ok(aliasDualRw.some((e) => e.includes("multiple read_write storage bindings")));

console.log(`wgsl-storage-aliasing-check: ok (${all.length} WGSL items + 4 static negative cases + 5 bind-group aliasing checks)`);
