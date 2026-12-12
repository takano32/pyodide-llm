// tests/contracts/wgsl-uniform-std140-check.ts (T1876):
// Verifies automatic std140 16-byte uniform struct alignment static check across all
// generated WGSL shaders and .wgsl modules, plus positive/negative regression cases.
import assert from "node:assert/strict";
import {
  collectAllShaders,
  stripComments,
  checkUniformStd140Alignment,
} from "../../scripts/validate_wgsl.ts";

// 1. All repository shaders and .wgsl modules must pass with 0 errors
const all = collectAllShaders();
assert.ok(all.length >= 370, `expected >= 370 WGSL items, got ${all.length}`);
let checkedModules = 0;
let checkedShaders = 0;
for (const item of all) {
  const errs = checkUniformStd140Alignment(stripComments(item.code), item.kind);
  assert.deepEqual(errs, [], `${item.name} failed std140 check: ${errs.join("; ")}`);
  if (item.kind === "module") checkedModules++;
  else checkedShaders++;
}
assert.ok(checkedModules >= 24, `expected >= 24 .wgsl modules, got ${checkedModules}`);
assert.ok(checkedShaders >= 350, `expected >= 350 generated shaders, got ${checkedShaders}`);

// 2. Positive cases
assert.deepEqual(
  checkUniformStd140Alignment(`
    struct Ok16 { a: u32, b: u32, c: f32, d: u32 }
    @group(0) @binding(0) var<uniform> u: Ok16;
  `),
  [],
);
assert.deepEqual(
  checkUniformStd140Alignment(`
    struct OkArr { a: u32, b: u32, c: u32, d: u32, arr: array<vec4<u32>, 2> }
    @group(0) @binding(0) var<uniform> u: OkArr;
  `),
  [],
);
assert.deepEqual(
  checkUniformStd140Alignment(`@group(0) @binding(0) var<uniform> u: vec4<u32>;`),
  [],
);

// 3. Negative cases
const neg12B = checkUniformStd140Alignment(`
  struct Bad12 { a: u32, b: u32, c: f32 }
  @group(0) @binding(0) var<uniform> u: Bad12;
`);
assert.ok(neg12B.some((e) => e.includes("not a multiple of 16 bytes")), `expected 12B error, got ${neg12B}`);

const negScalarArr = checkUniformStd140Alignment(`
  struct BadArr { a: u32, b: u32, c: u32, d: u32, arr: array<f32, 4> }
  @group(0) @binding(0) var<uniform> u: BadArr;
`);
assert.ok(negScalarArr.some((e) => e.includes("element stride")), `expected array stride error, got ${negScalarArr}`);

const negF16 = checkUniformStd140Alignment(`
  struct BadF16 { a: f16, b: f16, c: f16, d: f16, e: f16, f: f16, g: f16, h: f16 }
  @group(0) @binding(0) var<uniform> u: BadF16;
`);
assert.ok(negF16.some((e) => e.includes("f16")), `expected f16 error, got ${negF16}`);

const negRuntimeArr = checkUniformStd140Alignment(`
  struct BadDyn { arr: array<vec4<u32>> }
  @group(0) @binding(0) var<uniform> u: BadDyn;
`);
assert.ok(negRuntimeArr.some((e) => e.includes("runtime-sized")), `expected runtime-sized error, got ${negRuntimeArr}`);

const negBareVec3 = checkUniformStd140Alignment(`@group(0) @binding(0) var<uniform> u: vec3<f32>;`);
assert.ok(negBareVec3.some((e) => e.includes("not a multiple of 16 bytes")), `expected vec3 error, got ${negBareVec3}`);

const negModuleParams = checkUniformStd140Alignment(`struct FooParams { a: u32, b: u32 }`, "module");
assert.ok(negModuleParams.some((e) => e.includes("not a multiple of 16 bytes")), `expected module Params error, got ${negModuleParams}`);

console.log(`wgsl-uniform-std140-check: ok (${checkedShaders} shaders + ${checkedModules} .wgsl modules + 6 negative cases verified)`);
