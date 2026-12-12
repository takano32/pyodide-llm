// tests/contracts/wgsl-apple-metal-audit-check.ts (T1878):
// Audits Apple GPU (Metal / Safari) compatibility across all generated WGSL shaders:
// workgroup_size bounds (<= 256 invocations, per-axis 256/256/64), 32-bit integer shift bounds (<32),
// no 64-bit scalar types, Apple Safari promptForms fallback availability, and negative cases.
import assert from "node:assert/strict";
import {
  collectAllShaders,
  stripComments,
  checkAppleMetalLimits,
} from "../../scripts/validate_wgsl.ts";
import { promptForms } from "../../src/runtime/shaders/prompt.ts";

// 1. All generated shaders must satisfy Apple Metal / Safari 256-invocation baseline
const all = collectAllShaders();
const shaders = all.filter((item) => item.kind === "shader");
assert.ok(shaders.length >= 350, `expected >= 350 shaders, got ${shaders.length}`);

for (const item of shaders) {
  const errs = checkAppleMetalLimits(stripComments(item.code), 256);
  assert.deepEqual(errs, [], `${item.name} failed Apple Metal audit: ${errs.join("; ")}`);
}

// 2. Apple Safari / Metal baseline device profile (16KiB shared mem, 256 invocations, f16=true, subgroups=false, dp4a=false)
const safariForms = promptForms({
  half: true,
  subgroups: false,
  dp4a: false,
  maxWorkgroupStorage: 16384,
  maxInvocations: 256,
  maxWorkgroupX: 256,
});
assert.ok(safariForms.length > 0, "Safari/Metal profile must yield promptForms");
const runnableSafari = safariForms.filter((f) => !f.none);
assert.ok(runnableSafari.length >= 1, "Safari/Metal profile must have at least 1 runnable prompt form");
for (const f of runnableSafari) {
  if (f.constants) {
    const inv = f.constants.WORKGROUP_SIZE_M * f.constants.WORKGROUP_SIZE_N;
    assert.ok(inv <= 256, `Safari form '${f.name}' workgroup invocations ${inv} > 256`);
  }
}

// 3. Negative cases
assert.ok(
  checkAppleMetalLimits("@compute @workgroup_size(512) fn main() {}").some((e) => e.includes("exceeds")),
  "must reject @workgroup_size(512)",
);
assert.ok(
  checkAppleMetalLimits("@compute @workgroup_size(16, 16, 2) fn main() {}").some((e) => e.includes("exceeds 256")),
  "must reject 16*16*2=512 > 256",
);
assert.ok(
  checkAppleMetalLimits("@compute @workgroup_size(1, 1, 128) fn main() {}").some((e) => e.includes("per-axis limits")),
  "must reject z=128 > 64",
);
assert.ok(
  checkAppleMetalLimits("@compute @workgroup_size(64) fn main() { let x = 1u << 32u; }").some((e) => e.includes("shift amount 32")),
  "must reject 32-bit shift >= 32",
);
assert.ok(
  checkAppleMetalLimits("@compute @workgroup_size(64) fn main() { var x: u64 = 0u; }").some((e) => e.includes("64-bit")),
  "must reject u64",
);

console.log(`wgsl-apple-metal-audit-check: ok (${shaders.length} shaders <= 256 invocations, ${runnableSafari.length} runnable Safari/Metal forms, 5 negative cases)`);
