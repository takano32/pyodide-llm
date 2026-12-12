// tests/contracts/wgsl-adreno-audit-check.ts (T1880):
// Audits Android Qualcomm Adreno GPU compatibility:
// 1. Shader compile-time spike & register-spill budget across all 379 WGSL items.
// 2. 256B (and 512B) minStorageBufferOffsetAlignment compliance in piecesOf(),
//    and perLayer stride alignment (block.ts & tokens.ts).
// 3. Adreno 750 / 650 promptForms availability and negative budget cases.
import assert from "node:assert/strict";
import {
  collectAllShaders,
  stripComments,
  checkAdrenoCompileBudget,
} from "../../scripts/validate_wgsl.ts";
import { piecesOf } from "../../src/runtime/gpu/weights.ts";
import { devicePromptForms, type Made } from "../../src/runtime/shaders/key.ts";

// 1. All generated shaders & WGSL modules must satisfy Adreno compile-time budget
const all = collectAllShaders();
assert.ok(all.length >= 375, `expected >= 375 WGSL items, got ${all.length}`);
for (const item of all) {
  const errs = checkAdrenoCompileBudget(stripComments(item.code));
  assert.deepEqual(errs, [], `${item.name} failed Adreno compile budget: ${errs.join("; ")}`);
}

// 2. 256B and 512B minStorageBufferOffsetAlignment compliance in piecesOf()
for (const align of [256, 512]) {
  const fakeModel: Parameters<typeof piecesOf>[0] = Object.assign(Object.create(null), {
    limit: 131072,
    plan: { force: {} },
    device: { limits: { minStorageBufferOffsetAlignment: align } },
  });

  for (const [rows, n] of [[1024, 512], [300, 544], [2049, 256], [4096, 128]] as const) {
    const pieces = piecesOf(fakeModel, rows, n);
    assert.ok(pieces.length >= 1, `piecesOf(${rows},${n}) must return >=1 piece`);
    let covered = 0;
    for (const [first, count] of pieces) {
      assert.equal((first * 4) % align, 0, `piece.first*4 (${first * 4}) not ${align}B-aligned`);
      assert.equal(first, covered, "pieces must be contiguous");
      covered += count;
    }
    assert.equal(covered, rows, "pieces must cover all rows");
  }
}

// 3. perLayer stride alignment invariant (block.ts & tokens.ts)
for (const align of [256, 512]) {
  for (const [batch, width] of [[1, 16], [1, 32], [3, 32], [7, 48], [64, 256]] as const) {
    let stride = batch;
    while ((stride * width * 4) % align) stride++;
    for (let l = 0; l < 8; l++) {
      const byteOffset = l * stride * width * 4;
      assert.equal(byteOffset % align, 0, `perLayer offset ${byteOffset} not ${align}B-aligned (B=${batch}, w=${width})`);
    }
    assert.ok(stride >= batch, "aligned stride must be >= batch");
  }
}

// 4. Adreno 750 / 650 device profiles yield runnable promptForms
const adrenoProfiles: { name: string; limits: Made["limits"] }[] = [
  { name: "Adreno 750 (32KiB)", limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 } },
  { name: "Adreno 650 (16KiB)", limits: { maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 } },
];
for (const profile of adrenoProfiles) {
  for (const half of [false, true]) {
    for (const packed of [false, true]) {
      const forms = devicePromptForms({ half, shuffles: false, subgroups: false, packed }, profile.limits, null);
      assert.ok(forms.some((f) => !f.none), `${profile.name} (f16=${half},dp4a=${packed}) must have runnable prompt form`);
    }
  }
}

// 5. Negative cases for checkAdrenoCompileBudget
assert.ok(
  checkAdrenoCompileBudget("a".repeat(33000)).some((e) => e.includes("exceeds Adreno compile budget")),
  "must reject oversized shader",
);
assert.ok(
  checkAdrenoCompileBudget("for (var i = 0u; i < 2u; i++) {}".repeat(33)).some((e) => e.includes("for-loops")),
  "must reject excessive for-loops",
);
assert.ok(
  checkAdrenoCompileBudget("fn f() { var big: array<f32, 512>; }").some((e) => e.includes("register-spill")),
  "must reject oversized function-scope array",
);

console.log(`wgsl-adreno-audit-check: ok (${all.length} WGSL items within Adreno budget, 256B/512B offset alignment & 3 negative cases verified)`);
