// tests/contracts/wgsl-vulkan-subgroup-audit-check.ts (T1882):
// Audits Linux Vulkan (Mesa RADV Wave64/Wave32, Mesa ANV variable 8..32, NVIDIA Warp32)
// resilience across variable subgroup sizes (8/16/32/64) and optional timestamp-query handling.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { type ShaderItem, validateStaticBatch } from "./wgsl-validator-bridge.ts";
import { devicePromptForms, type Made } from "../../src/runtime/shaders/key.ts";
import { flashShape, flashTile } from "../../src/runtime/shaders/attention.ts";
import {
  flashVec,
  flashVecReduce,
  flashVecShape,
  flashVecSplits,
} from "../../src/runtime/shaders/attentionvec.ts";
import { fusedMatVec, FUSED_INPUTS, FUSED_OUTPUTS } from "../../src/runtime/shaders/fused.ts";
import { mulMatVec } from "../../src/runtime/shaders/matvec.ts";

type VulkanProfile = {
  name: string;
  limits: Made["limits"];
  subgroupMin: number;
  subgroupMax: number;
};

const VULKAN_PROFILES: VulkanProfile[] = [
  {
    name: "Mesa RADV (AMD Wave64 fixed)",
    limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 },
    subgroupMin: 64,
    subgroupMax: 64,
  },
  {
    name: "Mesa RADV (AMD Wave32/64 variable)",
    limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 1024, maxComputeWorkgroupSizeX: 1024 },
    subgroupMin: 32,
    subgroupMax: 64,
  },
  {
    name: "Mesa ANV (Intel variable 8..32)",
    limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 },
    subgroupMin: 8,
    subgroupMax: 32,
  },
  {
    name: "NVIDIA Vulkan (Warp32)",
    limits: { maxComputeWorkgroupStorageSize: 49152, maxComputeInvocationsPerWorkgroup: 1024, maxComputeWorkgroupSizeX: 1024 },
    subgroupMin: 32,
    subgroupMax: 32,
  },
];

const pendingVulkanWgsl: Array<{ item: ShaderItem; maxInvocations: number }> = [];
let validated = 0;
function assertValidWgsl(name: string, code: string, maxInvocations = 256) {
  pendingVulkanWgsl.push({ item: { name, kind: "shader", code }, maxInvocations });
  validated++;
}

// 1. Variable subgroup sizes across RADV / ANV / NVIDIA profiles
for (const profile of VULKAN_PROFILES) {
  const threads = Math.min(profile.limits.maxComputeInvocationsPerWorkgroup, profile.limits.maxComputeWorkgroupSizeX);

  // Prompt forms (including DP4A subgroups path which must dynamically guard sg_size == 16u)
  const forms = devicePromptForms({ half: true, shuffles: true, subgroups: true, packed: true }, profile.limits, null);
  const runnable = forms.filter((f) => !f.none);
  assert.ok(runnable.length >= 2, `${profile.name}: expected >= 2 runnable prompt forms`);
  const dp4aSg = runnable.find((f) => f.name.includes("DP4A") && f.name.includes("subgroups"));
  assert.ok(dp4aSg, `${profile.name}: expected DP4A subgroups form`);
  assert.ok(
    dp4aSg.code.includes("if (sg_size == 16u)") && dp4aSg.code.includes("} else {"),
    `${profile.name}: DP4A subgroups shader must guard sg_size == 16u with fallback else branch for Wave32/64`,
  );
  assertValidWgsl(`${profile.name} ${dp4aSg.name}`, dp4aSg.code);

  // Flash attention (prompt flashTile & decode flashVec/flashVecReduce)
  for (const headSize of [64, 96, 128, 256]) {
    for (const half of [false, true]) {
      const shape = flashShape({
        headSize,
        half,
        subgroups: true,
        memory: profile.limits.maxComputeWorkgroupStorageSize,
        threads,
        subgroupMin: profile.subgroupMin,
        subgroupMax: profile.subgroupMax,
      });
      assert.equal(shape.none, undefined, `${profile.name} flashShape(d=${headSize}, f16=${half}) unexpected none: ${shape.none}`);
      assert.ok(shape.wgSize >= 4 * profile.subgroupMax, `${profile.name} flashShape wgSize ${shape.wgSize} < 4*${profile.subgroupMax}`);
      const tileCode = flashTile(shape);
      assert.ok(tileCode.includes("@builtin(subgroup_size)"), `${profile.name} flashTile must use @builtin(subgroup_size)`);
      assert.ok(tileCode.includes("subgroup_size == 0u || num_subgroups < Q_TILE"), `${profile.name} flashTile must guard dynamic subgroup count`);
      assertValidWgsl(`${profile.name} flashTile(d=${headSize},f16=${+half})`, tileCode);
    }

    const vec = flashVecShape({
      headSize,
      subgroups: true,
      threads,
      subgroupMin: profile.subgroupMin,
      subgroupMax: profile.subgroupMax,
    });
    assert.equal(vec.none, undefined, `${profile.name} flashVecShape(d=${headSize}) unexpected none: ${vec.none}`);
    assert.equal(vec.wgSize, profile.subgroupMax, `${profile.name} flashVec wgSize must match subgroupMax`);
    assert.equal(vec.splits, profile.subgroupMin, `${profile.name} flashVec splits must match subgroupMin`);
    assert.equal((headSize / 4) % vec.dSplit, 0, `${profile.name} dSplit ${vec.dSplit} must divide headSize/4`);
    assert.ok(vec.reduceSize <= threads, `${profile.name} reduceSize ${vec.reduceSize} > threads ${threads}`);
    for (const positions of [1, 31, 64, 129, 1024, 4096]) {
      const nwg = flashVecSplits(vec, positions);
      assert.ok(nwg >= 1 && nwg <= vec.splits, `${profile.name} invalid nwg=${nwg} for positions=${positions}`);
    }
    const vecCode = flashVec(vec);
    const redCode = flashVecReduce(vec);
    assert.ok(vecCode.includes("@builtin(subgroup_size)"), `${profile.name} flashVec must read @builtin(subgroup_size)`);
    assert.ok(redCode.includes("if (params.nwg > subgroup_size)"), `${profile.name} flashVecReduce must guard nwg > subgroup_size`);
    assertValidWgsl(`${profile.name} flashVec(d=${headSize})`, vecCode);
    assertValidWgsl(`${profile.name} flashVecReduce(d=${headSize})`, redCode, threads);
  }
}

// 2. Wave64 with constrained threads=128 must fail closed via shape.none
const tightWave64 = flashShape({
  headSize: 64,
  half: false,
  subgroups: true,
  memory: 32768,
  threads: 128,
  subgroupMin: 64,
  subgroupMax: 64,
});
assert.ok(
  tightWave64.none && tightWave64.none.includes("subgroups of 64"),
  `Wave64 with threads=128 must return none, got ${tightWave64.none}`,
);

// 3. Fused matvec & matvec subgroup paths must use dynamic subgroup_size (never hardcoded 32)
const mvSg = mulMatVec({ subgroups: true });
assert.ok(mvSg.includes("k += subgroup_size"), "mulMatVec({ subgroups: true }) must stride by dynamic subgroup_size");
assertValidWgsl("mulMatVec(subgroups=true)", mvSg);
for (const input of FUSED_INPUTS) {
  for (const output of FUSED_OUTPUTS) {
    const code = fusedMatVec({ input, output, subgroups: true });
    assert.ok(code.includes("@builtin(subgroup_size)"), `fusedMatVec(${input},${output}) must use @builtin(subgroup_size)`);
    assert.ok(code.includes("k += subgroup_size"), `fusedMatVec(${input},${output}) must stride by dynamic subgroup_size`);
    assertValidWgsl(`fusedMatVec(${input},${output},sg=1)`, code);
  }
}

// 4. timestamp-query optionality & resource cleanup contract audit
const benchDevice = readFileSync("src/runtime/benchmark/gpu/device.ts", "utf8");
assert.ok(
  benchDevice.includes('"timestamp-query"') && benchDevice.includes(".filter((name) => shared.adapter.features.has(name))"),
  "timestamp-query must be requested optionally based on adapter feature support",
);
const benchLayer = readFileSync("src/runtime/benchmark/gpu/layer.ts", "utf8");
assert.ok(
  benchLayer.includes('!shared.device.features.has("timestamp-query")'),
  "timestamps() must gracefully return { none } when timestamp-query is absent",
);
assert.ok(
  benchLayer.includes("set.destroy()") && benchLayer.includes("scoped(async (owned)"),
  "timestamps() must clean up GPUQuerySet and resolved buffer via scoped()",
);

const maxInvByName = new Map(pendingVulkanWgsl.map((entry) => [entry.item.name, entry.maxInvocations]));
const vulkanErrors = validateStaticBatch(pendingVulkanWgsl.map((entry) => entry.item)).filter((e) => {
  const maxInv = maxInvByName.get(e.name) ?? 256;
  return maxInv > 256 ? !e.message.includes("exceeds Metal/WebGPU baseline") && !e.message.includes("exceeds 256") : true;
});
assert.deepEqual(vulkanErrors, [], `Vulkan subgroup WGSL validation failed: ${JSON.stringify(vulkanErrors.slice(0, 5))}`);

console.log(`wgsl-vulkan-subgroup-audit-check: ok (${VULKAN_PROFILES.length} Vulkan profiles [Wave64/32/ANV/NVIDIA], ${validated} WGSL validations, timestamp-query safety verified)`);
