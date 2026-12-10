// Contract check for T921: ?run=quick E2E harness, GPU quick plan exclusion, and CI bench-quick job.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gpuPlan } from "../../src/benchmark/tables/gpusection.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

// 1. gpuPlan("quick") runs only lightweight steps and excludes heavy full-only steps
const quickSteps = gpuPlan(
  { packed: true, fallback: false, maxBufferSize: 1024 * 1024 * 1024 },
  [{ name: "Llama 3.2 1B", layers: 16, width: 2048, ffn: 8192, heads: 32, kvHeads: 8, vocab: 128256, bytes: 1_240_000_000 }],
  "quick",
);
const quickKeys = quickSteps.map((s) => s.message.step);
assert.deepEqual(quickKeys, ["check", "layer", "prompt"], "quick GPU plan must run check, layer, prompt only");
for (const heavy of ["bandwidth", "token", "generate", "overhead", "layerSteps", "ternary"]) {
  assert.ok(!quickKeys.includes(heavy as never), `quick GPU plan must exclude heavy step ${heavy}`);
}

// 2. bench-check.ts has --quick, --max-seconds, --artifact-dir, 4-section & JSON/Markdown checks
const benchCheck = fs.readFileSync(path.join(ROOT, "tests/bench/bench-check.ts"), "utf8");
for (const token of [
  "--quick",
  "--max-seconds",
  "--artifact-dir",
  '["device", "cpu", "gpu", "nextgen"]',
  "HEAVY_FULL_GPU_KEYS",
  "schemaVersion === 1",
  "-failure.png",
  "-console.log",
]) {
  assert.ok(benchCheck.includes(token), `bench-check.ts must include ${token}`);
}

// 3. .github/workflows/bench.yml has bench-quick job with timeout, duration threshold, and failure artifact upload
const benchYml = fs.readFileSync(path.join(ROOT, ".github/workflows/bench.yml"), "utf8");
for (const token of [
  "bench-quick:",
  "timeout-minutes: 30",
  "--quick --max-seconds 240",
  "--artifact-dir .tmp/bench-quick-artifacts",
  "actions/upload-artifact@v7",
  "bench-quick-failure",
]) {
  assert.ok(benchYml.includes(token), `bench.yml must include ${token}`);
}

// 4. Docs updated
const devSetup = fs.readFileSync(path.join(ROOT, "docs/notes/dev-setup.md"), "utf8");
assert.ok(devSetup.includes("--quick"), "dev-setup.md must document --quick E2E command");
const verification = fs.readFileSync(path.join(ROOT, "docs/agents/verification.md"), "utf8");
assert.ok(verification.includes("?run=quick"), "verification.md must document ?run=quick checklist");

console.log("bench-quick-check: ok");
