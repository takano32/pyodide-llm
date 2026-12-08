// tests/contracts/error-recovery-check.ts (T893.3.2):
// Unit tests for cause-specific error classification and one-click recovery buttons
// (network retry, OOM 6-bit reload, WebGPU fallback to CPU, OPFS cache cleanup).
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { classifyError, recoveryActionsFor } from "../../src/page/recovery.ts";

// 1. OOM classification -> 6-bit reload + retry
assert.equal(classifyError("failed to allocate memory", { memory: true }), "oom");
assert.equal(classifyError("Out of memory while allocating WASM heap"), "oom");
assert.deepEqual(
  recoveryActionsFor("Out of memory", { memory: true }).map((a) => a.kind),
  ["reload-6bit", "retry"],
);

// 2. WebGPU device lost -> CPU fallback + retry
assert.equal(classifyError("WebGPU device lost (destroyed)"), "webgpu-lost");
assert.equal(classifyError("the GPU refused a block (validation)"), "webgpu-lost");
assert.deepEqual(
  recoveryActionsFor("WebGPU device lost").map((a) => a.kind),
  ["fallback-cpu", "retry"],
);

// 3. Storage / OPFS quota -> clear cache + retry
assert.equal(classifyError("OPFS quota exceeded: insufficient free space"), "storage");
assert.deepEqual(
  recoveryActionsFor("OPFS quota exceeded").map((a) => a.kind),
  ["clear-cache", "retry"],
);

// 4. Network / timeout -> retry
assert.equal(classifyError("Failed to fetch part 003 (timed out)"), "network");
assert.deepEqual(
  recoveryActionsFor("Failed to fetch").map((a) => a.kind),
  ["retry"],
);

// 5. Fallback / other -> retry
assert.equal(classifyError("unexpected tokenizer header"), "other");
assert.deepEqual(
  recoveryActionsFor("unexpected tokenizer header").map((a) => a.kind),
  ["retry"],
);

// 6. Verify UI wiring in draw.ts and receiver.ts
const read = (rel: string) => fs.readFileSync(fileURLToPath(new URL(`../../${rel}`, import.meta.url)), "utf8");
const drawSrc = read("src/page/draw.ts");
const receiverSrc = read("src/page/receiver.ts");
assert.ok(drawSrc.includes("messageWithActions") && drawSrc.includes("recovery-btn"), "draw.ts must render .recovery-btn action buttons");
assert.ok(receiverSrc.includes('"reload-6bit"') && receiverSrc.includes('"fallback-cpu"') && receiverSrc.includes('"clear-cache"'),
  "receiver.ts must handle reload-6bit, fallback-cpu, and clear-cache actions");

console.log("error-recovery-check: ok (OOM, WebGPU lost, OPFS storage, network, and UI recovery actions verified)");
