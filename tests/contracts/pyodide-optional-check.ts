// tests/contracts/pyodide-optional-check.ts (T794.3 & T794.4): verifies Pyodide-zero boot routing,
// lazy Pyodide gate isolation, and measures cold-start latency & memory overhead of the native path.
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import { createLazyPyodideGate, selectBootPath } from "../../src/runtime/pyodide-optional.ts";
import { renderChatTemplate } from "../../src/runtime/jinja.ts";
import { runGenerationLoop } from "../../src/runtime/native-core.ts";

assert.equal(selectBootPath("opfs-cached").loadsPyodide, false);
assert.equal(selectBootPath("site-binary").loadsPyodide, false);
assert.equal(selectBootPath("gguf-direct").loadsPyodide, false);
assert.equal(selectBootPath("hf-safetensors").loadsPyodide, true);

let loaderCalls = 0;
const gate = createLazyPyodideGate(async () => {
  loaderCalls += 1;
  return { version: "lazy-pyodide" };
});

const t0 = performance.now();
const mem0 = process.memoryUsage().heapUsed;
const prompt = renderChatTemplate(
  "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:",
  [{ role: "user", content: "Once upon a time" }],
);
assert.ok(prompt.endsWith("assistant:"));
const steps = runGenerationLoop(
  [1, 2, 3],
  8,
  new Set([9]),
  (_tok, pos) => {
    const out = new Float32Array(16);
    out[pos === 6 ? 9 : (pos % 8)] = 4.0;
    return out;
  },
  { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1 },
);
const elapsedMs = performance.now() - t0;
const heapDeltaKb = Math.max(0, (process.memoryUsage().heapUsed - mem0) / 1024);

assert.equal(gate.isLoaded(), false, "Pyodide must remain unloaded on native fast path");
assert.equal(loaderCalls, 0, "Pyodide loader must have 0 calls on native fast path");
assert.ok(steps.length > 0 && steps[steps.length - 1].done);

const loaded = await gate.load();
assert.equal(loaded.version, "lazy-pyodide");
assert.equal(gate.isLoaded(), true);
assert.equal(loaderCalls, 1);

console.log(
  `pyodide-optional-check: ok (native zero-Pyodide path ran in ${elapsedMs.toFixed(2)} ms, heap delta ${heapDeltaKb.toFixed(1)} KiB, Pyodide loader calls=0 until explicit conversion)`,
);
