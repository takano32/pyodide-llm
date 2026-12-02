// tests/contracts/native-core-check.ts (T794.2): verifies fflate ZIP round-trip, deterministic sampler,
// and pure-TS generation loop control.
import assert from "node:assert/strict";
import { createZipArchive, extractZipArchive, runGenerationLoop, sampleNextToken } from "../../src/runtime/native-core.ts";

// 1. fflate ZIP round-trip
const payload = new TextEncoder().encode("hello pyodide-zero");
const zipped = createZipArchive({ "model/config.json": payload });
const unzipped = extractZipArchive(zipped);
assert.equal(new TextDecoder().decode(unzipped["model/config.json"]), "hello pyodide-zero");

// 2. Greedy sampler & repetition penalty
const logits = new Float32Array([0.1, 2.5, 1.9, -0.5]);
assert.equal(sampleNextToken(logits, [], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1 }), 1);
assert.equal(sampleNextToken(logits, [1], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 2.0 }), 2);

// 3. Deterministic seeded generation loop with stop token
const steps = runGenerationLoop(
  [1, 2],
  10,
  new Set([4]),
  (_tok, pos) => {
    const out = new Float32Array(6);
    out[Math.min(pos + 1, 4)] = 5.0;
    return out;
  },
  { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1, seed: 42 },
);
assert.deepEqual(steps.map((s) => s.token), [2, 3, 4]);
assert.equal(steps[steps.length - 1].done, true);

console.log("native-core-check: ok (fflate ZIP + deterministic sampler + generation loop verified)");
