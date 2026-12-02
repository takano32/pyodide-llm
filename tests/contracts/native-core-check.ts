// tests/contracts/native-core-check.ts (T794.2): verifies fflate ZIP round-trip, deterministic sampler,
// and pure-TS generation loop control.
import assert from "node:assert/strict";
import { createZipArchive, extractZipArchive, runGenerationLoop, sampleNextToken } from "../../src/runtime/native-core.ts";
import { extractArchiveFiles, generateTokensNative, inspectZipArchive, normalizeNativeSampleParams, sampleTokenNative } from "../../src/runtime/worker/native.ts";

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

// 4. T806.2: verify worker/native.ts bridge (ZIP inspection, sampling normalization, native generation loop)
const inspected = await inspectZipArchive(zipped);
assert.deepEqual(inspected, ["model/config.json"]);
assert.equal(await inspectZipArchive(new Uint8Array([1, 2])), undefined);
const extracted = await extractArchiveFiles(zipped);
assert.equal(new TextDecoder().decode(extracted["model/config.json"]), "hello pyodide-zero");
const normParams = normalizeNativeSampleParams({ temperature: 0, topp: 0.9, top_k: 40, repetition_penalty: 1.1, seed: 42 });
assert.deepEqual(normParams, { temperature: 0, topP: 0.9, topK: 40, repetitionPenalty: 1.1, seed: 42 });
assert.equal(await sampleTokenNative(logits, [], { temperature: 0, topP: 1, topK: 0, repetitionPenalty: 1 }), 1);
const nativeSteps = await generateTokensNative(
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
assert.deepEqual(nativeSteps.map((s) => s.token), [2, 3, 4]);

console.log("native-core-check: ok (fflate ZIP + deterministic sampler + generation loop + worker bridge verified)");
