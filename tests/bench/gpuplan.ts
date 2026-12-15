// tests/bench/bench.ts's part (T643.13): the GPU section's steps, asked and kept by their keys (src/benchmark/tables/gpusection.ts).
// tests/bench/bench.ts runs the parts in their order, and a part reads by name what an earlier part made.

import assert from "node:assert/strict";
import { gpuPlan, gpuKept, gpuMobileGuardReason, gpuSkippedSteps, MOBILE_GUARD_MAX_BUFFER_BYTES, quickThreadCounts } from "../../src/bench.ts";

// T643.12: the steps the page asks after the adapter's, counted before the first (T192: by hand, the last two read "N / N"):
// the check alone on a fallback adapter (T182; T263: and the NaN step, which says what a software adapter does), and otherwise every step, a token of each model twice where the packed
// int8 dot is; and each kept by its key, the bandwidths and the tokens in the order asked
const MODELS2: ("llm-jp-3 150M" | "Llama 3.2 1B")[] = ["llm-jp-3 150M", "Llama 3.2 1B"];
assert.deepEqual(gpuPlan({ packed: true, fallback: true }, MODELS2), [{ name: "the shaders against JavaScript", message: { step: "check" } },
  { name: "NaN and infinities", message: { step: "nan" } }]);
const quickModePlan = gpuPlan({ packed: true, fallback: false }, MODELS2, "quick");
assert.deepEqual(quickModePlan.map(({ message }) => message.step), ["check", "layer", "prompt"]);
assert.deepEqual(quickModePlan.at(-1)!.message, { step: "prompt", counts: [16] });
assert.deepEqual(quickThreadCounts(1), [1]);
assert.deepEqual(quickThreadCounts(6), [1, 6]);
assert.deepEqual(quickThreadCounts(8), [1, 8]);
const quick = gpuPlan({ packed: true, fallback: false }, MODELS2);
assert.deepEqual(quick.map(({ message }) => message.step), ["check", "nan", "layer", "ceilings", "prompt"]);
assert.deepEqual(quick.at(-1)!.message, { step: "prompt", counts: [16, 64] });
const planned = gpuPlan({ packed: true, fallback: false }, MODELS2, true);
assert.deepEqual(planned.map(({ name }) => name), ["the shaders against JavaScript", "NaN and infinities", "bandwidth: llm-jp-3 150M w1", "bandwidth: Llama 3.2 1B w1", "bandwidth: Llama 3.2 1B classifier",
  "a token of llm-jp-3 150M", "a token of llm-jp-3 150M, packed int8", "a token of Llama 3.2 1B", "a token of Llama 3.2 1B, packed int8", "a token of Llama 3.2 1B, chosen on the GPU",
  "a layer of a token", "the steps of a layer", "tokens generated on the GPU", "what a token costs besides the weights", "the device's ceilings", "a prompt all at once",
  "ternary weights"]);
assert.deepEqual(planned.map(({ message }) => message.step), ["check", "nan", "bandwidth", "bandwidth", "bandwidth", "token", "token", "token", "token", "token",
  "layer", "layer steps", "generate", "overhead", "ceilings", "prompt", "ternary"]);
assert.deepEqual(planned.filter((one): one is { name: string; message: Extract<typeof one.message, { step: "token" }> } => one.message.step === "token").map(({ message }) => [message.model, message.kind, message.sample]),
  [["llm-jp-3 150M", "widen", undefined], ["llm-jp-3 150M", "packed", undefined], ["Llama 3.2 1B", "widen", undefined], ["Llama 3.2 1B", "packed", undefined], ["Llama 3.2 1B", "widen", true]]);
assert.deepEqual(planned[2].message, { step: "bandwidth", shape: [2048, 512] });
// (T643.15: the shapes of gpu/models.ts's table, whose numbers are the models' own: Llama 3.2 1B's w1 [hidden, dim] and its classifier [vocab, dim])
assert.deepEqual(planned[3].message, { step: "bandwidth", shape: [8192, 2048] });
assert.deepEqual(planned[4].message, { step: "bandwidth", shape: [128256, 2048] });
assert.deepEqual(planned.at(-2)!.message, { step: "prompt", counts: [1, 16, 64] });
assert.deepEqual(planned.at(-1)!.message, { step: "ternary" });
assert.equal(gpuPlan({ packed: false, fallback: false }, [...MODELS2, "Llama 3.2 3B" as const], true).length, 17 - 2 + 1, "without the packed dot a token of each model once, and the 3B where it is asked for");
// a step kept by its key in its place is kept once: no other step of the plan has its key (gpuKept() would write over it)
const onceKeys = planned.map(({ message }) => message.step).filter((key) => key !== "bandwidth" && key !== "token");
assert.equal(new Set(onceKeys).size, onceKeys.length, `a step asked twice is kept once: ${onceKeys}`);
const keptFound: { bandwidth: any[]; token: any[]; [key: string]: any } = { bandwidth: [], token: [] };
for (const [i, { name, message }] of planned.entries()) gpuKept(keptFound, message.step, { name, result: i as never });
assert.deepEqual(keptFound.bandwidth.map(({ result }) => result), [2, 3, 4]);
assert.deepEqual(keptFound.token.map(({ name }) => name), planned.slice(5, 10).map(({ name }) => name));
assert.deepEqual(Object.keys(keptFound), ["bandwidth", "token", "check", "nan", "layer", "layer steps", "generate", "overhead", "ceilings", "prompt", "ternary"]);
assert.deepEqual([keptFound.check, keptFound.prompt], [{ name: "the shaders against JavaScript", result: 0 }, { name: "a prompt all at once", result: 15 }]);

// T907: mobile / low maxBufferSize guard excludes full-model (~1.24 GB+) allocations in full mode
const IPHONE_MAX_BUFFER = 683 * 2 ** 20;
assert.ok(IPHONE_MAX_BUFFER < MOBILE_GUARD_MAX_BUFFER_BYTES);
const iphoneGuard = gpuMobileGuardReason({ maxBufferSize: IPHONE_MAX_BUFFER }, { deviceMemory: null });
assert.ok(iphoneGuard && iphoneGuard.includes("683 MiB") && iphoneGuard.includes("device memory not disclosed"));
const iphoneFull = gpuPlan({ packed: true, fallback: false, maxBufferSize: IPHONE_MAX_BUFFER }, [...MODELS2, "Llama 3.2 3B" as const], "full", { deviceMemory: null });
assert.ok(!iphoneFull.some(({ message }) => message.step === "generate"), "full-model generate step is skipped on iPhone Safari");
assert.ok(!iphoneFull.some(({ message }) => message.step === "token" && message.model !== "llm-jp-3 150M"), "Llama 3.2 1B/3B token steps are skipped on iPhone Safari");
assert.ok(iphoneFull.some(({ message }) => message.step === "token" && message.model === "llm-jp-3 150M"), "small 150M token step stays in plan");
assert.ok(iphoneFull.some(({ message }) => message.step === "layer") && iphoneFull.some(({ message }) => message.step === "prompt"), "layer and prompt steps stay in plan");
const iphoneSkipped = gpuSkippedSteps({ packed: true, fallback: false, maxBufferSize: IPHONE_MAX_BUFFER }, MODELS2, "full", { deviceMemory: null });
assert.ok(iphoneSkipped, "skipped summary is recorded");
assert.equal(iphoneSkipped.reason, iphoneGuard);
assert.deepEqual(iphoneSkipped.steps, [
  "a token of Llama 3.2 1B",
  "a token of Llama 3.2 1B, packed int8",
  "a token of Llama 3.2 1B, chosen on the GPU",
  "tokens generated on the GPU",
]);
// quick and standard modes never need the mobile full-breakdown guard
assert.equal(gpuSkippedSteps({ packed: true, fallback: false, maxBufferSize: IPHONE_MAX_BUFFER }, MODELS2, "quick", { deviceMemory: null }), undefined);
assert.equal(gpuSkippedSteps({ packed: true, fallback: false, maxBufferSize: IPHONE_MAX_BUFFER }, MODELS2, "standard", { deviceMemory: null }), undefined);
// desktop Safari / Firefox (deviceMemory null, high maxBufferSize >= 1024 MiB) is NOT guarded
assert.equal(gpuMobileGuardReason({ maxBufferSize: 4096 * 2 ** 20 }, { deviceMemory: null }), undefined);
assert.equal(gpuSkippedSteps({ packed: true, fallback: false, maxBufferSize: 4096 * 2 ** 20 }, MODELS2, "full", { deviceMemory: null }), undefined);
assert.equal(gpuPlan({ packed: true, fallback: false, maxBufferSize: 4096 * 2 ** 20 }, MODELS2, "full", { deviceMemory: null }).length, 17);
// undisclosed deviceMemory AND undisclosed maxBufferSize triggers mobile guard
assert.ok(gpuMobileGuardReason({}, { deviceMemory: null }));
assert.ok(gpuSkippedSteps({ packed: true, fallback: false }, MODELS2, "full", { deviceMemory: null }));
// low explicit deviceMemory (< 4 GB) also triggers guard
assert.ok(gpuMobileGuardReason({ maxBufferSize: 2048 * 2 ** 20 }, { deviceMemory: 2 }));
