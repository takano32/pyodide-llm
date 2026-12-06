// A step of /benchmark/'s GPU worker (src/runtime/benchmark/gpu.ts) in Node on Dawn (the npm package webgpu, not a
// dependency of this project: gpu-prompt.yml installs it under .tmp/dawn) with Mesa's lavapipe (shader-f16 and
// subgroups, whose width LP_NATIVE_VECTOR_WIDTH sets: 128 → 4, 512 → 16), with no browser: the worker's answer as one
// line "RESULT <seconds> <json>" (its result, or { error }). T219 (from T191's review's throwaway tool): the CI's
// tests.yml runs it with extra= on a branch, e.g. the step "check" for the sampling's verdicts.
//   VK_ICD_FILENAMES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -1) \
//   node tests/bench/bench-dawn.ts <the webgpu package's directory> [<the directory of the runtime's files: this tree's by default>] [<step>] [<counts>] [<keys>]
// step: as the page asks the worker ("info", "check", "prompt", "generate", ...); counts: the prompt's, as 1,16,64;
// keys: only these of the result, as "sampling,sampling in chunks" (the check's verdicts are long).
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { runtime } from "../tree.ts";

const [webgpu, dir = runtime(), step = "check", counts = "16", keys = ""] = process.argv.slice(2);
if (!webgpu) {
  console.error("node tests/bench-dawn.ts <the webgpu package's directory> [<the directory of the runtime's files: this tree's by default>] [<step>] [<counts>] [<keys>]");
  process.exit(2);
}
const { create, globals } = await import(pathToFileURL(path.resolve(webgpu, "index.js")).href);
Object.assign(globalThis, globals);
(globalThis as any).self = globalThis;
globalThis.onmessage = null;
// (T225's review: GPU_ROUNDING=toward-zero|away|everything gives the device's shaders another rounding of a float32 to a
// float16 than lavapipe's own, the nearest: tests/runtime/rounding.ts, tests/runtime/rounding-check.ts)
const { roundedGpu } = await import("../runtime/rounding.ts");
Object.defineProperty(globalThis, "navigator", { value: { gpu: roundedGpu(create([]), process.env.GPU_ROUNDING ?? "") }, configurable: true });
let answer: ((message: any) => void) | undefined;
globalThis.postMessage = (message) => {
  if (message.lost) console.log("LOST", message.lost);
  // (the worker's progress: alive, lost and stage are no answer)
  if (!message.alive && !message.lost && !message.stage) answer?.(message);
};
// (T368.7: the worker's window is gpu.ts; a directory of an older tree given by hand has gpu.js. Node runs either)
const window_ = ["benchmark/gpu.ts", "benchmark/gpu.js"].map((name) => path.resolve(dir, name)).find((file) => fs.existsSync(file));
if (!window_) throw new Error(`${dir} holds no benchmark/gpu.ts (nor .js): is it the runtime's folder?`);
await import(pathToFileURL(window_).href);
const began = performance.now();
const reply = await new Promise((resolve) => {
  answer = resolve;
  (globalThis as any).onmessage!({ data: { step, counts: counts.split(",").map(Number) } });
});
const replyObj = reply as any;
const result = replyObj.result ?? { error: replyObj.error };
const shown = keys && !result.error ? Object.fromEntries(keys.split(",").map((key: string) => [key, result[key]])) : result;
console.log("RESULT", ((performance.now() - began) / 1000).toFixed(1), JSON.stringify(shown));
process.exit(0);
