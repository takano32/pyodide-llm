// tests/gpu/gpu-worker-parts-check.ts (T378.4): the parts of the model's GPU worker (src/runtime/gpu/) that hold its state,
// each by itself on a stand-in for WebGPU that writes down what it is asked and keeps every buffer's bytes. It computes
// nothing: no shader runs here, and nothing here says that a shader is right (CI's gpu-check does, on a device).
// What is held is who holds what, and what each owner does when it is told that something happened:
//   - device.js: what openDevice() puts in the model's record and no more; a fallback adapter refused before anything
//     is made; handed() (the memory and the plan of start()); held() and end() (the model's own buffers, then the ones
//     held last, then the device, then "ended"); stopAsked() and a device lost, read by the other modules as they are;
//   - weights.js: the record it makes (m.weights), every matrix's and vector's bytes on the GPU as the shared memory
//     holds them; a matrix past a buffer in pieces, and why a token's layer is not joined then; a model on the GPU
//     alone: its routes, and routed() writing a checkpoint that comes in stretches of any size as whole words (the
//     bytes of a word a stretch cuts wait for the rest: unwritten() says so);
//   - block.js: the record it makes (m.block) from the weights' record and a stand-in for the forms'; the cache made,
//     grown (the old one copied and let go, the new one's buffers held for end()), roomFor(); a block's writes,
//     dispatches and its keys and values into the staging, or nowhere where the request was given up; keysIn();
//   - requests.js: a prompt's block answered in the control area (done, failed, the beat), a request given up
//     answered nowhere, and a device lost before or during the work read as it is then: failed, and said.
//   - tokens.js (T379.1), of what makes no pipeline: the WGSL of every form of a token's layer is the catalogue's
//     (shaders/engine.ts), and the matrices are those of the model's own packing of the weights;
//   - block.js and tokens.js (T344's review): the gate of a gated FFN is the plan's activation's own (the exact GELU's
//     GEGLU_ERF and geglu_erf, not the tanh GELU's), and an activation the GPU has no shader of is refused.
// Not here, because their work is checked against JavaScript by a device that computes: forms.js, the rest of tokens.js,
// tokenattention.js, tokenforms.js (m.forms and m.tokens are made after checks pass) and start.js.
// The type check holds their names (tests/types.ts), tests/gpu/gpu-modules-check.ts their owners. Node only, under a second:
//
//   node tests/gpu/gpu-worker-parts-check.ts
import assert from "node:assert/strict";
import { run_weights } from "../gpu-worker-parts/weights.ts";
import { run_block } from "../gpu-worker-parts/block.ts";
import { run_tokens } from "../gpu-worker-parts/tokens.ts";

const ctx = await run_weights();
await run_block(ctx);
await run_tokens();
console.log("gpu-worker-parts-check: ok");
