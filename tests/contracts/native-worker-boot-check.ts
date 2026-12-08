// tests/contracts/native-worker-boot-check.ts (T883.1.2, T883.2, T883.3):
// Verifies that worker/load.ts bypasses Pyodide (runtimeReady) and boots createNativeLlama()
// for eligible site-binary/local checkpoints, and falls back to runtimeReady() for non-native options.
import assert from "node:assert/strict";
import fs from "node:fs";
import { canBootNativeLlama } from "../../src/runtime/native-llama.ts";
import { runtime } from "../tree.ts";

// 1. Static wiring verification: checkpointLoaded uses forwardReady() for native path and llamaNative()
const loadSrc = fs.readFileSync(runtime("worker/load.ts"), "utf8");
assert.ok(loadSrc.includes("useNative = canBootNativeLlama(options)"), "load.ts must gate native path via canBootNativeLlama");
assert.ok(loadSrc.includes("await (useNative ? forwardReady() : runtimeReady())"), "load.ts must bypass runtimeReady() when useNative");
assert.ok(loadSrc.includes("if (useNative && weights.llamaNative)"), "load.ts must construct model via weights.llamaNative");
assert.ok(loadSrc.includes("adopted(weights.llamaNative(vocabulary, options))"), "load.ts must adopt native Llama directly");

const weightsSrc = fs.readFileSync(runtime("worker/weights.ts"), "utf8");
assert.ok(weightsSrc.includes("llamaNative: (vocabulary, opts) =>"), "weights.ts must provide llamaNative on WASM weights");
assert.ok(weightsSrc.includes("createNativeLlama(outside, header, nativeDtype, vocabulary, opts, nativeOpts)"), "weights.ts must instantiate createNativeLlama");

// 2. Fallback gating matrix: Llama/Qwen2/Qwen3/Gemma3/Gemma4/LFM2/YaRN -> native; unsupported arch/tok/MoE/rotated -> Pyodide fallback
assert.equal(canBootNativeLlama({}), true, "default Llama boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bpe" }), true, "explicit Llama+BPE boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "llama3" }), true, "Llama+bytebpe (T883.2) boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", qk_norm: true, head_dim: 128, tokenizer_kind: "bytebpe", pretokenizer: "qwen" }), true, "Qwen3 boots natively (T883.3)");
assert.equal(canBootNativeLlama({ arch: "gemma3", local: { layers: [0], window: 512, rope_theta: 10000 } }), true, "Gemma3 boots natively (T883.3)");
assert.equal(canBootNativeLlama({ arch: "gemma4", local: { layers: [0], window: 512, rope_theta: 10000 } }), true, "Gemma4 boots natively (T883.3)");
assert.equal(canBootNativeLlama({ arch: "lfm2", convolution: { layers: "ca", taps: 3 } }), true, "LFM2 boots natively (T883.3)");
assert.equal(canBootNativeLlama({ arch: "llama", rope_scaling: { rope_type: "yarn", factor: 4, original_max_position_embeddings: 8192 } }), true, "YaRN boots natively (T883.3)");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "tekken" }), true, "Tekken boots natively (T889.2)");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "unigram" }), true, "Unigram boots natively (T889.2)");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "unknown-pretok" }), false, "unsupported pretokenizer falls back to Pyodide");
assert.equal(canBootNativeLlama({ arch: "qwen35" }), false, "Qwen3.5 linear attention falls back to Pyodide");

console.log("native-worker-boot-check: ok (Pyodide bypass wiring + multi-arch fallback gating verified)");
