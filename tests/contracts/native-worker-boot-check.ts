// tests/contracts/native-worker-boot-check.ts (T883.1.2, T883.2):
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

// 2. Fallback gating matrix: standard Llama (bpe / supported bytebpe) -> native; non-Llama / unsupported tok / MoE / rotated -> Pyodide fallback
assert.equal(canBootNativeLlama({}), true, "default Llama boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bpe" }), true, "explicit Llama+BPE boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "llama3" }), true, "Llama+bytebpe (T883.2) boots natively");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "tekken" }), false, "unsupported pretokenizer falls back to Pyodide");
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "unigram" }), false, "unigram falls back to Pyodide");
assert.equal(canBootNativeLlama({ arch: "qwen3" }), false, "Qwen3 falls back to Pyodide until T883.3");
assert.equal(canBootNativeLlama({ arch: "gemma3" }), false, "Gemma3 falls back to Pyodide until T883.3");
assert.equal(canBootNativeLlama({ arch: "llama", rope_scaling: { rope_type: "yarn" } }), false, "YaRN falls back to Pyodide until T883.3");

console.log("native-worker-boot-check: ok (Pyodide bypass wiring + fallback gating verified)");
