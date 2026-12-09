// tests/contracts/native-llama-check.ts (T872.2.1, T872.3.1, T883.2): End-to-end Pyodide-zero inference test
// running createNativeLlama() directly on forward.ts + compiled simdkernel_plain.wasm.
//
//   node tests/contracts/native-llama-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { built } from "../tree.ts";
import { compileKernels, external } from "../../src/runtime/forward.ts";
import { canBootNativeLlama, createNativeLlama } from "../../src/runtime/native-llama.ts";

// 1. Native eligibility gating
assert.equal(canBootNativeLlama({}), true);
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bpe" }), true);
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "llama3" }), true);
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "tekken" }), true);
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "unigram" }), true);
assert.equal(canBootNativeLlama({ arch: "llama", tokenizer_kind: "bytebpe", pretokenizer: "unknown-pretok" }), false);
assert.equal(canBootNativeLlama({ arch: "qwen35" }), false);
assert.equal(canBootNativeLlama({ arch: "llama", moe: { experts: 4, top_k: 2, shared: 0, expert_dim: 64, shared_dim: 0, norm_topk: true } }), false);

// 2. Build a real 748-byte float32 Llama checkpoint (dim=4, hidden=4, layers=1, heads=2, kv=2, vocab=6, seq=16)
const HEADER = [4, 4, 1, 2, 2, 6, 16];
// 28 + 4 * (24 + 4 + 64 + 4 + 48 + 4 + 32) = 28 + 4 * 180 = 748 bytes
const SIZE = 748;
const ckpt = new Uint8Array(SIZE);
new Int32Array(ckpt.buffer, 0, 7).set(HEADER);
const floats = new Float32Array(ckpt.buffer, 28);
for (let i = 0; i < floats.length; i++) floats[i] = ((i % 7) - 3) * 0.05;

// Build a matching 6-piece tokenizer.bin (0=<unk>, 1=<s>, 2=</s>, 3=" ", 4="a", 5=" a")
const pieces: Array<[number, string]> = [[0, "<unk>"], [0, "<s>"], [0, "</s>"], [-1.0, " "], [-1.0, "a"], [-0.1, " a"]];
const enc = new TextEncoder();
const encoded = pieces.map(([s, t]) => [s, enc.encode(t)] as const);
const tokBin = new Uint8Array(4 + encoded.reduce((a, [, b]) => a + 8 + b.length, 0));
const view = new DataView(tokBin.buffer);
view.setInt32(0, 4, true);
let at = 4;
for (const [score, bytes] of encoded) {
  view.setFloat32(at, score, true);
  view.setInt32(at + 4, bytes.length, true);
  tokBin.set(bytes, at + 8);
  at += 8 + bytes.length;
}

// 3. Instantiate real compiled WASM SIMD kernel + forward.external() without Pyodide
const wasmBytes = fs.readFileSync(built("simdkernel_plain.wasm"));
const kernels = compileKernels(wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength), null);
const memory = new WebAssembly.Memory({ initial: 16 });
const base = 65536;
new Uint8Array(memory.buffer, base, SIZE).set(ckpt);

const outside = external({ memory, base, size: SIZE, kernels, halfKeys: false, oneThread: true });
const llama = createNativeLlama(outside, HEADER, "float32", tokBin, { eos: 99 }, { int8: false, relaxed: false, halfKv: false });

assert.ok(llama.backend.includes("SIMD kernels"), `unexpected backend: ${llama.backend}`);
assert.equal(llama.seq_len, 16);

// 4. Generate 4 tokens greedily — zero Pyodide involved!
const gen = llama.generate.callKwargs("a", { steps: 4, temperature: 0, echo: false });
const out: string[] = [];
while (true) {
  const { done, value } = gen.next();
  if (done) break;
  out.push(value);
}
gen.return();
gen.destroy();

const stats = llama.stats.toJs({ dict_converter: Object.fromEntries });
assert.equal(stats.prompt_tokens, 2, "BOS + ' a'");
assert.equal(stats.tokens, 4, "generated 4 tokens natively");
assert.equal(out.length, 4);

await llama.release?.();
llama.destroy();

console.log(`native-llama-check: ok (Pyodide-zero E2E inference via forward.ts + WASM SIMD: backend="${llama.backend}", prompt=${stats.prompt_tokens}, tokens=${stats.tokens})`);
