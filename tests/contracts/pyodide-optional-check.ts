// tests/contracts/pyodide-optional-check.ts (T969.3): verifies zero-Pyodide bypass modules are retired
// and Pyodide is the single unified runtime path.
import assert from "node:assert/strict";
import fs from "node:fs";

const RETIRED = [
  "src/runtime/pyodide-optional.ts",
  "src/runtime/jinja.ts",
  "src/runtime/translate-native.ts",
  "src/runtime/tokenizer-bin.ts",
  "src/runtime/tokenizer-bytebpe.ts",
  "src/runtime/tokenizer-unigram.ts",
  "src/runtime/shaders/likecpu.ts",
  "src/runtime/native-llama.ts",
  "src/runtime/convert/gguf-reader.ts",
  "src/runtime/convert/stream-writer.ts",
  "src/runtime/convert/native-converter.ts",
];
for (const path of RETIRED) {
  assert.equal(fs.existsSync(path), false, `retired duplicate TS module must not exist: ${path}`);
}

Object.assign(globalThis, { self: globalThis });
const { pyodideGateLoaded } = await import("../../src/runtime/worker/runtime.ts");
assert.equal(pyodideGateLoaded(), false);
console.log("pyodide-optional-check: ok (zero-Pyodide bypass retired; Python SSOT unified)");
