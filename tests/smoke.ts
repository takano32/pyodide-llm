// Smoke test for the deployment: the Python engine under the latest Pyodide (in Node, no browser), with the
// models that `make models` has just produced. A broken engine, a broken conversion or an incompatible Pyodide
// release fails here instead of on the site.
//
//   make models kernels && node tests/smoke.ts
import fs from "node:fs";
import { version } from "pyodide";
import { pyodideWithEngine } from "./lib/engine.ts";

import { CORE_SMOKE_PY } from "./smoke/core.ts";
import { FORMATS_SMOKE_PY } from "./smoke/formats.ts";
import { KERNELS_SMOKE_PY } from "./smoke/kernels.ts";
import { runOptionsSmoke } from "./smoke/options.ts";
const root = new URL("../", import.meta.url).pathname;
// kernel_llama(): the engine with the forward pass of src/runtime/forward.js, as the page runs it (T93)
const { pyodide } = await pyodideWithEngine();
for (const file of ["stories260K.bin", "tok512.bin", "stories3_5M-v4k.bin", "tok4096.bin",
                    "stories15M.f32", "tokenizer.bin", "tiny-lm.bin", "tiny-lm.tokenizer.bin"]) {
  pyodide.FS.writeFile(file.split("/").pop(), fs.readFileSync(root + file));
}
// T362: blocks that are the same on every machine, and what a 64-bit NumPy reads of them
// (and T257: a sentencepiece BPE model written out as a tokenizer.json, with the ids a 64-bit Python reads with it)
for (const file of ["tests/lib/superblock_cases.py", "tests/fixtures/superblocks.json", "tests/runtime/saluki_form.py", "tests/lib/spelled_bpe_cases.py"]) {
  pyodide.FS.writeFile(file.split("/").pop(), fs.readFileSync(root + file));
}

const started = Date.now();
pyodide.runPython(CORE_SMOKE_PY);
let report = pyodide.runPython(KERNELS_SMOKE_PY);
const formatsReport = pyodide.runPython(FORMATS_SMOKE_PY);
report = `${report}, ${formatsReport}`;
report = await runOptionsSmoke(pyodide, root, report);
console.log(`Pyodide ${version}, ${report} (${((Date.now() - started) / 1000).toFixed(1)}s)`);
console.log("ok");
