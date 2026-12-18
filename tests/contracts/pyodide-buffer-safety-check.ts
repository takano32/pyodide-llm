// tests/contracts/pyodide-buffer-safety-check.ts (T1203):
// Audits every Pyodide `getBuffer()` zero-copy view callsite in `src/` for dangling-view
// hazards across WASM `memory.grow` (requires immediate `try/finally { view.release() }`,
// zero `await` while view is live, zero Python re-entry while view is live), and dynamically
// verifies real `WebAssembly.Memory.grow()` detachment protection.
//
//   node tests/contracts/pyodide-buffer-safety-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const srcDir = path.join(root, "src");

function walkTs(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkTs(full, out);
    } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
      out.push(full);
    }
  }
  return out;
}

// 1. Static audit of every `.getBuffer(` callsite in `src/`
const tsFiles = walkTs(srcDir);
const callsites: string[] = [];

for (const file of tsFiles) {
  const rel = path.relative(root, file);
  const text = fs.readFileSync(file, "utf8");
  const lines = text.split("\n");

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    // Skip type declarations and comments
    const trimmed = line.trim();
    if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("export type ")) continue;
    if (!/\.getBuffer\s*\(/.test(line)) continue;

    callsites.push(`${rel}:${i + 1}`);

    // Inspect the window from this line until `.release()` (must appear within 30 lines)
    const windowLines = lines.slice(i, Math.min(lines.length, i + 30));
    const releaseIdx = windowLines.findIndex((l) => /\.release\s*\(\s*\)/.test(l));
    assert.ok(
      releaseIdx > 0,
      `${rel}:${i + 1}: getBuffer() callsite missing matching .release() within 30 lines`,
    );

    const liveBlock = windowLines.slice(0, releaseIdx + 1).join("\n");
    assert.ok(
      /\btry\s*\{/.test(liveBlock) && /\bfinally\s*\{/.test(liveBlock),
      `${rel}:${i + 1}: getBuffer() view must be released inside try { ... } finally { view.release(); }`,
    );
    assert.ok(
      !/\bawait\b/.test(liveBlock),
      `${rel}:${i + 1}: getBuffer() view must not cross an await boundary (risk of WASM memory.grow detachment)`,
    );
    assert.ok(
      !/pyodide\.(runPython|globals)/.test(liveBlock),
      `${rel}:${i + 1}: getBuffer() view must not invoke Pyodide Python allocation while live`,
    );
  }
}

assert.ok(callsites.length >= 5, `expected at least 5 getBuffer() callsites in src/, found ${callsites.length}`);

// 2. Dynamic real WebAssembly.Memory.grow() detachment & fresh-view / slice protection test
{
  const mem = new WebAssembly.Memory({ initial: 1, maximum: 4 });
  const staleF32 = new Float32Array(mem.buffer, 0, 8);
  staleF32.set([1, 2, 3, 4, 5, 6, 7, 8]);
  const ownedCopy = staleF32.slice();

  // Trigger WASM linear memory growth (detaches old ArrayBuffer)
  mem.grow(1);
  assert.equal(staleF32.byteLength, 0, "stale Float32Array view must be detached after memory.grow");
  assert.equal(staleF32.buffer.detached, true, "old WASM ArrayBuffer must be detached after memory.grow");

  // Owned `.slice()` survives memory.grow intact (convert.ts / weights.ts pattern)
  assert.deepEqual(Array.from(ownedCopy), [1, 2, 3, 4, 5, 6, 7, 8]);

  // Fresh view acquired after memory.grow sees preserved bytes (backend.ts / pythonBuffer pattern)
  const freshF32 = new Float32Array(mem.buffer, 0, 8);
  assert.deepEqual(Array.from(freshF32), [1, 2, 3, 4, 5, 6, 7, 8]);
  freshF32[0] = 42;
  mem.grow(1);
  assert.equal(freshF32.byteLength, 0);
  const freshAfterSecondGrow = new Float32Array(mem.buffer, 0, 8);
  assert.equal(freshAfterSecondGrow[0], 42);
}

// 3. Audit PyProxy stats cleanup in worker.ts and timing.ts (T3148.1.3)
for (const [rel, proxyVar] of [
  ["src/runtime/worker.ts", "llama.stats"],
  ["src/runtime/worker/timing.ts", "python.stats"],
] as const) {
  const body = fs.readFileSync(path.join(root, rel), "utf8");
  const idx = body.indexOf(proxyVar);
  assert.ok(idx >= 0, `${rel}: expected ${proxyVar} access`);
  const snippet = body.slice(idx, idx + 320);
  assert.ok(
    /\btry\s*\{/.test(snippet) && /\bfinally\s*\{/.test(snippet) && /\.destroy\??\./.test(snippet),
    `${rel}: ${proxyVar} PyProxy must be destroyed in a try/finally block`,
  );
}

// 4. Audit postMessage transferable ArrayBuffer ownership in src/runtime/ (T3148.1.3)
const transferCallsites: string[] = [];
for (const file of tsFiles) {
  const rel = path.relative(root, file).replace(/\\/g, "/");
  if (!rel.startsWith("src/runtime/")) continue;
  const lines = fs.readFileSync(file, "utf8").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!/postMessage\s*\([^)]*,\s*\[/.test(line)) continue;
    transferCallsites.push(`${rel}:${i + 1}`);
    const prevBlock = lines.slice(Math.max(0, i - 4), i + 1).join("\n");
    assert.ok(
      /\.slice\s*\(/.test(prevBlock),
      `${rel}:${i + 1}: transferable postMessage buffer must be sliced/owned before transfer to prevent detaching shared/WASM memory`,
    );
  }
}

// 5. Dynamic ArrayBuffer transfer detachment check via structuredClone (T3148.1.3)
{
  const srcView = new Uint8Array([10, 20, 30, 40]);
  const ownedSlice = srcView.slice(1, 3);
  const transferred = structuredClone(ownedSlice, { transfer: [ownedSlice.buffer] });
  assert.equal(ownedSlice.buffer.detached, true, "transferred slice buffer must be detached");
  assert.equal(srcView.buffer.detached, false, "source buffer must remain attached when transferring a .slice()");
  assert.deepEqual(Array.from(transferred), [20, 30]);
  assert.deepEqual(Array.from(srcView), [10, 20, 30, 40]);
}

console.log(
  `pyodide-buffer-safety-check: ok (${callsites.length} getBuffer callsites audited: ${callsites.join(", ")}; ${transferCallsites.length} transfer callsite(s) owned; PyProxy stats & memory.grow/transfer detachment verified)`,
);
