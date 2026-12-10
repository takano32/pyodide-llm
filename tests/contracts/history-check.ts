// tests/contracts/history-check.ts (T915.1, T915.2, T915.3):
// Contract tests for local conversation history persistence, reload restoration, multi-thread
// CRUD/search, corrupt JSON rejection, and 1-to-1 JSON/Markdown parity with Python engine/history.py.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  HISTORY_SCHEMA_VERSION,
  ThreadStore,
  createMemoryHistoryBackend,
  formatThreadMarkdown,
  parseHistoryJson,
} from "../../src/page/history.ts";

// 1. Multi-thread CRUD, auto-title, search, and reload restoration
const backend = createMemoryHistoryBackend();
const store = new ThreadStore(backend);
await store.init();
assert.equal(store.threads.value.length, 1);

const t1 = await store.appendMessage("user", "ブラウザで Pyodide LLM を動かす手順は？", "tiny-lm");
assert.equal(t1.title, "ブラウザで Pyodide LLM を動かす手順は？");
await store.appendMessage("assistant", "OPFS にキャッシュされたモデルをそのまま推論できます。", "tiny-lm", {
  tokens: 16,
  tokens_per_second: 22.4,
});

const t2 = await store.createThread("Second topic", "hf-shisa-v2.1c-lfm2-350m-q4");
await store.appendMessage("user", "Hello world", "hf-shisa-v2.1c-lfm2-350m-q4");
await store.renameThread(t2.id, "Renamed second topic");

// Keyword search matches both title and message content
assert.equal(store.search("OPFS").length, 1);
assert.equal(store.search("OPFS")[0].id, t1.id);
assert.equal(store.search("renamed").length, 1);
assert.equal(store.search("renamed")[0].id, t2.id);

// Simulate reload with a fresh ThreadStore reading the same backend
const reloaded = new ThreadStore(backend);
await reloaded.init();
assert.equal(reloaded.threads.value.length, 2);
assert.equal(reloaded.activeThreadId.value, t2.id);
assert.equal(reloaded.activeThread()?.title, "Renamed second topic");

// Delete active thread falls back cleanly to remaining thread
await reloaded.deleteThread(t2.id);
assert.equal(reloaded.threads.value.length, 1);
assert.equal(reloaded.activeThreadId.value, t1.id);

// 2. Export JSON -> re-import round-trip into a brand-new store
const exportedJson = reloaded.exportJson();
const parsed = parseHistoryJson(exportedJson);
assert.equal(parsed.schema_version, HISTORY_SCHEMA_VERSION);
assert.equal(parsed.threads.length, 1);
assert.equal(parsed.threads[0].messages.length, 2);
assert.deepEqual(parsed.threads[0].messages[1].meta, { tokens: 16, tokens_per_second: 22.4 });

const importedStore = new ThreadStore(createMemoryHistoryBackend());
await importedStore.importJson(exportedJson);
assert.equal(importedStore.activeThread()?.title, t1.title);
assert.equal(importedStore.activeThread()?.messages[1].content, "OPFS にキャッシュされたモデルをそのまま推論できます。");

// 3. Markdown export format
const md = formatThreadMarkdown(parsed.threads[0]);
assert.match(md, /^# ブラウザで Pyodide LLM を動かす手順は？/m);
assert.match(md, /## User/);
assert.match(md, /## Assistant \(tiny-lm\)/);

// 4. Reject corrupt / invalid JSON
for (const bad of [
  "",
  "{broken",
  "[]",
  JSON.stringify({ schema_version: 99, exported_at: "2026-12-10T00:00:00Z", threads: [] }),
  JSON.stringify({ schema_version: 1, exported_at: "2026-12-10T00:00:00Z", active_thread_id: "nope", threads: [] }),
]) {
  assert.throws(() => parseHistoryJson(bad), /./, `must reject invalid history JSON: ${bad}`);
}

// 5. Cross-language 1-to-1 parity check: Python engine.history deserializes TS-exported JSON and produces identical Markdown
const py = spawnSync(
  "python3",
  [
    "-c",
    `import sys; sys.path.insert(0, "src/python"); from engine.history import deserialize_history, export_thread_markdown; b = deserialize_history(sys.stdin.read()); assert len(b.threads) == 1; print(export_thread_markdown(b.threads[0]), end="")`,
  ],
  { input: exportedJson, encoding: "utf8" },
);
assert.equal(py.status, 0, `Python parity check failed: ${py.stderr}`);
assert.equal(py.stdout, md, "TS and Python Markdown exports must match 1-to-1");

console.log("history-check: ok (CRUD + reload restore + search + JSON/MD round-trip + Python 1-to-1 parity verified)");
