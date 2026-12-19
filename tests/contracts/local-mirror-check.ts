// tests/contracts/local-mirror-check.ts (T948.3.1, T948.3.2):
// Verifies local .gguf/HF folder classification, OPFS chunk streaming progress,
// FSA/webkitdirectory fallback, custom HF mirror URL validation, and DOM hooks.

import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  DEFAULT_HF_ENDPOINT,
  isCustomMirror,
  mirrorBadgeText,
  readMirrorFromUrl,
  resolveHfUrl,
  validateHfEndpoint,
} from "../../src/page/hf-mirror.ts";
import {
  classifyLocalSelection,
  type LocalStreamProgress,
  pickDirectoryWithFallback,
  streamLocalToOpfs,
} from "../../src/page/local-loader.ts";

async function main(): Promise<void> {
  // 1. Local .gguf classification & chunked OPFS streaming
  const ggufPayload = new Uint8Array(100);
  ggufPayload.set([0x47, 0x47, 0x55, 0x46], 0); // "GGUF"
  const ggufPlan = classifyLocalSelection([
    {
      name: "qwen-0.5b-q4.gguf",
      size: ggufPayload.byteLength,
      readChunk: (offset, len) => ggufPayload.subarray(offset, offset + len),
    },
  ]);
  assert.equal(ggufPlan.mode, "gguf");
  assert.equal(ggufPlan.modelName, "qwen-0.5b-q4");

  const written: Array<{ path: string; offset: number; len: number }> = [];
  const progressEvents: LocalStreamProgress[] = [];
  const res = await streamLocalToOpfs(
    ggufPlan,
    {
      writeChunk(path, offset, chunk) {
        written.push({ path, offset, len: chunk.byteLength });
      },
    },
    (p) => progressEvents.push(p),
    32,
  );
  assert.equal(res.totalBytes, 100);
  assert.deepEqual(res.filesWritten, ["qwen-0.5b-q4.gguf"]);
  assert.equal(written.length, 4);
  assert.equal(progressEvents[progressEvents.length - 1].fraction, 1);

  // 2. Sharded HF folder classification
  const hfPlan = classifyLocalSelection([
    { name: "llama-local/model-00002-of-00002.safetensors", size: 512 },
    { name: "llama-local/config.json", size: 64 },
    { name: "llama-local/model-00001-of-00002.safetensors", size: 512 },
    { name: "llama-local/tokenizer.json", size: 128 },
  ]);
  assert.equal(hfPlan.mode, "hf_safetensors");
  assert.equal(hfPlan.modelName, "llama-local");
  assert.equal(hfPlan.primaryFiles.length, 2);
  assert.equal(hfPlan.totalBytes, 1024);

  // 3. FSA showDirectoryPicker vs webkitdirectory fallback
  let fallbackTriggered = false;
  const fallbackRes = await pickDirectoryWithFallback(undefined, () => {
    fallbackTriggered = true;
  });
  assert.equal(fallbackRes.method, "webkitdirectory");
  assert.equal(fallbackTriggered, true);

  const fsaRes = await pickDirectoryWithFallback(
    async () => [{ name: "a.gguf", size: 16 }],
    () => {
      throw new Error("should not call fallback");
    },
  );
  assert.equal(fsaRes.method, "fsa");
  assert.equal(fsaRes.files.length, 1);

  // 4. Custom HF mirror validation, URL resolution, and rejection of unsafe schemes
  assert.equal(validateHfEndpoint(""), DEFAULT_HF_ENDPOINT);
  assert.equal(validateHfEndpoint("https://hf-mirror.com/"), "https://hf-mirror.com");
  assert.equal(validateHfEndpoint("http://localhost:8080/hf/"), "http://localhost:8080/hf");
  assert.equal(isCustomMirror("https://hf-mirror.com"), true);
  assert.equal(isCustomMirror("https://huggingface.co"), false);
  assert.equal(mirrorBadgeText("https://hf-mirror.com"), "HF Mirror: hf-mirror.com");
  assert.equal(mirrorBadgeText(DEFAULT_HF_ENDPOINT), "");

  assert.equal(
    resolveHfUrl("org/model", "config.json", "main", "https://hf-mirror.com"),
    "https://hf-mirror.com/org/model/resolve/main/config.json",
  );
  assert.equal(
    readMirrorFromUrl("?hf_endpoint=https%3A%2F%2Fhf-mirror.com"),
    "https://hf-mirror.com",
  );

  for (const bad of [
    "javascript:alert(1)",
    "file:///etc/passwd",
    "data:text/plain,abc",
    "http://untrusted.example.com",
    "https://user:pw@hf-mirror.com",
  ]) {
    assert.throws(() => validateHfEndpoint(bad), `Expected rejection for ${bad}`);
  }

  // 5. DOM hooks in index.html & styles in chat.css
  const html = readFileSync("index.html", "utf-8");
  for (const id of [
    "local-folder-btn",
    "local-folder-input",
    "local-convert-progress",
    "hf-endpoint",
    "hf-mirror-badge",
    "hf-mirror-reset",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `index.html missing #${id}`);
  }
  const css = readProductionChatCssBundle();
  assert.ok(css.includes(".hf-mirror-badge"), "chat.css missing .hf-mirror-badge");
  assert.ok(css.includes(".open-folder-btn"), "chat.css missing .open-folder-btn");

  console.log("local-mirror-check: OK (local GGUF/HF stream, FSA fallback, HF mirror validation, DOM hooks)");
}

await main();
