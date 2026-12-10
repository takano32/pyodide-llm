/**
 * Contract test for ?lora= query parsing, OPFS cache key isolation, and UI hooks (T937.3.3).
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  LoraParamError,
  activateLoraFromUrl,
  clearActiveLoraState,
  computeLoraCacheKey,
  getActiveLoraState,
  hashLoraSource,
  parseLoraQueryParam,
} from "../../src/page/lora.ts";

async function run(): Promise<void> {
  // 1. Valid ?lora= parsing
  assert.equal(parseLoraQueryParam(""), null);
  assert.equal(
    parseLoraQueryParam("?lora=https://huggingface.co/user/adapter/resolve/main/adapter_model.safetensors"),
    "https://huggingface.co/user/adapter/resolve/main/adapter_model.safetensors",
  );

  // 2. Unsafe schemes & traversal rejected
  assert.throws(() => parseLoraQueryParam("?lora=javascript:alert(1)"), LoraParamError);
  assert.throws(() => parseLoraQueryParam("?lora=../../etc/passwd"), LoraParamError);
  assert.throws(() => parseLoraQueryParam("?lora="), LoraParamError);

  // 3. OPFS cache key isolation: base vs LoRA A vs LoRA B never collide
  const baseId = "hf-shisa-v2.1c-lfm2-350m-q4";
  const hashA = await hashLoraSource(new Uint8Array([1, 2, 3, 4]));
  const hashB = await hashLoraSource(new Uint8Array([1, 2, 3, 5]));
  const keyA = computeLoraCacheKey(baseId, hashA);
  const keyB = computeLoraCacheKey(baseId, hashB);

  assert.notEqual(keyA, baseId);
  assert.notEqual(keyB, baseId);
  assert.notEqual(keyA, keyB);
  assert.ok(keyA.startsWith(`${baseId}__lora_`));

  // 4. Activation & clear lifecycle
  clearActiveLoraState();
  assert.equal(getActiveLoraState(), null);
  const active = await activateLoraFromUrl("https://example.invalid/ja-coder.safetensors");
  assert.equal(active.sourceLabel, "https://example.invalid/ja-coder.safetensors");
  assert.equal(getActiveLoraState()?.cacheKeySuffix.length, 16);
  clearActiveLoraState();
  assert.equal(getActiveLoraState(), null);

  // 5. DOM hooks present in index.html
  const html = readFileSync("index.html", "utf-8");
  for (const id of ["lora-file", "lora-clear", "lora-status"]) {
    assert.ok(html.includes(`id="${id}"`), `Missing #${id} in index.html`);
  }

  console.log("lora-check: ok");
}

await run();
