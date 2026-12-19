/**
 * Contract test for OPFS checkpoint export/import & preset URL sharing (T932.3).
 */

import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadLocaleCatalog, t } from "../../src/page/i18n.ts";
import {
  ARCHIVE_MAGIC,
  CheckpointTransferError,
  createMemoryAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
  formatTransferStatus,
  parseManifest,
} from "../../src/page/checkpoint-transfer.ts";
import {
  PRESET_SCHEMA_VERSION,
  PresetValidationError,
  buildPresetShareUrl,
  decodePresetQuery,
  deserializePresetJson,
  encodePresetQuery,
  readPresetFromSearch,
  serializePresetJson,
  validatePreset,
} from "../../src/page/presets.ts";

async function run(): Promise<void> {
  // 1. Export -> Delete -> Re-import -> Bit-for-bit identical checkpoint payload (T932.3.1)
  const storage = createMemoryAdapter();
  const modelId = "tiny-lm-q8";
  const weights = new Uint8Array(4096);
  for (let i = 0; i < weights.length; i += 1) {
    weights[i] = (i * 31 + 17) & 0xff;
  }
  const tokenizer = new TextEncoder().encode('{"vocab_size":32000,"bos":1,"eos":2}');
  const options = new TextEncoder().encode('{"dtype":"int8","layers":4}');

  await storage.writeFile(modelId, "model.bin", weights);
  await storage.writeFile(modelId, "tokenizer.bin", tokenizer);
  await storage.writeFile(modelId, "options.json", options);

  const phases: string[] = [];
  const exported = await exportCheckpointArchive(storage, modelId, {
    converterVersion: 7,
    onProgress: (p) => phases.push(p.phase),
  });
  assert.equal(exported.manifest.modelId, modelId);
  assert.equal(exported.manifest.converterVersion, 7);
  assert.equal(exported.manifest.files.length, 3);
  assert.ok(phases.includes("hashing") && phases.includes("packing") && phases.includes("done"));
  assert.equal(new TextDecoder().decode(exported.bytes.subarray(0, 8)), ARCHIVE_MAGIC);

  // Simulate moving to another device by deleting original OPFS directory
  await storage.deleteModel(modelId);
  assert.deepEqual(await storage.listFiles(modelId), []);

  const imported = await importCheckpointArchive(exported.bytes, storage, {
    expectedConverterVersion: 7,
  });
  assert.equal(imported.manifest.modelId, modelId);
  assert.deepEqual(imported.writtenFiles, ["model.bin", "options.json", "tokenizer.bin"]);

  const restoredWeights = await storage.readFile(modelId, "model.bin");
  const restoredTok = await storage.readFile(modelId, "tokenizer.bin");
  const restoredOpt = await storage.readFile(modelId, "options.json");
  assert.deepEqual(restoredWeights, weights);
  assert.deepEqual(restoredTok, tokenizer);
  assert.deepEqual(restoredOpt, options);

  // 2. Tampered / truncated / version-mismatched / aborted archive safely rejected (T932.3.2)
  const cleanTarget = createMemoryAdapter();

  // 2a. Flip 1 byte in payload -> HASH_MISMATCH, 0 files written
  const tampered = new Uint8Array(exported.bytes);
  tampered[tampered.length - 1] = (tampered[tampered.length - 1] ?? 0) ^ 0xff;
  await assert.rejects(
    () => importCheckpointArchive(tampered, cleanTarget, { expectedConverterVersion: 7 }),
    (err: unknown) => err instanceof CheckpointTransferError && err.code === "HASH_MISMATCH",
  );
  assert.deepEqual(await cleanTarget.listFiles(modelId), []);

  // 2b. Truncated archive -> SIZE_MISMATCH, 0 files written
  const truncated = exported.bytes.subarray(0, exported.bytes.length - 10);
  await assert.rejects(
    () => importCheckpointArchive(truncated, cleanTarget),
    (err: unknown) => err instanceof CheckpointTransferError && err.code === "SIZE_MISMATCH",
  );
  assert.deepEqual(await cleanTarget.listFiles(modelId), []);

  // 2c. Corrupted magic -> INVALID_MAGIC
  const badMagic = new Uint8Array(exported.bytes);
  badMagic[0] = 0x00;
  await assert.rejects(
    () => importCheckpointArchive(badMagic, cleanTarget),
    (err: unknown) => err instanceof CheckpointTransferError && err.code === "INVALID_MAGIC",
  );

  // 2d. Converter version mismatch -> VERSION_MISMATCH
  await assert.rejects(
    () => importCheckpointArchive(exported.bytes, cleanTarget, { expectedConverterVersion: 99 }),
    (err: unknown) => err instanceof CheckpointTransferError && err.code === "VERSION_MISMATCH",
  );

  // 2e. AbortSignal cancellation -> ABORTED
  const abortCtrl = new AbortController();
  abortCtrl.abort();
  await assert.rejects(
    () => importCheckpointArchive(exported.bytes, cleanTarget, { signal: abortCtrl.signal }),
    (err: unknown) => err instanceof CheckpointTransferError && err.code === "ABORTED",
  );
  assert.deepEqual(await cleanTarget.listFiles(modelId), []);

  // 3. Preset URL sharing, JSON import, and invalid parameter rejection (T932.3.3)
  const preset = validatePreset({
    schema_version: PRESET_SCHEMA_VERSION,
    name: "Code Reviewer",
    model: "hf-shisa-v2.1c-lfm2-350m-q4",
    system_prompt: "Review diffs concisely.",
    temperature: 0.25,
    top_p: 0.9,
    top_k: 40,
    max_tokens: 1024,
    repeat_penalty: 1.1,
    seed: 123,
  });

  const shareUrl = buildPresetShareUrl("https://example.invalid/chat/", preset);
  const parsedUrl = new URL(shareUrl);
  const restored = readPresetFromSearch(parsedUrl.search);
  assert.deepEqual(restored, preset);

  const roundtripJson = deserializePresetJson(serializePresetJson(preset));
  assert.deepEqual(roundtripJson, preset);

  const token = encodePresetQuery(preset);
  assert.deepEqual(decodePresetQuery(token), preset);

  assert.throws(
    () => validatePreset({ name: "bad", model: "tiny-lm", temperature: 99 }),
    PresetValidationError,
  );
  assert.throws(
    () => validatePreset({ name: "bad", model: "tiny-lm", extra: true }),
    PresetValidationError,
  );
  assert.throws(() => decodePresetQuery("!!!bad!!!"), PresetValidationError);

  // 4. DOM hooks present in index.html
  const html = readFileSync("index.html", "utf-8");
  for (const id of [
    "preset-select",
    "preset-name",
    "preset-save",
    "preset-copy-url",
    "preset-import-json",
    "opfs-export-btn",
    "opfs-import-file",
    "opfs-transfer-progress",
    "opfs-transfer-cancel",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `Missing #${id} in index.html`);
  }


  // T1294: Verify progress status formatting and direct manifest parser export
  assert.equal(
    formatTransferStatus({ phase: "verifying", completedBytes: 50, totalBytes: 200, currentFile: "weights.000" }),
    "verifying: 25% (weights.000)",
  );
  assert.equal(
    formatTransferStatus({ phase: "done", completedBytes: 0, totalBytes: 0 }),
    "done: 100%",
  );
  assert.throws(() => parseManifest(null), /Manifest must be a JSON object/);

  // T2006: i18n EN/JA parity, a11y hooks, narrow-mobile CSS, and lazy-load boundary
  await loadLocaleCatalog("ja");
  const transferKeys = [
    "transfer.exportBtn",
    "transfer.importLabel",
    "transfer.cancel",
    "transfer.progressAria",
    "transfer.cancelled",
    "transfer.selectModel",
    "transfer.busy",
    "transfer.exporting",
    "transfer.exported",
    "transfer.exportFailed",
    "transfer.importing",
    "transfer.imported",
    "transfer.importRejected",
  ] as const;
  for (const key of transferKeys) {
    const enVal = t(key, { model: "m", file: "f.pllmx", files: 2, bytes: 10, error: "e" }, "en");
    const jaVal = t(key, { model: "m", file: "f.pllmx", files: 2, bytes: 10, error: "e" }, "ja");
    assert.ok(enVal.length > 0 && jaVal.length > 0, `Empty transfer i18n string for ${key}`);
    assert.notEqual(enVal, jaVal, `Untranslated Japanese transfer string for ${key}`);
    assert.ok(!enVal.includes("{") && !jaVal.includes("{"), `Uninterpolated placeholder for ${key}`);
  }
  assert.ok(html.includes('data-i18n="transfer.exportBtn"'), "Missing data-i18n on #opfs-export-btn");
  assert.ok(html.includes('data-i18n="transfer.importLabel"'), "Missing data-i18n on #opfs-import-file label");
  assert.ok(html.includes('data-i18n="transfer.cancel"'), "Missing data-i18n on #opfs-transfer-cancel");
  assert.ok(html.includes('data-i18n-aria="transfer.progressAria"'), "Missing data-i18n-aria on #opfs-transfer-progress");
  assert.ok(html.includes('id="opfs-import-file" class="transfer-file-input"'), "File input should use keyboard-focusable .transfer-file-input");

  const chatCss = readProductionChatCssBundle();
  assert.ok(chatCss.includes(".transfer-import-label:focus-within"), "Missing focus-within ring for .transfer-import-label");
  assert.ok(chatCss.includes(".transfer-file-input"), "Missing .transfer-file-input visually-hidden class");
  assert.ok(chatCss.includes("overflow-wrap: anywhere"), "Missing overflow-wrap: anywhere for narrow-mobile transfer UI");
  assert.ok(chatCss.includes("min-height: 44px"), "Missing 44px touch target for mobile transfer controls");

  const mainTs = readFileSync("src/page/main.ts", "utf-8");
  assert.ok(mainTs.includes('import("./checkpoint-transfer.ts")'), "checkpoint-transfer must remain dynamically imported");
  assert.ok(!/^import\s+.*from\s+["']\.\/checkpoint-transfer\.ts["']/m.test(mainTs), "checkpoint-transfer must not be statically imported in main.ts");

  console.log("checkpoint-transfer-check: ok");
}

await run();
