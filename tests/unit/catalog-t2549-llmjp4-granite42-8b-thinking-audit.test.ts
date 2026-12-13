// T2549: Audit & regression tests for 8B thinking catalog models:
// - `hf-llm-jp-4-8b-thinking` (llm-jp-4 8B thinking)
// - `hf-granite-4.2-8b-thinking` (IBM Granite 4.2 8B (thinking))
// Verifies split catalog consistency, pinned HF GGUF & vocabulary resolve URLs,
// Apache License 2.0 attribution, >8 GiB 16 GB desktop memory tier,
// thinking template/special-token config, and compatibility assessment.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  devicesOf,
  exceedsMaxBuffer,
  fits,
  MOBILE_MAX_BUFFER_BYTES,
  memoryWarning,
  modelBytes,
  PAGE_MEMORY,
  requiredMemoryGb,
  SIX_OF_EIGHT,
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const EIGHT_GIB = 8 * 1024 * 1024 * 1024;
const SIXTEEN_GIB = 16 * 1024 * 1024 * 1024;
const EXPECTED_LICENSE = "Apache License 2.0";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed.models) || !isRecord(parsed.licenses)) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return { model: found, licenses: parsed.licenses };
}

describe("T2549: catalog model hf-llm-jp-4-8b-thinking (llm-jp-4 8B thinking) audit", () => {
  const MODEL_ID = "hf-llm-jp-4-8b-thinking";
  const EXPECTED_DOWNLOAD = 9_132_708_672;
  const EXPECTED_CONVERTED = 9_700_000_000;
  const ORIGINAL_REPO = "llm-jp/llm-jp-4-8b-thinking";
  const GGUF_REPO = "mmnga-o/llm-jp-4-8b-thinking-gguf";
  const GGUF_REV = "d10eb8c8470f89b2082e793a5ffa086a402a23fc";
  const VOCAB_REV = "fc7c15c262710016c19bcda4372a96ff68875846";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("llm-jp-4 8B thinking");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("llm-jp-4");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("9.1 GB");
    expect(entry.note).toContain("9.7 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "llm-jp-4-8b-thinking-Q8_0.gguf",
      vocabulary: {
        repo: ORIGINAL_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/llm-jp-4-8b-thinking-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("llm-jp-4 8B thinking");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("llm-jp-4 8B thinking (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("llm-jp");
    expect(pickerMeta.familyId).toBe("llm-jp-4");
  });

  it("configures Harmony-channel special tokens, {date}/{prompt} thinking template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 10,
      specials: ["<|channel|>", "<|message|>", "<|start|>", "<|end|>"],
      stop_tokens: [1, 2, 13],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("Current date: {date}");
    expect(entry.template).toContain("<|start|>user<|message|>{prompt}<|end|>");
    expect(entry.template.endsWith("<|start|>assistant<|channel|>analysis<|message|>")).toBe(true);

    const rendered = filled(entry.template, entry.prompt, new Date(2026, 11, 13));
    expect(rendered).toContain("Current date: 2026-12-13");
    expect(rendered).toContain(`<|start|>user<|message|>${entry.prompt}<|end|>`);
    expect(rendered).not.toContain("{date}");
    expect(rendered).not.toContain("{prompt}");
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 9.7 GB + 300 MB = 10,000 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("10,000 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("10,000 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});

describe("T2549: catalog model hf-granite-4.2-8b-thinking (IBM Granite 4.2 8B (thinking)) audit", () => {
  const MODEL_ID = "hf-granite-4.2-8b-thinking";
  const SIBLING_NO_THINKING_ID = "hf-granite-4.2-8b";
  const EXPECTED_DOWNLOAD = 9_345_613_952;
  const EXPECTED_CONVERTED = 9_900_000_000;
  const ORIGINAL_REPO = "ibm-granite/granite-4.2-8b";
  const GGUF_REPO = "ibm-granite/granite-4.2-8b-GGUF";
  const GGUF_REV = "93f3f6a8938ee922b784cf4e5b4203cd3428df8f";
  const VOCAB_REV = "f8de16cdcdbc6c779ca517604e050d82cc119e44";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("IBM Granite 4.2 8B (thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("granite");
    expect(entry.architecture).toBe("granite");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_NO_THINKING_ID]);
    expect(loadModelEntry(SIBLING_NO_THINKING_ID)).toBeDefined();

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("9.3 GB");
    expect(entry.note).toContain("9.9 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "granite-4.2-8b-Q8_0.gguf",
      vocabulary: {
        repo: ORIGINAL_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/granite-4.2-8b-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("IBM Granite 4.2 8B (thinking)");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("IBM Granite 4.2 8B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("ibm");
    expect(pickerMeta.familyId).toBe("granite");
  });

  it("configures Granite 4.2 special tokens, ChatML thinking template, and thinking budget", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options?.bos).toBe(100256);
    expect(entry.options?.stop_tokens).toEqual([100256, 100257, 100283]);
    expect(entry.options?.specials).toHaveLength(14);
    expect(entry.options?.specials).toEqual(
      expect.arrayContaining(["<|im_start|>", "<|im_end|>", "<think>", "</think>"]),
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe(
      "system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
    if (!entry.template) return;
    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toBe(
      `system\n<|im_end|>\n<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`,
    );
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 9.9 GB + 300 MB = 10,200 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("10,200 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("10,200 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});
