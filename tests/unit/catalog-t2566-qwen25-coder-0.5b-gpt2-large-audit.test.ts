// T2566: Audit & regression tests for catalog models `hf-qwen2.5-coder-0.5b-instruct`
// (Alibaba Qwen2.5 Coder 0.5B Instruct) and `hf-gpt2-large` (OpenAI GPT-2 large 774M) —
// split catalog consistency, Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 &
// Modified MIT license attribution, int8/int6 byte estimates, ChatML vs. base-LM
// tokenizer/template/generation config, and mobile/desktop device-fit & WebGPU buffer limits.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { QWEN25, QWEN3_OWN_BOS } from "../../src/models/formats.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, MODELS, sourceOf, sources } from "../../src/models/listed.ts";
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
const FOUR_GIB_BYTES = 4 * 1024 * 1024 * 1024;
const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const SHA_PATTERN = /^[0-9a-f]{40}$/;
const SAFE_FILENAME = /^[A-Za-z0-9._-]+$/;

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

describe("T2566: catalog model hf-qwen2.5-coder-0.5b-instruct (Alibaba Qwen2.5 Coder 0.5B Instruct) audit", () => {
  const MODEL_ID = "hf-qwen2.5-coder-0.5b-instruct";
  const EXPECTED_DOWNLOAD = 531_068_576;
  const EXPECTED_CONVERTED = 556_000_000;
  const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen2.5-Coder-0.5B-Instruct";
  const EXPECTED_GGUF_REPO = "bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF";
  const EXPECTED_GGUF_REV = "69a2c192eed24297fb09a34d8ba948b8624cc3e2";
  const EXPECTED_WEIGHTS = "Qwen2.5-Coder-0.5B-Instruct-Q8_0.gguf";
  const EXPECTED_LICENSE = "Apache License 2.0";

  const entry = loadModelEntry(MODEL_ID);
  const listed = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listed).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listed || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listed).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Alibaba Qwen2.5 Coder 0.5B Instruct");
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("qwen2.5");
    expect(entry.architecture).toBe("qwen2");
    expect(entry.params_b).toBe(0.5);
    expect(entry.context_length).toBe(32768);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`int8 ${Math.round(EXPECTED_CONVERTED / 1e6)} MB`);
    expect(entry.note).toContain("writes code");
  });

  it("pins valid Hugging Face GGUF repository, commit revision, and asset URL", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.names).toContain("Alibaba Qwen2.5 Coder 0.5B Instruct");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("Alibaba Qwen2.5 Coder 0.5B Instruct (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.familyId).toBe("qwen2.5");
  });

  it("configures Qwen2.5 BOS/stop tokens, sampling defaults, code prompt, and ChatML system template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(QWEN3_OWN_BOS);
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("Write a Python function that reverses a string.");
    expect(entry.placeholder).toContain("Write a Python function");

    expect(entry.template).toBe(QWEN25);
    if (!entry.template) return;
    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toBe(
      `<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`,
    );
    expect(rendered).not.toContain("{prompt}");
  });

  it("fits mobile and desktop memory tiers with int8/int6 sizing and mobile WebGPU buffer headroom", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      2,
    );

    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    expect(fits(entry, 1, true)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("Alibaba Qwen2.5 Coder 0.5B Instruct");
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);
    expect(exceedsMaxBuffer(entry, FOUR_GIB_BYTES)).toBe(false);

    const mobile2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile2gb.level).toBe("comfortable");
    expect(mobile2gb.bufferWarning).toBeUndefined();

    const mobile1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile1gb.level).toBe("heavy");
  });
});

describe("T2566: catalog model hf-gpt2-large (OpenAI GPT-2 large 774M) audit", () => {
  const MODEL_ID = "hf-gpt2-large";
  const EXPECTED_DOWNLOAD = 898_165_824;
  const EXPECTED_CONVERTED = 873_000_000;
  const EXPECTED_ORIGINAL_REPO = "openai-community/gpt2-large";
  const EXPECTED_GGUF_REPO = "mradermacher/gpt2-large-GGUF";
  const EXPECTED_GGUF_REV = "c83630987bcee4945f3e947b1977c70e6b2760a1";
  const EXPECTED_VOCAB_REV = "32b71b12589c2f8d625668d2335a01cac3249519";
  const EXPECTED_WEIGHTS = "gpt2-large.Q8_0.gguf";
  const EXPECTED_TOKENIZER = "tokenizer.json";
  const EXPECTED_LICENSE = "Modified MIT License";

  const entry = loadModelEntry(MODEL_ID);
  const listed = MODELS.find((m) => m.id === MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(listed).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !listed || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(listed).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("OpenAI GPT-2 large 774M");
    expect(entry.japanese).toBe(false);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("openai-gpt-2");
    expect(entry.architecture).toBe("gpt2");
    expect(entry.params_b).toBe(0.774);
    expect(entry.context_length).toBe(1024);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`int8 ${Math.round(EXPECTED_CONVERTED / 1e6)} MB`);
  });

  it("pins valid Hugging Face GGUF & vocabulary repositories, commit revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(entry.hf?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.vocabulary?.repo).toMatch(REPO_PATTERN);
    expect(entry.hf?.vocabulary?.revision).toMatch(SHA_PATTERN);
    expect(entry.hf?.weights).toMatch(SAFE_FILENAME);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(SAFE_FILENAME);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Modified MIT License attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.names).toContain("OpenAI GPT-2 large 774M");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("OpenAI GPT-2 large 774M (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.familyId).toBe("openai-gpt-2");
  });

  it("configures base-LM story continuation defaults with no chat template and empty options", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toContain("beginning of a story");
  });

  it("enforces 4 GB memory tier, int8/int6 sizing, and mobile WebGPU buffer boundary", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      2,
    );

    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("OpenAI GPT-2 large 774M");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, FOUR_GIB_BYTES)).toBe(false);

    const desktop4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: FOUR_GIB_BYTES,
    });
    expect(desktop4gb.level).toBe("comfortable");
    expect(desktop4gb.bufferWarning).toBeUndefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toBeDefined();

    const mobile1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile1gb.level).toBe("exceeds");
  });
});
