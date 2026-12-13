// T2553: Audit & regression tests for catalog models `hf-shisa-v2.1-unphi4-14b`
// (Shisa V2.1 unphi4 14B) and `hf-deepseek-r1-qwen-14b-japanese`
// (CyberAgent DeepSeek-R1 Distill Qwen 14B Japanese) — split catalog consistency,
// pinned Hugging Face Q4_K_M GGUF & vocabulary fetch URLs, MIT License attribution,
// blocks-kept (`loaded` / `rebuilt`) byte estimates, chat template/thinking/sampling
// config, and 16 GB tier (> 8 GiB weights/footprint) / Chrome & Firefox WebGPU limits.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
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
const EXPECTED_LICENSE = "MIT License";

interface TargetModelSpec {
  id: string;
  name: string;
  thinking: boolean;
  tags: readonly string[];
  notePrefix: string;
  download: number;
  downloadGbLabel: string;
  loaded: number;
  loadedGbLabel: string;
  totalMbLabel: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weights: string;
  vocabRev: string;
  makerId: string;
  family: string;
  architecture: string;
  paramsB: number;
  contextLength: number;
  options: {
    bos?: number;
    stop_tokens?: readonly number[];
  };
  template?: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
    thinking?: number;
  };
  prompt: string;
  placeholder: string;
}

const TARGET_MODELS: readonly TargetModelSpec[] = [
  {
    id: "hf-shisa-v2.1-unphi4-14b",
    name: "Shisa V2.1 unphi4 14B",
    thinking: false,
    tags: ["japanese", "gguf"],
    notePrefix: "answers instructions",
    download: 8_890_306_688,
    downloadGbLabel: "8.9 GB",
    loaded: 10_748_285_996,
    loadedGbLabel: "10.7 GB",
    totalMbLabel: "11,048 MB",
    originalRepo: "shisa-ai/shisa-v2.1-unphi4-14b",
    ggufRepo: "mradermacher/shisa-v2.1-unphi4-14b-GGUF",
    ggufRev: "3f3044899c094d10d71e4a2c51c85c77cd330633",
    weights: "shisa-v2.1-unphi4-14b.Q4_K_M.gguf",
    vocabRev: "fb2ae1891b6296fc2ecb4c2399912ef2caed4719",
    makerId: "shisa-ai",
    family: "shisa",
    architecture: "llama",
    paramsB: 14.0,
    contextLength: 8192,
    options: {
      bos: 100264,
      stop_tokens: [100257, 100265],
    },
    template: "user<|im_sep|>{prompt:trim}<|im_end|><|im_start|>assistant<|im_sep|>",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "これからの流行りを3つ挙げてください。",
    placeholder: "質問や指示を入力（例: 日本の首都は？）",
  },
  {
    id: "hf-deepseek-r1-qwen-14b-japanese",
    name: "CyberAgent DeepSeek-R1 Distill Qwen 14B Japanese",
    thinking: true,
    tags: ["japanese", "thinking", "gguf"],
    notePrefix: "thinks before it answers",
    download: 8_988_110_464,
    downloadGbLabel: "9.0 GB",
    loaded: 10_801_599_532,
    loadedGbLabel: "10.8 GB",
    totalMbLabel: "11,102 MB",
    originalRepo: "cyberagent/DeepSeek-R1-Distill-Qwen-14B-Japanese",
    ggufRepo: "mmnga/cyberagent-DeepSeek-R1-Distill-Qwen-14B-Japanese-gguf",
    ggufRev: "a8f469dc6c0da43dcb8fe8cc0d6702c7ea51733c",
    weights: "cyberagent-DeepSeek-R1-Distill-Qwen-14B-Japanese-Q4_K_M.gguf",
    vocabRev: "cc1ebcc1e37521c3f4f69145ce922ca8f01e4cd0",
    makerId: "cyberagent",
    family: "deepseek",
    architecture: "deepseek_v2",
    paramsB: 14.0,
    contextLength: 32768,
    options: {},
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
    prompt: "17 × 24 はいくつですか？考えてから答えてください。",
    placeholder: "質問や指示を入力（例: 日本の首都は？）",
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

describe.each(TARGET_MODELS)("T2553: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const raw = loadRawCatalogModel(spec.id);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === spec.id)).toBe(true);
    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(spec.thinking ? true : undefined);
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBeUndefined();
    expect(entry.loaded).toBe(spec.loaded);
    expect(entry.rebuilt).toBe(true);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe(spec.architecture);
    expect(entry.params_b).toBe(spec.paramsB);
    expect(entry.context_length).toBe(spec.contextLength);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(spec.thinking);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(spec.tags);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(spec.download);
    expect(raw.model.loaded).toBe(spec.loaded);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.thinks).toBe(spec.thinking ? true : undefined);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(spec.notePrefix);
    expect(entry.note).toContain("4-bit weights");
    expect(entry.note).toContain(`${spec.downloadGbLabel} (GGUF)`);
    expect(entry.note).toContain(spec.loadedGbLabel);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q4_K_M GGUF weights and tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weights,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRev,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/Q4_K_M\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRev}/tokenizer.json`,
    );
  });

  it("maintains consistent MIT License attribution across original repo, GGUF repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(spec.ggufRepo);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe(spec.makerId);
    expect(pickerMeta.familyId).toBe(spec.family);
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures blocks-kept conversion, tokenizer options, template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({ dtype: "int8", blocks: true });
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe(spec.prompt);
    expect(entry.placeholder).toBe(spec.placeholder);

    if (spec.template) {
      const rendered = filled(spec.template, `  ${spec.prompt}\n`);
      expect(rendered).toBe(
        `user<|im_sep|>${spec.prompt}<|im_end|><|im_start|>assistant<|im_sep|>`,
      );
      expect(rendered).not.toContain("{prompt");
    } else {
      expect(entry.generation.thinking).toBe(3584);
      expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    }
  });

  it("verifies fixed blocks-kept loaded footprint, 16 GB tier, and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Blocks-kept models report `loaded` bytes directly regardless of keeps/dtype override.
    expect(modelBytes(entry, true)).toBe(spec.loaded);
    expect(modelBytes(entry, false)).toBe(spec.loaded);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBe(spec.loaded);

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Explicit `conversion.dtype: "int8"` takes precedence in weightsFor() across all memory tiers.
    for (const memGb of [2, 4, 8, 16, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("int8");
      expect(weightsFor(entry, "6", memGb)).toBe("int8");
    }

    // ~10.7–10.8 GB loaded weights exceed 8 GiB, and total footprint (~11.0–11.1 GB) fits 16 GiB.
    expect(spec.loaded).toBeGreaterThan(8 * 1024 ** 3);
    expect(spec.loaded + PAGE_MEMORY).toBeLessThan(16 * 1024 ** 3);

    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(spec.totalMbLabel);
    }

    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain(spec.totalMbLabel);
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");

    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");

    const desktop16gb8gBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb8gBuf.level).toBe("heavy");
    expect(desktop16gb8gBuf.label).toBe("GPU buffer limit");
    expect(desktop16gb8gBuf.reason).toContain("maxBufferSize");

    const desktop16gb16gBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb16gBuf.level).toBe("comfortable");
    expect(desktop16gb16gBuf.bufferWarning).toBeUndefined();
  });
});
