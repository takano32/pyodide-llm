// T2542: Audit & regression tests for catalog models `hf-cat-thinking-8b`
// (CyberAgent CAT-Thinking 8B) and `hf-qwen3-8b-thinking` (Alibaba Qwen3 8B (thinking)) —
// split catalog consistency, pinned Hugging Face GGUF & vocabulary URLs, Apache 2.0 license
// attribution, thinking template/tokenizer config, and 16 GB desktop-only device compatibility.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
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

interface Thinking8bSpec {
  readonly id: string;
  readonly name: string;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weightsFile: string;
  readonly vocabRevision: string;
  readonly download: number;
  readonly converted: number;
  readonly family: string;
  readonly makerId: string;
  readonly contextLength: number;
  readonly options: Record<string, unknown>;
  readonly generation: Record<string, unknown>;
  readonly template: string | undefined;
  readonly shares: readonly string[] | undefined;
}

const SPECS: readonly Thinking8bSpec[] = [
  {
    id: "hf-cat-thinking-8b",
    name: "CyberAgent CAT-Thinking 8B",
    originalRepo: "cyberagent/CAT-Thinking-8B",
    ggufRepo: "mmnga-o/CAT-Thinking-8B-gguf",
    ggufRevision: "d1747e658749aa7a67858914f0a60a2364172c2b",
    weightsFile: "CAT-Thinking-8B-Q8_0.gguf",
    vocabRevision: "0337f7bcf8d5e6dc08610e205bfe01d566e17669",
    download: 8_709_518_944,
    converted: 9_200_000_000,
    family: "cat-thinking",
    makerId: "cyberagent",
    contextLength: 32768,
    options: {
      stop_tokens: [151643, 151645],
    },
    generation: {
      steps: 0,
      temperature: 0.8,
      topp: 0.95,
      repetition_penalty: 1.05,
      thinking: 3584,
    },
    template: undefined,
    shares: undefined,
  },
  {
    id: "hf-qwen3-8b-thinking",
    name: "Alibaba Qwen3 8B (thinking)",
    originalRepo: "Qwen/Qwen3-8B",
    ggufRepo: "Qwen/Qwen3-8B-GGUF",
    ggufRevision: "7c41481f57cb95916b40956ab2f0b139b296d974",
    weightsFile: "Qwen3-8B-Q8_0.gguf",
    vocabRevision: "b968826d9c46dd6066d109eabc6255188de91218",
    download: 8_709_518_112,
    converted: 9_200_000_000,
    family: "qwen3",
    makerId: "alibaba",
    contextLength: 40960,
    options: {
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    },
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    shares: ["hf-qwen3-8b-thinking", "hf-qwen3-8b"],
  },
];

const EXPECTED_LICENSE = "Apache License 2.0";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(
    readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"),
  );
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

const rawCatalog = readRawCatalog();

describe.each(SPECS)("T2542: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const recipe = CATALOG_RECIPES.recipes[spec.id];
  const rawModel = rawCatalog.models.find((m) => m.id === spec.id);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(spec.id)).toEqual(entry);
    expect(entry.id).toBe(spec.id);
    expect(entry.name).toBe(spec.name);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(spec.download);
    expect(entry.converted).toBe(spec.converted);
    expect(entry.family).toBe(spec.family);
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(spec.contextLength);
    expect(entry.shares).toEqual(spec.shares);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    expect(indexItem.name).toBe(spec.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(spec.download);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(rawModel.name).toBe(spec.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.thinks).toBe(true);
    expect(rawModel.original).toBe(spec.originalRepo);
    expect(rawModel.download).toBe(spec.download);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe(spec.family);
    expect(rawModel.architecture).toBe("qwen3");
    expect(rawModel.params_b).toBe(8.0);
    expect(rawModel.context_length).toBe(spec.contextLength);
    expect(rawModel.note).toBe(indexItem.note);

    expect((spec.download / 1e9).toFixed(1)).toBe("8.7");
    expect((spec.converted / 1e9).toFixed(1)).toBe("9.2");
    expect(entry.note).toContain("8.7 GB (GGUF)");
    expect(entry.note).toContain("int8 9.2 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and separate tokenizer.json fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRevision,
      weights: spec.weightsFile,
      vocabulary: {
        repo: spec.originalRepo,
        revision: spec.vocabRevision,
        tokenizer: "tokenizer.json",
      },
    });
    if (!entry.hf || !entry.hf.vocabulary) return;

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(sourceOf(entry)).toBe(spec.ggufRepo);
    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRevision}/${spec.weightsFile}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [spec.originalRepo, spec.ggufRepo]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(rawCatalog.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel = repo === spec.ggufRepo ? `${spec.name} (GGUF)` : spec.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(spec.ggufRepo);
    expect(meta.license).toBe(EXPECTED_LICENSE);
    expect(meta.makerId).toBe(spec.makerId);
    expect(meta.familyId).toBe(spec.family);
  });

  it("configures Qwen3 thinking tokenizer options, sampling budget, and prompt template handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.generation.thinking).toBe(3584);
    expect(entry.generation.thinking).toBeLessThan(spec.contextLength);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(entry.template).toBe(spec.template);

    if (spec.template) {
      expect(filled(spec.template, entry.prompt)).toBe(
        `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`,
      );
    } else {
      expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    }
  });

  it("enforces download confirmation, 16 GB memory tier, and > 8 GiB WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(spec.converted).toBeGreaterThan(8 * 2 ** 30);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, "6", 16)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 9,200 MB + 300 MB = 9,500 MB > 8 GiB: warns on <= 8 GB, fits 16 GB+.
    expect(spec.converted + PAGE_MEMORY).toBe(9_500_000_000);
    for (const memGb of [1, 2, 4, 8]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(spec.name);
      expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
    }
    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 16 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.requiredMemoryGb).toBe(16);

    const desktop16gb8gBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb8gBuf.level).toBe("heavy");
    expect(desktop16gb8gBuf.label).toBe("GPU buffer limit");
    expect(desktop16gb8gBuf.reason).toContain("maxBufferSize");

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("heavy");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
    expect(mobile4gb.alternativeName).toBeDefined();
  });
});

describe("T2542: cross-model & sibling invariants for hf-cat-thinking-8b and hf-qwen3-8b-thinking", () => {
  it("verifies Qwen3 8B thinking shares HF weights with non-thinking sibling while CAT-Thinking 8B is standalone", () => {
    const catThinking = loadModelEntry("hf-cat-thinking-8b");
    const qwenThinking = loadModelEntry("hf-qwen3-8b-thinking");
    const qwenNoThinking = loadModelEntry("hf-qwen3-8b");
    expect(catThinking).toBeDefined();
    expect(qwenThinking).toBeDefined();
    expect(qwenNoThinking).toBeDefined();
    if (!catThinking || !qwenThinking || !qwenNoThinking) return;

    expect(catThinking.shares).toBeUndefined();
    expect(qwenThinking.hf).toEqual(qwenNoThinking.hf);
    expect(qwenThinking.template).not.toContain("<think>");
    expect(qwenNoThinking.template).toContain("<think>\n\n</think>");
  });
});
