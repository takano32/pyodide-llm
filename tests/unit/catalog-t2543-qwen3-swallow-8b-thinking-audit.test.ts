// T2543: Audit & regression tests for catalog models `hf-qwen3-8b` (Alibaba Qwen3 8B (no thinking))
// and `hf-qwen3-swallow-8b-thinking` (Science Tokyo Qwen3 Swallow 8B RL (thinking)) — split catalog
// consistency, pinned Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 license attribution,
// byte estimates, Qwen3 ChatML thinking/no-thinking template & cache-sharing config, and 16 GB tier
// (> 8 GiB weights/footprint) / Chrome & Firefox WebGPU buffer compatibility.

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
import { CHATML } from "../../src/models/formats.ts";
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
const EXPECTED_LICENSE = "Apache License 2.0";

interface TargetModelSpec {
  id: string;
  siblingId: string;
  shares: readonly [string, string];
  name: string;
  thinking: boolean;
  tags: readonly string[];
  notePrefix: string;
  download: number;
  converted: number;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weights: string;
  vocabRev: string;
  makerId: string;
  options: {
    bos: number;
    stop_tokens: readonly number[];
  };
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
    thinking?: number;
  };
  template: string;
}

const TARGET_MODELS: readonly TargetModelSpec[] = [
  {
    id: "hf-qwen3-8b",
    siblingId: "hf-qwen3-8b-thinking",
    shares: ["hf-qwen3-8b-thinking", "hf-qwen3-8b"],
    name: "Alibaba Qwen3 8B (no thinking)",
    thinking: false,
    tags: ["japanese", "gguf"],
    notePrefix: "answers at once",
    download: 8_709_518_112,
    converted: 9_200_000_000,
    originalRepo: "Qwen/Qwen3-8B",
    ggufRepo: "Qwen/Qwen3-8B-GGUF",
    ggufRev: "7c41481f57cb95916b40956ab2f0b139b296d974",
    weights: "Qwen3-8B-Q8_0.gguf",
    vocabRev: "b968826d9c46dd6066d109eabc6255188de91218",
    makerId: "alibaba",
    options: {
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    },
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
    },
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  },
  {
    id: "hf-qwen3-swallow-8b-thinking",
    siblingId: "hf-qwen3-swallow-8b",
    shares: ["hf-qwen3-swallow-8b-thinking", "hf-qwen3-swallow-8b"],
    name: "Science Tokyo Qwen3 Swallow 8B RL (thinking)",
    thinking: true,
    tags: ["japanese", "thinking", "gguf"],
    notePrefix: "thinks before it answers",
    download: 8_709_519_968,
    converted: 9_200_000_000,
    originalRepo: "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2",
    ggufRepo: "mmnga-o/Qwen3-Swallow-8B-RL-v0.2-gguf",
    ggufRev: "3fc755c6ab3780ebad6671130fc1b630bbd1575b",
    weights: "Qwen3-Swallow-8B-RL-v0.2-Q8_0.gguf",
    vocabRev: "9218f4843b6f93369a0b0999d8f58d61487ea71c",
    makerId: "science-tokyo",
    options: {
      bos: 151643,
      stop_tokens: [151643, 151645],
    },
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
    template: CHATML,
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

describe.each(TARGET_MODELS)("T2543: catalog model $id ($name) audit", (spec) => {
  const entry = loadModelEntry(spec.id);
  const sibling = loadModelEntry(spec.siblingId);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
  const raw = loadRawCatalogModel(spec.id);

  it("matches across catalog/models.json, split generated artifacts, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !sibling || !indexItem) return;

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
    expect(entry.converted).toBe(spec.converted);
    expect(entry.shares).toEqual(spec.shares);
    expect(sibling.hf).toEqual(entry.hf);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(40960);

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
    expect(raw.model.converted).toBe(spec.converted);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.thinks).toBe(spec.thinking ? true : undefined);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(spec.notePrefix);
    expect(entry.note).toContain("8.7 GB (GGUF)");
    expect(entry.note).toContain("int8 9.2 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and tokenizer.json fetch URLs", () => {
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
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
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

  it("maintains consistent Apache License 2.0 attribution across original repo, GGUF repo, and sources()", () => {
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
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Qwen3 BOS/stop tokens, thinking/no-thinking ChatML template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(spec.options);
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain(entry.prompt);
    expect(rendered).not.toContain("{prompt}");
    if (spec.thinking) {
      expect(entry.generation.thinking).toBe(3584);
      expect(rendered).not.toContain("</think>");
    } else {
      expect(entry.generation.thinking).toBeUndefined();
      expect(rendered.endsWith("<think>\n\n</think>\n\n")).toBe(true);
    }
  });

  it("verifies download confirmation, 16 GB tier (> 8 GiB weights/footprint), and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(spec.converted);
    expect(modelBytes(entry, false)).toBe(spec.converted);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      spec.converted * SIX_OF_EIGHT,
      0,
    );

    expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // 9,200 MB weights alone exceed 8 GiB (8,589,934,592 B), and total footprint is 9,500 MB (< 16 GiB).
    expect(spec.converted).toBeGreaterThan(8 * 1024 ** 3);
    expect(spec.converted + PAGE_MEMORY).toBe(9_500_000_000);
    expect(spec.converted + PAGE_MEMORY).toBeLessThan(16 * 1024 ** 3);

    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain("9,500 MB");
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }

    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("9,500 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(weightsFor(entry, null, 8)).toBeUndefined();

    for (const memGb of [16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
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
