// T2544: Audit & regression tests for catalog models `hf-qwen3-swallow-8b`
// (Science Tokyo Qwen3 Swallow 8B RL (no thinking)) and
// `hf-qwen3-swallow-8b-sft-thinking` (Science Tokyo Qwen3 Swallow 8B SFT (thinking)) —
// split catalog consistency, pinned Hugging Face GGUF & vocabulary fetch URLs,
// Apache License 2.0 attribution, byte estimates, ChatML thinking/no-thinking
// template & tokenizer config, shared weights pairing, and 16 GB desktop /
// Chrome-Firefox memory & WebGPU maxBufferSize limits.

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
const EXPECTED_DOWNLOAD = 8_709_519_968;
const EXPECTED_CONVERTED = 9_200_000_000;
const EXPECTED_TOTAL_MB_LABEL = "9,500 MB";

interface ModelAuditSpec {
  id: string;
  name: string;
  thinking: boolean;
  tags: readonly string[];
  noteLead: string;
  originalRepo: string;
  ggufRepo: string;
  ggufRev: string;
  weights: string;
  vocab: {
    repo: string;
    revision: string;
    tokenizer: string;
  };
  shares: readonly [string, string];
  siblingId: string;
  template: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
    thinking?: number;
  };
}

const TARGET_MODELS: readonly ModelAuditSpec[] = [
  {
    id: "hf-qwen3-swallow-8b",
    name: "Science Tokyo Qwen3 Swallow 8B RL (no thinking)",
    thinking: false,
    tags: ["japanese", "gguf"],
    noteLead: "answers at once",
    originalRepo: "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2",
    ggufRepo: "mmnga-o/Qwen3-Swallow-8B-RL-v0.2-gguf",
    ggufRev: "3fc755c6ab3780ebad6671130fc1b630bbd1575b",
    weights: "Qwen3-Swallow-8B-RL-v0.2-Q8_0.gguf",
    vocab: {
      repo: "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2",
      revision: "9218f4843b6f93369a0b0999d8f58d61487ea71c",
      tokenizer: "tokenizer.json",
    },
    shares: ["hf-qwen3-swallow-8b-thinking", "hf-qwen3-swallow-8b"],
    siblingId: "hf-qwen3-swallow-8b-thinking",
    template:
      "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
    },
  },
  {
    id: "hf-qwen3-swallow-8b-sft-thinking",
    name: "Science Tokyo Qwen3 Swallow 8B SFT (thinking)",
    thinking: true,
    tags: ["japanese", "thinking", "gguf"],
    noteLead: "thinks before it answers",
    originalRepo: "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2",
    ggufRepo: "mmnga-o/Qwen3-Swallow-8B-SFT-v0.2-gguf",
    ggufRev: "70d77c73962e9e7571ee3c4f25324f270fcdbe53",
    weights: "Qwen3-Swallow-8B-SFT-v0.2-Q8_0.gguf",
    vocab: {
      repo: "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2",
      revision: "496cd5558fef4af1d426e96327d7a74681063280",
      tokenizer: "tokenizer.json",
    },
    shares: ["hf-qwen3-swallow-8b-sft-thinking", "hf-qwen3-swallow-8b-sft"],
    siblingId: "hf-qwen3-swallow-8b-sft",
    template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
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

describe.each(TARGET_MODELS)("T2544: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(entry.original).toBe(spec.originalRepo);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.thinks).toBe(spec.thinking ? true : undefined);
    expect(entry.shares).toEqual(spec.shares);

    const sibling = loadModelEntry(spec.siblingId);
    expect(sibling).toBeDefined();
    expect(sibling?.shares).toEqual(spec.shares);
    expect(sibling?.hf).toEqual(entry.hf);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(spec.thinking);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(spec.tags);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(spec.originalRepo);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(spec.noteLead);
    expect(entry.note).toContain("8.7 GB (GGUF)");
    expect(entry.note).toContain("int8 9.2 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face GGUF weights and external vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: spec.ggufRepo,
      revision: spec.ggufRev,
      weights: spec.weights,
      vocabulary: spec.vocab,
    });
    expect(sourceOf(entry)).toBe(spec.ggufRepo);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);

    const weightsUrl = new URL(
      `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${spec.ggufRepo}/resolve/${spec.ggufRev}/${spec.weights}`,
    );

    expect(entry.hf?.vocabulary?.repo).toBe(spec.originalRepo);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const vocabUrl = new URL(
      `https://huggingface.co/${spec.vocab.repo}/resolve/${spec.vocab.revision}/${spec.vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${spec.vocab.repo}/resolve/${spec.vocab.revision}/${spec.vocab.tokenizer}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across both repos and sources()", () => {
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
    expect(pickerMeta.makerId).toBe("science-tokyo");
    expect(pickerMeta.familyId).toBe("qwen3");
  });

  it("configures Qwen3 ChatML template, BOS/stop tokens, and thinking/no-thinking sampling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
    });
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain(`<|im_start|>user\n${entry.prompt}<|im_end|>`);
    expect(rendered).toContain("<|im_start|>assistant\n");
    if (spec.thinking) {
      expect(rendered.endsWith("<|im_start|>assistant\n")).toBe(true);
      expect(rendered).not.toContain("<think>");
    } else {
      expect(rendered.endsWith("<think>\n\n</think>\n\n")).toBe(true);
    }
  });

  it("verifies download confirmation, 16 GB desktop/Chrome-Firefox tier, and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Total footprint (9,500 MB) exceeds 8 GiB (8,589 MB), so <=8 GB warns and 16 GB fits.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4, 8]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(EXPECTED_TOTAL_MB_LABEL);
    }
    for (const lowGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }
    for (const memGb of [8, 16, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    for (const okGb of [16, undefined]) {
      expect(fits(entry, okGb, true)).toBe(true);
      expect(fits(entry, okGb, false)).toBe(true);
      expect(memoryWarning(entry, okGb)).toBe("");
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

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 16 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
  });
});
