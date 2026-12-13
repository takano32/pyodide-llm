// T2554: Audit & regression tests for catalog models
// `hf-abeja-qwen3-14b-agentic-thinking` (ABEJA Qwen3 14B Agentic 256k v0.1 (thinking))
// and `hf-abeja-qwen3-14b-agentic` (ABEJA Qwen3 14B Agentic 256k v0.1 (no thinking)) —
// split catalog consistency, pinned Hugging Face Q4_K_M GGUF & vocabulary fetch URLs,
// Apache License 2.0 attribution, block-kept `loaded` byte estimates (`blocks: true`),
// Qwen3 ChatML BOS-prefixed template & thinking/no-thinking sampling config, shared
// weights pairing, and 16 GB desktop / Chrome-Firefox memory & WebGPU maxBufferSize limits.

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
const EXPECTED_LICENSE = "Apache License 2.0";
const EXPECTED_ORIGINAL_REPO = "abeja/ABEJA-Qwen3-14B-Agentic-256k-v0.1";
const EXPECTED_GGUF_REPO = "mmnga-o/ABEJA-Qwen3-14B-Agentic-256k-v0.1-gguf";
const EXPECTED_GGUF_REV = "4bda31b7b9c3c7b170e06d98fcff28dd16d8a8dc";
const EXPECTED_WEIGHTS = "ABEJA-Qwen3-14B-Agentic-256k-v0.1-Q4_K_M.gguf";
const EXPECTED_VOCAB = {
  repo: EXPECTED_ORIGINAL_REPO,
  revision: "c18c202ab2deefede0e50eabb8f3ede832eb9cdb",
  tokenizer: "tokenizer.json",
} as const;
const EXPECTED_DOWNLOAD = 9_001_753_696;
const EXPECTED_LOADED = 10_869_609_516;
const EXPECTED_TOTAL_MB_LABEL = "11,170 MB";
const EXPECTED_SHARES: readonly [string, string] = [
  "hf-abeja-qwen3-14b-agentic-thinking",
  "hf-abeja-qwen3-14b-agentic",
];

interface ModelAuditSpec {
  id: string;
  name: string;
  thinking: boolean;
  tags: readonly string[];
  noteLead: string;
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
    id: "hf-abeja-qwen3-14b-agentic-thinking",
    name: "ABEJA Qwen3 14B Agentic 256k v0.1 (thinking)",
    thinking: true,
    tags: ["japanese", "thinking", "gguf"],
    noteLead: "thinks before it answers",
    siblingId: "hf-abeja-qwen3-14b-agentic",
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    generation: {
      steps: 0,
      temperature: 0.6,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    },
  },
  {
    id: "hf-abeja-qwen3-14b-agentic",
    name: "ABEJA Qwen3 14B Agentic 256k v0.1 (no thinking)",
    thinking: false,
    tags: ["japanese", "gguf"],
    noteLead: "answers at once",
    siblingId: "hf-abeja-qwen3-14b-agentic-thinking",
    template: "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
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

describe.each(TARGET_MODELS)("T2554: catalog model $id ($name) audit", (spec) => {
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
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.converted).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.family).toBe("qwen3");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(14.0);
    expect(entry.context_length).toBe(40960);
    expect(entry.thinks).toBe(spec.thinking ? true : undefined);
    expect(entry.shares).toEqual(EXPECTED_SHARES);

    const sibling = loadModelEntry(spec.siblingId);
    expect(sibling).toBeDefined();
    expect(sibling?.shares).toEqual(EXPECTED_SHARES);
    expect(sibling?.hf).toEqual(entry.hf);
    expect(sibling?.conversion).toEqual(entry.conversion);
    expect(sibling?.options).toEqual(entry.options);
    expect(sibling?.loaded).toBe(entry.loaded);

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
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(spec.noteLead);
    expect(entry.note).toContain("4-bit weights");
    expect(entry.note).toContain("9.0 GB (GGUF)");
    expect(entry.note).toContain("10.9 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q4_K_M GGUF weights and external vocabulary fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: EXPECTED_VOCAB,
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/Q4_K_M\.gguf$/);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    expect(entry.hf?.vocabulary?.repo).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_VOCAB.repo}/resolve/${EXPECTED_VOCAB.revision}/${EXPECTED_VOCAB.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB.repo}/resolve/${EXPECTED_VOCAB.revision}/${EXPECTED_VOCAB.tokenizer}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across both repos and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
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
      const expectedLabel = repo === EXPECTED_GGUF_REPO ? `${spec.name} (GGUF)` : spec.name;
      expect(grouped?.names).toContain(expectedLabel);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.familyId).toBe("qwen3");
  });

  it("configures block-kept conversion, BOS=151644 ChatML template, and thinking/no-thinking sampling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
    });
    expect(entry.generation).toEqual(spec.generation);
    expect(entry.template).toBe(spec.template);
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    // BOS token 151644 emits `<|im_start|>`, so the template begins directly with `user\n`.
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered.startsWith(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`)).toBe(
      true,
    );
    if (spec.thinking) {
      expect(rendered.endsWith("<|im_start|>assistant\n")).toBe(true);
      expect(rendered).not.toContain("<think>");
    } else {
      expect(rendered.endsWith("<think>\n\n</think>\n\n")).toBe(true);
    }
  });

  it("verifies fixed block-kept memory bytes, 16 GB desktop/Chrome-Firefox tier, and WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // `loaded` is fixed for block-kept GGUF weights and is not rescaled by `?bits=6`.
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBe(EXPECTED_LOADED);

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Explicit `conversion.dtype: "int8"` pins weightsFor() across all deviceMemory tiers.
    for (const memGb of [1, 2, 4, 8, 16, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("int8");
      expect(weightsFor(entry, "6", memGb)).toBe("int8");
    }

    // Total footprint (11,170 MB) exceeds 8 GiB (8,589 MB), so <=8 GB warns and 16 GB fits.
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(8 * 1024 ** 3);
    for (const lowGb of [1, 2, 4, 8]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain(EXPECTED_TOTAL_MB_LABEL);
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
