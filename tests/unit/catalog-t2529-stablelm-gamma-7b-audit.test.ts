// T2529: Audit & regression tests for Stability AI Japanese StableLM Gamma 7B catalog models:
// - `hf-japanese-stablelm-instruct-gamma-7b` (Stability AI Japanese StableLM Instruct Gamma 7B)
// - `hf-japanese-stablelm-base-gamma-7b` (Stability AI Japanese StableLM Base Gamma 7B)
// Verifies split catalog consistency, pinned HF GGUF & SentencePiece resolve URLs,
// Apache License 2.0 attribution, byte estimates, template/generation config,
// and 64-bit desktop-only device compatibility.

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
const EXPECTED_CONVERTED_BYTES = 8_100_000_000;
const EXPECTED_LICENSE = "Apache License 2.0";

interface StableLmGammaSpec {
  readonly id: string;
  readonly name: string;
  readonly download: number;
  readonly originalRepo: string;
  readonly ggufRepo: string;
  readonly ggufRevision: string;
  readonly weights: string;
  readonly vocabRevision: string;
  readonly generation: {
    readonly steps: number;
    readonly temperature: number;
    readonly topp: number;
    readonly repetition_penalty: number;
  };
  readonly template?: string;
  readonly prompt: string;
  readonly placeholderSubstring: string;
}

const TARGET_MODELS: readonly StableLmGammaSpec[] = [
  {
    id: "hf-japanese-stablelm-instruct-gamma-7b",
    name: "Stability AI Japanese StableLM Instruct Gamma 7B",
    download: 7_695_857_856,
    originalRepo: "stabilityai/japanese-stablelm-instruct-gamma-7b",
    ggufRepo: "featherless-ai-quants/stabilityai-japanese-stablelm-instruct-gamma-7b-GGUF",
    ggufRevision: "91ce351b24bd0cf8cd4707d2b62bd20996364050",
    weights: "stabilityai-japanese-stablelm-instruct-gamma-7b-Q8_0.gguf",
    vocabRevision: "bb4590d461327a6d63f52a5cdbaa64cfceabbb4a",
    generation: {
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    },
    template:
      "以下は、タスクを説明する指示と、文脈のある入力の組み合わせです。要求を適切に満たす応答を書きなさい。\n\n### 指示: \n{prompt}\n\n### 応答: \n",
    prompt: "これからの流行りを3つ挙げてください。",
    placeholderSubstring: "日本の首都",
  },
  {
    id: "hf-japanese-stablelm-base-gamma-7b",
    name: "Stability AI Japanese StableLM Base Gamma 7B",
    download: 7_695_857_280,
    originalRepo: "stabilityai/japanese-stablelm-base-gamma-7b",
    ggufRepo: "mmnga/japanese-stablelm-base-gamma-7b-gguf",
    ggufRevision: "9d14a6b269fcb8190ec9c8b2a29803d24803f800",
    weights: "japanese-stablelm-base-gamma-7b-q8_0.gguf",
    vocabRevision: "ffc474da0e4f5dbb9db54e96a94a22c081fc7fbf",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "これからの流行りは",
    placeholderSubstring: "富士山",
  },
];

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

for (const spec of TARGET_MODELS) {
  describe(`T2529: catalog model ${spec.id} (${spec.name}) audit`, () => {
    const entry = loadModelEntry(spec.id);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === spec.id);
    const raw = loadRawCatalogModel(spec.id);

    it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
      expect(entry).toBeDefined();
      expect(indexItem).toBeDefined();
      if (!entry || !indexItem) return;

      expect(entryOf(spec.id)).toEqual(entry);
      expect(entry.id).toBe(spec.id);
      expect(entry.name).toBe(spec.name);
      expect(entry.japanese).toBe(true);
      expect(entry.group).toBe("hf");
      expect(indexItem.group).toBe("hf");
      expect(indexItem.japanese).toBe(true);
      expect(indexItem.thinking).toBe(false);
      expect(indexItem.vision).toBe(false);
      expect(indexItem.tags).toEqual(["japanese", "gguf"]);
      expect(indexItem.download).toBe(spec.download);
      expect(entry.download).toBe(spec.download);
      expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
      expect(indexItem.deviceClass).toBe("desktop-gpu");
      expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

      expect(entry.family).toBe("japanese-stablelm");
      expect(entry.architecture).toBe("stablelm");
      expect(entry.params_b).toBe(7.0);
      expect(entry.context_length).toBe(4096);

      // Source catalog/models.json stays in sync with generated index & recipes.
      expect(raw.model.name).toBe(entry.name);
      expect(raw.model.original).toBe(spec.originalRepo);
      expect(raw.model.download).toBe(spec.download);
      expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
      expect(raw.model.note).toBe(indexItem.note);
      expect(entry.note).toContain("7.7 GB");
      expect(entry.note).toContain("8.1 GB");
      expect(entry.note).toContain("desktop only");
      expect(entry.note).toContain("Chrome and Firefox");
    });

    it("resolves pinned Hugging Face Q8_0 GGUF weights and SentencePiece tokenizer URLs safely", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.checkpoint).toBeUndefined();
      expect(entry.url).toBeUndefined();
      expect(entry.original).toBe(spec.originalRepo);
      expect(entry.hf).toEqual({
        repo: spec.ggufRepo,
        revision: spec.ggufRevision,
        weights: spec.weights,
        vocabulary: {
          repo: spec.originalRepo,
          revision: spec.vocabRevision,
          tokenizer: "tokenizer.model",
        },
      });
      expect(sourceOf(entry)).toBe(spec.ggufRepo);

      // Both repos use owner/repo format and revisions are pinned 40-char lowercase SHA-1 hashes.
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
        `https://huggingface.co/${spec.ggufRepo}/resolve/${spec.ggufRevision}/${spec.weights}`,
      );
      expect(ggufUrl.protocol).toBe("https:");
      expect(ggufUrl.hostname).toBe("huggingface.co");
      expect(ggufUrl.pathname).toBe(
        `/${spec.ggufRepo}/resolve/${spec.ggufRevision}/${spec.weights}`,
      );

      const vocabUrl = new URL(
        `https://huggingface.co/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.model`,
      );
      expect(vocabUrl.protocol).toBe("https:");
      expect(vocabUrl.hostname).toBe("huggingface.co");
      expect(vocabUrl.pathname).toBe(
        `/${spec.originalRepo}/resolve/${spec.vocabRevision}/tokenizer.model`,
      );
    });

    it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      for (const repo of [spec.originalRepo, spec.ggufRepo]) {
        expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
        expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
        expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
        expect(NOTICES[repo]).toBeUndefined();
        expect(LICENSE_TEXTS[repo]).toBeUndefined();
      }

      const allSources = sources();
      const originalGroup = allSources.find((item) => item.repo === spec.originalRepo);
      expect(originalGroup).toBeDefined();
      expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
      expect(originalGroup?.names).toContain(spec.name);

      const ggufGroup = allSources.find((item) => item.repo === spec.ggufRepo);
      expect(ggufGroup).toBeDefined();
      expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
      expect(ggufGroup?.names).toContain(`${spec.name} (GGUF)`);

      const pickerMeta = normalizeModelMeta(entry);
      expect(pickerMeta.sourceRepo).toBe(spec.ggufRepo);
      expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
      expect(pickerMeta.makerId).toBe("stability-ai");
      expect(pickerMeta.familyId).toBe("japanese-stablelm");
    });

    it("configures SentencePiece vocabulary, generation defaults, and prompt/template handling", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.model");
      expect(entry.conversion).toEqual({});
      expect(entry.options).toEqual({});
      expect(entry.generation).toEqual(spec.generation);
      expect(entry.prompt).toBe(spec.prompt);
      expect(entry.placeholder).toContain(spec.placeholderSubstring);

      if (spec.template) {
        expect(entry.template).toBe(spec.template);
        const rendered = filled(spec.template, entry.prompt);
        expect(rendered).toContain(`### 指示: \n${entry.prompt}\n\n### 応答: \n`);
        expect(rendered).not.toContain("{prompt}");
      } else {
        expect(entry.template).toBeUndefined();
        expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
        expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
      }
    });

    it("requires 64-bit desktop browsers (>4 GiB int8), warns on <=4 GB RAM, and fits 16 GB desktop", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      // Download exceeds UNASKED_BYTES (500 MB), so page asks before starting fresh download.
      expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);

      // Converted int8 footprint is 8.1 GB (> 4 GiB); int6 scales cleanly by SIX_OF_EIGHT (~6.3 GB).
      expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
      expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
      expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
        EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
        0,
      );

      // 8.1 GB + 300 MB = 8,400 MB exceeds 4 GB half-RAM budget (2 GiB) -> auto-selects int6 and warns.
      expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
      for (const memGb of [1, 2, 4]) {
        expect(weightsFor(entry, null, memGb)).toBe("int6");
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb)).toContain("8,400 MB");
        expect(memoryWarning(entry, memGb)).toContain(`${memGb} GB`);
      }

      // Fits 8 GB (cap = 8 GiB = 8,590 MB >= 8,400 MB) and unknown memory devices without warnings.
      expect(weightsFor(entry, null, 8)).toBeUndefined();
      expect(weightsFor(entry, "6", 8)).toBe("int6");
      for (const memGb of [8, undefined]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(fits(entry, memGb, false)).toBe(true);
        expect(memoryWarning(entry, memGb)).toBe("");
      }

      // Exceeds both 4 GB mobile half-RAM AND 4 GiB 32-bit Wasm ceiling -> desktop only + Chrome and Firefox.
      expect(EXPECTED_CONVERTED_BYTES).toBeGreaterThan(2 ** 32);
      expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
      expect(requiredMemoryGb(entry)).toBe(8);

      // 8.1 GB exceeds mobile 683 MiB and 4 GiB WebGPU buffer ceilings, fits 8 GiB desktop adapter.
      const fourGiB = 4 * 1024 * 1024 * 1024;
      const eightGiB = 8 * 1024 * 1024 * 1024;
      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
      expect(exceedsMaxBuffer(entry, fourGiB)).toBe(true);
      expect(exceedsMaxBuffer(entry, eightGiB)).toBe(false);

      // Picker compatibility assessment using DeviceEnv.deviceMemory.
      const mobile4Gb = assessCompatibility(entry, {
        deviceMemory: 4,
        hasWebGpu: true,
        maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
      });
      expect(mobile4Gb.level).toBe("exceeds");
      expect(mobile4Gb.bufferWarning).toBeDefined();
      expect(mobile4Gb.alternativeId).toBeDefined();

      const desktop16Gb = assessCompatibility(entry, {
        deviceMemory: 16,
        hasWebGpu: true,
        maxBufferSize: eightGiB,
      });
      expect(desktop16Gb.level).toBe("comfortable");
    });
  });
}
