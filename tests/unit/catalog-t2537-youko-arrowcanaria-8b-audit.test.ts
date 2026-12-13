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
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"));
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

interface EightBAuditSpec {
  id: string;
  name: string;
  weightsRepo: string;
  weightsRev: string;
  weightsFile: string;
  originalRepo: string;
  vocabRev: string;
  tokenizerFile: string;
  download: number;
  converted: number;
  license: string;
  makerId: string;
  familyId: string;
  generation: {
    steps: number;
    temperature: number;
    topp: number;
    repetition_penalty: number;
  };
  prompt: string;
  placeholderSnippet: string;
}

const SPECS: readonly EightBAuditSpec[] = [
  {
    id: "hf-llama-3-youko-8b",
    name: "rinna Llama 3 Youko 8B",
    weightsRepo: "mradermacher/llama-3-youko-8b-GGUF",
    weightsRev: "22d2d9dc444414874ab405308c0d99a5f631dcc3",
    weightsFile: "llama-3-youko-8b.Q8_0.gguf",
    originalRepo: "rinna/llama-3-youko-8b",
    vocabRev: "6af890bc6294b8f311e25a1462fcd38554d95b8e",
    tokenizerFile: "tokenizer.json",
    download: 8_540_770_592,
    converted: 9_000_000_000,
    license: "Meta Llama 3 Community License",
    makerId: "rinna",
    familyId: "llama-3",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    prompt: "これからの流行りは",
    placeholderSnippet: "富士山",
  },
  {
    id: "hf-arrowcanaria-llama-8b-rl",
    name: "DataPilot ArrowCanaria Llama 8B RL v0.1",
    weightsRepo: "mradermacher/ArrowCanaria-Llama-8B-RL-v0.1-GGUF",
    weightsRev: "ec04d0610d5ef9a7d6c2e01e814023db6b3e7b9d",
    weightsFile: "ArrowCanaria-Llama-8B-RL-v0.1.Q8_0.gguf",
    originalRepo: "DataPilot/ArrowCanaria-Llama-8B-RL-v0.1",
    vocabRev: "2b487b422b5a30dbe5f4127cd6b60a15d25ad226",
    tokenizerFile: "tokenizer.json",
    download: 8_540_772_256,
    converted: 9_000_000_000,
    license: "Llama 3.1 Community License and Gemma Terms of Use",
    makerId: "datapilot",
    familyId: "arrowcanaria",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.05,
    },
    prompt: "最近ちょっと疲れてるんだよね。何かリフレッシュできる方法ない？",
    placeholderSnippet: "日本の首都",
  },
];

describe("T2537: catalog audit for hf-llama-3-youko-8b and hf-arrowcanaria-llama-8b-rl", () => {
  for (const spec of SPECS) {
    describe(`${spec.id} (${spec.name})`, () => {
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
        expect(entry.download).toBe(spec.download);
        expect(entry.converted).toBe(spec.converted);
        expect(entry.family).toBe(spec.familyId);
        expect(entry.architecture).toBe("llama");
        expect(entry.params_b).toBe(8.0);
        expect(entry.context_length).toBe(8192);
        expect(entry.checkpoint).toBeUndefined();
        expect(entry.url).toBeUndefined();

        // Index metadata mirrors source catalog, GGUF tag, and desktop-gpu device class.
        expect(indexItem.name).toBe(entry.name);
        expect(indexItem.group).toBe("hf");
        expect(indexItem.japanese).toBe(true);
        expect(indexItem.thinking).toBe(false);
        expect(indexItem.vision).toBe(false);
        expect(indexItem.download).toBe(spec.download);
        expect(indexItem.tags).toEqual(["japanese", "gguf"]);
        expect(indexItem.deviceClass).toBe("desktop-gpu");
        expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

        // Raw catalog matches generated recipe fields verbatim.
        expect(rawModel.name).toBe(entry.name);
        expect(rawModel.group).toBe("hf");
        expect(rawModel.original).toBe(spec.originalRepo);
        expect(rawModel.download).toBe(spec.download);
        expect(rawModel.converted).toBe(recipe.converted);
        expect(rawModel.family).toBe(spec.familyId);
        expect(rawModel.architecture).toBe("llama");
        expect(rawModel.params_b).toBe(8.0);
        expect(rawModel.context_length).toBe(8192);
        expect(rawModel.note).toBe(indexItem.note);

        // Displayed GB sizes and desktop/64-bit browser hints align with 8.5 GB download and 9.0 GB int8.
        expect((spec.download / 1e9).toFixed(1)).toBe("8.5");
        expect((spec.converted / 1e9).toFixed(1)).toBe("9.0");
        expect(entry.note).toContain("8.5 GB (GGUF)");
        expect(entry.note).toContain("int8 9.0 GB");
        expect(entry.note).toContain("desktop only");
        expect(entry.note).toContain("Chrome and Firefox");
      });

      it("uses pinned GGUF and vocabulary Hugging Face repos, 40-char commit SHAs, and valid HTTPS resolve URLs", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        expect(entry.hf).toEqual({
          repo: spec.weightsRepo,
          revision: spec.weightsRev,
          weights: spec.weightsFile,
          vocabulary: {
            repo: spec.originalRepo,
            revision: spec.vocabRev,
            tokenizer: spec.tokenizerFile,
          },
        });
        if (!entry.hf || !entry.hf.vocabulary) return;

        expect(sourceOf(entry)).toBe(spec.weightsRepo);
        expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
        expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
        expect(entry.hf.vocabulary.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
        expect(entry.hf.vocabulary.revision).toMatch(/^[0-9a-f]{40}$/);

        const safeFilename = /^[A-Za-z0-9._-]+$/;
        expect(entry.hf.weights).toMatch(safeFilename);
        expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

        const weightsUrl = new URL(
          `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
        );
        expect(weightsUrl.protocol).toBe("https:");
        expect(weightsUrl.hostname).toBe("huggingface.co");
        expect(weightsUrl.pathname).toBe(
          `/${spec.weightsRepo}/resolve/${spec.weightsRev}/${spec.weightsFile}`,
        );

        const vocabUrl = new URL(
          `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
        );
        expect(vocabUrl.protocol).toBe("https:");
        expect(vocabUrl.hostname).toBe("huggingface.co");
        expect(vocabUrl.pathname).toBe(
          `/${spec.originalRepo}/resolve/${spec.vocabRev}/${spec.tokenizerFile}`,
        );
      });

      it("declares consistent license attribution for both repos and picker metadata", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        const allSources = sources();
        for (const repo of [spec.weightsRepo, spec.originalRepo]) {
          expect(LICENSES[repo]).toBe(spec.license);
          expect(CATALOG_RECIPES.licenses[repo]).toBe(spec.license);
          expect(rawCatalog.licenses[repo]).toBe(spec.license);
          expect(NOTICES[repo]).toBeUndefined();
          expect(LICENSE_TEXTS[repo]).toBeUndefined();

          const credit = allSources.find((s) => s.repo === repo);
          expect(credit).toBeDefined();
          expect(credit?.license).toBe(spec.license);
          const expectedLabel =
            repo === spec.weightsRepo ? `${entry.name} (GGUF)` : entry.name;
          expect(credit?.names).toContain(expectedLabel);
        }

        const meta = normalizeModelMeta(entry);
        expect(meta.sourceRepo).toBe(spec.weightsRepo);
        expect(meta.license).toBe(spec.license);
        expect(meta.makerId).toBe(spec.makerId);
        expect(meta.familyId).toBe(spec.familyId);
      });

      it("configures tokenizer.json, Japanese sampling defaults, and passthrough prompt handling", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
        expect(entry.conversion).toEqual({});
        expect(entry.options).toEqual({});
        expect(entry.generation).toEqual(spec.generation);
        expect(entry.prompt).toBe(spec.prompt);
        expect(entry.placeholder).toContain(spec.placeholderSnippet);
        expect(entry.template).toBeUndefined();

        expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
        expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
      });

      it("enforces download prompt, 16 GB desktop-only + 64-bit browser tier, and >8 GiB WebGPU buffer guard", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        // 8.54 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
        expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
        expect(asksBefore(entry)).toBe(true);

        // Loaded int8 footprint is 9.0 GB regardless of OPFS persistence.
        expect(modelBytes(entry, true)).toBe(spec.converted);
        expect(modelBytes(entry, false)).toBe(spec.converted);

        // 9,000 MB + 300 MB PAGE_MEMORY = 9,300 MB > 8 GiB -> warns on 1/2/4/8 GB.
        expect(spec.converted + PAGE_MEMORY).toBe(9_300_000_000);
        for (const memGb of [1, 2, 4]) {
          expect(fits(entry, memGb, true)).toBe(false);
          expect(memoryWarning(entry, memGb)).toContain("9,300 MB");
          expect(weightsFor(entry, null, memGb)).toBe("int6");
        }
        expect(fits(entry, 8, true)).toBe(false);
        expect(memoryWarning(entry, 8)).toContain("9,300 MB");
        expect(memoryWarning(entry, 8)).toContain("8 GB or more");
        expect(weightsFor(entry, null, 8)).toBeUndefined();

        // 16 GB and unknown memory fit cleanly.
        for (const memGb of [16, undefined]) {
          expect(fits(entry, memGb, true)).toBe(true);
          expect(fits(entry, memGb, false)).toBe(true);
          expect(memoryWarning(entry, memGb)).toBe("");
        }
        expect(weightsFor(entry, "6", 8)).toBe("int6");
        expect(weightsFor(entry, "8", 8)).toBe("int8");

        // Exceeds 4 GiB (2**32) and 8 GiB total -> 16 GB desktop-only + Chrome/Firefox.
        expect(spec.converted).toBeGreaterThan(2 ** 32);
        expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
        expect(requiredMemoryGb(entry)).toBe(16);

        // 9.0 GB exceeds mobile Safari (683 MiB), 4 GiB, and 8 GiB maxBufferSize, but fits 16 GiB adapters.
        expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
        expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024)).toBe(true);
        expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(true);
        expect(exceedsMaxBuffer(entry, 16 * 1024 * 1024 * 1024)).toBe(false);

        // Compatibility assessment: 1/2/4 GB exceed; 8 GB (Chromium cap) is heavy; 16 GB / 16 GiB is comfortable.
        for (const memGb of [1, 2, 4]) {
          const constrained = assessCompatibility(entry, {
            deviceMemory: memGb,
            hasWebGpu: false,
          });
          expect(constrained.level).toBe("exceeds");
        }

        const desktop8gbCap = assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: false,
        });
        expect(desktop8gbCap.level).toBe("heavy");

        const desktop16gbLowBuffer = assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 8 * 1024 * 1024 * 1024,
        });
        expect(desktop16gbLowBuffer.level).toBe("heavy");
        expect(desktop16gbLowBuffer.bufferWarning).toContain("maxBufferSize");
        expect(desktop16gbLowBuffer.alternativeId).toBeDefined();

        const desktop16gb = assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 16 * 1024 * 1024 * 1024,
        });
        expect(desktop16gb.level).toBe("comfortable");
      });
    });
  }
});
