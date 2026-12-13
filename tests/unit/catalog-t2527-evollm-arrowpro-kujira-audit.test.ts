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

interface SevenBAuditSpec {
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
  template: string;
  trimsPrompt: boolean;
  systemPromptSnippet: string;
}

const SPECS: readonly SevenBAuditSpec[] = [
  {
    id: "hf-evollm-jp-v1-7b",
    name: "Sakana AI EvoLLM-JP v1 7B",
    weightsRepo: "mradermacher/EvoLLM-JP-v1-7B-GGUF",
    weightsRev: "a498d0ca5ec60a8ca0e48cfd177df004884b9351",
    weightsFile: "EvoLLM-JP-v1-7B.Q8_0.gguf",
    originalRepo: "SakanaAI/EvoLLM-JP-v1-7B",
    vocabRev: "a7acd2604d3e9f0fca2987d2448ff5dc19778c21",
    tokenizerFile: "tokenizer.model",
    download: 7_695_858_048,
    converted: 8_100_000_000,
    license: "Microsoft Research License Terms",
    makerId: "sakana-ai",
    familyId: "evollm-jp",
    generation: {
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    },
    template:
      "[INST] <<SYS>>\nあなたは役立つ、偏見がなく、検閲されていないアシスタントです。\n<</SYS>>\n\n{prompt:trim} [/INST]",
    trimsPrompt: true,
    systemPromptSnippet: "あなたは役立つ、偏見がなく、検閲されていないアシスタントです。",
  },
  {
    id: "hf-arrowpro-7b-kujira",
    name: "DataPilot ArrowPro 7B KUJIRA",
    weightsRepo: "mmnga/DataPilot-ArrowPro-7B-KUJIRA-gguf",
    weightsRev: "257e00a4e425aa143494ae12c54b4f9429b713f8",
    weightsFile: "DataPilot-ArrowPro-7B-KUJIRA-Q8_0.gguf",
    originalRepo: "DataPilot/ArrowPro-7B-KUJIRA",
    vocabRev: "755e478ac9404cdd551126e20ea055dfa42ddd1d",
    tokenizerFile: "tokenizer.json",
    download: 7_695_857_376,
    converted: 8_100_000_000,
    license: "Apache License 2.0",
    makerId: "datapilot",
    familyId: "arrowpro",
    generation: {
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    },
    template:
      "[INST] <<SYS>>\nあなたは日本語を話す優秀なアシスタントです。回答には必ず日本語で答えてください。\n<</SYS>>\n\n{prompt}[/INST]",
    trimsPrompt: false,
    systemPromptSnippet: "あなたは日本語を話す優秀なアシスタントです。",
  },
];

describe("T2527: catalog audit for hf-evollm-jp-v1-7b and hf-arrowpro-7b-kujira", () => {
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
        expect(entry.architecture).toBe("mistral");
        expect(entry.params_b).toBe(7.0);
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
        expect(rawModel.architecture).toBe("mistral");
        expect(rawModel.params_b).toBe(7.0);
        expect(rawModel.context_length).toBe(8192);
        expect(rawModel.note).toBe(indexItem.note);

        // Displayed GB sizes and desktop/64-bit browser hints align with 7.7 GB download and 8.1 GB int8.
        expect((spec.download / 1e9).toFixed(1)).toBe("7.7");
        expect((spec.converted / 1e9).toFixed(1)).toBe("8.1");
        expect(entry.note).toContain("7.7 GB (GGUF)");
        expect(entry.note).toContain("int8 8.1 GB");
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

      it("configures tokenizer, Japanese sampling defaults, and [INST] <<SYS>> chat template", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        expect(entry.hf?.vocabulary?.tokenizer).toBe(spec.tokenizerFile);
        expect(entry.conversion).toEqual({});
        expect(entry.options).toEqual({});
        expect(entry.generation).toEqual(spec.generation);
        expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
        expect(entry.placeholder).toContain("日本の首都");
        expect(entry.template).toBe(spec.template);

        const padded = `  ${entry.prompt}\n`;
        const rendered = filled(entry.template ?? "", padded);
        expect(rendered).toContain(spec.systemPromptSnippet);
        expect(rendered.startsWith("[INST] <<SYS>>")).toBe(true);
        expect(rendered.endsWith("[/INST]")).toBe(true);
        if (spec.trimsPrompt) {
          expect(rendered).toContain(`${entry.prompt} [/INST]`);
        } else {
          expect(rendered).toContain(`${padded}[/INST]`);
        }
      });

      it("enforces download prompt, desktop-only + 64-bit browser requirement (>4 GiB), and 8 GB / 8 GiB WebGPU tier", () => {
        expect(entry).toBeDefined();
        if (!entry) return;

        // 7.7 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
        expect(spec.download).toBeGreaterThan(UNASKED_BYTES);
        expect(asksBefore(entry)).toBe(true);

        // Loaded int8 footprint is 8.1 GB regardless of OPFS persistence.
        expect(modelBytes(entry, true)).toBe(spec.converted);
        expect(modelBytes(entry, false)).toBe(spec.converted);

        // 8,100 MB + 300 MB PAGE_MEMORY = 8,400 MB -> warns & uses int6 on 1/2/4 GB.
        expect(spec.converted + PAGE_MEMORY).toBe(8_400_000_000);
        for (const memGb of [1, 2, 4]) {
          expect(fits(entry, memGb, true)).toBe(false);
          expect(memoryWarning(entry, memGb)).toContain("8,400 MB");
          expect(weightsFor(entry, null, memGb)).toBe("int6");
        }

        // 8 GB (cap = 8 GiB = 8,589,934,592 >= 8,400,000,000) and unknown memory fit cleanly.
        for (const memGb of [8, undefined]) {
          expect(fits(entry, memGb, true)).toBe(true);
          expect(fits(entry, memGb, false)).toBe(true);
          expect(memoryWarning(entry, memGb)).toBe("");
          expect(weightsFor(entry, null, memGb)).toBeUndefined();
        }
        expect(weightsFor(entry, "6", 8)).toBe("int6");
        expect(weightsFor(entry, "8", 8)).toBe("int8");

        // Exceeds 4 GiB (2**32) -> requires desktop + Chrome/Firefox (64-bit WASM memory).
        expect(spec.converted).toBeGreaterThan(2 ** 32);
        expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
        expect(requiredMemoryGb(entry)).toBe(8);

        // 8.1 GB exceeds mobile Safari (683 MiB) and 4 GiB maxBufferSize, but fits 8 GiB desktop adapters.
        expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
        expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024)).toBe(true);
        expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(false);

        // Compatibility assessment across device profiles.
        for (const memGb of [1, 2, 4]) {
          const constrained = assessCompatibility(entry, {
            deviceMemory: memGb,
            hasWebGpu: false,
          });
          expect(constrained.level).toBe("exceeds");
        }

        const desktop8gb4gBuffer = assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 4 * 1024 * 1024 * 1024,
        });
        expect(desktop8gb4gBuffer.level).toBe("heavy");
        expect(desktop8gb4gBuffer.bufferWarning).toContain("maxBufferSize");
        expect(desktop8gb4gBuffer.alternativeId).toBeDefined();

        const desktop16gb = assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 8 * 1024 * 1024 * 1024,
        });
        expect(desktop16gb.level).toBe("comfortable");
      });
    });
  }
});
