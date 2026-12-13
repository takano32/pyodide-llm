import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

describe("T2577: catalog audit for hf-zephyr-7b-beta and hf-mistral-7b-instruct-v0.3", () => {
  describe("hf-zephyr-7b-beta (Hugging Face zephyr 7B beta)", () => {
    const MODEL_ID = "hf-zephyr-7b-beta";
    const EXPECTED_WEIGHTS_REPO = "TheBloke/zephyr-7B-beta-GGUF";
    const EXPECTED_WEIGHTS_REV = "e4714d14e9652aa9658fa937732cceadc63ac42e";
    const EXPECTED_ORIGINAL_REPO = "HuggingFaceH4/zephyr-7b-beta";
    const EXPECTED_VOCAB_REV = "892b3d7a7b1cf10c7a701c60881cd93df615734c";
    const EXPECTED_DOWNLOAD = 7_695_857_344;
    const EXPECTED_CONVERTED = 8_100_000_000;
    const EXPECTED_TEMPLATE = "<|user|>\n{prompt}</s>\n<|assistant|>\n";

    const entry = loadModelEntry(MODEL_ID);
    const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawMatches = rawCatalog.models.filter((m) => m.id === MODEL_ID);
    const rawEntry = rawMatches[0];

    it("keeps metadata synchronized across catalog/models.json, MODELS, generated index/recipes, and runtime entry", () => {
      expect(rawMatches).toHaveLength(1);
      expect(rawEntry).toBeDefined();
      expect(listedEntry).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entryOf(MODEL_ID)).toEqual(entry);
      expect(listedEntry).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.group).toBe("hf");
      expect(entry.name).toBe("Hugging Face zephyr 7B beta");
      expect(entry.japanese).toBe(false);
      expect(entry.thinking).toBeUndefined();
      expect(entry.vision).toBeUndefined();
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.converted).toBe(EXPECTED_CONVERTED);
      expect(entry.loaded).toBeUndefined();
      expect(entry.rebuilt).toBeUndefined();
      expect(entry.needs).toBeUndefined();
      expect(entry.family).toBe("zephyr");
      expect(entry.architecture).toBe("mistral");
      expect(entry.params_b).toBe(7);
      expect(entry.context_length).toBe(32768);

      expect(rawEntry?.name).toBe(entry.name);
      expect(rawEntry?.group).toBe(entry.group);
      expect(rawEntry?.japanese).toBe(false);
      expect(rawEntry?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(rawEntry?.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawEntry?.converted).toBe(EXPECTED_CONVERTED);
      expect(rawEntry?.note).toBe(entry.note);
      expect(rawEntry?.family).toBe("zephyr");
      expect(rawEntry?.architecture).toBe("mistral");
      expect(rawEntry?.params_b).toBe(7.0);
      expect(rawEntry?.context_length).toBe(32768);

      expect(indexItem).toMatchObject({
        id: MODEL_ID,
        name: "Hugging Face zephyr 7B beta",
        group: "hf",
        japanese: false,
        thinking: false,
        vision: false,
        download: EXPECTED_DOWNLOAD,
        note: entry.note,
        tags: ["gguf"],
        deviceClass: "desktop-gpu",
      });
      expect(recipe?.converted).toBe(EXPECTED_CONVERTED);
      expect(recipe?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(recipe?.family).toBe("zephyr");
      expect(recipe?.architecture).toBe("mistral");
      expect(recipe?.params_b).toBe(7);
      expect(recipe?.context_length).toBe(32768);
    });

    it("uses pinned Q8_0 GGUF and SentencePiece vocabulary Hugging Face repos, 40-char SHAs, and valid HTTPS resolve URLs", () => {
      const hf = entry.hf;
      expect(hf).toBeDefined();
      expect(hf?.repo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(hf?.revision).toBe(EXPECTED_WEIGHTS_REV);
      expect(hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.weights).toBe("zephyr-7b-beta.Q8_0.gguf");
      expect(hf?.vocabulary).toEqual({
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.model",
      });
      expect(hf?.vocabulary?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.mmproj).toBeUndefined();
      expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

      const weightsUrl = new URL(
        `https://huggingface.co/${hf?.repo}/resolve/${hf?.revision}/${hf?.weights}`,
      );
      const vocabUrl = new URL(
        `https://huggingface.co/${hf?.vocabulary?.repo}/resolve/${hf?.vocabulary?.revision}/${hf?.vocabulary?.tokenizer}`,
      );

      for (const url of [weightsUrl, vocabUrl]) {
        expect(url.protocol).toBe("https:");
        expect(url.hostname).toBe("huggingface.co");
      }
      expect(weightsUrl.pathname).toBe(
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/zephyr-7b-beta.Q8_0.gguf`,
      );
      expect(vocabUrl.pathname).toBe(
        `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.model`,
      );
    });

    it("declares consistent MIT License attribution for both repos and Hugging Face Zephyr picker metadata", () => {
      for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_WEIGHTS_REPO]) {
        expect(rawCatalog.licenses[repo]).toBe("MIT License");
        expect(LICENSES[repo]).toBe("MIT License");
        expect(NOTICES[repo]).toBeUndefined();
        expect(LICENSE_TEXTS[repo]).toBeUndefined();
      }

      const listedSources = sources([entry]);
      expect(listedSources.find((s) => s.repo === EXPECTED_ORIGINAL_REPO)).toEqual({
        repo: EXPECTED_ORIGINAL_REPO,
        license: "MIT License",
        names: ["Hugging Face zephyr 7B beta"],
        notice: undefined,
      });
      expect(listedSources.find((s) => s.repo === EXPECTED_WEIGHTS_REPO)).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        license: "MIT License",
        names: ["Hugging Face zephyr 7B beta (GGUF)"],
        notice: undefined,
      });

      const meta = normalizeModelMeta(entry);
      expect(meta.makerId).toBe("hugging-face");
      expect(meta.makerLabel).toBe("Hugging Face");
      expect(meta.familyId).toBe("zephyr");
      expect(meta.familyLabel).toBe("Hugging Face zephyr beta");
      expect(meta.variantLabel).toBe("Hugging Face zephyr 7B beta");
      expect(meta.architecture).toBe("mistral");
      expect(meta.paramsB).toBe(7);
      expect(meta.contextLength).toBe(32768);
      expect(meta.tags).toEqual([]);
      expect(meta.downloadBytes).toBe(EXPECTED_DOWNLOAD);
      expect(meta.modelMemoryBytes).toBe(EXPECTED_CONVERTED);
      expect(meta.estimatedMemoryBytes).toBe(EXPECTED_CONVERTED + PAGE_MEMORY);
      expect(meta.sizeBand).toBe("large");
      expect(meta.deviceClass).toBe("desktop-gpu");
      expect(meta.deviceClassLabel).toBe("Desktop GPU");
      expect(meta.license).toBe("MIT License");
      expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(meta.asksBefore).toBe(true);
    });

    it("configures default GGUF conversion, </s> special token, sampling defaults, and Zephyr chat template", () => {
      expect(entry.conversion).toEqual({});
      expect(weightsFor(entry)).toBeUndefined();
      expect(entry.options).toEqual({ specials: ["</s>"] });
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.7,
        topp: 0.9,
        repetition_penalty: 1.1,
      });
      expect(entry.template).toBe(EXPECTED_TEMPLATE);
      expect(filled(entry.template ?? "", "Hello")).toBe("<|user|>\nHello</s>\n<|assistant|>\n");
      expect(entry.prompt).toBe("What will be popular next? Name three things.");
      expect(entry.placeholder).toBe("Ask or instruct (e.g. What is the capital of Japan?)");
      expect(entry.note).toContain("7.7 GB (GGUF)");
      expect(entry.note).toContain("int8 8.1 GB");
    });

    it("enforces download prompt, 8 GB desktop-only tier, and >4 GiB WebGPU buffer guard", () => {
      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);
      expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

      expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(8_400_000_000);
      for (const memGb of [1, 2, 4]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb, true)).toContain("8,400 MB");
      }
      for (const memGb of [8, 16]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb, true)).toBe("");
      }

      expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
      expect(requiredMemoryGb(entry, true)).toBe(8);
      expect(requiredMemoryGb(entry, false)).toBe(8);
      expect(deviceClassOf(entry)).toBe("desktop-gpu");

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024, true)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("exceeds");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 4 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 8 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
      expect(assessCompatibility(entry, { hasWebGpu: false }).level).toBe("heavy");
    });
  });

  describe("hf-mistral-7b-instruct-v0.3 (Mistral 7B Instruct v0.3)", () => {
    const MODEL_ID = "hf-mistral-7b-instruct-v0.3";
    const EXPECTED_WEIGHTS_REPO = "bartowski/Mistral-7B-Instruct-v0.3-GGUF";
    const EXPECTED_WEIGHTS_REV = "61fd4167fff3ab01ee1cfe0da183fa27a944db48";
    const EXPECTED_ORIGINAL_REPO = "mistralai/Mistral-7B-Instruct-v0.3";
    const EXPECTED_VOCAB_REV = "c170c708c41dac9275d15a8fff4eca08d52bab71";
    const EXPECTED_DOWNLOAD = 7_702_565_088;
    const EXPECTED_CONVERTED = 8_200_000_000;
    const EXPECTED_TEMPLATE = "[INST] {prompt}[/INST]";

    const entry = loadModelEntry(MODEL_ID);
    const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawMatches = rawCatalog.models.filter((m) => m.id === MODEL_ID);
    const rawEntry = rawMatches[0];

    it("keeps metadata synchronized across catalog/models.json, MODELS, generated index/recipes, and runtime entry", () => {
      expect(rawMatches).toHaveLength(1);
      expect(rawEntry).toBeDefined();
      expect(listedEntry).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entryOf(MODEL_ID)).toEqual(entry);
      expect(listedEntry).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.group).toBe("hf");
      expect(entry.name).toBe("Mistral 7B Instruct v0.3");
      expect(entry.japanese).toBe(false);
      expect(entry.thinking).toBeUndefined();
      expect(entry.vision).toBeUndefined();
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.converted).toBe(EXPECTED_CONVERTED);
      expect(entry.loaded).toBeUndefined();
      expect(entry.rebuilt).toBeUndefined();
      expect(entry.needs).toBeUndefined();
      expect(entry.family).toBe("mistral");
      expect(entry.architecture).toBe("mistral");
      expect(entry.params_b).toBe(7);
      expect(entry.context_length).toBe(32768);

      expect(rawEntry?.name).toBe(entry.name);
      expect(rawEntry?.group).toBe(entry.group);
      expect(rawEntry?.japanese).toBe(false);
      expect(rawEntry?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(rawEntry?.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawEntry?.converted).toBe(EXPECTED_CONVERTED);
      expect(rawEntry?.note).toBe(entry.note);
      expect(rawEntry?.family).toBe("mistral");
      expect(rawEntry?.architecture).toBe("mistral");
      expect(rawEntry?.params_b).toBe(7.0);
      expect(rawEntry?.context_length).toBe(32768);

      expect(indexItem).toMatchObject({
        id: MODEL_ID,
        name: "Mistral 7B Instruct v0.3",
        group: "hf",
        japanese: false,
        thinking: false,
        vision: false,
        download: EXPECTED_DOWNLOAD,
        note: entry.note,
        tags: ["gguf"],
        deviceClass: "desktop-gpu",
      });
      expect(recipe?.converted).toBe(EXPECTED_CONVERTED);
      expect(recipe?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(recipe?.family).toBe("mistral");
      expect(recipe?.architecture).toBe("mistral");
      expect(recipe?.params_b).toBe(7);
      expect(recipe?.context_length).toBe(32768);
    });

    it("uses pinned Q8_0 GGUF and SentencePiece vocabulary Hugging Face repos, 40-char SHAs, and valid HTTPS resolve URLs", () => {
      const hf = entry.hf;
      expect(hf).toBeDefined();
      expect(hf?.repo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(hf?.revision).toBe(EXPECTED_WEIGHTS_REV);
      expect(hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.weights).toBe("Mistral-7B-Instruct-v0.3-Q8_0.gguf");
      expect(hf?.vocabulary).toEqual({
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.model",
      });
      expect(hf?.vocabulary?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.mmproj).toBeUndefined();
      expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

      const weightsUrl = new URL(
        `https://huggingface.co/${hf?.repo}/resolve/${hf?.revision}/${hf?.weights}`,
      );
      const vocabUrl = new URL(
        `https://huggingface.co/${hf?.vocabulary?.repo}/resolve/${hf?.vocabulary?.revision}/${hf?.vocabulary?.tokenizer}`,
      );

      for (const url of [weightsUrl, vocabUrl]) {
        expect(url.protocol).toBe("https:");
        expect(url.hostname).toBe("huggingface.co");
      }
      expect(weightsUrl.pathname).toBe(
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/Mistral-7B-Instruct-v0.3-Q8_0.gguf`,
      );
      expect(vocabUrl.pathname).toBe(
        `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.model`,
      );
    });

    it("declares consistent Apache License 2.0 attribution for both repos and Mistral picker metadata", () => {
      for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_WEIGHTS_REPO]) {
        expect(rawCatalog.licenses[repo]).toBe("Apache License 2.0");
        expect(LICENSES[repo]).toBe("Apache License 2.0");
        expect(NOTICES[repo]).toBeUndefined();
        expect(LICENSE_TEXTS[repo]).toBeUndefined();
      }

      const listedSources = sources([entry]);
      expect(listedSources.find((s) => s.repo === EXPECTED_ORIGINAL_REPO)).toEqual({
        repo: EXPECTED_ORIGINAL_REPO,
        license: "Apache License 2.0",
        names: ["Mistral 7B Instruct v0.3"],
        notice: undefined,
      });
      expect(listedSources.find((s) => s.repo === EXPECTED_WEIGHTS_REPO)).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        license: "Apache License 2.0",
        names: ["Mistral 7B Instruct v0.3 (GGUF)"],
        notice: undefined,
      });

      const meta = normalizeModelMeta(entry);
      expect(meta.makerId).toBe("mistral");
      expect(meta.makerLabel).toBe("Mistral");
      expect(meta.familyId).toBe("mistral");
      expect(meta.familyLabel).toBe("Mistral");
      expect(meta.variantLabel).toBe("7B Instruct v0.3");
      expect(meta.architecture).toBe("mistral");
      expect(meta.paramsB).toBe(7);
      expect(meta.contextLength).toBe(32768);
      expect(meta.tags).toEqual([]);
      expect(meta.downloadBytes).toBe(EXPECTED_DOWNLOAD);
      expect(meta.modelMemoryBytes).toBe(EXPECTED_CONVERTED);
      expect(meta.estimatedMemoryBytes).toBe(EXPECTED_CONVERTED + PAGE_MEMORY);
      expect(meta.sizeBand).toBe("large");
      expect(meta.deviceClass).toBe("desktop-gpu");
      expect(meta.deviceClassLabel).toBe("Desktop GPU");
      expect(meta.license).toBe("Apache License 2.0");
      expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(meta.asksBefore).toBe(true);
    });

    it("configures default GGUF conversion, [INST]/[/INST] special tokens, sampling defaults, and Mistral instruct template", () => {
      expect(entry.conversion).toEqual({});
      expect(weightsFor(entry)).toBeUndefined();
      expect(entry.options).toEqual({ specials: ["[/INST]", "[INST]"] });
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.7,
        topp: 0.9,
        repetition_penalty: 1.1,
      });
      expect(entry.template).toBe(EXPECTED_TEMPLATE);
      expect(filled(entry.template ?? "", "Hello")).toBe("[INST] Hello[/INST]");
      expect(entry.prompt).toBe("What will be popular next? Name three things.");
      expect(entry.placeholder).toBe("Ask or instruct (e.g. What is the capital of Japan?)");
      expect(entry.note).toContain("7.7 GB (GGUF)");
      expect(entry.note).toContain("int8 8.2 GB");
    });

    it("enforces download prompt, 8 GB desktop-only tier, and >4 GiB WebGPU buffer guard", () => {
      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);
      expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

      expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(8_500_000_000);
      for (const memGb of [1, 2, 4]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb, true)).toContain("8,500 MB");
      }
      for (const memGb of [8, 16]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb, true)).toBe("");
      }

      expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
      expect(requiredMemoryGb(entry, true)).toBe(8);
      expect(requiredMemoryGb(entry, false)).toBe(8);
      expect(deviceClassOf(entry)).toBe("desktop-gpu");

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024, true)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("exceeds");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 4 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 8 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
      expect(assessCompatibility(entry, { hasWebGpu: false }).level).toBe("heavy");
    });
  });
});
