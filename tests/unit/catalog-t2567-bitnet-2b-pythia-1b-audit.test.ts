import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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

describe("T2567: catalog audit for hf-bitnet-b1.58-2b-4t and hf-pythia-1b", () => {
  describe("hf-bitnet-b1.58-2b-4t (Microsoft BitNet b1.58 2B4T)", () => {
    const MODEL_ID = "hf-bitnet-b1.58-2b-4t";
    const EXPECTED_REPO = "microsoft/bitnet-b1.58-2B-4T";
    const EXPECTED_REV = "04c3b9ad9361b824064a1f25ea60a8be9599b127";
    const EXPECTED_DOWNLOAD = 1_178_623_988;
    const EXPECTED_LOADED = 924_712_988;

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
      expect(entry.name).toBe("Microsoft BitNet b1.58 2B4T");
      expect(entry.japanese).toBe(false);
      expect(entry.thinking).toBeUndefined();
      expect(entry.vision).toBeUndefined();
      expect(entry.original).toBeUndefined();
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.loaded).toBe(EXPECTED_LOADED);
      expect(entry.converted).toBeUndefined();
      expect(entry.rebuilt).toBeUndefined();
      expect(entry.needs).toBeUndefined();
      expect(entry.family).toBe("bitnet");
      expect(entry.architecture).toBe("bitnet");
      expect(entry.params_b).toBe(2);
      expect(entry.context_length).toBe(4096);

      expect(rawEntry?.name).toBe(entry.name);
      expect(rawEntry?.group).toBe(entry.group);
      expect(rawEntry?.japanese).toBe(false);
      expect(rawEntry?.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawEntry?.loaded).toBe(EXPECTED_LOADED);
      expect(rawEntry?.note).toBe(entry.note);
      expect(rawEntry?.family).toBe("bitnet");
      expect(rawEntry?.architecture).toBe("bitnet");
      expect(rawEntry?.params_b).toBe(2.0);
      expect(rawEntry?.context_length).toBe(4096);

      expect(indexItem).toMatchObject({
        id: MODEL_ID,
        name: "Microsoft BitNet b1.58 2B4T",
        group: "hf",
        japanese: false,
        thinking: false,
        vision: false,
        download: EXPECTED_DOWNLOAD,
        note: entry.note,
        tags: [],
        deviceClass: "android-8gb",
      });
      expect(recipe?.loaded).toBe(EXPECTED_LOADED);
      expect(recipe?.family).toBe("bitnet");
      expect(recipe?.architecture).toBe("bitnet");
      expect(recipe?.params_b).toBe(2);
      expect(recipe?.context_length).toBe(4096);
    });

    it("uses a pinned Safetensors Hugging Face repo, 40-char SHA, and valid HTTPS resolve URLs", () => {
      const hf = entry.hf;
      expect(hf).toBeDefined();
      expect(hf?.repo).toBe(EXPECTED_REPO);
      expect(hf?.revision).toBe(EXPECTED_REV);
      expect(hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.weights).toBe("model.safetensors");
      expect(hf?.config).toBe("config.json");
      expect(hf?.tokenizer).toBe("tokenizer.json");
      expect(hf?.vocabulary).toBeUndefined();
      expect(hf?.mmproj).toBeUndefined();
      expect(sourceOf(entry)).toBe(EXPECTED_REPO);

      const repoUrl = new URL(`https://huggingface.co/${hf?.repo}`);
      const weightsUrl = new URL(
        `https://huggingface.co/${hf?.repo}/resolve/${hf?.revision}/${hf?.weights}`,
      );
      const configUrl = new URL(
        `https://huggingface.co/${hf?.repo}/resolve/${hf?.revision}/${hf?.config}`,
      );
      const tokenizerUrl = new URL(
        `https://huggingface.co/${hf?.repo}/resolve/${hf?.revision}/${hf?.tokenizer}`,
      );

      for (const url of [repoUrl, weightsUrl, configUrl, tokenizerUrl]) {
        expect(url.protocol).toBe("https:");
        expect(url.hostname).toBe("huggingface.co");
      }
      expect(weightsUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/model.safetensors`);
      expect(configUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/config.json`);
      expect(tokenizerUrl.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/tokenizer.json`);
    });

    it("declares consistent MIT License attribution and Microsoft BitNet picker metadata", () => {
      expect(rawCatalog.licenses[EXPECTED_REPO]).toBe("MIT License");
      expect(LICENSES[EXPECTED_REPO]).toBe("MIT License");
      expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
      expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

      const sourceEntry = sources([entry]).find((s) => s.repo === EXPECTED_REPO);
      expect(sourceEntry).toEqual({
        repo: EXPECTED_REPO,
        license: "MIT License",
        names: ["Microsoft BitNet b1.58 2B4T"],
        notice: undefined,
      });

      const meta = normalizeModelMeta(entry);
      expect(meta.makerId).toBe("microsoft");
      expect(meta.makerLabel).toBe("Microsoft");
      expect(meta.familyId).toBe("bitnet");
      expect(meta.familyLabel).toBe("Microsoft BitNet b1.58 2B4T");
      expect(meta.variantLabel).toBe("Microsoft BitNet b1.58 2B4T");
      expect(meta.architecture).toBe("bitnet");
      expect(meta.paramsB).toBe(2);
      expect(meta.contextLength).toBe(4096);
      expect(meta.tags).toEqual([]);
      expect(meta.downloadBytes).toBe(EXPECTED_DOWNLOAD);
      expect(meta.modelMemoryBytes).toBe(EXPECTED_LOADED);
      expect(meta.estimatedMemoryBytes).toBe(EXPECTED_LOADED + PAGE_MEMORY);
      expect(meta.sizeBand).toBe("medium");
      expect(meta.deviceClass).toBe("android-8gb");
      expect(meta.deviceClassLabel).toBe("Android 8GB");
      expect(meta.license).toBe("MIT License");
      expect(meta.sourceRepo).toBe(EXPECTED_REPO);
      expect(meta.asksBefore).toBe(true);
    });

    it("configures int8 ternary conversion, empty runtime options, sampling defaults, and raw prompt mode", () => {
      expect(entry.conversion).toEqual({ dtype: "int8" });
      expect(weightsFor(entry)).toBe("int8");
      expect(entry.options).toEqual({});
      expect(entry.template).toBeUndefined();
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.6,
        topp: 0.9,
        repetition_penalty: 1,
      });
      expect(entry.prompt).toBe("What will be popular next? Name three things.");
      expect(entry.placeholder).toBe("Ask or instruct (e.g. What is the capital of Japan?)");
      expect(entry.note).toContain("ternary weights");
      expect(entry.note).toContain("1.2 GB");
      expect(entry.note).toContain("0.9 GB");
    });

    it("enforces download prompt, 4 GB memory threshold, and mobile WebGPU buffer guard", () => {
      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(EXPECTED_LOADED).toBeLessThan(EXPECTED_DOWNLOAD);
      expect(asksBefore(entry)).toBe(true);
      expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

      expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(1_224_712_988);
      for (const memGb of [1, 2]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb, true)).toContain("1,225 MB");
      }
      for (const memGb of [4, 8, 16]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb, true)).toBe("");
      }

      expect(devicesOf(entry)).toEqual([]);
      expect(requiredMemoryGb(entry, true)).toBe(4);
      expect(requiredMemoryGb(entry, false)).toBe(4);
      expect(deviceClassOf(entry)).toBe("desktop-gpu");

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 1 * 1024 * 1024 * 1024, true)).toBe(false);
      expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024, true)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false }).level).toBe("heavy");
      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("comfortable");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 4,
          hasWebGpu: true,
          maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
        }).level,
      ).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 2 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
      expect(assessCompatibility(entry, { hasWebGpu: false }).level).toBe("comfortable");
    });
  });

  describe("hf-pythia-1b (EleutherAI Pythia 1B)", () => {
    const MODEL_ID = "hf-pythia-1b";
    const EXPECTED_WEIGHTS_REPO = "mradermacher/pythia-1b-GGUF";
    const EXPECTED_WEIGHTS_REV = "56d6c599008603650e8ee607d49b885bfd766b72";
    const EXPECTED_ORIGINAL_REPO = "EleutherAI/pythia-1b";
    const EXPECTED_VOCAB_REV = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2";
    const EXPECTED_DOWNLOAD = 1_078_061_728;
    const EXPECTED_CONVERTED = 1_100_000_000;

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
      expect(entry.name).toBe("EleutherAI Pythia 1B");
      expect(entry.japanese).toBe(false);
      expect(entry.thinking).toBeUndefined();
      expect(entry.vision).toBeUndefined();
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.converted).toBe(EXPECTED_CONVERTED);
      expect(entry.loaded).toBeUndefined();
      expect(entry.rebuilt).toBeUndefined();
      expect(entry.needs).toBeUndefined();
      expect(entry.family).toBe("pythia");
      expect(entry.architecture).toBe("gpt_neox");
      expect(entry.params_b).toBe(1);
      expect(entry.context_length).toBe(2048);

      expect(rawEntry?.name).toBe(entry.name);
      expect(rawEntry?.group).toBe(entry.group);
      expect(rawEntry?.japanese).toBe(false);
      expect(rawEntry?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(rawEntry?.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawEntry?.converted).toBe(EXPECTED_CONVERTED);
      expect(rawEntry?.note).toBe(entry.note);
      expect(rawEntry?.family).toBe("pythia");
      expect(rawEntry?.architecture).toBe("gpt_neox");
      expect(rawEntry?.params_b).toBe(1.0);
      expect(rawEntry?.context_length).toBe(2048);

      expect(indexItem).toMatchObject({
        id: MODEL_ID,
        name: "EleutherAI Pythia 1B",
        group: "hf",
        japanese: false,
        thinking: false,
        vision: false,
        download: EXPECTED_DOWNLOAD,
        note: entry.note,
        tags: ["gguf"],
        deviceClass: "android-8gb",
      });
      expect(recipe?.converted).toBe(EXPECTED_CONVERTED);
      expect(recipe?.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(recipe?.family).toBe("pythia");
      expect(recipe?.architecture).toBe("gpt_neox");
      expect(recipe?.params_b).toBe(1);
      expect(recipe?.context_length).toBe(2048);
    });

    it("uses pinned Q8_0 GGUF and vocabulary Hugging Face repos, 40-char SHAs, and valid HTTPS resolve URLs", () => {
      const hf = entry.hf;
      expect(hf).toBeDefined();
      expect(hf?.repo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(hf?.revision).toBe(EXPECTED_WEIGHTS_REV);
      expect(hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(hf?.weights).toBe("pythia-1b.Q8_0.gguf");
      expect(hf?.vocabulary).toEqual({
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.json",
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
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/pythia-1b.Q8_0.gguf`,
      );
      expect(vocabUrl.pathname).toBe(
        `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
      );
    });

    it("declares consistent Apache License 2.0 attribution for both repos and EleutherAI Pythia picker metadata", () => {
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
        names: ["EleutherAI Pythia 1B"],
        notice: undefined,
      });
      expect(listedSources.find((s) => s.repo === EXPECTED_WEIGHTS_REPO)).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        license: "Apache License 2.0",
        names: ["EleutherAI Pythia 1B (GGUF)"],
        notice: undefined,
      });

      const meta = normalizeModelMeta(entry);
      expect(meta.makerId).toBe("eleutherai");
      expect(meta.makerLabel).toBe("EleutherAI");
      expect(meta.familyId).toBe("pythia");
      expect(meta.familyLabel).toBe("EleutherAI Pythia");
      expect(meta.variantLabel).toBe("1B");
      expect(meta.architecture).toBe("gpt_neox");
      expect(meta.paramsB).toBe(1);
      expect(meta.contextLength).toBe(2048);
      expect(meta.tags).toEqual([]);
      expect(meta.downloadBytes).toBe(EXPECTED_DOWNLOAD);
      expect(meta.modelMemoryBytes).toBe(EXPECTED_CONVERTED);
      expect(meta.estimatedMemoryBytes).toBe(EXPECTED_CONVERTED + PAGE_MEMORY);
      expect(meta.sizeBand).toBe("medium");
      expect(meta.deviceClass).toBe("android-8gb");
      expect(meta.deviceClassLabel).toBe("Android 8GB");
      expect(meta.license).toBe("Apache License 2.0");
      expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(meta.asksBefore).toBe(true);
    });

    it("configures default GGUF conversion, empty options, completion sampling defaults, and no chat template", () => {
      expect(entry.conversion).toEqual({});
      expect(weightsFor(entry)).toBeUndefined();
      expect(entry.options).toEqual({});
      expect(entry.template).toBeUndefined();
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.7,
        topp: 0.9,
        repetition_penalty: 1.1,
      });
      expect(entry.prompt).toBe("Once upon a time");
      expect(entry.placeholder).toBe(
        "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
      );
      expect(entry.note).toContain("GGUF");
      expect(entry.note).toContain("int8 1.1 GB");
    });

    it("enforces download prompt, 4 GB memory threshold, and >1 GiB WebGPU buffer guard", () => {
      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);
      expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

      expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(1_400_000_000);
      for (const memGb of [1, 2]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb, true)).toContain("1,400 MB");
      }
      for (const memGb of [4, 8, 16]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb, true)).toBe("");
      }

      expect(devicesOf(entry)).toEqual([]);
      expect(requiredMemoryGb(entry, true)).toBe(4);
      expect(requiredMemoryGb(entry, false)).toBe(4);
      expect(deviceClassOf(entry)).toBe("desktop-gpu");

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 1 * 1024 * 1024 * 1024, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024, true)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 2, hasWebGpu: false }).level).toBe("heavy");
      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("comfortable");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 4,
          hasWebGpu: true,
          maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
        }).level,
      ).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 8,
          hasWebGpu: true,
          maxBufferSize: 2 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
      expect(assessCompatibility(entry, { hasWebGpu: false }).level).toBe("comfortable");
    });
  });
});
