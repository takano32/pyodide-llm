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

describe("T2547: catalog audit for hf-medical-qwen3-swallow-8b and hf-qwen3.5-27b-iq2", () => {
  describe("hf-medical-qwen3-swallow-8b (Science Tokyo Medical Qwen3 Swallow 8B (no thinking))", () => {
    const MODEL_ID = "hf-medical-qwen3-swallow-8b";
    const EXPECTED_REPO = "tokyotech-llm/Medical-Qwen3-Swallow-8B";
    const EXPECTED_REV = "f9a3d4dc38270d39196a8c5b5e14f56088fd0876";
    const EXPECTED_DOWNLOAD = 16_381_525_680;
    const EXPECTED_CONVERTED = 9_200_000_000;
    const EXPECTED_TEMPLATE =
      "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    const entry = loadModelEntry(MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

    it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
      expect(rawModel).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entry).toBeDefined();
      if (!rawModel || !indexItem || !recipe || !entry) return;

      expect(entryOf(MODEL_ID)).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.name).toBe("Science Tokyo Medical Qwen3 Swallow 8B (no thinking)");
      expect(entry.group).toBe("hf");
      expect(entry.japanese).toBe(true);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.converted).toBe(EXPECTED_CONVERTED);
      expect(entry.family).toBe("qwen3");
      expect(entry.architecture).toBe("qwen3");
      expect(entry.params_b).toBe(8.0);
      expect(entry.context_length).toBe(40960);
      expect(entry.shares).toEqual([
        "hf-medical-qwen3-swallow-8b-thinking",
        "hf-medical-qwen3-swallow-8b",
      ]);

      expect(indexItem.name).toBe(entry.name);
      expect(indexItem.group).toBe("hf");
      expect(indexItem.japanese).toBe(true);
      expect(indexItem.thinking).toBe(false);
      expect(indexItem.vision).toBe(false);
      expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
      expect(indexItem.tags).toEqual(["japanese"]);
      expect(indexItem.deviceClass).toBe("desktop-gpu");
      expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

      expect(rawModel.name).toBe(entry.name);
      expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawModel.converted).toBe(recipe.converted);
      expect(rawModel.note).toBe(indexItem.note);

      expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("16.4");
      expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("9.2");
      expect(entry.note).toContain("16.4 GB");
      expect(entry.note).toContain("int8 9.2 GB");
      expect(entry.note).toContain("desktop only");
      expect(entry.note).toContain("Chrome and Firefox");
    });

    it("uses pinned safetensors Hugging Face repo, 40-char commit SHA, and valid HTTPS resolve URLs", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.hf).toEqual({
        repo: EXPECTED_REPO,
        revision: EXPECTED_REV,
        weights: "model.safetensors",
        config: "config.json",
        tokenizer: "tokenizer.json",
      });
      if (!entry.hf) return;

      expect(sourceOf(entry)).toBe(EXPECTED_REPO);
      expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
      expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);

      const safeFilename = /^[A-Za-z0-9._-]+$/;
      for (const file of [entry.hf.weights, entry.hf.config, entry.hf.tokenizer]) {
        expect(typeof file).toBe("string");
        if (typeof file !== "string") continue;
        expect(file).toMatch(safeFilename);
        const url = new URL(
          `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`,
        );
        expect(url.protocol).toBe("https:");
        expect(url.hostname).toBe("huggingface.co");
        expect(url.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${file}`);
      }
    });

    it("declares consistent Apache License 2.0 attribution and Science Tokyo picker metadata", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(LICENSES[EXPECTED_REPO]).toBe("Apache License 2.0");
      expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe("Apache License 2.0");
      expect(rawCatalog.licenses[EXPECTED_REPO]).toBe("Apache License 2.0");
      expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
      expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

      const credit = sources().find((s) => s.repo === EXPECTED_REPO);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe("Apache License 2.0");
      expect(credit?.names).toContain(entry.name);

      const meta = normalizeModelMeta(entry);
      expect(meta.sourceRepo).toBe(EXPECTED_REPO);
      expect(meta.license).toBe("Apache License 2.0");
      expect(meta.makerId).toBe("science-tokyo");
      expect(meta.familyId).toBe("qwen3");
    });

    it("configures Qwen3 BOS/stop tokens, sampling defaults, and no-thinking chat template", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.conversion).toEqual({});
      expect(entry.options).toEqual({
        bos: 151643,
        stop_tokens: [151643, 151645],
      });
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.6,
        topp: 0.95,
        repetition_penalty: 1,
      });
      expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
      expect(entry.placeholder).toContain("日本の首都");
      expect(entry.template).toBe(EXPECTED_TEMPLATE);

      const rendered = filled(entry.template ?? "", entry.prompt);
      expect(rendered).toBe(
        `<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
    });

    it("enforces download prompt, 16 GB desktop-only + 64-bit browser tier, and >8 GiB WebGPU buffer guard", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);
      expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

      expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(9_500_000_000);
      for (const memGb of [1, 2, 4]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
        expect(weightsFor(entry, null, memGb)).toBe("int6");
      }
      expect(fits(entry, 8, true)).toBe(false);
      expect(memoryWarning(entry, 8)).toContain("9,500 MB");
      expect(weightsFor(entry, null, 8)).toBeUndefined();

      for (const memGb of [16, undefined]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb)).toBe("");
      }

      expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
      expect(requiredMemoryGb(entry)).toBe(16);

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
      expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(true);
      expect(exceedsMaxBuffer(entry, 16 * 1024 * 1024 * 1024)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 8, hasWebGpu: false }).level).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 16 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
    });
  });

  describe("hf-qwen3.5-27b-iq2 (Alibaba Qwen3.5 27B (IQ2_XXS))", () => {
    const MODEL_ID = "hf-qwen3.5-27b-iq2";
    const EXPECTED_WEIGHTS_REPO = "unsloth/Qwen3.5-27B-GGUF";
    const EXPECTED_WEIGHTS_REV = "3221f178a6b842d04f1fb42f1c413534adcc0a6a";
    const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.5-27B";
    const EXPECTED_VOCAB_REV = "81a287ca484a5e71148f5beb7f367bb5286d70f9";
    const EXPECTED_DOWNLOAD = 8_573_593_504;
    const EXPECTED_LOADED = 9_200_000_000;
    const EXPECTED_MMPROJ_BYTES = 927_607_040;
    const EXPECTED_TEMPLATE =
      "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    const entry = loadModelEntry(MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

    it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
      expect(rawModel).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entry).toBeDefined();
      if (!rawModel || !indexItem || !recipe || !entry) return;

      expect(entryOf(MODEL_ID)).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.name).toBe("Alibaba Qwen3.5 27B (IQ2_XXS)");
      expect(entry.group).toBe("hf");
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.japanese).toBe(true);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.loaded).toBe(EXPECTED_LOADED);
      expect(entry.rebuilt).toBe(true);
      expect(entry.needs).toBe(16);
      expect(entry.family).toBe("qwen3.5");
      expect(entry.architecture).toBe("qwen3_5");
      expect(entry.params_b).toBe(27.0);
      expect(entry.context_length).toBe(131072);

      // Index metadata reflects vision capability (mmproj), GGUF tag, and desktop-gpu class.
      expect(indexItem.name).toBe(entry.name);
      expect(indexItem.group).toBe("hf");
      expect(indexItem.japanese).toBe(true);
      expect(indexItem.thinking).toBe(false);
      expect(indexItem.vision).toBe(true);
      expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
      expect(indexItem.tags).toEqual(["japanese", "vision", "gguf"]);
      expect(indexItem.deviceClass).toBe("desktop-gpu");
      expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

      expect(rawModel.name).toBe(entry.name);
      expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawModel.loaded).toBe(recipe.loaded);
      expect(rawModel.needs).toBe(16);
      expect(rawModel.note).toBe(indexItem.note);

      expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("8.6");
      expect((EXPECTED_LOADED / 1e9).toFixed(1)).toBe("9.2");
      expect(entry.note).toContain("2-bit weights");
      expect(entry.note).toContain("8.6 GB (GGUF)");
      expect(entry.note).toContain("9.2 GB");
      expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
      expect(entry.note).toContain("Chrome and Firefox");
    });

    it("uses pinned IQ2_XXS GGUF, vocabulary, and vision mmproj Hugging Face repos with 40-char SHAs and HTTPS URLs", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.hf).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        revision: EXPECTED_WEIGHTS_REV,
        weights: "Qwen3.5-27B-UD-IQ2_XXS.gguf",
        vocabulary: {
          repo: EXPECTED_ORIGINAL_REPO,
          revision: EXPECTED_VOCAB_REV,
          tokenizer: "tokenizer.json",
        },
        mmproj: {
          repo: EXPECTED_WEIGHTS_REPO,
          revision: EXPECTED_WEIGHTS_REV,
          file: "mmproj-F16.gguf",
          bytes: EXPECTED_MMPROJ_BYTES,
        },
      });
      if (!entry.hf || !entry.hf.vocabulary || !entry.hf.mmproj) return;

      expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
      const repoRe = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
      const shaRe = /^[0-9a-f]{40}$/;
      const safeFile = /^[A-Za-z0-9._-]+$/;

      expect(entry.hf.repo).toMatch(repoRe);
      expect(entry.hf.revision).toMatch(shaRe);
      expect(entry.hf.weights).toMatch(safeFile);

      expect(entry.hf.vocabulary.repo).toMatch(repoRe);
      expect(entry.hf.vocabulary.revision).toMatch(shaRe);
      expect(entry.hf.vocabulary.tokenizer).toMatch(safeFile);

      expect(entry.hf.mmproj.repo).toMatch(repoRe);
      expect(entry.hf.mmproj.revision).toMatch(shaRe);
      expect(entry.hf.mmproj.file).toMatch(safeFile);
      expect(entry.hf.mmproj.bytes).toBe(EXPECTED_MMPROJ_BYTES);

      const urls = [
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
        `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
        `https://huggingface.co/${entry.hf.mmproj.repo}/resolve/${entry.hf.mmproj.revision}/${entry.hf.mmproj.file}`,
      ];
      for (const rawUrl of urls) {
        const parsed = new URL(rawUrl);
        expect(parsed.protocol).toBe("https:");
        expect(parsed.hostname).toBe("huggingface.co");
        expect(parsed.pathname).not.toContain("..");
      }
    });

    it("declares consistent Apache License 2.0 attribution for both repos and Alibaba Qwen3.5 picker metadata", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      const allSources = sources();
      for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_ORIGINAL_REPO]) {
        expect(LICENSES[repo]).toBe("Apache License 2.0");
        expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
        expect(rawCatalog.licenses[repo]).toBe("Apache License 2.0");
        expect(NOTICES[repo]).toBeUndefined();
        expect(LICENSE_TEXTS[repo]).toBeUndefined();

        const credit = allSources.find((s) => s.repo === repo);
        expect(credit).toBeDefined();
        expect(credit?.license).toBe("Apache License 2.0");
        const expectedLabel =
          repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
        expect(credit?.names).toContain(expectedLabel);
      }

      const meta = normalizeModelMeta(entry);
      expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
      expect(meta.license).toBe("Apache License 2.0");
      expect(meta.makerId).toBe("alibaba");
      expect(meta.familyId).toBe("qwen3.5");
    });

    it("configures blocks-preserved 2-bit conversion, Qwen3.5 specials, sampling defaults, and no-thinking template", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.conversion).toEqual({
        dtype: "int8",
        blocks: true,
        longest: 262144,
      });
      expect(entry.options).toEqual({
        bos: 248045,
        stop_tokens: [248044, 248045, 248046],
        specials: [
          "</tool_response>",
          "<tool_response>",
          "<|fim_middle|>",
          "<|fim_prefix|>",
          "<|fim_suffix|>",
          "<|repo_name|>",
          "</tool_call>",
          "<|file_sep|>",
          "<|im_start|>",
          "<tool_call>",
          "<|fim_pad|>",
          "<|im_end|>",
          "</think>",
          "<think>",
        ],
      });
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.7,
        topp: 0.8,
        repetition_penalty: 1,
        top_k: 20,
        presence_penalty: 1.5,
      });
      expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
      expect(entry.placeholder).toContain("日本の首都");
      expect(entry.template).toBe(EXPECTED_TEMPLATE);

      // Fixed conversion.dtype ("int8") wins in weightsFor() across all device memories.
      for (const memGb of [1, 2, 4, 8, undefined]) {
        expect(weightsFor(entry, null, memGb)).toBe("int8");
      }

      const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
      expect(rendered).toBe(
        `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
    });

    it("enforces download prompt, explicit 16 GB desktop-only + 64-bit browser tier, and >8 GiB WebGPU buffer guard", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);

      // Uses explicit `loaded` bytes (9.2 GB) directly.
      expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

      expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(9_500_000_000);
      for (const memGb of [1, 2, 4, 8]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb)).toContain("9,500 MB");
      }
      for (const memGb of [16, undefined]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb)).toBe("");
      }

      // Explicit `needs: 16` formats desktop-only notice with memory requirement + Chrome/Firefox.
      expect(devicesOf(entry)).toEqual([
        "desktop only (needs 16 GB of memory)",
        "Chrome and Firefox",
      ]);
      expect(requiredMemoryGb(entry)).toBe(16);

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
      expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(true);
      expect(exceedsMaxBuffer(entry, 16 * 1024 * 1024 * 1024)).toBe(false);

      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 8, hasWebGpu: false }).level).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 8 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          maxBufferSize: 16 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
    });
  });
});
