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

describe("T2557: catalog audit for hf-qwen3-30b-a3b-q2 and hf-qwen4-35b-a3b-iq2", () => {
  describe("hf-qwen3-30b-a3b-q2 (Alibaba Qwen3 30B-A3B MoE (Q2_K))", () => {
    const MODEL_ID = "hf-qwen3-30b-a3b-q2";
    const EXPECTED_WEIGHTS_REPO = "unsloth/Qwen3-30B-A3B-GGUF";
    const EXPECTED_WEIGHTS_REV = "d5b1d57bd0b504ac62ae6c725904e96ef228dc74";
    const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3-30B-A3B";
    const EXPECTED_VOCAB_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39";
    const EXPECTED_DOWNLOAD = 11_258_610_240;
    const EXPECTED_LOADED = 12_100_000_000;
    const EXPECTED_TEMPLATE =
      "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    const entry = loadModelEntry(MODEL_ID);
    const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

    it("keeps metadata synchronized across catalog/models.json, MODELS, generated index/recipes, and runtime entry", () => {
      expect(rawModel).toBeDefined();
      expect(listedEntry).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entry).toBeDefined();
      if (!rawModel || !listedEntry || !indexItem || !recipe || !entry) return;

      expect(entryOf(MODEL_ID)).toEqual(entry);
      expect(listedEntry).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.name).toBe("Alibaba Qwen3 30B-A3B MoE (Q2_K)");
      expect(entry.group).toBe("hf");
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.japanese).toBe(true);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.loaded).toBe(EXPECTED_LOADED);
      expect(entry.rebuilt).toBe(true);
      expect(entry.needs).toBe(16);
      expect(entry.family).toBe("qwen3");
      expect(entry.architecture).toBe("qwen3");
      expect(entry.params_b).toBe(30.0);
      expect(entry.context_length).toBe(40960);

      expect(indexItem.name).toBe(entry.name);
      expect(indexItem.group).toBe("hf");
      expect(indexItem.japanese).toBe(true);
      expect(indexItem.thinking).toBe(false);
      expect(indexItem.vision).toBe(false);
      expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
      expect(indexItem.tags).toEqual(["japanese", "gguf"]);
      expect(indexItem.deviceClass).toBe("desktop-gpu");
      expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

      expect(rawModel.name).toBe(entry.name);
      expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
      expect(rawModel.loaded).toBe(recipe.loaded);
      expect(rawModel.needs).toBe(16);
      expect(rawModel.note).toBe(indexItem.note);

      expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("11.3");
      expect((EXPECTED_LOADED / 1e9).toFixed(1)).toBe("12.1");
      expect(entry.note).toContain("MoE 2-bit weights");
      expect(entry.note).toContain("11.3 GB (GGUF)");
      expect(entry.note).toContain("12.1 GB");
      expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
      expect(entry.note).toContain("Chrome and Firefox");
    });

    it("uses pinned Q2_K GGUF and vocabulary Hugging Face repos, 40-char SHAs, and valid HTTPS resolve URLs", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.hf).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        revision: EXPECTED_WEIGHTS_REV,
        weights: "Qwen3-30B-A3B-Q2_K.gguf",
        vocabulary: {
          repo: EXPECTED_ORIGINAL_REPO,
          revision: EXPECTED_VOCAB_REV,
          tokenizer: "tokenizer.json",
        },
      });
      if (!entry.hf || !entry.hf.vocabulary) return;

      expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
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
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/Qwen3-30B-A3B-Q2_K.gguf`,
      );

      const vocabUrl = new URL(
        `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
      );
      expect(vocabUrl.protocol).toBe("https:");
      expect(vocabUrl.hostname).toBe("huggingface.co");
      expect(vocabUrl.pathname).toBe(
        `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
      );
    });

    it("declares consistent Apache License 2.0 attribution for both repos and Alibaba Qwen3 picker metadata", () => {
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
      expect(meta.familyId).toBe("qwen3");
    });

    it("configures blocks-preserved Q2_K conversion, Qwen3 BOS/stop tokens, sampling defaults, and no-thinking template", () => {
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
      expect(entry.generation).toEqual({
        steps: 0,
        temperature: 0.7,
        topp: 0.8,
        repetition_penalty: 1,
      });
      expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
      expect(entry.placeholder).toContain("日本の首都");
      expect(entry.template).toBe(EXPECTED_TEMPLATE);

      for (const memGb of [1, 2, 4, 8, undefined]) {
        expect(weightsFor(entry, null, memGb)).toBe("int8");
      }

      const rendered = filled(entry.template ?? "", entry.prompt);
      expect(rendered).toBe(
        `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
      );
    });

    it("enforces download prompt, explicit 16 GB desktop-only + 64-bit browser tier, and >8 GiB WebGPU buffer guard", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);

      expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

      expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(12_400_000_000);
      for (const memGb of [1, 2, 4, 8]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb)).toContain("12,400 MB");
      }
      for (const memGb of [16, undefined]) {
        expect(fits(entry, memGb, true)).toBe(true);
        expect(memoryWarning(entry, memGb)).toBe("");
      }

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
          maxBufferSize: 16 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
    });
  });

  describe("hf-qwen4-35b-a3b-iq2 (Alibaba Qwen4 35B-A3B MoE (IQ2_XS))", () => {
    const MODEL_ID = "hf-qwen4-35b-a3b-iq2";
    const EXPECTED_WEIGHTS_REPO = "bartowski/Qwen4-35B-A3B-GGUF";
    const EXPECTED_WEIGHTS_REV = "beca70cfdea28322e3ed11e224848936fb0ccfc6";
    const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen4-35B-A3B";
    const EXPECTED_VOCAB_REV = "849378c8db0d4537b7c6731738147378729d8920";
    const EXPECTED_DOWNLOAD = 23_586_042_144;
    const EXPECTED_LOADED = 12_800_000_000;
    const EXPECTED_TABLE = 10_786_042_144;
    const EXPECTED_MMPROJ_BYTES = 899_283_168;
    const EXPECTED_TEMPLATE =
      "system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>";

    const entry = loadModelEntry(MODEL_ID);
    const listedEntry = MODELS.find((m) => m.id === MODEL_ID);
    const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
    const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
    const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

    it("keeps metadata synchronized across catalog/models.json, MODELS, generated index/recipes, and runtime entry", () => {
      expect(rawModel).toBeDefined();
      expect(listedEntry).toBeDefined();
      expect(indexItem).toBeDefined();
      expect(recipe).toBeDefined();
      expect(entry).toBeDefined();
      if (!rawModel || !listedEntry || !indexItem || !recipe || !entry) return;

      expect(entryOf(MODEL_ID)).toEqual(entry);
      expect(listedEntry).toEqual(entry);

      expect(entry.id).toBe(MODEL_ID);
      expect(entry.name).toBe("Alibaba Qwen4 35B-A3B MoE (IQ2_XS)");
      expect(entry.group).toBe("hf");
      expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
      expect(entry.japanese).toBe(true);
      expect(entry.download).toBe(EXPECTED_DOWNLOAD);
      expect(entry.loaded).toBe(EXPECTED_LOADED);
      expect(entry.table).toBe(EXPECTED_TABLE);
      expect(entry.rebuilt).toBe(true);
      expect(entry.needs).toBe(16);
      expect(entry.family).toBe("qwen4");
      expect(entry.architecture).toBe("qwen4");
      expect(entry.params_b).toBe(35.0);
      expect(entry.context_length).toBe(131072);

      // OPFS offload accounting: loaded (12.8 GB) + offloaded table (10.79 GB) = download (23.59 GB).
      expect(EXPECTED_LOADED + EXPECTED_TABLE).toBe(EXPECTED_DOWNLOAD);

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
      expect(rawModel.table).toBe(recipe.table);
      expect(rawModel.needs).toBe(16);
      expect(rawModel.note).toBe(indexItem.note);

      expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("23.6");
      expect((EXPECTED_LOADED / 1e9).toFixed(1)).toBe("12.8");
      expect(entry.note).toContain("MoE 2-bit weights");
      expect(entry.note).toContain("23.6 GB (GGUF)");
      expect(entry.note).toContain("OPFS offload: 12.8 GB in memory");
      expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
      expect(entry.note).toContain("Chrome and Firefox");
    });

    it("uses pinned IQ2_XS GGUF, nested vocabulary path, and vision mmproj Hugging Face repos with 40-char SHAs", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(entry.hf).toEqual({
        repo: EXPECTED_WEIGHTS_REPO,
        revision: EXPECTED_WEIGHTS_REV,
        weights: "Qwen4-35B-A3B-IQ2_XS.gguf",
        vocabulary: {
          repo: EXPECTED_ORIGINAL_REPO,
          revision: EXPECTED_VOCAB_REV,
          tokenizer: "tokenizer-compat/tokenizer.json",
        },
        mmproj: {
          repo: EXPECTED_WEIGHTS_REPO,
          revision: EXPECTED_WEIGHTS_REV,
          file: "mmproj-Qwen4-35B-A3B-f16.gguf",
          bytes: EXPECTED_MMPROJ_BYTES,
        },
      });
      if (!entry.hf || !entry.hf.vocabulary || !entry.hf.mmproj) return;

      expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
      const repoRe = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
      const shaRe = /^[0-9a-f]{40}$/;
      const safeRelPath = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/;

      expect(entry.hf.repo).toMatch(repoRe);
      expect(entry.hf.revision).toMatch(shaRe);
      expect(entry.hf.weights).toMatch(safeRelPath);

      expect(entry.hf.vocabulary.repo).toMatch(repoRe);
      expect(entry.hf.vocabulary.revision).toMatch(shaRe);
      expect(entry.hf.vocabulary.tokenizer).toMatch(safeRelPath);

      expect(entry.hf.mmproj.repo).toMatch(repoRe);
      expect(entry.hf.mmproj.revision).toMatch(shaRe);
      expect(entry.hf.mmproj.file).toMatch(safeRelPath);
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

    it("declares consistent Apache License 2.0 attribution for both repos and Alibaba Qwen4 picker metadata", () => {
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
      expect(meta.familyId).toBe("qwen4");
    });

    it("configures blocks-preserved IQ2_XS conversion, Qwen4 specials, sampling defaults, and no-thinking template", () => {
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

      for (const memGb of [1, 2, 4, 8, undefined]) {
        expect(weightsFor(entry, null, memGb)).toBe("int8");
      }

      const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
      expect(rendered).toBe(
        `system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n  ${entry.prompt}\n<|im_end|>\n<|im_start|>assistant\n<think></think>`,
      );
    });

    it("enforces OPFS keeps=true/false memory accounting, 16 GB desktop-only tier, and WebGPU buffer guard", () => {
      expect(entry).toBeDefined();
      if (!entry) return;

      expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
      expect(asksBefore(entry)).toBe(true);

      // With OPFS (keeps=true): 12.8 GB in RAM. Without OPFS (keeps=false): loaded + table = 23.59 GB.
      expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
      expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED + EXPECTED_TABLE);

      expect(EXPECTED_LOADED + PAGE_MEMORY).toBe(13_100_000_000);
      for (const memGb of [1, 2, 4, 8]) {
        expect(fits(entry, memGb, true)).toBe(false);
        expect(memoryWarning(entry, memGb, true)).toContain("13,100 MB");
      }

      // Fits 16 GB with OPFS offload, but exceeds 16 GB when OPFS is unavailable (23.89 GB > 16 GiB).
      expect(fits(entry, 16, true)).toBe(true);
      expect(memoryWarning(entry, 16, true)).toBe("");
      expect(fits(entry, 16, false)).toBe(false);
      expect(memoryWarning(entry, 16, false)).toContain("23,886 MB");

      expect(devicesOf(entry)).toEqual([
        "desktop only (needs 16 GB of memory)",
        "Chrome and Firefox",
      ]);
      expect(requiredMemoryGb(entry)).toBe(16);

      expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024, true)).toBe(true);
      expect(exceedsMaxBuffer(entry, 16 * 1024 * 1024 * 1024, true)).toBe(false);
      expect(exceedsMaxBuffer(entry, 16 * 1024 * 1024 * 1024, false)).toBe(true);

      expect(assessCompatibility(entry, { deviceMemory: 4, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { deviceMemory: 8, hasWebGpu: false }).level).toBe("exceeds");
      expect(assessCompatibility(entry, { hasWebGpu: false }).level).toBe("heavy");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: true,
          keeps: true,
          maxBufferSize: 16 * 1024 * 1024 * 1024,
        }).level,
      ).toBe("comfortable");
      expect(
        assessCompatibility(entry, {
          deviceMemory: 16,
          hasWebGpu: false,
          keeps: false,
        }).level,
      ).toBe("heavy");
    });
  });
});
