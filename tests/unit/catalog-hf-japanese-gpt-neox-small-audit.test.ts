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

const MODEL_ID = "hf-japanese-gpt-neox-small";
const EXPECTED_REPO = "rinna/japanese-gpt-neox-small";
const EXPECTED_REVISION = "84d18c0fa8c9940a61cfc4e25bd9a5686898bac1";
const EXPECTED_DOWNLOAD = 663_470_088;
const EXPECTED_CONVERTED = 173_000_000;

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

describe("T2417: catalog model hf-japanese-gpt-neox-small (rinna japanese-gpt-neox small) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const rawCatalog = readRawCatalog();
  const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);

    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("rinna japanese-gpt-neox small");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("rinna-japanese-gpt-neox");
    expect(entry.architecture).toBe("gpt_neox");
    expect(entry.params_b).toBe(0.17);
    expect(entry.context_length).toBe(2048);
    expect(entry.template).toBeUndefined();
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog and download/device classification.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(EXPECTED_CONVERTED)).toBe("iphone-se");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe("rinna-japanese-gpt-neox");
    expect(rawModel.architecture).toBe("gpt_neox");
    expect(rawModel.params_b).toBe(0.17);
    expect(rawModel.context_length).toBe(2048);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed MB sizes in note align with exact download (663 MB) and int8 converted (173 MB) bytes.
    expect(Math.round(EXPECTED_DOWNLOAD / 1e6)).toBe(663);
    expect(Math.round(EXPECTED_CONVERTED / 1e6)).toBe(173);
    expect(entry.note).toContain("663 MB");
    expect(entry.note).toContain("int8 173 MB");
  });

  it("uses pinned Hugging Face repo, 40-char commit SHA, and valid HTTPS resolve URLs for weights/config/tokenizer", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_REPO,
      revision: EXPECTED_REVISION,
      weights: "model.safetensors",
      config: "config.json",
      tokenizer: "spiece.model",
    });
    if (!entry.hf) return;

    // Repository and pinned revision formats.
    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);

    // Relative filenames are safe (no path traversal) and resolve to valid HTTPS Hugging Face URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    const files = [entry.hf.weights, entry.hf.config, entry.hf.tokenizer];
    for (const file of files) {
      expect(typeof file).toBe("string");
      if (typeof file !== "string") continue;
      expect(file).toMatch(safeFilename);
      const resolveUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`,
      );
      expect(resolveUrl.protocol).toBe("https:");
      expect(resolveUrl.hostname).toBe("huggingface.co");
      expect(resolveUrl.pathname).toBe(
        `/rinna/japanese-gpt-neox-small/resolve/${EXPECTED_REVISION}/${file}`,
      );
    }

    const repoUrl = new URL(`https://huggingface.co/${entry.hf.repo}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe("/rinna/japanese-gpt-neox-small");
  });

  it("declares consistent MIT License attribution and picker maker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_REPO]).toBe("MIT License");
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe("MIT License");
    expect(rawCatalog.licenses[EXPECTED_REPO]).toBe("MIT License");
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    // Appears in aggregated catalog sources list with matching attribution.
    const credit = sources().find((s) => s.repo === EXPECTED_REPO);
    expect(credit).toBeDefined();
    expect(credit?.license).toBe("MIT License");
    expect(credit?.names).toContain(entry.name);

    // Picker metadata identifies source repo, license, maker, and family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_REPO);
    expect(meta.license).toBe("MIT License");
    expect(meta.makerId).toBe("rinna");
    expect(meta.familyId).toBe("rinna-japanese-gpt-neox");
  });

  it("configures SentencePiece tokenizer, Japanese sampling defaults, and base-model passthrough template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.tokenizer).toBe("spiece.model");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toContain("富士山");
    expect(entry.template).toBeUndefined();

    // Continuation base model: no chat template wrapper; passthrough template preserves prompt verbatim.
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("asks before large HF download while fitting comfortably on low-RAM mobile devices once converted", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 663 MB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded int8 footprint is 173 MB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // Auto dtype stays undefined (worker default int8) on 2/4/8 GB; explicit ?bits= overrides work.
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // Low-RAM device checks: 173 MB + 300 MB PAGE_MEMORY = 473 MB < 512 MiB half-budget on 1 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on constrained mobile devices.
    const lowRamMobile = assessCompatibility(entry, {
      deviceMemoryGb: 2,
      isMobile: true,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRamMobile.level).toBe("comfortable");

    const iphoneSe = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
  });
});
