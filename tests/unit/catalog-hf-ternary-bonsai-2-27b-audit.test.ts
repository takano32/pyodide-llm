// T2522: Audit & regression tests for catalog model `hf-ternary-bonsai-2-27b`
// (Prism ML Ternary Bonsai 2 27B (no thinking)) — split catalog consistency,
// pinned ternary GGUF, vision mmproj, & vocabulary Hugging Face URLs, Apache 2.0
// license attribution, ternary quantization & no-thinking template config, and
// 16 GB / Chrome & Firefox desktop-only device compatibility.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { qwen35 } from "../../src/models/formats.ts";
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
  TERNARY_OF_EIGHT,
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const MODEL_ID = "hf-ternary-bonsai-2-27b";
const SIBLING_ID = "hf-ternary-bonsai-2-27b-thinking";
const EXPECTED_WEIGHTS_REPO = "prism-ml/Ternary-Bonsai-2-27B-gguf";
const EXPECTED_WEIGHTS_REV = "b072e1d3b35a0a630cece372c2127528e0994386";
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.8-27B";
const EXPECTED_VOCAB_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";
const EXPECTED_WEIGHTS_FILE = "Ternary-Bonsai-2-27B-PTQ1_0.gguf";
const EXPECTED_MMPROJ_FILE = "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf";
const EXPECTED_MMPROJ_BYTES = 629_246_976;
const EXPECTED_DOWNLOAD = 5_946_648_928;
const EXPECTED_CONVERTED = 7_200_000_000;
const EXPECTED_TEMPLATE =
  "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(
    readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"),
  );
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

describe("T2522: catalog model hf-ternary-bonsai-2-27b (Prism ML Ternary Bonsai 2 27B (no thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const sibling = loadModelEntry(SIBLING_ID);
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
    expect(entry.name).toBe("Prism ML Ternary Bonsai 2 27B (no thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.weights).toBe("ternary");
    expect(entry.rebuilt).toBe(true);
    expect(entry.needs).toBe(16);
    expect(entry.shares).toEqual([SIBLING_ID, MODEL_ID]);
    expect(entry.family).toBe("ternary-bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(27.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, vision/gguf/ternary tags, and desktop-gpu device class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(true);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "vision", "gguf", "ternary"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.weights).toBe("ternary");
    expect(rawModel.rebuilt).toBe(true);
    expect(rawModel.needs).toBe(16);
    expect(rawModel.family).toBe("ternary-bonsai");
    expect(rawModel.architecture).toBe("qwen3");
    expect(rawModel.params_b).toBe(27.0);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("5.9");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("7.2");
    expect(entry.note).toContain("ternary weights");
    expect(entry.note).toContain("5.9 GB (GGUF)");
    expect(entry.note).toContain("ternary 7.2 GB");
    expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("uses pinned ternary GGUF, vision mmproj, and vocabulary HF repos shared with thinking sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: EXPECTED_WEIGHTS_FILE,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
      mmproj: {
        repo: EXPECTED_WEIGHTS_REPO,
        revision: EXPECTED_WEIGHTS_REV,
        file: EXPECTED_MMPROJ_FILE,
        bytes: EXPECTED_MMPROJ_BYTES,
      },
    });
    expect(sibling.hf).toEqual(entry.hf);
    if (!entry.hf || !entry.hf.vocabulary || !entry.hf.mmproj) return;

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);
    expect(entry.hf.mmproj.repo).toMatch(repoPattern);
    expect(entry.hf.mmproj.revision).toMatch(shaPattern);
    expect(entry.hf.mmproj.file).toMatch(safeFilename);
    expect(entry.hf.mmproj.bytes).toBeGreaterThan(0);
    expect(entry.hf.mmproj.bytes).toBeLessThan(EXPECTED_DOWNLOAD);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/${EXPECTED_WEIGHTS_FILE}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );

    const mmprojUrl = new URL(
      `https://huggingface.co/${entry.hf.mmproj.repo}/resolve/${entry.hf.mmproj.revision}/${entry.hf.mmproj.file}`,
    );
    expect(mmprojUrl.protocol).toBe("https:");
    expect(mmprojUrl.pathname).toBe(
      `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/${EXPECTED_MMPROJ_FILE}`,
    );
  });

  it("declares consistent Apache License 2.0 attribution for both GGUF and original repos and picker metadata", () => {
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
    expect(meta.makerId).toBe("prism-ml");
    expect(meta.familyId).toBe("ternary-bonsai");
  });

  it("configures ternary quantization, Qwen3.5 BOS/specials, sampling defaults, and no-thinking template", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.weights).toBe("ternary");
    expect(entry.conversion).toEqual({ longest: 262144 });
    expect(entry.options).toEqual(qwen35);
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
    expect(sibling.thinks).toBe(true);

    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );

    // Auto dtype selects ternary weights; explicit ?bits=8 / ?bits=6 widen size estimates accordingly.
    for (const memGb of [1, 2, 4, 8, 16, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("ternary");
    }
    expect(weightsFor(entry, "8", 16)).toBe("int8");
    expect(weightsFor(entry, "6", 16)).toBe("int6");
    expect(modelBytes({ ...entry, conversion: { dtype: "int8" } })).toBeCloseTo(
      EXPECTED_CONVERTED / TERNARY_OF_EIGHT,
      0,
    );
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      (EXPECTED_CONVERTED / TERNARY_OF_EIGHT) * SIX_OF_EIGHT,
      0,
    );
  });

  it("enforces download prompt, 16 GB desktop-only / Chrome & Firefox restrictions, and GPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(EXPECTED_CONVERTED).toBeGreaterThan(2 ** 32);

    // 7,200 MB + 300 MB = 7,500 MB exceeds 2 GiB (4 GB half-budget); warns on <= 4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(7_500_000_000);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("7,500 MB");
    }
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    // `needs: 16` + `!fits(entry, 4)` + `bytes > 4 GiB` produces exact device notice & 16 GB tier.
    expect(devicesOf(entry)).toEqual([
      "desktop only (needs 16 GB of memory)",
      "Chrome and Firefox",
    ]);
    expect(requiredMemoryGb(entry)).toBe(16);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.requiredMemoryGb).toBe(16);

    const desktop16gb4gBuf = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop16gb4gBuf.level).toBe("heavy");
    expect(desktop16gb4gBuf.label).toBe("GPU buffer limit");
    expect(desktop16gb4gBuf.reason).toContain("maxBufferSize");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
    expect(mobile4gb.alternativeName).toBeDefined();
  });
});
