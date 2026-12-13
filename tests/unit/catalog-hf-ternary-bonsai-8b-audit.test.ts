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
  SIX_OF_EIGHT,
  TERNARY_OF_EIGHT,
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";

const MODEL_ID = "hf-ternary-bonsai-8b";
const EXPECTED_WEIGHTS_REPO = "prism-ml/Ternary-Bonsai-8B-gguf";
const EXPECTED_WEIGHTS_REV = "c2aefbeb4b24469cd11579c3384b990404c17a30";
const EXPECTED_ORIGINAL_REPO = "prism-ml/Ternary-Bonsai-8B-unpacked";
const EXPECTED_VOCAB_REV = "ac20f03fc62e872399218b659c8e949dfca05769";
const EXPECTED_DOWNLOAD = 2_182_184_672;
const EXPECTED_CONVERTED = 2_200_000_000;
const EXPECTED_TEMPLATE = "user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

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

describe("T2477: catalog model hf-ternary-bonsai-8b (Prism ML Ternary Bonsai 8B) audit", () => {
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
    expect(entry.name).toBe("Prism ML Ternary Bonsai 8B");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.weights).toBe("ternary");
    expect(entry.family).toBe("ternary-bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, ternary/gguf tags, and device class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "gguf", "ternary"]);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.weights).toBe("ternary");
    expect(rawModel.family).toBe("ternary-bonsai");
    expect(rawModel.architecture).toBe("qwen3");
    expect(rawModel.params_b).toBe(8.0);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed GB sizes and desktop-only hint align with download (~2.2 GB GGUF) and ternary (2.2 GB).
    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("2.2");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("2.2");
    expect(entry.note).toContain("ternary weights");
    expect(entry.note).toContain("2.2 GB (GGUF)");
    expect(entry.note).toContain("ternary 2.2 GB");
    expect(entry.note).toContain("desktop only");
  });

  it("uses pinned ternary GGUF and unpacked vocabulary Hugging Face repos with 40-char SHAs and HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: "Ternary-Bonsai-8B-PQ2_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    if (!entry.hf || !entry.hf.vocabulary) return;

    // Repository identifiers and pinned 40-char commit SHAs.
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.vocabulary.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.vocabulary.revision).toMatch(/^[0-9a-f]{40}$/);

    // Safe relative filenames and valid HTTPS Hugging Face resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/prism-ml/Ternary-Bonsai-8B-gguf/resolve/${EXPECTED_WEIGHTS_REV}/Ternary-Bonsai-8B-PQ2_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/prism-ml/Ternary-Bonsai-8B-unpacked/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("declares consistent Apache License 2.0 attribution for both GGUF and unpacked repos and picker metadata", () => {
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

    // Picker metadata identifies source repo, license, maker, and family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe("Apache License 2.0");
    expect(meta.makerId).toBe("prism-ml");
    expect(meta.familyId).toBe("ternary-bonsai");
  });

  it("configures ternary quantization, Qwen3 BOS/stop tokens, sampling defaults, and no-thinking chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.weights).toBe("ternary");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151644,
      stop_tokens: [151643, 151644, 151645],
      rope_scaling: {},
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 0.85,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // No-thinking template embeds prompt verbatim and pre-closes an empty <think> block.
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );

    // Auto dtype selects ternary weights; explicit ?bits=8 / ?bits=6 overrides widen size estimates accordingly.
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("ternary");
    }
    expect(weightsFor(entry, "8", 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(modelBytes({ ...entry, conversion: { dtype: "int8" } })).toBeCloseTo(
      EXPECTED_CONVERTED / TERNARY_OF_EIGHT,
      0,
    );
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      (EXPECTED_CONVERTED / TERNARY_OF_EIGHT) * SIX_OF_EIGHT,
      0,
    );
  });

  it("enforces download prompt, desktop-only 8 GB tier, 1–4 GB warnings, and WebGPU maxBufferSize thresholds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 2.18 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded ternary footprint is 2.2 GB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 2,200 MB + 300 MB PAGE_MEMORY = 2,500 MB > 2 GiB half-budget on 4 GB -> warns on 1/2/4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(2_500_000_000);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("2,500 MB");
    }

    // 8 GB (cap) and unknown memory: fits cleanly.
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    // Classified as desktop-only (8 GB tier) because it exceeds 4 GB device half-budget.
    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);

    // 2.2 GB exceeds mobile Safari (683 MiB) and 2 GiB maxBufferSize, but fits 4 GiB desktop adapters.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024)).toBe(false);

    // Compatibility assessment across device profiles.
    for (const memGb of [1, 2]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toContain("maxBufferSize");
    expect(mobile4gb.alternativeId).toBeDefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");
  });
});
