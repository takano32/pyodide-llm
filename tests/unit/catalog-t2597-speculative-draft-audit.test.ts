// T2597: Automated audit & regression tests for Speculative Decoding recommended
// draft/target pair definitions — verifying existence in catalog/models.json and MODELS,
// strict draft < target sizing, family/architecture/vocabulary/BOS/template compatibility,
// sync with src/python/engine/speculative.py (SPECULATIVE_PAIR_PROFILES), and absence
// of self-pairing or circular draft references.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { MODELS } from "../../src/models/listed.ts";
import { modelBytes } from "../../src/models/memory.ts";
import type { ModelEntry } from "../../src/runtime/contracts/catalog.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const SPECULATIVE_PY_PATH = path.resolve(ROOT, "src/python/engine/speculative.py");

interface SpeculativePairSpec {
  readonly label: string;
  readonly draftId: string;
  readonly targetId: string;
  readonly profileName?: string;
  readonly expectExactBosAndTemplate: boolean;
}

interface ParsedPythonProfile {
  readonly name: string;
  readonly draftMb: number;
  readonly targetMb: number;
  readonly draftToTargetSpeed: number;
}

interface DraftCompatibilityResult {
  readonly compatible: boolean;
  readonly exactTemplateMatch: boolean;
  readonly reasons: string[];
}

const RECOMMENDED_DRAFT_PAIRS: readonly SpeculativePairSpec[] = [
  // Profiles defined in src/python/engine/speculative.py (SPECULATIVE_PAIR_PROFILES)
  {
    label: "Qwen2.5 0.5B Instruct -> 3B Instruct",
    draftId: "hf-qwen2.5-0.5b-instruct",
    targetId: "hf-qwen2.5-3b-instruct",
    profileName: "Qwen2.5 0.5B + 3B",
    // T399: 0.5B keeps explicit <|endoftext|> BOS (151643) + QWEN25 template;
    // 3B uses converter-supplied <|im_start|> BOS and chat_template.
    expectExactBosAndTemplate: false,
  },
  {
    label: "Qwen3 0.6B -> 4B",
    draftId: "hf-qwen3-0.6b",
    targetId: "hf-qwen3-4b",
    profileName: "Qwen3 0.6B + 4B",
    // T399: 0.6B keeps BOS 151643 + QWEN3_AT_ONCE; 4B uses BOS 151644 + QWEN3_AT_ONCE_AFTER_START.
    expectExactBosAndTemplate: false,
  },
  {
    label: "Llama 3.2 1B Instruct -> 3B Instruct",
    draftId: "hf-llama-3.2-1b-instruct",
    targetId: "hf-llama-3.2-3b-instruct",
    profileName: "Llama 3.2 1B + 3B",
    expectExactBosAndTemplate: true,
  },
  // Exact-BOS / exact-template same-family pairs across catalog families
  {
    label: "Qwen2.5 Coder 0.5B Instruct -> 3B Instruct",
    draftId: "hf-qwen2.5-coder-0.5b-instruct",
    targetId: "hf-qwen2.5-coder-3b-instruct",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Qwen3 1.7B -> 4B",
    draftId: "hf-qwen3-1.7b",
    targetId: "hf-qwen3-4b",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Qwen3 1.7B (thinking) -> 4B (thinking)",
    draftId: "hf-qwen3-1.7b-thinking",
    targetId: "hf-qwen3-4b-thinking",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Qwen3.5 0.8B -> 4B",
    draftId: "hf-qwen3.5-0.8b",
    targetId: "hf-qwen3.5-4b",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Qwen3.5 0.8B (thinking) -> 4B (thinking)",
    draftId: "hf-qwen3.5-0.8b-thinking",
    targetId: "hf-qwen3.5-4b-thinking",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Gemma 3 270M -> 4B",
    draftId: "hf-gemma-3-270m",
    targetId: "hf-gemma-3-4b",
    expectExactBosAndTemplate: true,
  },
  {
    label: "Gemma 3 1B -> 4B",
    draftId: "hf-gemma-3-1b",
    targetId: "hf-gemma-3-4b",
    expectExactBosAndTemplate: true,
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModels(): Map<string, Record<string, unknown>> {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed.models)) {
    throw new Error("catalog/models.json missing expected models array");
  }
  const byId = new Map<string, Record<string, unknown>>();
  for (const item of parsed.models) {
    if (isRecord(item) && typeof item.id === "string") {
      byId.set(item.id, item);
    }
  }
  return byId;
}

function parseSpeculativePairProfiles(): ParsedPythonProfile[] {
  const source = fs.readFileSync(SPECULATIVE_PY_PATH, "utf8");
  const pattern =
    /SpeculativePairProfile\(\s*"([^"]+)",\s*draft_mb=([0-9.]+),\s*target_mb=([0-9.]+),\s*draft_to_target_speed=([0-9.]+)\s*\)/g;
  const profiles: ParsedPythonProfile[] = [];
  for (const match of source.matchAll(pattern)) {
    const name = match[1];
    const draftMb = Number(match[2]);
    const targetMb = Number(match[3]);
    const draftToTargetSpeed = Number(match[4]);
    if (
      typeof name === "string" &&
      Number.isFinite(draftMb) &&
      Number.isFinite(targetMb) &&
      Number.isFinite(draftToTargetSpeed)
    ) {
      profiles.push({ name, draftMb, targetMb, draftToTargetSpeed });
    }
  }
  return profiles;
}

function sameStringArray(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
  if (a === undefined && b === undefined) return true;
  if (a === undefined || b === undefined) return false;
  if (a.length !== b.length) return false;
  return a.every((item, idx) => item === b[idx]);
}

function sameNumberArray(a: readonly number[] | undefined, b: readonly number[] | undefined): boolean {
  if (a === undefined && b === undefined) return true;
  if (a === undefined || b === undefined) return false;
  if (a.length !== b.length) return false;
  return a.every((item, idx) => item === b[idx]);
}

function checkDraftCompatibility(draft: ModelEntry, target: ModelEntry): DraftCompatibilityResult {
  const reasons: string[] = [];

  if (draft.id === target.id) {
    reasons.push(`self-pairing is invalid (${draft.id})`);
  }

  const draftBytes = modelBytes(draft, true);
  const targetBytes = modelBytes(target, true);
  if (!(draftBytes < targetBytes)) {
    reasons.push(`draft bytes (${draftBytes}) must be strictly smaller than target (${targetBytes})`);
  }

  if (
    typeof draft.params_b === "number" &&
    typeof target.params_b === "number" &&
    !(draft.params_b < target.params_b)
  ) {
    reasons.push(
      `draft params (${draft.params_b}B) must be strictly smaller than target (${target.params_b}B)`,
    );
  }

  if (!draft.family || !target.family || draft.family !== target.family) {
    reasons.push(`family mismatch: ${draft.family ?? "none"} vs ${target.family ?? "none"}`);
  }

  if (!draft.architecture || !target.architecture || draft.architecture !== target.architecture) {
    reasons.push(
      `architecture mismatch: ${draft.architecture ?? "none"} vs ${target.architecture ?? "none"}`,
    );
  }

  if (Boolean(draft.thinks) !== Boolean(target.thinks)) {
    reasons.push(`thinking mode mismatch: ${Boolean(draft.thinks)} vs ${Boolean(target.thinks)}`);
  }

  if (draft.options?.tokenizer_kind !== target.options?.tokenizer_kind) {
    reasons.push(
      `tokenizer_kind mismatch: ${draft.options?.tokenizer_kind ?? "default"} vs ${target.options?.tokenizer_kind ?? "default"}`,
    );
  }

  if (!sameStringArray(draft.options?.specials, target.options?.specials)) {
    reasons.push("specials token list mismatch");
  }

  const exactTemplateMatch =
    draft.options?.bos === target.options?.bos &&
    sameNumberArray(draft.options?.stop_tokens, target.options?.stop_tokens) &&
    draft.template === target.template;

  return {
    compatible: reasons.length === 0,
    exactTemplateMatch,
    reasons,
  };
}

function hasCycle(edges: ReadonlyArray<{ readonly draftId: string; readonly targetId: string }>): boolean {
  const adjacency = new Map<string, string[]>();
  for (const edge of edges) {
    const existing = adjacency.get(edge.draftId);
    if (existing) {
      existing.push(edge.targetId);
    } else {
      adjacency.set(edge.draftId, [edge.targetId]);
    }
  }

  const state = new Map<string, "visiting" | "visited">();
  const dfs = (node: string): boolean => {
    const current = state.get(node);
    if (current === "visiting") return true;
    if (current === "visited") return false;
    state.set(node, "visiting");
    const neighbors = adjacency.get(node) ?? [];
    for (const next of neighbors) {
      if (dfs(next)) return true;
    }
    state.set(node, "visited");
    return false;
  };

  for (const node of adjacency.keys()) {
    if (dfs(node)) return true;
  }
  return false;
}

describe("T2597: Speculative Decoding recommended draft pair vocabulary & tokenizer audit", () => {
  const rawModels = loadRawCatalogModels();
  const pythonProfiles = parseSpeculativePairProfiles();

  it("matches every SPECULATIVE_PAIR_PROFILES entry in engine/speculative.py to real catalog pairs with consistent sizes", () => {
    expect(pythonProfiles.length).toBe(3);

    for (const profile of pythonProfiles) {
      expect(profile.draftMb).toBeGreaterThan(0);
      expect(profile.targetMb).toBeGreaterThan(profile.draftMb);
      expect(profile.draftToTargetSpeed).toBeGreaterThan(1);

      const mapped = RECOMMENDED_DRAFT_PAIRS.find((pair) => pair.profileName === profile.name);
      expect(mapped).toBeDefined();
      if (!mapped) continue;

      const draft = loadModelEntry(mapped.draftId);
      const target = loadModelEntry(mapped.targetId);
      expect(draft).toBeDefined();
      expect(target).toBeDefined();
      if (!draft || !target) continue;

      // Profile MB estimates in speculative.py should stay within 10% of catalog download MB.
      const draftDownloadMb = (draft.download ?? modelBytes(draft, true)) / 1e6;
      const targetDownloadMb = (target.download ?? modelBytes(target, true)) / 1e6;
      expect(Math.abs(profile.draftMb - draftDownloadMb) / draftDownloadMb).toBeLessThan(0.1);
      expect(Math.abs(profile.targetMb - targetDownloadMb) / targetDownloadMb).toBeLessThan(0.1);
    }
  });

  it("verifies every recommended draft and target model exists in catalog/models.json, CATALOG_INDEX, and MODELS with strict size ordering", () => {
    for (const pair of RECOMMENDED_DRAFT_PAIRS) {
      expect(pair.draftId).not.toBe(pair.targetId);

      const draftRaw = rawModels.get(pair.draftId);
      const targetRaw = rawModels.get(pair.targetId);
      const draftIndex = CATALOG_INDEX.models.find((m) => m.id === pair.draftId);
      const targetIndex = CATALOG_INDEX.models.find((m) => m.id === pair.targetId);
      const draftListed = MODELS.find((m) => m.id === pair.draftId);
      const targetListed = MODELS.find((m) => m.id === pair.targetId);
      const draft = loadModelEntry(pair.draftId);
      const target = loadModelEntry(pair.targetId);

      expect(draftRaw).toBeDefined();
      expect(targetRaw).toBeDefined();
      expect(draftIndex).toBeDefined();
      expect(targetIndex).toBeDefined();
      expect(draftListed).toBeDefined();
      expect(targetListed).toBeDefined();
      expect(draft).toBeDefined();
      expect(target).toBeDefined();
      if (!draft || !target) continue;

      expect(draftListed).toEqual(draft);
      expect(targetListed).toEqual(target);

      expect(modelBytes(draft, true)).toBeLessThan(modelBytes(target, true));
      expect(draft.download ?? 0).toBeLessThan(target.download ?? 0);
      expect(typeof draft.params_b).toBe("number");
      expect(typeof target.params_b).toBe("number");
      if (typeof draft.params_b === "number" && typeof target.params_b === "number") {
        expect(draft.params_b).toBeLessThan(target.params_b);
      }
    }
  });

  it("verifies family, architecture, tokenizer, thinking mode, and chat template compatibility for all recommended pairs", () => {
    const samplePrompt = "Explain speculative decoding in one sentence.";

    for (const pair of RECOMMENDED_DRAFT_PAIRS) {
      const draft = loadModelEntry(pair.draftId);
      const target = loadModelEntry(pair.targetId);
      expect(draft).toBeDefined();
      expect(target).toBeDefined();
      if (!draft || !target) continue;

      const check = checkDraftCompatibility(draft, target);
      expect(check.reasons).toEqual([]);
      expect(check.compatible).toBe(true);
      expect(check.exactTemplateMatch).toBe(pair.expectExactBosAndTemplate);

      if (pair.expectExactBosAndTemplate) {
        expect(draft.options?.bos).toBe(target.options?.bos);
        expect(draft.options?.stop_tokens).toEqual(target.options?.stop_tokens);
        expect(draft.template).toBe(target.template);

        if (draft.template && target.template) {
          expect(filled(draft.template, samplePrompt)).toBe(filled(target.template, samplePrompt));
        }
      } else {
        // Documented T399 BOS/template divergence: verify shared stop-token overlap
        // so runtime alignment remains feasible without vocabulary mismatch.
        const draftStops = draft.options?.stop_tokens ?? [];
        const targetStops = target.options?.stop_tokens ?? [];
        if (draftStops.length > 0 && targetStops.length > 0) {
          const overlap = draftStops.filter((tok) => targetStops.includes(tok));
          expect(overlap.length).toBeGreaterThan(0);
        }
      }
    }
  });

  it("ensures no self-pairing, no circular draft chains, and valid catalog shares references", () => {
    expect(hasCycle(RECOMMENDED_DRAFT_PAIRS)).toBe(false);

    // Cycle detector sanity check on a synthetic circular draft chain
    expect(
      hasCycle([
        { draftId: "hf-qwen3-0.6b", targetId: "hf-qwen3-1.7b" },
        { draftId: "hf-qwen3-1.7b", targetId: "hf-qwen3-4b" },
        { draftId: "hf-qwen3-4b", targetId: "hf-qwen3-0.6b" },
      ]),
    ).toBe(true);

    // Audit every catalog model's `shares` links to ensure all referenced IDs exist
    for (const model of MODELS) {
      if (!model.shares) continue;
      expect(model.shares.length).toBeGreaterThan(1);
      expect(model.shares).toContain(model.id);
      for (const sharedId of model.shares) {
        expect(rawModels.has(sharedId)).toBe(true);
      }
    }
  });

  it("rejects incompatible pairs: self-pairing, inverted sizes, cross-family vocabs, and thinking-mode mismatches", () => {
    const qwen25Small = loadModelEntry("hf-qwen2.5-0.5b-instruct");
    const qwen3Small = loadModelEntry("hf-qwen3-0.6b");
    const qwen3MidThinking = loadModelEntry("hf-qwen3-1.7b-thinking");
    const qwen3Target = loadModelEntry("hf-qwen3-4b");
    const qwen35Target = loadModelEntry("hf-qwen3.5-4b");
    const llama32Target = loadModelEntry("hf-llama-3.2-3b-instruct");
    const gemmaSmall = loadModelEntry("hf-gemma-3-270m");

    expect(qwen25Small).toBeDefined();
    expect(qwen3Small).toBeDefined();
    expect(qwen3MidThinking).toBeDefined();
    expect(qwen3Target).toBeDefined();
    expect(qwen35Target).toBeDefined();
    expect(llama32Target).toBeDefined();
    expect(gemmaSmall).toBeDefined();
    if (
      !qwen25Small ||
      !qwen3Small ||
      !qwen3MidThinking ||
      !qwen3Target ||
      !qwen35Target ||
      !llama32Target ||
      !gemmaSmall
    ) {
      return;
    }

    // 1. Self-pairing
    const selfPair = checkDraftCompatibility(qwen3Target, qwen3Target);
    expect(selfPair.compatible).toBe(false);
    expect(selfPair.reasons.some((r) => r.includes("self-pairing"))).toBe(true);

    // 2. Inverted size (larger model drafting for smaller model)
    const inverted = checkDraftCompatibility(qwen3Target, qwen3Small);
    expect(inverted.compatible).toBe(false);
    expect(inverted.reasons.some((r) => r.includes("strictly smaller"))).toBe(true);

    // 3. Cross-family / cross-vocabulary (Qwen2.5 -> Llama 3.2)
    const crossFamily = checkDraftCompatibility(qwen25Small, llama32Target);
    expect(crossFamily.compatible).toBe(false);
    expect(crossFamily.reasons.some((r) => r.includes("family mismatch"))).toBe(true);

    // 4. Qwen3 (151k vocab, BOS 151643) -> Qwen3.5 (248k vocab, BOS 248045)
    const qwen3ToQwen35 = checkDraftCompatibility(qwen3Small, qwen35Target);
    expect(qwen3ToQwen35.compatible).toBe(false);
    expect(qwen3ToQwen35.reasons.some((r) => r.includes("family mismatch"))).toBe(true);
    expect(qwen3ToQwen35.reasons.some((r) => r.includes("architecture mismatch"))).toBe(true);

    // 5. Gemma 3 -> Qwen3
    const gemmaToQwen3 = checkDraftCompatibility(gemmaSmall, qwen3Target);
    expect(gemmaToQwen3.compatible).toBe(false);

    // 6. Thinking-mode mismatch within same family (Qwen3 1.7B thinking -> Qwen3 4B non-thinking)
    const thinkingMismatch = checkDraftCompatibility(qwen3MidThinking, qwen3Target);
    expect(thinkingMismatch.compatible).toBe(false);
    expect(thinkingMismatch.reasons.some((r) => r.includes("thinking mode mismatch"))).toBe(true);
  });
});
