import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  AGENTS_A1_SAMPLING,
  atOnce,
  BONSAI_2_SAMPLING,
  BONSAI_27B_SAMPLING,
  graniteSampling,
  greedy,
  JAPANESE_SAMPLING,
  QWEN35_JA_SFT_SAMPLING,
  QWEN35_SAMPLING,
  SALUKI_SAMPLING,
  SPARK_SAMPLING,
  sampled,
  THOUGHT_BUDGET,
  thinking,
  thinks,
} from "../../src/models/sampling.ts";
import { LIMITS } from "../../src/page/fields.ts";
import type { Sampled } from "../../src/runtime/contracts/messages.ts";
import { parseValue, SampledSettingsSchema } from "../../src/runtime/schemas.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SOURCE = readFileSync(resolve(REPO_ROOT, "src/models/sampling.ts"), "utf8");

const ALL_PRESETS: readonly (readonly [string, Sampled])[] = [
  ["greedy", greedy],
  ["JAPANESE_SAMPLING", JAPANESE_SAMPLING],
  ["thinking", thinking],
  ["atOnce", atOnce],
  ["QWEN35_SAMPLING.thinking", QWEN35_SAMPLING.thinking],
  ["QWEN35_SAMPLING.atOnce", QWEN35_SAMPLING.atOnce],
  ["AGENTS_A1_SAMPLING.thinking", AGENTS_A1_SAMPLING.thinking],
  ["AGENTS_A1_SAMPLING.atOnce", AGENTS_A1_SAMPLING.atOnce],
  ["BONSAI_2_SAMPLING.thinking", BONSAI_2_SAMPLING.thinking],
  ["BONSAI_2_SAMPLING.atOnce", BONSAI_2_SAMPLING.atOnce],
  ["BONSAI_27B_SAMPLING.thinking", BONSAI_27B_SAMPLING.thinking],
  ["BONSAI_27B_SAMPLING.atOnce", BONSAI_27B_SAMPLING.atOnce],
  ["QWEN35_JA_SFT_SAMPLING.thinking", QWEN35_JA_SFT_SAMPLING.thinking],
  ["QWEN35_JA_SFT_SAMPLING.atOnce", QWEN35_JA_SFT_SAMPLING.atOnce],
  ["SALUKI_SAMPLING.thinking", SALUKI_SAMPLING.thinking],
  ["SALUKI_SAMPLING.atOnce", SALUKI_SAMPLING.atOnce],
  ["graniteSampling", graniteSampling],
  ["SPARK_SAMPLING.thinking", SPARK_SAMPLING.thinking],
  ["SPARK_SAMPLING.atOnce", SPARK_SAMPLING.atOnce],
];

describe("src/models/sampling.ts audit & contract tests (T2082)", () => {
  describe("default sampling parameter ranges & schema clamping safety", () => {
    it("keeps every exported preset within LIMITS and SampledSettingsSchema bounds", () => {
      for (const [name, preset] of ALL_PRESETS) {
        expect(preset.steps, `${name}.steps`).toBe(0);

        if (preset.temperature !== undefined) {
          expect(preset.temperature, `${name}.temperature`).toBeGreaterThanOrEqual(LIMITS.temperature.low);
          expect(preset.temperature, `${name}.temperature`).toBeLessThanOrEqual(LIMITS.temperature.high);
          expect(parseValue(SampledSettingsSchema.entries.temperature, preset.temperature)).toBe(preset.temperature);
        }
        if (preset.topp !== undefined) {
          expect(preset.topp, `${name}.topp`).toBeGreaterThanOrEqual(LIMITS.topp.low);
          expect(preset.topp, `${name}.topp`).toBeLessThanOrEqual(LIMITS.topp.high);
          expect(parseValue(SampledSettingsSchema.entries.topp, preset.topp)).toBe(preset.topp);
        }
        if (preset.repetition_penalty !== undefined) {
          expect(preset.repetition_penalty, `${name}.repetition_penalty`).toBeGreaterThanOrEqual(
            LIMITS.repetition_penalty.low,
          );
          expect(preset.repetition_penalty, `${name}.repetition_penalty`).toBeLessThanOrEqual(
            LIMITS.repetition_penalty.high,
          );
          expect(parseValue(SampledSettingsSchema.entries.repetition_penalty, preset.repetition_penalty)).toBe(
            preset.repetition_penalty,
          );
        }
        if (preset.top_k !== undefined) {
          expect(Number.isInteger(preset.top_k), `${name}.top_k`).toBe(true);
          expect(preset.top_k, `${name}.top_k`).toBeGreaterThanOrEqual(LIMITS.top_k.low);
          expect(preset.top_k, `${name}.top_k`).toBeLessThanOrEqual(LIMITS.top_k.high);
          expect(parseValue(SampledSettingsSchema.entries.top_k, preset.top_k)).toBe(preset.top_k);
        }
        if (preset.min_p !== undefined) {
          expect(preset.min_p, `${name}.min_p`).toBeGreaterThanOrEqual(LIMITS.min_p.low);
          expect(preset.min_p, `${name}.min_p`).toBeLessThanOrEqual(LIMITS.min_p.high);
          expect(parseValue(SampledSettingsSchema.entries.min_p, preset.min_p)).toBe(preset.min_p);
        }
        if (preset.presence_penalty !== undefined) {
          expect(preset.presence_penalty, `${name}.presence_penalty`).toBeGreaterThanOrEqual(
            LIMITS.presence_penalty.low,
          );
          expect(preset.presence_penalty, `${name}.presence_penalty`).toBeLessThanOrEqual(
            LIMITS.presence_penalty.high,
          );
          expect(parseValue(SampledSettingsSchema.entries.presence_penalty, preset.presence_penalty)).toBe(
            preset.presence_penalty,
          );
        }
      }
    });

    it("builds sampled() presets cleanly and preserves greedy & Japanese defaults", () => {
      expect(sampled(1.1)).toEqual({ steps: 0, temperature: 0.7, topp: 0.9, repetition_penalty: 1.1 });
      expect(JAPANESE_SAMPLING).toEqual({ steps: 0, temperature: 0.7, topp: 0.9, repetition_penalty: 1.1 });
      expect(greedy).toEqual({ steps: 0, temperature: 0.0 });
    });

    it("defines a safe THOUGHT_BUDGET with headroom for prompt + answer and normalizes thinks()", () => {
      expect(THOUGHT_BUDGET).toBe(3584);
      expect(Number.isInteger(THOUGHT_BUDGET)).toBe(true);
      expect(THOUGHT_BUDGET).toBeGreaterThan(0);
      expect(THOUGHT_BUDGET).toBeLessThan(4096);

      expect(thinks({})).toBe(false);
      expect(thinks({ thinks: false })).toBe(false);
      expect(thinks({ thinks: true })).toBe(true);
    });
  });

  describe("lazy-load isolation & strict TypeScript compliance", () => {
    it("uses type-only imports and complies with strict TypeScript guardrails", () => {
      const imports = SOURCE.match(/^\s*import\s+.*$/gm) ?? [];
      expect(imports).toEqual(['import type { Sampled } from "../runtime/contracts/messages.ts";']);
      expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(SOURCE).not.toContain("@ts-ignore");
      expect(SOURCE).not.toContain("@ts-expect-error");
      expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    });
  });
});
