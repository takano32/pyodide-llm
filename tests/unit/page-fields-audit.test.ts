import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  changedFrom,
  defaults,
  FIELDS,
  LIMITS,
  linkSettings,
  parseStopStrings,
  type Settings,
} from "../../src/page/fields.ts";
import type { Model } from "../../src/page/model.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SOURCE = readFileSync(resolve(REPO_ROOT, "src/page/fields.ts"), "utf8");

function makeModel(generation: Partial<Model["generation"]> = {}): Model {
  return {
    id: "test-model",
    name: "Test Model",
    size: "1B",
    context: 4096,
    generation: {
      temperature: 0.7,
      steps: 0,
      ...generation,
    },
  };
}

describe("src/page/fields.ts audit & contract tests (T2027)", () => {
  describe("LIMITS & defaults invariants", () => {
    it("defines valid low < high bounds for all 15 numeric Sampled keys", () => {
      const keys = Object.keys(LIMITS);
      expect(keys).toHaveLength(15);
      for (const [, spec] of Object.entries(LIMITS)) {
        expect(Number.isFinite(spec.low)).toBe(true);
        expect(Number.isFinite(spec.high)).toBe(true);
        expect(spec.low).toBeLessThan(spec.high);
      }
      expect(LIMITS.steps.whole).toBe(true);
      expect(LIMITS.seed.whole).toBe(true);
      expect(LIMITS.top_k.whole).toBe(true);
      expect(LIMITS.thinking.whole).toBe(true);
      expect(LIMITS.mirostat_mode.whole).toBe(true);
    });

    it("merges model generation defaults over base sampling defaults", () => {
      const base = defaults(makeModel());
      expect(base.temperature).toBe(0.7);
      expect(base.steps).toBe(0);
      expect(base.topp).toBe(0.9);
      expect(base.repetition_penalty).toBe(1.0);
      expect(base.frequency_penalty).toBe(0);
      expect(base.mirostat_tau).toBe(5);

      const overridden = defaults(makeModel({ temperature: 0, topp: 0.95, repetition_penalty: 1.15 }));
      expect(overridden.temperature).toBe(0);
      expect(overridden.topp).toBe(0.95);
      expect(overridden.repetition_penalty).toBe(1.15);
    });
  });

  describe("parseStopStrings & linkSettings validation", () => {
    it("trims, deduplicates, truncates at 256 chars, and caps stop strings at 16 entries", () => {
      expect(parseStopStrings("")).toEqual([]);
      expect(parseStopStrings(" , , ")).toEqual([]);
      expect(parseStopStrings(" END , ### , END ,  stop ")).toEqual(["END", "###", "stop"]);

      const longToken = "x".repeat(400);
      expect(parseStopStrings(longToken)[0]?.length).toBe(256);

      const twenty = Array.from({ length: 20 }, (_, i) => `s${i}`).join(",");
      const parsed = parseStopStrings(twenty);
      expect(parsed).toHaveLength(16);
      expect(parsed[0]).toBe("s0");
      expect(parsed[15]).toBe("s15");
    });

    it("parses valid URLSearchParams, rounds whole-number params, and rejects out-of-range or NaN values", () => {
      const params = new URLSearchParams(
        "temperature=0.8&topp=0.95&steps=256&seed=42&mirostat_mode=2&stop=END,###&stop=STOP",
      );
      const linked = linkSettings(params);
      expect(linked.temperature).toBe(0.8);
      expect(linked.topp).toBe(0.95);
      expect(linked.steps).toBe(256);
      expect(linked.seed).toBe(42);
      expect(linked.mirostat_mode).toBe(2);
      expect(linked.stop).toEqual(["END", "###", "STOP"]);

      const invalid = new URLSearchParams("temperature=99&topp=-1&steps=-5&seed=abc&mirostat_mode=5");
      expect(linkSettings(invalid)).toEqual({});

      expect(linkSettings(new URLSearchParams("steps=3.5"))).toEqual({ steps: 4 });
    });

    it("supports parameter sources without getAll()", () => {
      const minimal = {
        get(name: string): string | null {
          if (name === "temperature") return "0.5";
          if (name === "stop") return "DONE,END";
          return null;
        },
      };
      expect(linkSettings(minimal)).toEqual({ temperature: 0.5, stop: ["DONE", "END"] });
    });
  });

  describe("FIELDS formatting, mobile 375px compactness, and changedFrom equivalence", () => {
    it("formats all 6 range fields compactly for narrow 375px sheets and maps steps <-> longest", () => {
      expect(FIELDS).toHaveLength(6);
      const ids = new Set(FIELDS.map((f) => f.id));
      expect(ids.size).toBe(FIELDS.length);

      const tempField = FIELDS.find((f) => f.key === "temperature");
      const stepsField = FIELDS.find((f) => f.key === "steps");
      const tauField = FIELDS.find((f) => f.key === "mirostat_tau");

      expect(tempField?.said(0)).toBe("greedy");
      expect(tempField?.said(0.7)).toBe("0.70");
      expect(tauField?.said(5)).toBe("5.0");

      expect(stepsField?.shown?.(0, 4096)).toBe(4096);
      expect(stepsField?.shown?.(512, 4096)).toBe(512);
      expect(stepsField?.shown?.(8192, 4096)).toBe(4096);
      expect(stepsField?.taken?.(4096, 4096)).toBe(0);
      expect(stepsField?.taken?.(512, 4096)).toBe(512);
    });

    it("treats steps=0 and steps>=longest as equivalent in changedFrom and detects stop/numeric diffs", () => {
      const usual: Settings = defaults(makeModel({ temperature: 0.7, steps: 0 }));
      expect(changedFrom({ ...usual, steps: 4096 }, usual, 4096)).toBe(false);
      expect(changedFrom({ ...usual, steps: 256 }, usual, 4096)).toBe(true);
      expect(changedFrom({ ...usual, temperature: 0.8 }, usual, 4096)).toBe(true);
      expect(changedFrom({ ...usual, stop: ["END"] }, usual, 4096)).toBe(true);
      expect(changedFrom({ ...usual, stop: ["END"] }, { ...usual, stop: ["END"] }, 4096)).toBe(false);
    });
  });

  describe("lazy-load boundary and strict TypeScript compliance", () => {
    it("stays DOM-free, worker-free, and complies with strict TS guardrails", () => {
      expect(SOURCE).not.toMatch(/\bdocument\b|\bwindow\b|\blocalStorage\b/);
      expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(SOURCE).not.toContain("@ts-ignore");
      expect(SOURCE).not.toContain("@ts-expect-error");
      expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    });
  });
});
