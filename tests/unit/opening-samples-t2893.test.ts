// T2893: Unit tests for bilingual empty-state 1-tap sample prompts in `src/page/opening.ts`.

import { afterEach, describe, expect, it, vi } from "vitest";
import type { SampleCategory } from "../../src/page/opening.ts";

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  get length(): number {
    return this.store.size;
  }
  clear(): void {
    this.store.clear();
  }
  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }
  key(index: number): string | null {
    return [...this.store.keys()][index] ?? null;
  }
  removeItem(key: string): void {
    this.store.delete(key);
  }
  setItem(key: string, value: string): void {
    this.store.set(key, value);
  }
}

async function importOpening() {
  vi.resetModules();
  vi.stubGlobal("location", { search: "" });
  vi.stubGlobal("navigator", { deviceMemory: 8, hardwareConcurrency: 4 });
  vi.stubGlobal("localStorage", new MemoryStorage());
  return import("../../src/page/opening.ts");
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("T2893: bilingual empty-state 1-tap sample prompts", () => {
  it("provides balanced ja and en sample presets covering coding, summary, translation, and reasoning", async () => {
    const opening = await importOpening();
    const expectedCategories: readonly SampleCategory[] = [
      "coding",
      "summary",
      "translation",
      "reasoning",
    ];

    const jaSamples = opening.getOpeningSamples("ja");
    const enSamples = opening.getOpeningSamples("en");

    expect(jaSamples.length).toBe(4);
    expect(enSamples.length).toBe(4);
    expect(opening.getOpeningSamples()).toHaveLength(8);

    const ids = new Set(opening.OPENING_SAMPLES.map((s) => s.id));
    expect(ids.size).toBe(opening.OPENING_SAMPLES.length);

    for (const cat of expectedCategories) {
      expect(jaSamples.some((s) => s.category === cat)).toBe(true);
      expect(enSamples.some((s) => s.category === cat)).toBe(true);
    }

    for (const sample of opening.OPENING_SAMPLES) {
      expect(sample.label.trim().length).toBeGreaterThan(0);
      expect(sample.prompt.trim().length).toBeGreaterThan(10);
    }
  });

  it("normalizes locale variants (ja-JP, en-US) and filters by category", async () => {
    const opening = await importOpening();

    expect(opening.getOpeningSamples("ja-JP").every((s) => s.locale === "ja")).toBe(true);
    expect(opening.getOpeningSamples("en-US").every((s) => s.locale === "en")).toBe(true);
    expect(opening.getOpeningSamples("fr-FR").every((s) => s.locale === "en")).toBe(true);

    const jaCoding = opening.getOpeningSamples("ja", "coding");
    expect(jaCoding).toHaveLength(1);
    expect(jaCoding[0]?.id).toBe("ja-coding-palindrome");

    const allReasoning = opening.getOpeningSamples(null, "reasoning");
    expect(allReasoning).toHaveLength(2);
    expect(allReasoning.map((s) => s.locale).sort()).toEqual(["en", "ja"]);
  });

  it("formats 1-tap execution payloads and throws Error for unknown sample IDs", async () => {
    const opening = await importOpening();

    const payload = opening.formatOpeningSampleTap("en-summary-webgpu");
    expect(payload.id).toBe("en-summary-webgpu");
    expect(payload.locale).toBe("en");
    expect(payload.category).toBe("summary");
    expect(payload.submitImmediately).toBe(true);
    expect(payload.prompt).toContain("WebGPU");

    expect(() => opening.pickOpeningSample("non-existent-id")).toThrow(Error);
    expect(() => opening.formatOpeningSampleTap("non-existent-id")).toThrow(
      /Unknown opening sample/,
    );
  });
});
