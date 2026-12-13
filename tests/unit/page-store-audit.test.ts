import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  activeModelId,
  activeModelName,
  isGenerating,
  isOffline,
  keptModelIds,
  streamedTokens,
} from "../../src/page/store.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SOURCE = readFileSync(resolve(REPO_ROOT, "src/page/store.ts"), "utf8");

describe("src/page/store.ts audit & contract tests (T2064)", () => {
  afterEach(() => {
    activeModelId.value = "";
    activeModelName.value = "";
    isGenerating.value = false;
    streamedTokens.value = 0;
    keptModelIds.value = new Set();
    isOffline.value = false;
  });

  describe("initial state & reactive signal integrity", () => {
    it("initializes all 6 signals to safe deterministic defaults", () => {
      expect(activeModelId.value).toBe("");
      expect(activeModelName.value).toBe("");
      expect(isGenerating.value).toBe(false);
      expect(streamedTokens.value).toBe(0);
      expect(keptModelIds.value.size).toBe(0);
      expect(typeof isOffline.value).toBe("boolean");
    });

    it("notifies subscribers on state transitions and supports clean unsubscribe", () => {
      const seenGenerating: boolean[] = [];
      const seenTokens: number[] = [];

      const unsubGen = isGenerating.subscribe((v) => seenGenerating.push(v));
      const unsubTok = streamedTokens.subscribe((v) => seenTokens.push(v));

      isGenerating.value = true;
      streamedTokens.value = 12;
      streamedTokens.value = 24;
      isGenerating.value = false;

      unsubGen();
      unsubTok();

      // Updates after unsubscribe must not notify detached listeners
      isGenerating.value = true;
      streamedTokens.value = 99;

      expect(seenGenerating).toEqual([false, true, false]);
      expect(seenTokens).toEqual([0, 12, 24]);
    });

    it("tracks immutable ReadonlySet replacements for keptModelIds and model metadata", () => {
      const observedSizes: number[] = [];
      const unsub = keptModelIds.subscribe((set) => observedSizes.push(set.size));

      activeModelId.value = "qwen2.5-0.5b";
      activeModelName.value = "Qwen 2.5 0.5B";
      keptModelIds.value = new Set(["qwen2.5-0.5b"]);
      keptModelIds.value = new Set(["qwen2.5-0.5b", "lfm2.5-350m"]);

      unsub();

      expect(activeModelId.value).toBe("qwen2.5-0.5b");
      expect(activeModelName.value).toBe("Qwen 2.5 0.5B");
      expect(keptModelIds.value.has("qwen2.5-0.5b")).toBe(true);
      expect(keptModelIds.value.has("lfm2.5-350m")).toBe(true);
      expect(observedSizes).toEqual([0, 1, 2]);
    });
  });

  describe("SSR/Node safety, lazy-load boundary, and strict TypeScript compliance", () => {
    it("guards navigator access for SSR/Node and imports only @preact/signals", () => {
      const imports = SOURCE.match(/^\s*import\s+.*$/gm) ?? [];
      expect(imports).toEqual(['import { signal } from "@preact/signals";']);
      expect(SOURCE).toContain('typeof navigator !== "undefined" && navigator.onLine === false');
      expect(SOURCE).not.toMatch(/\bdocument\b|\bwindow\b|\blocalStorage\b/);
    });

    it("enforces ReadonlySet immutability and strict TypeScript guardrails", () => {
      expect(SOURCE).toContain("signal<ReadonlySet<string>>(new Set())");
      expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(SOURCE).not.toContain("@ts-ignore");
      expect(SOURCE).not.toContain("@ts-expect-error");
      expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    });
  });
});
