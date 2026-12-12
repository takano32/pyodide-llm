import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { chosenOf, sheetSays } from "../../src/page/choosing.ts";
import {
  detectDeviceEnv,
  loadPinnedModels,
  loadRecentModels,
  MAX_RECENT_MODELS,
  recordRecentModel,
  type StorageLike,
  togglePinnedModel,
} from "../../src/page/picker-state.ts";

describe("T2928: Python/TS boundary audit for choose.ts / choosing.ts / picker-state.ts", () => {
  it("keeps choosing.ts DOM-free and validates HF sheet inputs deterministically", () => {
    const src = readFileSync("src/page/choosing.ts", "utf-8");
    expect(src).not.toMatch(/\b(document|window|localStorage|fetch)\b/);

    expect(sheetSays("https://huggingface.co/owner/model/tree/main", "", "")).toEqual({
      repository: "owner/model",
      revision: "main",
      file: undefined,
    });
    expect(sheetSays("not-a-repo", "main", "")).toMatchObject({ wrong: "name" });
    expect(sheetSays("owner/model", "bad rev!", "")).toMatchObject({ wrong: "revision" });
    expect(() => chosenOf("nonexistent-model-id", undefined)).toThrow("Unknown model");
  });

  it("caps recent models, toggles pins, and tolerates corrupt storage in picker-state.ts", () => {
    const map = new Map<string, string>();
    const storage: StorageLike = {
      getItem: (k) => map.get(k) ?? null,
      setItem: (k, v) => {
        map.set(k, v);
      },
    };

    for (let i = 0; i < MAX_RECENT_MODELS + 3; i += 1) {
      recordRecentModel(`model-${i}`, storage);
    }
    const recent = loadRecentModels(storage);
    expect(recent).toHaveLength(MAX_RECENT_MODELS);
    expect(recent[0]).toBe(`model-${MAX_RECENT_MODELS + 2}`);

    // Ignored sentinel IDs
    expect(recordRecentModel("local", storage)).toEqual(recent);
    expect(recordRecentModel("__other__", storage)).toEqual(recent);

    // Pin toggle round-trip
    expect(togglePinnedModel("m1", storage)).toEqual(["m1"]);
    expect(loadPinnedModels(storage)).toEqual(["m1"]);
    expect(togglePinnedModel("m1", storage)).toEqual([]);

    // Corrupt JSON resilience
    map.set("pyodide-llm:recent-models", "{bad json");
    expect(loadRecentModels(storage)).toEqual([]);

    const env = detectDeviceEnv(false);
    expect(env.keeps).toBe(false);
    expect(typeof env.hasWebGpu).toBe("boolean");
  });

  it("verifies choose.ts / choosing.ts / picker-state.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of ["src/page/choose.ts", "src/page/choosing.ts", "src/page/picker-state.ts"]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
