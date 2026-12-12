import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { LIMITS, linkSettings, parseStopStrings } from "../../src/page/fields.ts";
import { addressWith } from "../../src/page/parameters.ts";
import {
  deserializePresetJson,
  PresetValidationError,
  serializePresetJson,
  validatePreset,
} from "../../src/page/presets.ts";

describe("T2929: Python/TS boundary audit for parameters.ts / presets.ts / fields.ts", () => {
  it("keeps parameters.ts and fields.ts DOM-free and enforces numeric/stop bounds", () => {
    for (const rel of ["src/page/parameters.ts", "src/page/fields.ts"]) {
      const src = readFileSync(rel, "utf-8");
      expect(src).not.toMatch(/\b(document|window|localStorage|fetch)\b/);
    }

    expect(parseStopStrings("END, , STOP, END")).toEqual(["END", "STOP"]);
    const params = new URLSearchParams("temperature=999&top_p=-1&seed=42");
    const linked = linkSettings(params);
    expect(linked.temperature).toBeUndefined();
    expect(linked.top_p).toBeUndefined();
    expect(linked.seed).toBe(42);
    expect(LIMITS.temperature.low).toBeLessThan(LIMITS.temperature.high);

    const updated = addressWith("https://example.com/?model=old&seed=7", { model: "new", seed: null });
    expect(updated).toBe("https://example.com/?model=new");
  });

  it("enforces strict schema validation and JSON round-trip in presets.ts", () => {
    const valid = validatePreset({
      schema_version: 1,
      name: "Test Preset",
      model: "qwen3-0.6b",
      system_prompt: "Be concise.",
      temperature: 0.7,
      top_p: 0.9,
      top_k: 40,
      max_tokens: 256,
      repeat_penalty: 1.1,
    });
    const roundTripped = deserializePresetJson(serializePresetJson(valid));
    expect(roundTripped.name).toBe("Test Preset");
    expect(roundTripped.temperature).toBe(0.7);

    expect(() => validatePreset(null)).toThrow(PresetValidationError);
    expect(() => validatePreset({ schema_version: 99, name: "bad" })).toThrow(PresetValidationError);
    expect(() => deserializePresetJson("{not-json")).toThrow(PresetValidationError);
  });

  it("verifies parameters.ts / presets.ts / fields.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of ["src/page/parameters.ts", "src/page/presets.ts", "src/page/fields.ts"]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
