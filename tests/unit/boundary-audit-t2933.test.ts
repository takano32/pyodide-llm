import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { sha256Hex } from "../../src/page/checkpoint-transfer.ts";
import { isLocalConverted, openHuggingFace, TOKENIZERS } from "../../src/page/folder.ts";
import { classifyLocalSelection } from "../../src/page/local-loader.ts";

describe("T2933: Python/TS boundary audit for checkpoint-transfer.ts / local-loader.ts / folder.ts", () => {
  it("computes deterministic SHA-256 via checkpoint-transfer barrel and preserves Python tokenizer SSOT", async () => {
    const hash = await sha256Hex(new TextEncoder().encode("pyodide-llm"));
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(TOKENIZERS.length).toBeGreaterThan(0);
    expect(isLocalConverted([])).toBe(false);
  });

  it("rejects malformed or non-object settings JSON in openHuggingFace with a clear error (T3158.1.2)", async () => {
    const gguf = () => new File([new Uint8Array(16)], "tiny.gguf");

    await expect(
      openHuggingFace([gguf(), new File(["{bad json"], "custom-settings.json")]),
    ).rejects.toThrow(/Invalid JSON in settings file custom-settings\.json/);

    for (const invalidBody of ["null", "[]", "[1, 2]", '"hello"', "42", "true"]) {
      await expect(
        openHuggingFace([gguf(), new File([invalidBody], "bad-shape.json")]),
      ).rejects.toThrow(/Settings file bad-shape\.json must contain a JSON object/);
    }
  });

  it("classifies local GGUF and HuggingFace selections cleanly in local-loader.ts", () => {
    const ggufPlan = classifyLocalSelection([
      { name: "model.gguf", size: 1024, readChunk: async () => new Uint8Array(0) },
    ]);
    expect(ggufPlan.mode).toBe("gguf");
    expect(ggufPlan.totalBytes).toBe(1024);

    const hfPlan = classifyLocalSelection([
      { name: "config.json", size: 64, readChunk: async () => new Uint8Array(0) },
      { name: "model.safetensors", size: 4096, readChunk: async () => new Uint8Array(0) },
    ]);
    expect(hfPlan.mode).toBe("hf_safetensors");
    expect(hfPlan.totalBytes).toBe(4096);
    expect(hfPlan.configFile?.size).toBe(64);
  });

  it("verifies checkpoint-transfer.ts / local-loader.ts / folder.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of [
      "src/page/checkpoint-transfer.ts",
      "src/page/local-loader.ts",
      "src/page/folder.ts",
    ]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
