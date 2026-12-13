import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { LIMITS, linkSettings, parseStopStrings } from "../../src/page/fields.ts";
import type { Model } from "../../src/page/model.ts";
import { MODEL_NAMES, NAMES, addressOf, addressWith } from "../../src/page/parameters.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const PARAMETERS_SRC = fs.readFileSync(path.join(ROOT, "src/page/parameters.ts"), "utf8");

function makeModel(overrides: Partial<Model>): Model {
  return {
    id: "qwen25-0.5b",
    name: "Qwen2.5 0.5B",
    options: {},
    generation: { steps: 0, temperature: 0.7 },
    prompt: "",
    placeholder: "",
    ...overrides,
  };
}

describe("Page module audit: src/page/parameters.ts (T2051)", () => {
  it("satisfies strict TypeScript cleanliness and stays pure/DOM-free for lazy and Node consumption", () => {
    const codeOnly = PARAMETERS_SRC.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    expect(codeOnly).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(PARAMETERS_SRC).not.toContain("@ts-ignore");
    expect(PARAMETERS_SRC).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(codeOnly).not.toMatch(/\b(?:window|document|location|localStorage)\b/);
  });

  it("partitions NAMES into model/engine/visit/translation categories and preserves MODEL_NAMES order", () => {
    expect(MODEL_NAMES).toEqual([
      "model",
      "hf",
      "revision",
      "file",
      "checkpoint",
      "tokenizer",
      "template",
      "prompt",
    ]);

    const categories = new Set(Object.values(NAMES));
    expect(categories).toEqual(new Set(["model", "engine", "visit", "translation"]));
    expect(NAMES.target).toBe("translation");
    expect(NAMES.form).toBe("translation");
    expect(NAMES.threads).toBe("engine");
    expect(NAMES.context).toBe("engine");
  });

  it("sets, deletes, and preserves query parameters cleanly in addressWith()", () => {
    const base = "https://example.test/?model=old&temperature=0.7&threads=4#section";
    const updated = addressWith(base, { model: "gemma3-1b", threads: null, target: "ja" });
    const parsed = new URL(updated);

    expect(parsed.searchParams.get("model")).toBe("gemma3-1b");
    expect(parsed.searchParams.get("temperature")).toBe("0.7");
    expect(parsed.searchParams.get("threads")).toBeNull();
    expect(parsed.searchParams.get("target")).toBe("ja");
    expect(parsed.hash).toBe("#section");

    expect(() => addressWith("not-a-valid-url", { model: "x" })).toThrow();
  });

  it("serializes catalog, Hugging Face, direct-URL, and local-disk models via addressOf() without leaking stale params", () => {
    const dirtyHref =
      "https://example.test/?hf=org/old&revision=dev&file=old.gguf&checkpoint=https://c&tokenizer=https://t&temperature=0.8&threads=4";

    // 1. Catalog model clears all unlisted/HF/URL params while preserving engine & sampling params.
    const catalogUrl = new URL(addressOf(makeModel({ id: "smollm2-135m" }), dirtyHref));
    expect(catalogUrl.searchParams.get("model")).toBe("smollm2-135m");
    expect(catalogUrl.searchParams.get("hf")).toBeNull();
    expect(catalogUrl.searchParams.get("revision")).toBeNull();
    expect(catalogUrl.searchParams.get("file")).toBeNull();
    expect(catalogUrl.searchParams.get("checkpoint")).toBeNull();
    expect(catalogUrl.searchParams.get("tokenizer")).toBeNull();
    expect(catalogUrl.searchParams.get("temperature")).toBe("0.8");
    expect(catalogUrl.searchParams.get("threads")).toBe("4");

    // 2. Unlisted HF model with non-main revision and explicit GGUF file.
    const hfUrl = new URL(
      addressOf(
        makeModel({
          id: "local",
          hf: { repo: "Qwen/Qwen2.5-0.5B", revision: "v2", weights: "model-q4_k.gguf" },
          template: "chatml",
          prompt: "Hello",
        }),
        dirtyHref,
      ),
    );
    expect(hfUrl.searchParams.get("model")).toBeNull();
    expect(hfUrl.searchParams.get("hf")).toBe("Qwen/Qwen2.5-0.5B");
    expect(hfUrl.searchParams.get("revision")).toBe("v2");
    expect(hfUrl.searchParams.get("file")).toBe("model-q4_k.gguf");
    expect(hfUrl.searchParams.get("template")).toBe("chatml");
    expect(hfUrl.searchParams.get("prompt")).toBe("Hello");

    // 3. Direct checkpoint + tokenizer URL model.
    const directUrl = new URL(
      addressOf(
        makeModel({
          id: "local",
          url: { checkpoint: "https://cdn.example/m.bin", tokenizer: "https://cdn.example/tok.bin" },
        }),
        dirtyHref,
      ),
    );
    expect(directUrl.searchParams.get("checkpoint")).toBe("https://cdn.example/m.bin");
    expect(directUrl.searchParams.get("tokenizer")).toBe("https://cdn.example/tok.bin");
    expect(directUrl.searchParams.get("hf")).toBeNull();

    // 4. Local disk model clears all MODEL_NAMES.
    const diskUrl = new URL(addressOf(makeModel({ id: "local" }), dirtyHref));
    for (const key of MODEL_NAMES) {
      expect(diskUrl.searchParams.get(key)).toBeNull();
    }
    expect(diskUrl.searchParams.get("temperature")).toBe("0.8");
  });

  it("validates sampling parameter bounds via fields.ts LIMITS and linkSettings() roundtrip with addressWith()", () => {
    // All numeric sampling limits have valid finite low < high bounds.
    for (const [key, lim] of Object.entries(LIMITS)) {
      expect(Number.isFinite(lim.low), `${key}.low`).toBe(true);
      expect(Number.isFinite(lim.high), `${key}.high`).toBe(true);
      expect(lim.low, `${key} low < high`).toBeLessThan(lim.high);
    }

    const url = new URL(
      addressWith("https://example.test/", {
        temperature: "0.75",
        topp: "0.9",
        steps: "128",
        seed: "42",
        top_k: "40",
        min_p: "0.05",
        repetition_penalty: "1.1",
        stop: "END,###,END",
      }),
    );
    const linked = linkSettings(url.searchParams);
    expect(linked.temperature).toBe(0.75);
    expect(linked.topp).toBe(0.9);
    expect(linked.steps).toBe(128);
    expect(linked.seed).toBe(42);
    expect(linked.top_k).toBe(40);
    expect(linked.min_p).toBe(0.05);
    expect(linked.repetition_penalty).toBe(1.1);
    expect(linked.stop).toEqual(["END", "###"]);

    // Out-of-range or NaN sampling params are safely rejected/omitted.
    const invalid = new URLSearchParams("temperature=NaN&topp=99&steps=-5&mirostat_mode=9");
    const parsedInvalid = linkSettings(invalid);
    expect(parsedInvalid.temperature).toBeUndefined();
    expect(parsedInvalid.topp).toBeUndefined();
    expect(parsedInvalid.steps).toBeUndefined();
    expect(parsedInvalid.mirostat_mode).toBeUndefined();

    // Stop strings deduplicate, trim, cap at 16 entries, and truncate at 256 chars.
    const manyStops = Array.from({ length: 20 }, (_, i) => `s${i}`).join(",");
    expect(parseStopStrings(manyStops)).toHaveLength(16);
    expect(parseStopStrings("a".repeat(400))[0]).toHaveLength(256);
  });
});
