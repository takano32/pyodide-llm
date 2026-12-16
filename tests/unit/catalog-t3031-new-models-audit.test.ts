import { describe, expect, it } from "vitest";
import { LICENSES, MODELS, memoryWarning, modelBytes } from "../../src/models.ts";

const T3031_SPOT_IDS = [
  "hf-gemma-4-e2b-qat-q4",
  "hf-gemma-4-26b-a4b-qat-q4",
  "hf-medgemma-1.5-4b-q4",
  "hf-hermes-3-llama-3.1-8b-q4",
  "hf-llama-3.1-nemotron-nano-8b-q4",
  "hf-devstral-small-2507-q4",
  "hf-magistral-small-2506-q4",
  "hf-phi-4-mini-instruct-q8",
  "hf-granite-4.2-8b-q4",
  "hf-lfm2.5-1.2b-jp-q4",
  "hf-minicpm4.1-8b-q4",
  "hf-smollm3-3b-iq2",
  "hf-yi-1.5-34b-chat-iq2",
  "hf-pythia-12b-deduped-q4",
  "hf-stablelm-2-12b-chat-q4",
  "hf-gpt-oss-20b-q8",
] as const;

describe("T3031: Gemma / Llama / Mistral / Phi / Granite / LFM / Other GGUF expansion audit", () => {
  it("registers representative T3031 models with pinned commits, licenses, and valid note suffixes", () => {
    const byId = new Map(MODELS.map((m) => [m.id, m]));
    expect(MODELS.length).toBeGreaterThanOrEqual(552);

    for (const id of T3031_SPOT_IDS) {
      const entry = byId.get(id);
      if (!entry) throw new Error(`missing ${id}`);
      expect(entry.hf?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(entry.hf?.vocabulary?.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(LICENSES[entry.hf?.repo ?? ""]).toBeTruthy();
      expect(LICENSES[entry.hf?.vocabulary?.repo ?? ""]).toBeTruthy();

      const needsDesktop = memoryWarning(entry, 4) !== "";
      expect(entry.note.includes(" · desktop only")).toBe(needsDesktop);
      const bytes = modelBytes(entry);
      const needsWideBrowsers = Boolean(entry.wide) || (bytes !== undefined && bytes > 2 ** 32);
      expect(entry.note.includes(" · Chrome and Firefox")).toBe(needsWideBrowsers);
    }
  });
});
