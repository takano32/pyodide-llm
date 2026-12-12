import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  EMBED_PROTOCOL,
  EMBED_PROTOCOL_VERSION,
  validateEmbedMessage,
  validateEmbedSrc,
} from "../../src/page/embed-bridge.ts";
import { normalizeOpenAIError, OpenAICompatError } from "../../src/page/openai-client.ts";

describe("T2936: Python/TS boundary audit for embed-bridge.ts / embed-element.ts / openai-client.ts", () => {
  it("validates embed protocol and normalizes OpenAI-compatible errors deterministically", () => {
    expect(validateEmbedSrc("https://example.com/embed/").ok).toBe(true);
    expect(
      validateEmbedMessage({
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "ready",
      }).ok,
    ).toBe(true);

    const err = normalizeOpenAIError(new Error("Context length exceeded"));
    expect(err).toBeInstanceOf(OpenAICompatError);
    expect(err.toJSON().error.message).toContain("Context length");
  });

  it("verifies embed-bridge.ts / embed-element.ts / openai-client.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of [
      "src/page/embed-bridge.ts",
      "src/page/embed-element.ts",
      "src/page/openai-client.ts",
    ]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
