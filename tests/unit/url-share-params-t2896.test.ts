import { describe, expect, it } from "vitest";
import {
  addressWith,
  assertValidShareSettings,
  isSafeModelId,
  parseSafeLocale,
  parseShareParams,
  sanitizeShareSettings,
  serializeShareSettings,
  type ShareableSettings,
} from "../../src/page/parameters.js";

describe("T2896: safe validation and roundtrip for shareable URL settings", () => {
  it("roundtrips valid settings through query parameters", () => {
    const settings: ShareableSettings = {
      model: "hf-qwen3-4b-instruct-2507",
      locale: "ja",
      context: 8192,
      bits: 6,
      threads: 4,
      temperature: 0.7,
      topp: 0.9,
      steps: 512,
      seed: 42,
      reasoning: true,
    };

    const url = serializeShareSettings("https://example.com/app/?unrelated=keep", settings);
    expect(url).toContain("unrelated=keep");
    expect(url).toContain("model=hf-qwen3-4b-instruct-2507");
    expect(url).toContain("locale=ja");
    expect(parseShareParams(url)).toEqual(settings);
  });

  it("roundtrips valid settings through hash parameters and relative paths", () => {
    const settings: ShareableSettings = {
      model: "smollm2-360m.q8",
      locale: "en",
      context: 4096,
      bits: 8,
      reasoning: false,
    };

    const hashed = serializeShareSettings("/chat/?view=1", settings, { target: "hash" });
    expect(hashed.startsWith("/chat/?view=1#")).toBe(true);
    expect(parseShareParams(hashed)).toEqual(settings);

    // Supports hash-prefixed query form (#?model=...&locale=ja)
    expect(parseShareParams("/#?model=hf-pythia-410m&locale=ja-JP")).toEqual({
      model: "hf-pythia-410m",
      locale: "ja",
    });
  });

  it("rejects XSS, control characters, path traversal, and invalid locales", () => {
    const unsafeUrl =
      "https://example.com/?model=%3Cscript%3Ealert(1)%3C%2Fscript%3E&locale=javascript:alert(1)&context=4096";
    expect(parseShareParams(unsafeUrl)).toEqual({ context: 4096 });

    expect(isSafeModelId("hf-qwen3-4b")).toBe(true);
    expect(isSafeModelId("../etc/passwd")).toBe(false);
    expect(isSafeModelId("model..name")).toBe(false);
    expect(isSafeModelId("model\u0000id")).toBe(false);
    expect(isSafeModelId("model\nid")).toBe(false);
    expect(isSafeModelId('model"onclick=1')).toBe(false);
    expect(isSafeModelId("a".repeat(129))).toBe(false);

    expect(parseSafeLocale("ja")).toBe("ja");
    expect(parseSafeLocale("JA-JP")).toBe("ja");
    expect(parseSafeLocale("en-US")).toBe("en");
    expect(parseSafeLocale("fr")).toBeUndefined();
    expect(parseSafeLocale("ja\u007f")).toBeUndefined();
    expect(parseSafeLocale("en<svg>")).toBeUndefined();
  });

  it("enforces numeric boundaries and rejects out-of-range or malformed values", () => {
    // Exact min/max boundaries succeed
    const minValid = parseShareParams(
      "?context=128&threads=1&bits=6&temperature=0&topp=0&steps=0&seed=0",
    );
    expect(minValid).toEqual({
      context: 128,
      threads: 1,
      bits: 6,
      temperature: 0,
      topp: 0,
      steps: 0,
      seed: 0,
    });

    const maxValid = parseShareParams(
      "?context=1048576&threads=128&bits=8&temperature=2&topp=1&steps=65536&seed=2147483647",
    );
    expect(maxValid).toEqual({
      context: 1048576,
      threads: 128,
      bits: 8,
      temperature: 2,
      topp: 1,
      steps: 65536,
      seed: 2147483647,
    });

    // Out-of-range, negative, scientific notation, and non-numeric values are rejected
    const outOfRange = parseShareParams(
      "?context=127&threads=129&bits=4&temperature=2.1&topp=1.01&steps=-1&seed=1e5&reasoning=maybe",
    );
    expect(outOfRange).toEqual({});

    const overflowContext = parseShareParams("?context=1048577&threads=0&temperature=-0.1");
    expect(overflowContext).toEqual({});
  });

  it("sanitizes silently by default and throws Error in strict mode", () => {
    const sanitized = sanitizeShareSettings({
      model: "<img src=x onerror=alert(1)>",
      locale: "ja",
      context: 99,
      threads: 2,
    });
    expect(sanitized).toEqual({ locale: "ja", threads: 2 });

    expect(() =>
      assertValidShareSettings({
        model: "javascript:alert(1)",
        locale: "ja",
      }),
    ).toThrow(Error);

    expect(() =>
      serializeShareSettings(
        "https://example.com/",
        { model: "valid-model", context: 99999999 },
        { strict: true },
      ),
    ).toThrow(Error);
  });

  it("keeps addressWith compatible with existing parameter names", () => {
    const next = addressWith("https://example.com/?model=a", { context: "4096" });
    expect(next).toBe("https://example.com/?model=a&context=4096");
  });
});
