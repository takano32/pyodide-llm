// T2071: Audit & contract unit tests for src/page/translating.ts covering strict
// TypeScript compliance, pure/lazy-load boundary, Unicode/surrogate-pair safety,
// glossary parsing, one-click JA<->EN handoff, i18n/a11y labels, and mobile 375px conciseness.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildOneClickTranslationHandoff,
  detectTranslationDirection,
  extrasAsked,
  FORMS,
  formable,
  formatOneClickTranslateLabel,
  GLOSSARY_SEPARATORS,
  glossaryOf,
  glossaryWarning,
  moreSaid,
  TARGETS,
  translateAsked,
  unreadSaid,
  withoutLast,
} from "../../src/page/translating.ts";

const ROOT = process.cwd();
const MODULE_PATH = path.resolve(ROOT, "src/page/translating.ts");
const SOURCE = fs.readFileSync(MODULE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/translating.ts strict TypeScript, purity & lazy-load boundary (T2071)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, non-const type casts, or non-null assertions", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+(?!const\b)[A-Za-z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });

  it("stays pure (zero DOM globals) and imports only static translation facts", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/\b(document|window|navigator|HTMLElement|localStorage)\b/);

    const valueImports = Array.from(SOURCE.matchAll(/^import\s+(?!type\s).*?from\s+["']([^"']+)["'];/gm)).map(
      (m) => m[1],
    );
    expect(valueImports).toEqual(["../runtime/built/facts/translation.ts"]);
  });
});

describe("src/page/translating.ts targets, forms, and Unicode withoutLast invariants (T2071)", () => {
  it("populates TARGETS and FORMS and validates translateAsked/formable fallbacks", () => {
    expect(TARGETS.length).toBeGreaterThan(2);
    expect(TARGETS[0]).toEqual({ code: "auto", said: "Japanese ⇄ English (automatic)" });
    expect(FORMS.map((f) => f.code)).toEqual(["", "polite", "plain"]);

    expect(formable("auto")).toBe(true);
    expect(formable("ja")).toBe(true);
    expect(formable("en")).toBe(false);

    expect(translateAsked(null, "polite")).toEqual({ target: "auto", form: "polite" });
    expect(translateAsked("unknown-lang", "plain")).toEqual({ target: "auto", form: "plain" });
    expect(translateAsked("en", "polite")).toEqual({ target: "en" });
    expect(translateAsked("ja", "invalid")).toEqual({ target: "ja" });
    expect(translateAsked("ja", "")).toEqual({ target: "ja" });
    expect(translateAsked("ja", "polite")).toEqual({ target: "ja", form: "polite" });
  });

  it("strips code points safely in withoutLast without splitting surrogate pairs", () => {
    expect(withoutLast("hello", 0)).toBe("hello");
    expect(withoutLast("hello", -2)).toBe("hello");
    expect(withoutLast("hello", 2)).toBe("hel");
    expect(withoutLast("hello", 10)).toBe("");
    // Surrogate pairs (emoji + CJK Extension B U+20BB7) count as 1 code point each
    expect(withoutLast("A😀𠮷", 1)).toBe("A😀");
    expect(withoutLast("A😀𠮷", 2)).toBe("A");
    expect(withoutLast("A😀𠮷", 3)).toBe("");
  });
});

describe("src/page/translating.ts glossary parsing, hints, and warnings (T2071)", () => {
  it("parses all 4 separators with leftmost precedence, skips comments/blanks, and reports unread lines", () => {
    expect(GLOSSARY_SEPARATORS).toEqual(["\t", "=>", "→", "="]);
    const raw = [
      "# comment",
      "",
      "  foo = bar  ",
      "alpha => beta=gamma",
      "tab\tvalue",
      "arrow → 矢印",
      "missing_separator",
      "= empty_left",
      "empty_right =",
    ].join("\r\n");

    const { pairs, unread } = glossaryOf(raw);
    expect(pairs).toEqual([
      ["foo", "bar"],
      ["alpha", "beta=gamma"],
      ["tab", "value"],
      ["arrow", "矢印"],
    ]);
    expect(unread).toEqual([7, 8, 9]);

    expect(unreadSaid([])).toBe("");
    expect(unreadSaid([3])).toBe("Line 3 is not read: write a term, then = and its translation.");
    expect(unreadSaid([2, 5, 9])).toBe("Lines 2, 5 and 9 are not read: write a term, then = and its translation.");
  });

  it("formats moreSaid, extrasAsked, and glossaryWarning thresholds accurately", () => {
    expect(moreSaid("   ", 0)).toBe("Context and glossary");
    expect(moreSaid("medical", 1)).toBe("Context and glossary (context, 1 term)");
    expect(moreSaid("", 3)).toBe("Context and glossary (3 terms)");

    expect(extrasAsked("   ", "# only comment")).toEqual({});
    expect(extrasAsked("ctx", "a = b")).toEqual({ context: "ctx", glossary: [["a", "b"]] });

    expect(glossaryWarning([["a", "b"]])).toBe("");
    const hundredPairs: [string, string][] = Array.from({ length: 100 }, (_, i) => [`t${i}`, `v${i}`]);
    expect(glossaryWarning(hundredPairs)).toContain("100 terms");
    expect(glossaryWarning([["k", "x".repeat(4000)]])).toContain("1 term");
  });
});

describe("src/page/translating.ts one-click JA<->EN handoff & accessible i18n labels (T2071)", () => {
  it("infers translation direction and builds bounded handoff payloads", () => {
    expect(detectTranslationDirection("")).toBe("en-to-ja");
    expect(detectTranslationDirection("12345 !!!")).toBe("en-to-ja");
    expect(detectTranslationDirection("Hello world, this is English.")).toBe("en-to-ja");
    expect(detectTranslationDirection("これは日本語のテストです。")).toBe("ja-to-en");

    const handoff = buildOneClickTranslationHandoff(`  ${"A".repeat(200)}  `, { maxChars: 100 });
    // Floor is 128 chars
    expect(handoff.direction).toBe("en-to-ja");
    expect(handoff.targetCode).toBe("ja");
    expect(handoff.preferredModelId).toBe("firefox-en-ja");
    expect(handoff.truncated).toBe(true);
    expect(handoff.prompt.length).toBe(128);
    expect(handoff.originalChars).toBe(200);

    const jaHandoff = buildOneClickTranslationHandoff("日本語\r\nテスト");
    expect(jaHandoff.direction).toBe("ja-to-en");
    expect(jaHandoff.targetCode).toBe("English");
    expect(jaHandoff.preferredModelId).toBe("firefox-ja-en");
    expect(jaHandoff.prompt).toBe("日本語\nテスト");
    expect(jaHandoff.truncated).toBe(false);
  });

  it("provides concise mobile-safe labels and descriptive ariaLabel in both ja and en", () => {
    for (const dir of ["en-to-ja", "ja-to-en"] as const) {
      for (const locale of ["ja", "en"] as const) {
        const { label, ariaLabel } = formatOneClickTranslateLabel(dir, locale);
        expect(label.length).toBeGreaterThan(0);
        expect(label.length).toBeLessThanOrEqual(24);
        expect(ariaLabel.length).toBeGreaterThan(label.length);
        expect(label).not.toMatch(/<[a-z]/i);
        expect(ariaLabel).not.toMatch(/<[a-z]/i);
      }
    }
  });
});
