// tests/unit/page-answer-audit.test.ts (T2002):
// Audit and behavioral contract tests for src/page/answer.ts (lazy-load boundary, XSS/i18n/mobile safety,
// strict TS cleanliness, re-entry guards, and output pacing).
import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import * as answerMod from "../../src/page/answer.ts";

const ROOT = process.cwd();
const ANSWER_TS = path.resolve(ROOT, "src/page/answer.ts");
const source = fs.readFileSync(ANSWER_TS, "utf8");

function stripComments(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

function isHtmlElement(obj: Record<string, unknown>): obj is HTMLElement {
  return typeof obj === "object" && obj !== null;
}

function makeFakeBubble(id: string): HTMLElement {
  const raw: Record<string, unknown> = { id, tagName: "DIV", textContent: "" };
  if (!isHtmlElement(raw)) throw new Error("invalid mock HTMLElement");
  return raw;
}

afterEach(() => {
  answerMod.idle();
});

describe("page/answer.ts static audit (T2002)", () => {
  it("preserves lazy-load boundary (type-only imports, zero DOM/XSS/viewport coupling) and strict TS cleanliness", () => {
    const code = stripComments(source);

    // Every import statement must be type-only so answer.ts stays side-effect-free and Node-importable
    const imports = code.match(/^\s*import\s+.*$/gm) ?? [];
    expect(imports.length).toBeGreaterThan(0);
    for (const line of imports) {
      expect(line).toMatch(/^\s*import\s+type\s+/);
    }

    // Zero unsafe DOM/XSS sinks or desktop-only viewport assumptions
    expect(code).not.toMatch(/\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval|Function)\b/);
    expect(code).not.toMatch(/\b(document|window|localStorage|sessionStorage|innerWidth)\b/);

    // Strict TypeScript guardrails: zero any, zero @ts-ignore/@ts-expect-error, zero casts, zero bare catch
    expect(code).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(source).not.toMatch(/@ts-(?:ignore|expect-error)/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/catch\s*\{\s*\}/);
  });
});

describe("page/answer.ts state machine & pacing (T2002)", () => {
  it("handles greedy vs sampled runs, clamps steps, clones shape, and blocks re-entry while generating", () => {
    const bubble1 = makeFakeBubble("b1");
    const bubble2 = makeFakeBubble("b2");
    let seedCalls = 0;
    const nextSeed = () => {
      seedCalls++;
      return 12345;
    };

    // Greedy run (temperature: 0) strips seed and clamps steps to longest
    const drawnCfg = { markdown: true, thinking: false };
    const greedy = answerMod.answerBegan(
      bubble1,
      { steps: 5000, temperature: 0, seed: 999 },
      2048,
      nextSeed,
      drawnCfg,
    );
    expect(greedy).toEqual({ steps: 2048, temperature: 0 });
    expect(seedCalls).toBe(0);
    expect(answerMod.generating).toBe(true);
    expect(answerMod.answer).toBe(bubble1);
    expect(answerMod.shape).toEqual({ markdown: true, thinking: false });

    // Mutating caller's drawn object does not mutate internal shape
    drawnCfg.markdown = false;
    expect(answerMod.shape.markdown).toBe(true);

    // Re-entry while generating returns undefined and preserves active run state
    answerMod.wrote("hello", 10);
    const blocked = answerMod.answerBegan(bubble2, { steps: 64, temperature: 0.8 }, 1024, nextSeed);
    expect(blocked).toBeUndefined();
    expect(answerMod.answer).toBe(bubble1);
    expect(answerMod.written).toBe("hello");
    expect(seedCalls).toBe(0);

    // idle() clears generating while preserving answer & used for late footer updates
    answerMod.idle();
    expect(answerMod.generating).toBe(false);
    expect(answerMod.answer).toBe(bubble1);
    expect(answerMod.used).toEqual({ steps: 2048, temperature: 0 });

    // Sampled run draws seed when omitted and clamps non-positive steps to 0
    const sampled = answerMod.answerBegan(bubble2, { steps: -10, temperature: 0.7 }, 1024, nextSeed);
    expect(sampled).toEqual({ steps: 0, temperature: 0.7, seed: 12345 });
    expect(seedCalls).toBe(1);
    expect(answerMod.written).toBe("");
    expect(answerMod.undrawn).toBe(0);
    expect(answerMod.drawnAt).toBeUndefined();

    // Explicit caller seed is preserved without invoking seed()
    answerMod.idle();
    const seeded = answerMod.answerBegan(bubble2, { steps: 32, temperature: 0.9, seed: 777 }, 1024, nextSeed);
    expect(seeded).toEqual({ steps: 32, temperature: 0.9, seed: 777 });
    expect(seedCalls).toBe(1);
  });

  it("paces streaming output (first token, every 8 tokens, or >= 32ms) and supports Unicode rewrites", () => {
    const bubble = makeFakeBubble("stream");
    answerMod.answerBegan(bubble, { steps: 128, temperature: 0 }, 512, () => 1);

    // First token draws immediately
    expect(answerMod.wrote("こ", 100)).toBe(true);
    expect(answerMod.written).toBe("こ");
    expect(answerMod.undrawn).toBe(1);
    answerMod.drew(100);
    expect(answerMod.undrawn).toBe(0);
    expect(answerMod.drawnAt).toBe(100);

    // Tokens 1..7 within < 32ms buffer without triggering a redraw
    for (let i = 1; i <= 7; i++) {
      expect(answerMod.wrote("ん", 100 + i * 2)).toBe(false);
    }
    expect(answerMod.undrawn).toBe(7);
    // 8th token triggers redraw even when elapsed < 32ms
    expect(answerMod.wrote("に", 116)).toBe(true);
    answerMod.drew(116);

    // Time threshold: 31ms does not trigger, 32ms triggers
    expect(answerMod.wrote("ち", 147)).toBe(false);
    expect(answerMod.wrote("は", 148)).toBe(true);
    answerMod.drew(148);

    // rewrote() replaces buffered text (e.g. multilingual translation rollback) and marks undrawn
    answerMod.rewrote("こんにちは 🌍");
    expect(answerMod.written).toBe("こんにちは 🌍");
    expect(answerMod.undrawn).toBe(1);
  });
});
