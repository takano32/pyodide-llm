// tests/unit/browser-compat-intl-segmenter.test.ts (T2787):
// Cross-browser compatibility tests for Intl.Segmenter Japanese sentence/word segmentation & fallback.

import { afterEach, beforeAll, describe, expect, it } from "vitest";

let sentencesOf: (language: string) => (text: string) => string[];

beforeAll(async () => {
  if (typeof (globalThis as Record<string, unknown>).self === "undefined") {
    Object.defineProperty(globalThis, "self", { configurable: true, value: globalThis });
  }
  const mod = await import("../../src/runtime/worker/translate.ts");
  sentencesOf = mod.sentencesOf;
});

let restoreSegmenter: (() => void) | null = null;
afterEach(() => {
  restoreSegmenter?.();
  restoreSegmenter = null;
});

describe("Cross-browser Intl.Segmenter Japanese segmentation & fallback (T2787)", () => {
  it("splits Japanese sentences losslessly when Intl.Segmenter is available", () => {
    const splitJa = sentencesOf("ja");
    const sample = "今日は晴れです。明日も晴れるでしょう！本当ですか？";
    const segments = splitJa(sample);
    expect(segments.length).toBe(3);
    expect(segments.join("")).toBe(sample);
    expect(segments[0]).toBe("今日は晴れです。");
  });

  it("supports Japanese word-level Intl.Segmenter without losing characters", () => {
    const seg = new Intl.Segmenter("ja", { granularity: "word" });
    const sample = "ブラウザ上でLLMを動かす";
    const parts = Array.from(seg.segment(sample), ({ segment }) => segment);
    expect(parts.length).toBeGreaterThan(1);
    expect(parts.join("")).toBe(sample);
  });

  it("falls back to single-element array when Intl.Segmenter is unavailable", () => {
    const desc = Object.getOwnPropertyDescriptor(Intl, "Segmenter");
    Object.defineProperty(Intl, "Segmenter", { configurable: true, value: undefined });
    restoreSegmenter = () => {
      if (desc) Object.defineProperty(Intl, "Segmenter", desc);
    };

    const splitJa = sentencesOf("ja");
    const sample = "古いブラウザでも落ちない。フォールバック動作。";
    expect(splitJa(sample)).toEqual([sample]);
  });
});
