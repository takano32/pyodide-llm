// T2891: Dark theme WCAG 2.1 AA contrast headroom audit for code blocks, quotes, and muted text.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const TOKENS_PATH = path.resolve(ROOT, "src/styles/tokens.css");
const CSS = fs.readFileSync(TOKENS_PATH, "utf8");

function stripComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function parseCustomProps(blockBody: string): Map<string, string> {
  const props = new Map<string, string>();
  for (const match of blockBody.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/g)) {
    const name = match[1];
    const value = match[2];
    if (name !== undefined && value !== undefined) {
      props.set(name, value.trim());
    }
  }
  return props;
}

function srgbChannelToLinear(hex: string, offset: number): number {
  const channel = Number.parseInt(hex.slice(offset, offset + 2), 16) / 255;
  return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
}

function relativeLuminance(hex: string): number {
  if (!/^#[0-9a-f]{6}$/i.test(hex)) {
    throw new Error(`Expected 6-digit hex color, got "${hex}"`);
  }
  const r = srgbChannelToLinear(hex, 1);
  const g = srgbChannelToLinear(hex, 3);
  const b = srgbChannelToLinear(hex, 5);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(hexA: string, hexB: string): number {
  const lumA = relativeLuminance(hexA);
  const lumB = relativeLuminance(hexB);
  const lighter = Math.max(lumA, lumB);
  const darker = Math.min(lumA, lumB);
  return (lighter + 0.05) / (darker + 0.05);
}

function requireToken(tokens: Map<string, string>, name: string): string {
  const value = tokens.get(name);
  if (value === undefined) {
    throw new Error(`Missing dark theme token ${name}`);
  }
  return value;
}

const CLEAN = stripComments(CSS);
const DARK_MEDIA_MATCH = /@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*:root\s*\{([^}]+)\}/m.exec(CLEAN);
const DATA_DARK_MATCH = /:root\[data-theme="dark"\]\s*\{([^}]+)\}/m.exec(CLEAN);

describe("Dark theme WCAG 2.1 AA contrast headroom (T2891)", () => {
  it("keeps @media (prefers-color-scheme: dark) and :root[data-theme='dark'] in exact parity", () => {
    expect(DARK_MEDIA_MATCH).not.toBeNull();
    expect(DATA_DARK_MATCH).not.toBeNull();

    const mediaDark = parseCustomProps(DARK_MEDIA_MATCH?.[1] ?? "");
    const dataDark = parseCustomProps(DATA_DARK_MATCH?.[1] ?? "");

    expect(Array.from(dataDark.entries())).toEqual(Array.from(mediaDark.entries()));
    expect(requireToken(mediaDark, "--line")).toBe(requireToken(mediaDark, "--border"));
    expect(requireToken(mediaDark, "--panel")).toBe(requireToken(mediaDark, "--surface"));
    expect(requireToken(mediaDark, "--text")).toBe(requireToken(mediaDark, "--fg"));
  });

  it("ensures muted text and quote text exceed WCAG AA with generous headroom on dark surfaces", () => {
    const dark = parseCustomProps(DARK_MEDIA_MATCH?.[1] ?? "");
    const bg = requireToken(dark, "--bg");
    const panel = requireToken(dark, "--panel");
    const line = requireToken(dark, "--line");
    const muted = requireToken(dark, "--muted");
    const text = requireToken(dark, "--text");

    const mutedOnBg = contrastRatio(muted, bg);
    const mutedOnPanel = contrastRatio(muted, panel);
    const mutedOnLine = contrastRatio(muted, line);

    // Muted text on page background & bubble/quote panel exceeds WCAG AAA (>= 7.0:1)
    expect(mutedOnBg, `--muted (${muted}) on --bg (${bg})`).toBeGreaterThanOrEqual(7.0);
    expect(mutedOnPanel, `--muted (${muted}) on --panel (${panel})`).toBeGreaterThanOrEqual(7.0);
    // Muted text on inline code / bordered surface still clears WCAG AA (>= 5.0:1)
    expect(mutedOnLine, `--muted (${muted}) on --line (${line})`).toBeGreaterThanOrEqual(5.0);

    // Preserve visual hierarchy: primary text remains noticeably brighter than muted text
    expect(relativeLuminance(text)).toBeGreaterThan(relativeLuminance(muted));
  });

  it("ensures code blocks and inline code maintain crisp high contrast in dark theme", () => {
    const dark = parseCustomProps(DARK_MEDIA_MATCH?.[1] ?? "");
    const bg = requireToken(dark, "--bg");
    const panel = requireToken(dark, "--panel");
    const line = requireToken(dark, "--line");
    const text = requireToken(dark, "--text");

    // Fenced code blocks (<pre>) use --text on --bg or --panel
    expect(contrastRatio(text, bg), `code block --text on --bg`).toBeGreaterThanOrEqual(14.0);
    expect(contrastRatio(text, panel), `code block --text on --panel`).toBeGreaterThanOrEqual(12.0);
    // Inline <code> uses --text on --line background
    expect(contrastRatio(text, line), `inline code --text (${text}) on --line (${line})`).toBeGreaterThanOrEqual(10.0);
    // Code block borders and quote left-borders (--line) have clear separation from dark surfaces
    expect(contrastRatio(line, bg), `--line (${line}) separation from --bg (${bg})`).toBeGreaterThanOrEqual(1.5);
    expect(contrastRatio(line, panel), `--line (${line}) separation from --panel (${panel})`).toBeGreaterThanOrEqual(
      1.35,
    );
  });

  it("verifies all semantic dark theme foreground/background pairs pass WCAG AA (>= 4.5:1)", () => {
    const dark = parseCustomProps(DARK_MEDIA_MATCH?.[1] ?? "");
    const semanticPairs: readonly (readonly [string, string])[] = [
      ["--text", "--bg"],
      ["--text", "--panel"],
      ["--muted", "--bg"],
      ["--muted", "--panel"],
      ["--accent", "--bg"],
      ["--accent", "--panel"],
      ["--accent-text", "--accent"],
      ["--ok", "--bg"],
      ["--ok", "--panel"],
      ["--bad", "--bg"],
      ["--bad", "--panel"],
      ["--warn", "--bg"],
      ["--warn", "--panel"],
      ["--warn-fg", "--warn-bg"],
      ["--err-fg", "--err-bg"],
      ["--picker-warn-text", "--bg"],
      ["--picker-warn-text", "--panel"],
    ];

    for (const [fgKey, bgKey] of semanticPairs) {
      const fg = requireToken(dark, fgKey);
      const bg = requireToken(dark, bgKey);
      const ratio = contrastRatio(fg, bg);
      expect(ratio, `${fgKey} (${fg}) on ${bgKey} (${bg}) ratio=${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
    }
  });
});
