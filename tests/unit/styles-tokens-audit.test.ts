// T2091: Audit & contract unit tests for src/styles/tokens.css covering design-token
// completeness, light/dark/data-theme parity, WCAG AA (>= 4.5:1) contrast verification,
// forced-colors system color mappings, and zero duplicate or broken custom properties.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const TOKENS_PATH = path.resolve(ROOT, "src/styles/tokens.css");
const CSS = fs.readFileSync(TOKENS_PATH, "utf8");

function stripComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function hasBalancedBraces(css: string): boolean {
  let depth = 0;
  for (const ch of css) {
    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

function extractCustomProps(blockBody: string): { props: Map<string, string>; duplicates: string[] } {
  const props = new Map<string, string>();
  const duplicates: string[] = [];
  for (const match of blockBody.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/g)) {
    const name = match[1];
    const value = match[2].trim();
    if (props.has(name)) duplicates.push(name);
    props.set(name, value);
  }
  return { props, duplicates };
}

function parseHexChannel(hex: string, offset: number): number {
  const srgb = Number.parseInt(hex.slice(offset, offset + 2), 16) / 255;
  return srgb <= 0.03928 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
}

function contrastRatio(hexA: string, hexB: string): number {
  const lumA =
    0.2126 * parseHexChannel(hexA, 1) + 0.7152 * parseHexChannel(hexA, 3) + 0.0722 * parseHexChannel(hexA, 5);
  const lumB =
    0.2126 * parseHexChannel(hexB, 1) + 0.7152 * parseHexChannel(hexB, 3) + 0.0722 * parseHexChannel(hexB, 5);
  const lighter = Math.max(lumA, lumB);
  const darker = Math.min(lumA, lumB);
  return (lighter + 0.05) / (darker + 0.05);
}

const CLEAN = stripComments(CSS);
const LIGHT_ROOT_MATCH = /^:root\s*\{([^}]+)\}/m.exec(CLEAN);
const DARK_MEDIA_MATCH = /@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*:root\s*\{([^}]+)\}/m.exec(CLEAN);
const FORCED_COLORS_MATCH = /@media\s*\(forced-colors:\s*active\)\s*\{\s*:root\s*\{([^}]+)\}/m.exec(CLEAN);
const DATA_LIGHT_MATCH = /:root\[data-theme="light"\]\s*\{([^}]+)\}/m.exec(CLEAN);
const DATA_DARK_MATCH = /:root\[data-theme="dark"\]\s*\{([^}]+)\}/m.exec(CLEAN);

describe("src/styles/tokens.css syntax, completeness & light/dark parity (T2091)", () => {
  it("has balanced braces and defines all 5 theme blocks with zero duplicate or empty custom properties", () => {
    expect(hasBalancedBraces(CLEAN)).toBe(true);
    expect(LIGHT_ROOT_MATCH).not.toBeNull();
    expect(DARK_MEDIA_MATCH).not.toBeNull();
    expect(FORCED_COLORS_MATCH).not.toBeNull();
    expect(DATA_LIGHT_MATCH).not.toBeNull();
    expect(DATA_DARK_MATCH).not.toBeNull();

    const blocks = [
      ["default :root", LIGHT_ROOT_MATCH?.[1] ?? ""],
      ["prefers-color-scheme: dark", DARK_MEDIA_MATCH?.[1] ?? ""],
      ["forced-colors: active", FORCED_COLORS_MATCH?.[1] ?? ""],
      ['data-theme="light"', DATA_LIGHT_MATCH?.[1] ?? ""],
      ['data-theme="dark"', DATA_DARK_MATCH?.[1] ?? ""],
    ] as const;

    for (const [label, body] of blocks) {
      const { props, duplicates } = extractCustomProps(body);
      expect(duplicates, `${label} must have no duplicate custom properties`).toEqual([]);
      expect(props.size, `${label} must define custom properties`).toBeGreaterThanOrEqual(19);
      for (const [name, value] of props) {
        expect(value.length, `${label} ${name} must not be empty`).toBeGreaterThan(0);
        expect(value, `${label} ${name} must not self-reference`).not.toContain(`var(${name})`);
      }
    }
  });

  it("maintains exact token key & value parity between :root, prefers-color-scheme: dark, and data-theme overrides", () => {
    const lightRoot = extractCustomProps(LIGHT_ROOT_MATCH?.[1] ?? "").props;
    const darkMedia = extractCustomProps(DARK_MEDIA_MATCH?.[1] ?? "").props;
    const dataLight = extractCustomProps(DATA_LIGHT_MATCH?.[1] ?? "").props;
    const dataDark = extractCustomProps(DATA_DARK_MATCH?.[1] ?? "").props;

    expect(Array.from(darkMedia.keys())).toEqual(Array.from(lightRoot.keys()));
    expect(Array.from(dataLight.entries())).toEqual(Array.from(lightRoot.entries()));
    expect(Array.from(dataDark.entries())).toEqual(Array.from(darkMedia.entries()));

    // Explicit color-scheme declarations on data-theme overrides
    expect(DATA_LIGHT_MATCH?.[1]).toContain("color-scheme: light;");
    expect(DATA_DARK_MATCH?.[1]).toContain("color-scheme: dark;");

    // Semantic alias invariants in both light and dark themes
    for (const [label, map] of [
      ["light", lightRoot],
      ["dark", darkMedia],
    ] as const) {
      expect(map.get("--panel"), `${label} --panel === --surface`).toBe(map.get("--surface"));
      expect(map.get("--text"), `${label} --text === --fg`).toBe(map.get("--fg"));
      expect(map.get("--line"), `${label} --line === --border`).toBe(map.get("--border"));
      expect(map.get("--bad"), `${label} --bad === --err`).toBe(map.get("--err"));
      expect(map.get("--accent"), `${label} --accent === --picker-accent-fill`).toBe(map.get("--picker-accent-fill"));
      for (const [name, val] of map) {
        expect(val, `${label} ${name} must be 6-digit hex`).toMatch(/^#[0-9a-f]{6}$/i);
      }
    }
  });
});

describe("src/styles/tokens.css WCAG AA contrast & forced-colors accessibility (T2091)", () => {
  it("meets WCAG AA (>= 4.5:1) contrast for all foreground/background token pairs in both light and dark themes", () => {
    const themes = [
      ["light", extractCustomProps(LIGHT_ROOT_MATCH?.[1] ?? "").props],
      ["dark", extractCustomProps(DARK_MEDIA_MATCH?.[1] ?? "").props],
    ] as const;

    const pairs: readonly [string, string][] = [
      ["--text", "--bg"],
      ["--text", "--panel"],
      ["--muted", "--bg"],
      ["--muted", "--panel"],
      ["--accent-text", "--accent"],
      ["--warn-fg", "--warn-bg"],
      ["--err-fg", "--err-bg"],
      ["--ok", "--bg"],
      ["--bad", "--bg"],
      ["--picker-warn-text", "--bg"],
    ];

    for (const [themeName, tokens] of themes) {
      for (const [fgKey, bgKey] of pairs) {
        const fg = tokens.get(fgKey) ?? "";
        const bg = tokens.get(bgKey) ?? "";
        const ratio = contrastRatio(fg, bg);
        expect(ratio, `${themeName} ${fgKey} (${fg}) on ${bgKey} (${bg}) ratio=${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(
          4.5,
        );
      }
    }
  });

  it("maps forced-colors tokens strictly to CSS system colors and defines accessible focus/control/progress rules", () => {
    const forcedTokens = extractCustomProps(FORCED_COLORS_MATCH?.[1] ?? "").props;
    const allowedSystemColors = new Set(["Canvas", "CanvasText", "GrayText", "Highlight", "HighlightText"]);

    for (const [name, value] of forcedTokens) {
      expect(allowedSystemColors.has(value), `forced-colors ${name} must use a CSS system color, got '${value}'`).toBe(
        true,
      );
    }

    expect(CSS).toContain("border: 1px solid ButtonText;");
    expect(CSS).toContain("outline: 2px solid Highlight;");
    expect(CSS).toContain("outline-offset: 2px;");
    expect(CSS).toContain('[aria-selected="true"]');
    expect(CSS).toContain('[aria-pressed="true"]');
    expect(CSS).toContain('[aria-current="true"]');
    expect(CSS).toContain('[role="progressbar"]');
  });
});
