// T2892: Light theme border, button hover, and focus-ring visibility audit.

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
    throw new Error(`Missing light theme token ${name}`);
  }
  return value;
}

const CLEAN = stripComments(CSS);
const ROOT_LIGHT_MATCH = /^:root\s*\{([^}]+)\}/m.exec(CLEAN);
const DATA_LIGHT_MATCH = /:root\[data-theme="light"\]\s*\{([^}]+)\}/m.exec(CLEAN);

describe("Light theme border, hover, and focus-ring visibility (T2892)", () => {
  it("keeps default :root and :root[data-theme='light'] tokens in exact parity", () => {
    expect(ROOT_LIGHT_MATCH).not.toBeNull();
    expect(DATA_LIGHT_MATCH).not.toBeNull();

    const rootLight = parseCustomProps(ROOT_LIGHT_MATCH?.[1] ?? "");
    const dataLight = parseCustomProps(DATA_LIGHT_MATCH?.[1] ?? "");

    expect(Array.from(dataLight.entries())).toEqual(Array.from(rootLight.entries()));
    expect(requireToken(rootLight, "--line")).toBe(requireToken(rootLight, "--border"));
    expect(requireToken(rootLight, "--panel")).toBe(requireToken(rootLight, "--surface"));
    expect(requireToken(rootLight, "--text")).toBe(requireToken(rootLight, "--fg"));
  });

  it("provides visible border separation on light background and panel surfaces", () => {
    const light = parseCustomProps(ROOT_LIGHT_MATCH?.[1] ?? "");
    const bg = requireToken(light, "--bg");
    const panel = requireToken(light, "--panel");
    const line = requireToken(light, "--line");
    const strongLine = requireToken(light, "--picker-line-strong");

    expect(contrastRatio(line, bg), `--line (${line}) on --bg (${bg})`).toBeGreaterThanOrEqual(1.45);
    expect(contrastRatio(line, panel), `--line (${line}) on --panel (${panel})`).toBeGreaterThanOrEqual(1.3);
    expect(contrastRatio(strongLine, bg), `--picker-line-strong (${strongLine}) on --bg (${bg})`).toBeGreaterThanOrEqual(
      2.5,
    );
    expect(
      contrastRatio(strongLine, panel),
      `--picker-line-strong (${strongLine}) on --panel (${panel})`,
    ).toBeGreaterThanOrEqual(2.3);
  });

  it("ensures focus ring accent and interactive button hover rules are clearly visible", () => {
    const light = parseCustomProps(ROOT_LIGHT_MATCH?.[1] ?? "");
    const bg = requireToken(light, "--bg");
    const panel = requireToken(light, "--panel");
    const accent = requireToken(light, "--accent");

    // Focus ring color clears WCAG 2.1 non-text AA (3.0:1) and normal text AA (4.5:1)
    expect(contrastRatio(accent, bg), `--accent (${accent}) focus ring on --bg (${bg})`).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(accent, panel), `--accent (${accent}) focus ring on --panel (${panel})`).toBeGreaterThanOrEqual(
      4.5,
    );

    // Key entry stylesheets define explicit :focus-visible and :hover feedback
    const pickerModalCss = fs.readFileSync(path.resolve(ROOT, "src/styles/picker/modal.css"), "utf8");
    const benchmarkCss = fs.readFileSync(path.resolve(ROOT, "src/styles/benchmark.css"), "utf8");
    const decideCss = fs.readFileSync(path.resolve(ROOT, "src/styles/decide.css"), "utf8");

    expect(pickerModalCss).toContain(":focus-visible");
    expect(pickerModalCss).toContain(":hover");
    expect(benchmarkCss).toContain(":focus-visible");
    expect(decideCss).toContain(":focus-visible");
  });

  it("verifies all semantic light theme foreground/background pairs pass WCAG AA (>= 4.5:1)", () => {
    const light = parseCustomProps(ROOT_LIGHT_MATCH?.[1] ?? "");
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
      const fg = requireToken(light, fgKey);
      const bg = requireToken(light, bgKey);
      const ratio = contrastRatio(fg, bg);
      expect(ratio, `${fgKey} (${fg}) on ${bgKey} (${bg}) ratio=${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
    }
  });
});
