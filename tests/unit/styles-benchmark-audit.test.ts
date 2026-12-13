import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const BENCHMARK_CSS = readFileSync(resolve(ROOT, "src/styles/benchmark.css"), "utf-8");
const TOKENS_CSS = readFileSync(resolve(ROOT, "src/styles/tokens.css"), "utf-8");

function stripCssComments(css: string): string {
	return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function extractVarRefs(css: string): string[] {
	const refs = new Set<string>();
	for (const match of stripCssComments(css).matchAll(/var\(\s*(--[a-z0-9-]+)\b/gi)) {
		const name = match[1];
		if (name) refs.add(name);
	}
	return Array.from(refs).sort();
}

function extractTokenBlock(css: string, headerPattern: RegExp): Map<string, string> {
	const map = new Map<string, string>();
	const match = css.match(headerPattern);
	if (!match || !match[1]) return map;
	for (const decl of match[1].matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);/gi)) {
		const key = decl[1];
		const val = decl[2];
		if (key && val) map.set(key.trim(), val.trim());
	}
	return map;
}

function relativeLuminance(hex: string): number {
	const clean = hex.replace("#", "");
	const r = Number.parseInt(clean.slice(0, 2), 16) / 255;
	const g = Number.parseInt(clean.slice(2, 4), 16) / 255;
	const b = Number.parseInt(clean.slice(4, 6), 16) / 255;
	const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
	return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function contrastRatio(fgHex: string, bgHex: string): number {
	const l1 = relativeLuminance(fgHex);
	const l2 = relativeLuminance(bgHex);
	const lighter = Math.max(l1, l2);
	const darker = Math.min(l1, l2);
	return (lighter + 0.05) / (darker + 0.05);
}

describe("src/styles/benchmark.css audit & contract tests (T2083)", () => {
	const code = stripCssComments(BENCHMARK_CSS);

	it("imports tokens.css, has balanced braces, and resolves every referenced CSS custom property", () => {
		expect(BENCHMARK_CSS).toMatch(/^@import\s+["']\.\/tokens\.css["'];/);

		let depth = 0;
		for (const ch of code) {
			if (ch === "{") depth += 1;
			if (ch === "}") depth -= 1;
			expect(depth).toBeGreaterThanOrEqual(0);
		}
		expect(depth).toBe(0);

		const usedVars = extractVarRefs(BENCHMARK_CSS);
		expect(usedVars.length).toBeGreaterThanOrEqual(8);

		const lightTokens = extractTokenBlock(TOKENS_CSS, /:root\s*\{([^}]+)\}/);
		const darkTokens = extractTokenBlock(TOKENS_CSS, /:root\[data-theme="dark"\]\s*\{([^}]+)\}/);
		for (const token of usedVars) {
			expect(lightTokens.has(token), `missing light token ${token}`).toBe(true);
			expect(darkTokens.has(token), `missing dark token ${token}`).toBe(true);
		}
	});

	it("enforces mobile 375px responsive wrapping and horizontal overflow safety", () => {
		expect(code).toContain("box-sizing: border-box");
		expect(code).toMatch(/\.controls\s*\{[^}]*flex-wrap:\s*wrap/);
		expect(code).toMatch(/\.head\s*\{[^}]*flex-wrap:\s*wrap/);
		expect(code).toMatch(/button,\s*select\s*\{[^}]*max-width:\s*100%/);
		expect(code).toMatch(/\.progress\s*\{[^}]*minmax\(0,\s*1fr\)/);
		expect(code).toMatch(/\.progress\s+\.stage\s*\{[^}]*overflow-wrap:\s*anywhere/);
		expect(code).toMatch(/\.out\s*\{[^}]*overflow-x:\s*auto/);
		expect(code).toMatch(/\.out\s+table\.pairs\s+th,\s*\.out\s+table\.pairs\s+td\s*\{[^}]*white-space:\s*normal/);
		expect(code).toMatch(/\.out\s+p\s*\{[^}]*overflow-wrap:\s*anywhere/);
		expect(code).toMatch(/pre\s*\{[^}]*white-space:\s*pre-wrap/);
		expect(code).toMatch(/pre\s*\{[^}]*overflow-wrap:\s*anywhere/);

		// Ensure no fixed wide pixel width (> 320px) is declared on width/min-width
		for (const match of code.matchAll(/(?<![a-z-])(min-)?width:\s*(\d+)px/gi)) {
			const px = Number.parseInt(match[2] ?? "0", 10);
			expect(px).toBeLessThanOrEqual(320);
		}
	});

	it("preserves accessibility focus-visible ring, reduced-motion guard, and sticky scroll margin", () => {
		expect(code).toMatch(/:focus-visible\s*\{[^}]*outline:\s*2px\s+solid/);
		expect(code).toMatch(/:focus-visible\s*\{[^}]*outline-offset:\s*2px/);
		expect(code).not.toMatch(/outline:\s*(none|0)\b/i);
		expect(code).toMatch(/@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{[^}]*animation:\s*none/);
		expect(code).toMatch(/section\s*\{[^}]*scroll-margin-top:\s*\d+px/);
	});

	it("meets WCAG AA (>= 4.5:1) contrast on light/dark theme tokens and supports forced-colors", () => {
		const light = extractTokenBlock(TOKENS_CSS, /:root\s*\{([^}]+)\}/);
		const dark = extractTokenBlock(TOKENS_CSS, /:root\[data-theme="dark"\]\s*\{([^}]+)\}/);

		const pairs: ReadonlyArray<readonly [string, string]> = [
			["--text", "--bg"],
			["--muted", "--bg"],
			["--accent", "--bg"],
			["--accent-text", "--accent"],
			["--bad", "--bg"],
		];

		for (const [themeName, tokens] of [
			["light", light],
			["dark", dark],
		] as const) {
			for (const [fgKey, bgKey] of pairs) {
				const fg = tokens.get(fgKey);
				const bg = tokens.get(bgKey);
				expect(fg, `${themeName} missing ${fgKey}`).toBeDefined();
				expect(bg, `${themeName} missing ${bgKey}`).toBeDefined();
				if (fg && bg) {
					expect(
						contrastRatio(fg, bg),
						`${themeName} contrast ${fgKey} (${fg}) on ${bgKey} (${bg})`,
					).toBeGreaterThanOrEqual(4.5);
				}
			}
		}

		expect(TOKENS_CSS).toContain("@media (forced-colors: active)");
		expect(TOKENS_CSS).toMatch(/@media\s*\(forced-colors:\s*active\)[\s\S]*:focus-visible\s*\{[^}]*outline:\s*2px\s+solid\s+Highlight/);
	});
});
