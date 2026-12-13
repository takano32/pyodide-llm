import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MODELS } from "../../src/models.ts";
import { FORMS, TARGETS } from "../../src/page/translating.ts";

const ROOT = process.cwd();
const TARGET_TS = readFileSync(resolve(ROOT, "src/page/target.ts"), "utf-8");
const INDEX_HTML = readFileSync(resolve(ROOT, "index.html"), "utf-8");
const COMPOSER_CSS = readFileSync(resolve(ROOT, "src/styles/chat/composer.css"), "utf-8");

function stripComments(source: string): string {
	return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
}

interface FakeOption {
	text: string;
	value: string;
}

class FakeElement {
	hidden = false;
	textContent = "";
}

class FakeSelect extends FakeElement {
	value = "";
	options: FakeOption[] = [];
	onchange: (() => void) | null = null;
	add(opt: FakeOption) {
		this.options.push(opt);
	}
}

class FakeTextarea extends FakeElement {
	value = "";
	oninput: (() => void) | null = null;
}

interface TargetScenario {
	params?: Record<string, string>;
	stored?: Record<string, string>;
}

async function mountTargetModule(scenario: TargetScenario = {}) {
	vi.resetModules();

	// Minimal global Option & element constructors for Node Vitest environment
	vi.stubGlobal(
		"Option",
		class {
			text: string;
			value: string;
			constructor(text = "", value = "") {
				this.text = text;
				this.value = value;
			}
		},
	);
	vi.stubGlobal("HTMLSelectElement", FakeSelect);
	vi.stubGlobal("HTMLTextAreaElement", FakeTextarea);

	const fields = new FakeElement();
	const target = new FakeSelect();
	const form = new FakeSelect();
	const more = new FakeElement();
	const context = new FakeTextarea();
	const glossary = new FakeTextarea();
	const unread = new FakeElement();

	const elements: Record<string, FakeElement> = {
		translate: fields,
		target,
		form,
		"translate-more": more,
		context,
		glossary,
		"glossary-unread": unread,
	};

	const keep = vi.fn();
	const stored = scenario.stored ?? {};
	const recall = vi.fn(<T>(key: string, parse: (text: string | null) => T, fallback: T): T => {
		try {
			const raw = key in stored ? stored[key] : null;
			return parse(raw);
		} catch {
			return fallback;
		}
	});

	const searchParams = new URLSearchParams(scenario.params ?? {});

	vi.doMock("../../src/page/dom.ts", () => ({
		$: (id: string) => {
			const el = elements[id];
			if (!el) throw new Error(`Missing fake element #${id}`);
			return el;
		},
		$el: (id: string) => {
			const el = elements[id];
			if (!el) throw new Error(`Missing fake element #${id}`);
			return el;
		},
	}));
	vi.doMock("../../src/page/address.ts", () => ({ parameters: searchParams }));
	vi.doMock("../../src/page/remembered.ts", () => ({ keep, recall }));

	const mod = await import("../../src/page/target.ts");
	return { mod, fields, target, form, more, context, glossary, unread, keep, recall };
}

describe("src/page/target.ts audit & contract tests (T2067)", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
		vi.doUnmock("../../src/page/dom.ts");
		vi.doUnmock("../../src/page/address.ts");
		vi.doUnmock("../../src/page/remembered.ts");
	});

	it("complies with strict TypeScript, XSS-safe DOM writes, and lean import boundary", () => {
		const codeOnly = stripComments(TARGET_TS);
		expect(codeOnly).not.toMatch(/\bany\b/);
		expect(TARGET_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
		expect(codeOnly).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
		expect(codeOnly).not.toMatch(/innerHTML\s*=/);
		expect(codeOnly).not.toMatch(/HistoryDrawer|ModelPicker|compare\.ts|rag-panel|diagnostics/);
	});

	it("matches accessibility markup in index.html and mobile 375px wrapping rules in composer.css", () => {
		expect(INDEX_HTML).toContain('<div id="translate" hidden>');
		expect(INDEX_HTML).toContain('<select id="target" aria-label="Translate into"');
		expect(INDEX_HTML).toContain('<select id="form" aria-label="The form of the Japanese"');
		expect(INDEX_HTML).toContain('<summary id="translate-more">Context and glossary</summary>');
		expect(INDEX_HTML).toContain('<textarea id="context"');
		expect(INDEX_HTML).toContain('<textarea id="glossary"');
		expect(INDEX_HTML).toContain('id="glossary-unread"');

		// 375px overflow guards in composer.css
		expect(COMPOSER_CSS).toContain("#translate { display: flex; flex-wrap: wrap;");
		expect(COMPOSER_CSS).toContain("#translate select { min-width: 0; max-width: 100%;");
		expect(COMPOSER_CSS).toContain("#translate-extras[open] { flex-basis: 100%; }");
		expect(COMPOSER_CSS).toContain("width: 100%; box-sizing: border-box;");
	});

	it("populates TARGETS and FORMS, prioritizes URL parameters over recalled storage, and persists target/form", async () => {
		const ctx = await mountTargetModule({
			params: { target: "ja", form: "polite" },
			stored: {
				translate: JSON.stringify({ target: "en" }),
				glossary: "PLaMo = プラモ",
			},
		});

		expect(ctx.target.options.length).toBe(TARGETS.length);
		expect(ctx.form.options.length).toBe(FORMS.length);
		expect(ctx.target.value).toBe("ja");
		expect(ctx.form.value).toBe("polite");
		expect(ctx.glossary.value).toBe("PLaMo = プラモ");
		expect(ctx.unread.hidden).toBe(true);

		// Switching to a non-formable target hides #form and persists JSON under "translate"
		ctx.target.value = "en";
		ctx.target.onchange?.();
		expect(ctx.form.hidden).toBe(true);
		expect(ctx.keep).toHaveBeenCalledWith("translate", JSON.stringify({ target: "en" }));
		expect(ctx.mod.targetAsked()).toEqual({ target: "en" });
	});

	it("tracks context and glossary edits, persists only glossary (never context), and surfaces unread lines", async () => {
		const ctx = await mountTargetModule({
			params: { target: "ja" },
		});

		// Context updates summary and translationAsked() without writing to storage
		ctx.context.value = "Camera manual";
		ctx.context.oninput?.();
		expect(ctx.keep).not.toHaveBeenCalled();
		expect(ctx.more.textContent).toContain("context");
		expect(ctx.mod.translationAsked()).toEqual({
			target: "ja",
			context: "Camera manual",
		});

		// Glossary with an unread line shows warning note and persists raw text
		ctx.glossary.value = "GPU = グラフィック処理装置\nmalformed line without equals";
		ctx.glossary.oninput?.();
		expect(ctx.unread.hidden).toBe(false);
		expect(ctx.unread.textContent.length).toBeGreaterThan(0);
		expect(ctx.keep).toHaveBeenLastCalledWith("glossary", ctx.glossary.value);
		expect(ctx.mod.translationAsked()).toEqual({
			target: "ja",
			context: "Camera manual",
			glossary: [["GPU", "グラフィック処理装置"]],
		});

		// Clearing glossary passes null to keep() and hides unread note
		ctx.glossary.value = "";
		ctx.glossary.oninput?.();
		expect(ctx.unread.hidden).toBe(true);
		expect(ctx.keep).toHaveBeenLastCalledWith("glossary", null);
	});

	it("toggles #translate and #form visibility via showTarget(current) based on model.pfml", async () => {
		const ctx = await mountTargetModule({ params: { target: "ja" } });

		const pfmlModel = MODELS.find((m) => "pfml" in m && Boolean(m.pfml));
		const regularModel = MODELS.find((m) => !("pfml" in m && m.pfml));
		expect(pfmlModel).toBeDefined();
		expect(regularModel).toBeDefined();

		if (pfmlModel) {
			ctx.mod.showTarget(pfmlModel);
			expect(ctx.fields.hidden).toBe(false);
			expect(ctx.form.hidden).toBe(false);
		}
		if (regularModel) {
			ctx.mod.showTarget(regularModel);
			expect(ctx.fields.hidden).toBe(true);
		}
	});
});
