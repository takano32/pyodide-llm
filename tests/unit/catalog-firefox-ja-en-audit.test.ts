import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
	CATALOG_INDEX,
	CATALOG_LICENSES,
	CATALOG_LICENSE_TEXTS,
	CATALOG_NOTICES,
	loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import {
	LICENSES,
	LICENSE_TEXTS,
	NOTICES,
} from "../../src/models/licenses.ts";
import { MODELS, entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
	MOBILE_MAX_BUFFER_BYTES,
	asksBefore,
	devicesOf,
	exceedsMaxBuffer,
	fits,
	memoryWarning,
	modelBytes,
	requiredMemoryGb,
	weightsFor,
} from "../../src/models/memory.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const MODEL_ID = "firefox-ja-en";
const EXPECTED_BYTES = 59_504_955;
const EXPECTED_SHORTLIST_BYTES = 9_346_816;
const EXPECTED_SOURCE = "mozilla/translations";
const EXPECTED_LICENSE = "Mozilla Public License 2.0";

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readJsonRecord(relPath: string): Record<string, unknown> {
	const raw: unknown = JSON.parse(
		readFileSync(resolve(REPO_ROOT, relPath), "utf8"),
	);
	if (!isRecord(raw)) {
		throw new Error(`${relPath} must parse to a JSON object`);
	}
	return raw;
}

function isSafePathSegment(segment: string): boolean {
	if (segment.length === 0) return false;
	if (segment !== segment.trim()) return false;
	if (segment === "." || segment === "..") return false;
	if (
		segment.includes("/") ||
		segment.includes("\\") ||
		segment.includes("..")
	) {
		return false;
	}
	return true;
}

describe("catalog audit: firefox-ja-en (Mozilla Firefox Translations Japanese -> English desktop)", () => {
	it("maintains metadata parity across catalog/models.json, generated artifacts, and runtime loaders", () => {
		const rawCatalog = readJsonRecord("catalog/models.json");
		const rawModels = rawCatalog.models;
		if (!Array.isArray(rawModels)) {
			throw new Error("catalog/models.json must contain a models array");
		}
		const rawEntry = rawModels.find(
			(item): item is Record<string, unknown> =>
				isRecord(item) && item.id === MODEL_ID,
		);
		expect(rawEntry).toBeDefined();
		if (!rawEntry) return;

		const indexJson = readJsonRecord("catalog/generated/index.json");
		const indexModels = indexJson.models;
		if (!Array.isArray(indexModels)) {
			throw new Error("catalog/generated/index.json must contain a models array");
		}
		const indexEntry = indexModels.find(
			(item): item is Record<string, unknown> =>
				isRecord(item) && item.id === MODEL_ID,
		);
		expect(indexEntry).toBeDefined();
		if (!indexEntry) return;

		const recipesJson = readJsonRecord("catalog/generated/recipes.json");
		const recipes = recipesJson.recipes;
		if (!isRecord(recipes)) {
			throw new Error(
				"catalog/generated/recipes.json must contain a recipes object",
			);
		}
		const recipeEntry = recipes[MODEL_ID];
		expect(isRecord(recipeEntry)).toBe(true);
		if (!isRecord(recipeEntry)) return;

		const loaded = loadModelEntry(MODEL_ID);
		const listed = entryOf(MODEL_ID);
		const catalogIndexItem = CATALOG_INDEX.models.find(
			(item) => item.id === MODEL_ID,
		);

		expect(loaded).toBeDefined();
		expect(listed).toBeDefined();
		expect(catalogIndexItem).toBeDefined();
		if (!loaded || !listed || !catalogIndexItem) return;

		expect(MODELS.some((model) => model.id === MODEL_ID)).toBe(true);
		expect(listed).toEqual(loaded);

		expect(rawEntry.name).toBe(
			"Mozilla Firefox Translations Japanese \u2192 English (desktop)",
		);
		expect(rawEntry.note).toBe(
			"\u65e5\u672c\u8a9e, English, translation only, 60 MB",
		);
		expect(rawEntry.japanese).toBe(true);
		expect(rawEntry.source).toBe(EXPECTED_SOURCE);
		expect(rawEntry.bytes).toBe(EXPECTED_BYTES);
		expect(rawEntry.family).toBe("firefox-translations");
		expect(rawEntry.architecture).toBe("marian");
		expect(rawEntry.params_b).toBe(0.06);
		expect(rawEntry.context_length).toBe(512);

		expect(indexEntry.name).toBe(rawEntry.name);
		expect(indexEntry.note).toBe(rawEntry.note);
		expect(indexEntry.japanese).toBe(true);
		expect(indexEntry.group).toBe("site");
		expect(indexEntry.thinking).toBe(false);
		expect(indexEntry.vision).toBe(false);
		expect(indexEntry.download).toBe(EXPECTED_BYTES);
		expect(indexEntry.tags).toEqual(["japanese", "translation"]);
		expect(indexEntry.deviceClass).toBe("iphone-se");
		expect(catalogIndexItem).toEqual(indexEntry);

		// group === "site" is normalized to undefined on assembled ModelEntry.
		expect(loaded.group).toBeUndefined();
		expect(loaded.name).toBe(rawEntry.name);
		expect(loaded.note).toBe(rawEntry.note);
		expect(loaded.japanese).toBe(true);
		expect(loaded.source).toBe(EXPECTED_SOURCE);
		expect(loaded.bytes).toBe(EXPECTED_BYTES);
		expect(loaded.family).toBe("firefox-translations");
		expect(loaded.architecture).toBe("marian");
		expect(loaded.params_b).toBe(0.06);
		expect(loaded.context_length).toBe(512);
		expect(recipeEntry.bytes).toBe(EXPECTED_BYTES);
		expect(recipeEntry.source).toBe(EXPECTED_SOURCE);
	});

	it("uses safe relative fetch paths and resolves valid site-local translation asset URLs", () => {
		const entry = entryOf(MODEL_ID);
		expect(entry).toBeDefined();
		if (!entry) return;

		expect(entry.hf).toBeUndefined();
		expect(entry.translation).toBeDefined();
		if (!entry.translation) return;

		const { folder, model, source, target, shortlist } = entry.translation;
		expect(folder).toBe("ja-en-3.0");
		expect(model).toBe("model.jaen.intgemm.alphas.bin");
		expect(source).toBe("vocab.jaen.spm");
		expect(target).toBe("vocab.jaen.spm");
		expect(shortlist).toEqual({
			file: "lex.50.50.jaen.s2t.bin",
			bytes: EXPECTED_SHORTLIST_BYTES,
		});

		for (const part of [folder, model, source, target, shortlist.file]) {
			expect(isSafePathSegment(part)).toBe(true);
		}

		const base = "https://example.invalid/app/";
		const resolvedUrls = [model, source, target, shortlist.file].map(
			(filename) => new URL(`models/translations/${folder}/${filename}`, base),
		);
		for (const url of resolvedUrls) {
			expect(url.origin).toBe("https://example.invalid");
			expect(url.pathname).toMatch(
				/^\/app\/models\/translations\/ja-en-3\.0\/[^/]+$/,
			);
		}

		const sourcesListSrc = readFileSync(
			resolve(REPO_ROOT, "src/page/sources-list.ts"),
			"utf8",
		);
		expect(sourcesListSrc).toContain(
			'"mozilla/translations": "models/translations/LICENSE.txt"',
		);
	});

	it("aligns license attribution between catalog recipes, licenses.ts, and sources()", () => {
		const entry = entryOf(MODEL_ID);
		expect(entry).toBeDefined();
		if (!entry) return;

		expect(sourceOf(entry)).toBe(EXPECTED_SOURCE);
		expect(LICENSES[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
		expect(CATALOG_LICENSES[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
		expect(NOTICES[EXPECTED_SOURCE]).toBeUndefined();
		expect(CATALOG_NOTICES[EXPECTED_SOURCE]).toBeUndefined();
		expect(LICENSE_TEXTS[EXPECTED_SOURCE]).toBeUndefined();
		expect(CATALOG_LICENSE_TEXTS[EXPECTED_SOURCE]).toBeUndefined();

		const recipesJson = readJsonRecord("catalog/generated/recipes.json");
		const recipeLicenses = recipesJson.licenses;
		expect(isRecord(recipeLicenses)).toBe(true);
		if (isRecord(recipeLicenses)) {
			expect(recipeLicenses[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
		}

		const grouped = sources().find((item) => item.repo === EXPECTED_SOURCE);
		expect(grouped).toBeDefined();
		if (!grouped) return;
		expect(grouped.license).toBe(EXPECTED_LICENSE);
		expect(grouped.names).toContain(entry.name);
	});

	it("configures Marian shared-SentencePiece translation task parameters without a chat template", () => {
		const entry = entryOf(MODEL_ID);
		expect(entry).toBeDefined();
		if (!entry || !entry.translation) return;

		expect(entry.architecture).toBe("marian");
		expect(entry.family).toBe("firefox-translations");
		expect(entry.translation.from).toBe("ja");
		expect(entry.translation.to).toBe("en");
		expect(entry.translation.source.endsWith(".spm")).toBe(true);
		expect(entry.translation.target.endsWith(".spm")).toBe(true);
		// ja-en-3.0 uses a shared SentencePiece vocabulary for source and target.
		expect(entry.translation.source).toBe(entry.translation.target);
		expect(entry.translation.shortlist.bytes).toBeGreaterThan(0);
		expect(entry.translation.shortlist.bytes).toBeLessThan(EXPECTED_BYTES);

		expect(entry.generation).toEqual({ steps: 0, temperature: 0 });
		expect(entry.options).toEqual({});
		expect(entry.template).toBeUndefined();
		expect(entry.prompt.length).toBeGreaterThan(0);
		expect(entry.placeholder?.length ?? 0).toBeGreaterThan(0);
		expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);

		const pickerMetaSrc = readFileSync(
			resolve(REPO_ROOT, "src/models/picker-meta.ts"),
			"utf8",
		);
		expect(pickerMetaSrc).toContain('"firefox-translations"');

		const translatingSrc = readFileSync(
			resolve(REPO_ROOT, "src/page/translating.ts"),
			"utf8",
		);
		expect(translatingSrc).toContain('"firefox-ja-en"');
	});

	it("verifies byte estimates, download confirmation threshold, and mobile device-fit classification", () => {
		const entry = entryOf(MODEL_ID);
		const indexItem = CATALOG_INDEX.models.find(
			(item) => item.id === MODEL_ID,
		);
		expect(entry).toBeDefined();
		expect(indexItem).toBeDefined();
		if (!entry || !indexItem) return;

		expect(modelBytes(entry)).toBe(EXPECTED_BYTES);
		expect(Math.round(modelBytes(entry) / 1e6)).toBe(60);
		expect(entry.note).toContain("60 MB");

		expect(asksBefore(indexItem)).toBe(false);
		expect(weightsFor(entry, null, 4)).toBeUndefined();

		expect(indexItem.deviceClass).toBe("iphone-se");
		expect(requiredMemoryGb(entry)).toBe(4);
		expect(devicesOf(entry)).toEqual([]);
		expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

		expect(fits(entry, 4)).toBe(true);
		expect(fits(entry, 2)).toBe(true);
		expect(fits(entry, 1)).toBe(true);
		expect(fits(entry, 0.5)).toBe(false);

		expect(memoryWarning(entry, 4)).toBe("");
		expect(memoryWarning(entry, 1)).toBe("");
		expect(memoryWarning(entry, 0.5)).toContain(entry.name);
	});
});
