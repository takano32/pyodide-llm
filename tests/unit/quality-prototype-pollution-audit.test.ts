import { readdirSync, readFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { HfConfigSchema, parseJson, RememberedModelSchema } from "../../src/runtime/schemas.ts";

const ROOT = process.cwd();
const SRC_DIR = resolve(ROOT, "src");

function collectSourceFiles(dir: string, out: string[] = []): string[] {
	for (const entry of readdirSync(dir, { withFileTypes: true })) {
		const fullPath = join(dir, entry.name);
		if (entry.isDirectory()) {
			collectSourceFiles(fullPath, out);
		} else if (/\.(ts|tsx)$/.test(entry.name)) {
			out.push(fullPath);
		}
	}
	return out;
}

function stripComments(source: string): string {
	return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
}

describe("Static & runtime prototype-pollution security audit for src/ (T2198)", () => {
	const files = collectSourceFiles(SRC_DIR).sort();

	it("scans a non-trivial set of TypeScript/TSX source files under src/", () => {
		expect(files.length).toBeGreaterThan(200);
	});

	it("forbids __proto__, constructor.prototype, setPrototypeOf, and unguarded for..in loops across src/", () => {
		const forbiddenPatterns: ReadonlyArray<{ label: string; pattern: RegExp }> = [
			{ label: "__proto__", pattern: /\b__proto__\b/ },
			{ label: 'bracket["__proto__"]', pattern: /\[\s*["'`]__proto__["'`]\s*\]/ },
			{ label: "constructor.prototype", pattern: /\bconstructor\s*\.\s*prototype\b/ },
			{ label: 'bracket["prototype"]', pattern: /\[\s*["'`]prototype["'`]\s*\]/ },
			{ label: "Object.setPrototypeOf", pattern: /\bObject\s*\.\s*setPrototypeOf\b/ },
			{ label: "Reflect.setPrototypeOf", pattern: /\bReflect\s*\.\s*setPrototypeOf\b/ },
			{ label: "for..in loop", pattern: /\bfor\s*\(\s*(?:const|let|var)\s+[A-Za-z_$][\w$]*\s+in\b/ },
		];

		const violations: string[] = [];
		for (const file of files) {
			const rel = relative(ROOT, file);
			const code = stripComments(readFileSync(file, "utf-8"));
			for (const { label, pattern } of forbiddenPatterns) {
				if (pattern.test(code)) {
					violations.push(`${rel}: matched ${label}`);
				}
			}
		}

		expect(violations).toEqual([]);
	});

	it("ensures all Object.prototype references are read-only .hasOwnProperty.call / .toString.call", () => {
		const unsafeRefs: string[] = [];
		const safeCallRe = /\bObject\s*\.\s*prototype\s*\.\s*(?:hasOwnProperty|toString)\s*\.\s*call\b/g;

		for (const file of files) {
			const rel = relative(ROOT, file);
			const code = stripComments(readFileSync(file, "utf-8"));
			const sanitized = code.replace(safeCallRe, "");
			if (/\bObject\s*\.\s*prototype\b/.test(sanitized)) {
				unsafeRefs.push(rel);
			}
		}

		expect(unsafeRefs).toEqual([]);
	});

	it("forbids unsafe Object.assign/Object.fromEntries directly over unvalidated JSON.parse payloads", () => {
		const hazards: string[] = [];
		const directAssignJson = /\bObject\s*\.\s*assign\s*\([^)]*\bJSON\s*\.\s*parse\b/;
		const directFromEntriesJson =
			/\bObject\s*\.\s*fromEntries\s*\(\s*Object\s*\.\s*entries\s*\(\s*JSON\s*\.\s*parse\b/;

		for (const file of files) {
			const rel = relative(ROOT, file);
			const code = stripComments(readFileSync(file, "utf-8"));
			if (directAssignJson.test(code)) {
				hazards.push(`${rel}: Object.assign directly with JSON.parse`);
			}
			if (directFromEntriesJson.test(code)) {
				hazards.push(`${rel}: Object.fromEntries(Object.entries(JSON.parse(...)))`);
			}
		}

		expect(hazards).toEqual([]);
	});

	it("keeps Object.prototype unpolluted when parseJson processes malicious __proto__/constructor JSON payloads", () => {
		const maliciousLoose =
			'{"__proto__":{"polluted":"yes"},"constructor":{"prototype":{"polluted":"yes"}},"model_type":"llama"}';
		const parsedLoose = parseJson(HfConfigSchema, maliciousLoose);
		expect(parsedLoose).toBeDefined();
		expect(parsedLoose?.model_type).toBe("llama");

		// Strict schema strips unknown __proto__/constructor keys into a clean object
		const maliciousStrict =
			'{"__proto__":{"polluted":"yes"},"constructor":{"prototype":{"polluted":"yes"}},"id":"tiny-lm"}';
		const parsedStrict = parseJson(RememberedModelSchema, maliciousStrict);
		expect(parsedStrict).toEqual({ id: "tiny-lm" });
		if (parsedStrict) {
			expect(Object.keys(parsedStrict)).toEqual(["id"]);
			expect(Object.hasOwn(parsedStrict, "__proto__")).toBe(false);
		}

		expect(Object.hasOwn(Object.prototype, "polluted")).toBe(false);
		expect("polluted" in {}).toBe(false);
	});
});
