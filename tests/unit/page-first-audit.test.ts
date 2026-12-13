import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

const ROOT = process.cwd();
const FIRST_TS = readFileSync(resolve(ROOT, "src/page/first.ts"), "utf-8");
const MAIN_TS = readFileSync(resolve(ROOT, "src/page/main.ts"), "utf-8");

interface MockModel {
	id: string;
	name: string;
}

interface FirstLoadScenario {
	model: MockModel;
	recalled: MockModel | undefined;
	loads: number;
	stillKeptResult: boolean;
	opensWithResult: boolean;
	urlLookedResult: boolean;
	search?: string;
}

async function runFirstScenario(scenario: FirstLoadScenario) {
	vi.resetModules();
	vi.stubGlobal("location", { search: scenario.search ?? "" });

	const activeModelId = { value: "" };
	const remember = vi.fn();
	const show = vi.fn();
	const stillKept = vi.fn(async () => scenario.stillKeptResult);
	const opensWith = vi.fn(() => scenario.opensWithResult);
	const urlLooked = vi.fn(async () => scenario.urlLookedResult);
	const loadingAwakeStart = vi.fn();
	const postMessage = vi.fn();
	const weighed = vi.fn((m: MockModel) => ({ ...m, weighed: true }));
	const threadsFor = vi.fn(() => 4);
	const gpuFor = vi.fn(() => true);

	vi.doMock("../../src/page/store.ts", () => ({ activeModelId }));
	vi.doMock("../../src/models.ts", () => ({
		DEFAULT_MODEL: { id: "default-model", name: "Default" },
	}));
	vi.doMock("../../src/page/address.ts", () => ({ weighed }));
	vi.doMock("../../src/page/remembered.ts", () => ({
		gpuFor,
		recalled: scenario.recalled,
		remember,
		threadsFor,
	}));
	vi.doMock("../../src/page/model.ts", () => ({
		loads: scenario.loads,
		model: scenario.model,
		opensWith,
	}));
	vi.doMock("../../src/page/list.ts", () => ({ stillKept }));
	vi.doMock("../../src/page/settings.ts", () => ({ show }));
	vi.doMock("../../src/page/receiver.ts", () => ({
		loadingAwake: { start: loadingAwakeStart },
		root: "https://example.test/app/",
		worker: { postMessage },
	}));
	vi.doMock("../../src/page/choose.ts", () => ({ urlLooked }));

	await import("../../src/page/first.ts");
	// Flush microtasks for the async IIFE inside first.ts
	await Promise.resolve();
	await Promise.resolve();
	await new Promise((resolveTick) => setTimeout(resolveTick, 0));

	return {
		activeModelId,
		remember,
		show,
		stillKept,
		opensWith,
		urlLooked,
		loadingAwakeStart,
		postMessage,
		weighed,
		threadsFor,
		gpuFor,
	};
}

describe("src/page/first.ts audit & boot-sequence contract tests (T2028)", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
		vi.doUnmock("../../src/page/store.ts");
		vi.doUnmock("../../src/models.ts");
		vi.doUnmock("../../src/page/address.ts");
		vi.doUnmock("../../src/page/remembered.ts");
		vi.doUnmock("../../src/page/model.ts");
		vi.doUnmock("../../src/page/list.ts");
		vi.doUnmock("../../src/page/settings.ts");
		vi.doUnmock("../../src/page/receiver.ts");
		vi.doUnmock("../../src/page/choose.ts");
	});

	it("complies with strict TypeScript, zero DOM/i18n leakage, and lazy-load boot boundary", () => {
		expect(FIRST_TS).not.toMatch(/\bany\b/);
		expect(FIRST_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
		expect(FIRST_TS).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
		expect(FIRST_TS).not.toMatch(/innerHTML|document\./);
		expect(FIRST_TS).toContain("satisfies ToWorker");

		// Must not pull lazy panels or heavy UI drawers into the eager boot graph
		expect(FIRST_TS).not.toMatch(/HistoryDrawer|ModelPicker|compare\.ts|rag-panel|diagnostics/);

		// main.ts imports first.ts as the final eager boot module after composer.ts
		const composerIdx = MAIN_TS.indexOf('import "./composer.ts"');
		const firstIdx = MAIN_TS.indexOf('import "./first.ts"');
		expect(composerIdx).toBeGreaterThan(-1);
		expect(firstIdx).toBeGreaterThan(composerIdx);
	});

	it("syncs activeModelId immediately and posts typed init payload on initial load (loads === 1)", async () => {
		const model: MockModel = { id: "tiny-lm", name: "Tiny LM" };
		const ctx = await runFirstScenario({
			model,
			recalled: undefined,
			loads: 1,
			stillKeptResult: true,
			opensWithResult: false,
			urlLookedResult: true,
			search: "?hf=org/tiny",
		});

		expect(ctx.activeModelId.value).toBe("tiny-lm");
		expect(ctx.stillKept).not.toHaveBeenCalled();
		expect(ctx.remember).not.toHaveBeenCalled();
		expect(ctx.loadingAwakeStart).toHaveBeenCalledTimes(1);
		expect(ctx.postMessage).toHaveBeenCalledTimes(1);
		expect(ctx.postMessage).toHaveBeenCalledWith({
			type: "init",
			root: "https://example.test/app/",
			search: "?hf=org/tiny",
			model: { id: "tiny-lm", name: "Tiny LM", weighed: true },
			load: 1,
			threads: 4,
			gpu: true,
		});
	});

	it("falls back to DEFAULT_MODEL and clears remembered entry when recalled model is no longer kept", async () => {
		const recalledModel: MockModel = { id: "evicted-model", name: "Evicted" };
		const ctx = await runFirstScenario({
			model: recalledModel,
			recalled: recalledModel,
			loads: 1,
			stillKeptResult: false,
			opensWithResult: true,
			urlLookedResult: true,
		});

		expect(ctx.stillKept).toHaveBeenCalledWith(recalledModel);
		expect(ctx.opensWith).toHaveBeenCalledWith({ id: "default-model", name: "Default" });
		expect(ctx.remember).toHaveBeenCalledWith(undefined);
		expect(ctx.show).toHaveBeenCalledWith(recalledModel);
		expect(ctx.loadingAwakeStart).toHaveBeenCalledTimes(1);
		expect(ctx.postMessage).toHaveBeenCalledTimes(1);
	});

	it("skips duplicate worker init when another model load superseded first load (loads > 1)", async () => {
		const model: MockModel = { id: "chosen-early", name: "Chosen Early" };
		const ctx = await runFirstScenario({
			model,
			recalled: undefined,
			loads: 2,
			stillKeptResult: true,
			opensWithResult: false,
			urlLookedResult: true,
		});

		expect(ctx.activeModelId.value).toBe("chosen-early");
		expect(ctx.loadingAwakeStart).not.toHaveBeenCalled();
		expect(ctx.postMessage).not.toHaveBeenCalled();
	});

	it("skips worker init when urlLooked() resolves false", async () => {
		const model: MockModel = { id: "tiny-lm", name: "Tiny LM" };
		const ctx = await runFirstScenario({
			model,
			recalled: undefined,
			loads: 1,
			stillKeptResult: true,
			opensWithResult: false,
			urlLookedResult: false,
		});

		expect(ctx.activeModelId.value).toBe("tiny-lm");
		expect(ctx.loadingAwakeStart).not.toHaveBeenCalled();
		expect(ctx.postMessage).not.toHaveBeenCalled();
	});
});
