import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
	attachOfflineListener,
	DownloadAutoResumeController,
	type EventTargetLike,
	isBrowserOffline,
	OFFLINE_KEPT_FILTER_EVENT,
	offlineUncachedMessage,
	resolveOfflineKeptOnlyFilter,
	type VisibilityTargetLike,
} from "../../src/page/offline.ts";
import { isOffline } from "../../src/page/store.ts";

const ROOT = process.cwd();
const OFFLINE_TS = readFileSync(resolve(ROOT, "src/page/offline.ts"), "utf-8");
const BANNER_TSX = readFileSync(resolve(ROOT, "src/page/components/OfflineBanner.tsx"), "utf-8");

function makeEventTarget(initialVisibility = "visible") {
	const listeners = new Map<string, Set<() => void>>();
	const target: VisibilityTargetLike & {
		visibilityState: string;
		emit: (type: string) => void;
		listenerCount: (type: string) => number;
	} = {
		visibilityState: initialVisibility,
		addEventListener(type: string, listener: () => void) {
			const bucket = listeners.get(type) ?? new Set<() => void>();
			bucket.add(listener);
			listeners.set(type, bucket);
		},
		removeEventListener(type: string, listener: () => void) {
			listeners.get(type)?.delete(listener);
		},
		emit(type: string) {
			const bucket = listeners.get(type);
			if (!bucket) return;
			for (const fn of bucket) fn();
		},
		listenerCount(type: string) {
			return listeners.get(type)?.size ?? 0;
		},
	};
	return target;
}

describe("src/page/offline.ts audit & contract tests (T2047)", () => {
	it("complies with strict TypeScript, minimal lazy-load boundary, and a11y banner pairing", () => {
		expect(OFFLINE_TS).not.toMatch(/\bany\b/);
		expect(OFFLINE_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
		expect(OFFLINE_TS).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
		expect(OFFLINE_TS).not.toMatch(/innerHTML\s*=/);

		// Only imports store.ts (keeps eager boot path lightweight)
		const importMatches = OFFLINE_TS.match(/^\s*import\s+.*$/gm) ?? [];
		expect(importMatches).toEqual(['import { isOffline } from "./store.ts";']);

		// Paired OfflineBanner exposes accessible live-region semantics
		expect(BANNER_TSX).toContain('role="status"');
		expect(BANNER_TSX).toContain('aria-live="polite"');
		expect(BANNER_TSX).toContain('type="button"');
		expect(OFFLINE_KEPT_FILTER_EVENT).toBe("pyodide-llm:filter-kept-only");
	});

	it("detects offline status strictly and syncs reactive signal + cleanup in attachOfflineListener", () => {
		expect(isBrowserOffline({ onLine: false })).toBe(true);
		expect(isBrowserOffline({ onLine: true })).toBe(false);
		expect(isBrowserOffline({})).toBe(false);

		const win = makeEventTarget();
		const observed: boolean[] = [];
		const detach = attachOfflineListener(win, { onLine: false }, (offline) => {
			observed.push(offline);
		});

		expect(isOffline.value).toBe(true);
		expect(observed).toEqual([true]);
		expect(win.listenerCount("online")).toBe(1);
		expect(win.listenerCount("offline")).toBe(1);

		win.emit("online");
		expect(isOffline.value).toBe(false);
		expect(observed).toEqual([true, false]);

		win.emit("offline");
		expect(isOffline.value).toBe(true);
		expect(observed).toEqual([true, false, true]);

		detach();
		expect(win.listenerCount("online")).toBe(0);
		expect(win.listenerCount("offline")).toBe(0);

		// Events after detach must not mutate state
		win.emit("online");
		expect(isOffline.value).toBe(true);
		isOffline.value = false;
	});

	it("produces actionable Japanese offline guidance for cached vs empty-cache states", () => {
		const withKept = offlineUncachedMessage("Qwen3-0.6B", 2);
		expect(withKept).toContain("Qwen3-0.6B");
		expect(withKept).toContain("2 件");
		expect(withKept).toContain("ローカルファイル");

		const withoutKept = offlineUncachedMessage("Gemma-3-1B", 0);
		expect(withoutKept).toContain("Gemma-3-1B");
		expect(withoutKept).toContain("まだブラウザに保存済みのモデルがない");
		expect(withoutKept).toContain("ローカルファイル");
	});

	it("resolves offline kept-only filter transitions without clobbering manual user toggles", () => {
		const initial = { keptOnly: false, autoEnabledByOffline: false };

		// Going offline with cached models auto-enables filter
		const autoOn = resolveOfflineKeptOnlyFilter(initial, { offline: true, keptCount: 3 });
		expect(autoOn).toEqual({ keptOnly: true, autoEnabledByOffline: true });

		// Returning online disables only when auto-enabled
		const restored = resolveOfflineKeptOnlyFilter(autoOn, { offline: false, keptCount: 3 });
		expect(restored).toEqual({ keptOnly: false, autoEnabledByOffline: false });

		// Manual user selection stays enabled when returning online
		const manual = { keptOnly: true, autoEnabledByOffline: false };
		expect(resolveOfflineKeptOnlyFilter(manual, { offline: true, keptCount: 2 })).toBe(manual);
		expect(resolveOfflineKeptOnlyFilter(manual, { offline: false, keptCount: 2 })).toBe(manual);

		// Zero kept models always resets filter off
		expect(resolveOfflineKeptOnlyFilter(manual, { offline: true, keptCount: 0 })).toEqual({
			keptOnly: false,
			autoEnabledByOffline: false,
		});
	});

	it("enforces retry, cooldown, max-age, saveData, visibilitychange, and error recovery in DownloadAutoResumeController", async () => {
		let nowMs = 10_000;
		const navState: { onLine: boolean; connection: { saveData: boolean } } = {
			onLine: false,
			connection: { saveData: false },
		};
		const deferred: string[] = [];
		const attempts: Array<{ id: string; attempt: number }> = [];
		let shouldSucceed = false;
		let shouldThrow = false;

		const controller = new DownloadAutoResumeController({
			maxAttempts: 2,
			cooldownMs: 1_500,
			maxInterruptAgeMs: 60_000,
			now: () => nowMs,
			nav: navState,
			onDeferredForSaveData: (id) => deferred.push(id),
			onResume: async (id, attempt) => {
				attempts.push({ id, attempt });
				if (shouldThrow) throw new Error("transient network error");
				return shouldSucceed;
			},
		});

		controller.markInterrupted("model-a");
		// Offline -> skipped
		expect(await controller.tryResume()).toBe("skipped");

		// Online with saveData -> deferred & skipped
		navState.onLine = true;
		navState.connection.saveData = true;
		expect(await controller.tryResume()).toBe("skipped");
		expect(deferred).toEqual(["model-a"]);

		// SaveData off, attempt 1 throws -> returns "failed" and clears inFlight
		navState.connection.saveData = false;
		shouldThrow = true;
		const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
		expect(await controller.tryResume()).toBe("failed");
		warnSpy.mockRestore();

		// Within cooldown -> skipped
		nowMs += 500;
		expect(await controller.tryResume()).toBe("skipped");

		// Past cooldown, attempt 2 succeeds -> clears pending
		nowMs += 1_500;
		shouldThrow = false;
		shouldSucceed = true;
		expect(await controller.tryResume()).toBe("resumed");
		expect(controller.getPending()).toBeNull();
		expect(attempts).toEqual([
			{ id: "model-a", attempt: 1 },
			{ id: "model-a", attempt: 2 },
		]);

		// Expired interruption clears pending and skips
		controller.markInterrupted("model-b");
		nowMs += 61_000;
		expect(await controller.tryResume()).toBe("skipped");
		expect(controller.getPending()).toBeNull();

		// attach() triggers on online and visible visibilitychange, not hidden
		const win: EventTargetLike & { emit: (type: string) => void; listenerCount: (type: string) => number } =
			makeEventTarget();
		const doc = makeEventTarget("hidden");
		const detach = controller.attach(win, doc);

		controller.markInterrupted("model-c");
		doc.emit("visibilitychange");
		await Promise.resolve();
		expect(attempts.length).toBe(2);

		doc.visibilityState = "visible";
		doc.emit("visibilitychange");
		await Promise.resolve();
		expect(attempts.length).toBe(3);
		expect(controller.getPending()).toBeNull();

		detach();
		expect(win.listenerCount("online")).toBe(0);
		expect(doc.listenerCount("visibilitychange")).toBe(0);
	});
});
