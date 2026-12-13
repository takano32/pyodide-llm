import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
	type CompareMetrics,
	type CompareRunResult,
	type CompareSnapshot,
	formatComparisonMarkdown,
	formatSpeedBadge,
	runSequentialComparison,
} from "../../src/page/compare.ts";

const ROOT = process.cwd();
const COMPARE_TS = readFileSync(resolve(ROOT, "src/page/compare.ts"), "utf-8");
const MAIN_TS = readFileSync(resolve(ROOT, "src/page/main.ts"), "utf-8");
const INDEX_HTML = readFileSync(resolve(ROOT, "index.html"), "utf-8");
const PANELS_CSS = readFileSync(resolve(ROOT, "src/styles/chat/panels.css"), "utf-8");
const MOBILE_CSS = readFileSync(resolve(ROOT, "src/styles/chat/mobile.css"), "utf-8");

function makeResult(overrides: Partial<CompareRunResult> = {}): CompareRunResult {
	return {
		label: "Model",
		status: "ok",
		output: "hello",
		metrics: { ttftMs: 120, tokPerSec: 20, memoryMb: 512, tokens: 32 },
		...overrides,
	};
}

describe("src/page/compare.ts audit & contract tests (T2010)", () => {
	it("complies with strict TypeScript, XSS-safe DOM writes, and lazy-load boundary invariants", () => {
		expect(COMPARE_TS).not.toMatch(/\bany\b/);
		expect(COMPARE_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
		expect(COMPARE_TS).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
		expect(COMPARE_TS).not.toMatch(/innerHTML\s*=/);
		expect(COMPARE_TS).not.toMatch(/^\s*import\s+/m);

		// main.ts must load compare.ts lazily via dynamic import, never eagerly at top level
		expect(MAIN_TS).toContain('import("./compare.ts")');
		expect(MAIN_TS).not.toMatch(/^\s*import\s+.*from\s+["']\.\/compare\.ts["']/m);
	});

	it("matches required accessibility markup in index.html and mobile/panel CSS hooks", () => {
		expect(INDEX_HTML).toMatch(/<section[^>]*id="compare-panel"[^>]*hidden[^>]*aria-label=/);
		expect(INDEX_HTML).toMatch(/<label[^>]*>[\s\S]*?<input id="compare-toggle" type="checkbox"/);
		expect(INDEX_HTML).toContain('<button id="compare-copy-md" type="button">');
		expect(INDEX_HTML).toContain('<button id="compare-cancel" type="button">');
		expect(INDEX_HTML).toContain('id="compare-badge"');
		expect(INDEX_HTML).toContain('id="compare-pane-a"');
		expect(INDEX_HTML).toContain('id="compare-pane-b"');

		expect(PANELS_CSS).toContain(".compare-panel");
		expect(PANELS_CSS).toContain(".compare-panes");
		expect(PANELS_CSS).toContain(".compare-pane");
		expect(PANELS_CSS).toContain("white-space: pre-wrap");
		expect(MOBILE_CSS).toContain("body.keyboard-open footer #compare-panel");
		expect(MOBILE_CSS).toContain("footer #compare-panel");
	});

	it("formats speed badges accurately and guards against zero/null metrics", () => {
		const a = makeResult({
			label: "Model A",
			metrics: { ttftMs: 200, tokPerSec: 10, memoryMb: 400, tokens: 20 },
		});
		const b = makeResult({
			label: "Model B",
			metrics: { ttftMs: 150, tokPerSec: 25, memoryMb: 600, tokens: 20 },
		});
		expect(formatSpeedBadge(a, b)).toBe("Model B 2.50× tok/s vs Model A · TTFT -50 ms");

		// Positive TTFT delta includes explicit '+' sign
		const slowerB = makeResult({
			label: "Model B",
			metrics: { ttftMs: 240.4, tokPerSec: 10, memoryMb: 600, tokens: 20 },
		});
		expect(formatSpeedBadge(a, slowerB)).toBe("Model B 1.00× tok/s vs Model A · TTFT +40 ms");

		// Zero tok/s on Model A must never divide by zero
		const zeroSpeedA = makeResult({
			label: "Model A",
			metrics: { ttftMs: 100, tokPerSec: 0, memoryMb: 300, tokens: 0 },
		});
		const badgeZero = formatSpeedBadge(zeroSpeedA, b);
		expect(badgeZero).toBe("TTFT +50 ms");
		expect(badgeZero).not.toContain("Infinity");
		expect(badgeZero).not.toContain("NaN");

		// Status fallbacks
		expect(formatSpeedBadge(makeResult({ status: "cancelled" }), b)).toBe("Cancelled");
		expect(formatSpeedBadge(a, makeResult({ status: "error", error: "OOM" }))).toBe(
			"Partial result (error)",
		);
		expect(formatSpeedBadge(makeResult({ status: "running" }), makeResult({ status: "pending" }))).toBe(
			"Running sequential comparison…",
		);
	});

	it("renders markdown comparison tables with em-dash fallbacks and error/status sections", () => {
		const snap: CompareSnapshot = {
			prompt: "Explain WebGPU",
			badge: "Partial result (error)",
			a: makeResult({
				label: "Tiny-A",
				status: "ok",
				output: "WebGPU runs compute shaders.",
				metrics: { ttftMs: 88.6, tokPerSec: 18.44, memoryMb: 256.2, tokens: 12 },
			}),
			b: {
				label: "Tiny-B",
				status: "error",
				output: "",
				error: "device lost",
				metrics: { ttftMs: null, tokPerSec: null, memoryMb: null, tokens: 0 },
			},
		};

		const md = formatComparisonMarkdown(snap);
		expect(md).toContain("## Model Comparison");
		expect(md).toContain("**Prompt:** Explain WebGPU");
		expect(md).toContain("| Tiny-A | `ok` | 89 ms | 18.4 tok/s | 256 MB | 12 |");
		expect(md).toContain("| Tiny-B | `error` | — | — | — | 0 |");
		expect(md).toContain("### Tiny-A\nWebGPU runs compute shaders.");
		expect(md).toContain("### Tiny-B\n*error: device lost*");
	});

	it("executes Model A -> release A -> Model B -> release B sequentially and clones snapshots", async () => {
		const events: string[] = [];
		const updates: CompareSnapshot[] = [];

		const snap = await runSequentialComparison({
			prompt: "Hello",
			modelA: "alpha",
			modelB: "beta",
			runModel: async (id) => {
				events.push(`run:${id}`);
				const metrics: CompareMetrics =
					id === "alpha"
						? { ttftMs: 100, tokPerSec: 12, memoryMb: 300, tokens: 10 }
						: { ttftMs: 80, tokPerSec: 24, memoryMb: 350, tokens: 10 };
				return { output: `out:${id}`, metrics };
			},
			releaseModel: async (id) => {
				events.push(`release:${id}`);
			},
			onUpdate: (update) => {
				updates.push(update);
				// Mutating emitted snapshot must not leak back into orchestrator state
				update.a.output = "mutated";
			},
		});

		expect(events).toEqual(["run:alpha", "release:alpha", "run:beta", "release:beta"]);
		expect(snap.a.status).toBe("ok");
		expect(snap.a.output).toBe("out:alpha");
		expect(snap.b.status).toBe("ok");
		expect(snap.b.output).toBe("out:beta");
		expect(snap.badge).toBe("beta 2.00× tok/s vs alpha · TTFT -20 ms");
		expect(updates.length).toBe(4);
	});

	it("releases Model A on error and respects pre-aborted and mid-run AbortSignals", async () => {
		// 1. Error in Model A still releases A and runs/releases B
		const errEvents: string[] = [];
		const errSnap = await runSequentialComparison({
			prompt: "Test error",
			modelA: "alpha",
			modelB: "beta",
			runModel: async (id) => {
				errEvents.push(`run:${id}`);
				if (id === "alpha") throw new Error("load failed");
				return {
					output: "beta ok",
					metrics: { ttftMs: 50, tokPerSec: 30, memoryMb: 200, tokens: 5 },
				};
			},
			releaseModel: async (id) => {
				errEvents.push(`release:${id}`);
			},
		});
		expect(errEvents).toEqual(["run:alpha", "release:alpha", "run:beta", "release:beta"]);
		expect(errSnap.a.status).toBe("error");
		expect(errSnap.a.error).toBe("load failed");
		expect(errSnap.b.status).toBe("ok");
		expect(errSnap.badge).toBe("Partial result (error)");

		// 2. Pre-aborted signal skips both models and releases nothing
		const preAbort = new AbortController();
		preAbort.abort();
		const preEvents: string[] = [];
		const preSnap = await runSequentialComparison({
			prompt: "Pre-aborted",
			modelA: "alpha",
			modelB: "beta",
			signal: preAbort.signal,
			runModel: async (id) => {
				preEvents.push(`run:${id}`);
				return { output: "", metrics: { ttftMs: null, tokPerSec: null, memoryMb: null, tokens: 0 } };
			},
			releaseModel: async (id) => {
				preEvents.push(`release:${id}`);
			},
		});
		expect(preEvents).toEqual([]);
		expect(preSnap.a.status).toBe("cancelled");
		expect(preSnap.b.status).toBe("cancelled");
		expect(preSnap.badge).toBe("Cancelled");

		// 3. Mid-run abort during Model A releases A and cancels B without starting B
		const midAbort = new AbortController();
		const midEvents: string[] = [];
		const midSnap = await runSequentialComparison({
			prompt: "Mid-abort",
			modelA: "alpha",
			modelB: "beta",
			signal: midAbort.signal,
			runModel: async (id) => {
				midEvents.push(`run:${id}`);
				midAbort.abort();
				return { output: "partial", metrics: { ttftMs: 40, tokPerSec: 15, memoryMb: 100, tokens: 2 } };
			},
			releaseModel: async (id) => {
				midEvents.push(`release:${id}`);
			},
		});
		expect(midEvents).toEqual(["run:alpha", "release:alpha"]);
		expect(midSnap.a.status).toBe("cancelled");
		expect(midSnap.b.status).toBe("cancelled");
		expect(midSnap.badge).toBe("Cancelled");
	});
});
