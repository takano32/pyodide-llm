import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

const ROOT = process.cwd();
const WORKER_GPU_TS = readFileSync(resolve(ROOT, "src/runtime/benchmark/gpu.ts"), "utf-8");
const PAGE_GPU_TS = readFileSync(resolve(ROOT, "src/benchmark/gpu.ts"), "utf-8");

const EXPECTED_STEPS = [
	"info",
	"check",
	"bandwidth",
	"token",
	"layer",
	'"layer steps"',
	"generate",
	"overhead",
	"prompt",
	"ceilings",
	"ternary",
	"nan",
	"bridge",
] as const;

function stripComments(source: string): string {
	return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
}

interface WorkerHarness {
	posted: unknown[];
	dispatch: (data: unknown) => Promise<void>;
	loadMock: ReturnType<typeof vi.fn>;
	infoMock: ReturnType<typeof vi.fn>;
	checkMock: ReturnType<typeof vi.fn>;
	mod: typeof import("../../src/runtime/benchmark/gpu.ts");
}

async function mountBenchGpuWorker(): Promise<WorkerHarness> {
	vi.resetModules();

	const posted: unknown[] = [];
	const postMessageMock = vi.fn((msg: unknown) => {
		posted.push(msg);
	});
	vi.stubGlobal("postMessage", postMessageMock);

	let handler: ((ev: { data: unknown }) => Promise<void>) | null = null;
	Object.defineProperty(globalThis, "onmessage", {
		configurable: true,
		get: () => handler,
		set: (fn: ((ev: { data: unknown }) => Promise<void>) | null) => {
			handler = fn;
		},
	});

	const loadMock = vi.fn(async () => {});
	const infoMock = vi.fn(async () => ({
		adapter: "mock-gpu",
		features: ["shader-f16"],
		limits: { maxBufferSize: 268435456 },
	}));
	const checkMock = vi.fn(async () => ({ ok: true }));

	vi.doMock("../../src/runtime/benchmark/gpu/device.ts", async (importOriginal) => {
		const actual = await importOriginal<typeof import("../../src/runtime/benchmark/gpu/device.ts")>();
		return {
			...actual,
			load: loadMock,
			info: infoMock,
		};
	});
	vi.doMock("../../src/runtime/benchmark/gpu/check.ts", () => ({ check: checkMock }));

	const mod = await import("../../src/runtime/benchmark/gpu.ts");

	const dispatch = async (data: unknown): Promise<void> => {
		if (!handler) throw new Error("onmessage handler was not registered");
		await handler({ data });
	};

	return { posted, dispatch, loadMock, infoMock, checkMock, mod };
}

describe("src/runtime/benchmark/gpu.ts audit & regression tests (T2382)", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
		vi.doUnmock("../../src/runtime/benchmark/gpu/device.ts");
		vi.doUnmock("../../src/runtime/benchmark/gpu/check.ts");
	});

	it("complies with strict TypeScript rules, full step coverage, and worker termination cleanup", () => {
		const code = stripComments(WORKER_GPU_TS);
		expect(code).not.toMatch(/\bany\b/);
		expect(WORKER_GPU_TS).not.toMatch(/@ts-ignore|@ts-expect-error/);
		expect(code).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
		expect(code).toContain("Object.hasOwn(STEPS, message.step)");
		expect(code).toContain("satisfies Answer<Result>");

		for (const stepKey of EXPECTED_STEPS) {
			expect(code).toContain(`${stepKey}:`);
		}

		// Page controller terminates both benchmark GPU worker and bridge waiter to free GPU/SAB memory
		expect(PAGE_GPU_TS).toContain("w.terminate()");
		expect(PAGE_GPU_TS).toContain("waiter.terminate()");
	});

	it("dispatches valid steps with JSON-serializable Answer schema and rejects unknown/prototype keys safely", async () => {
		const harness = await mountBenchGpuWorker();

		await harness.dispatch({ step: "info" });
		expect(harness.loadMock).toHaveBeenCalledTimes(1);
		expect(harness.infoMock).toHaveBeenCalledTimes(1);
		expect(harness.posted.length).toBe(1);

		const firstAnswer = JSON.parse(JSON.stringify(harness.posted[0]));
		expect(firstAnswer).toEqual({
			step: "info",
			result: {
				adapter: "mock-gpu",
				features: ["shader-f16"],
				limits: { maxBufferSize: 268435456 },
			},
		});

		// Unknown and prototype-chain step names must fail closed without throwing
		for (const bogus of ["nonexistent", "toString", "__proto__", "constructor"]) {
			await harness.dispatch({ step: bogus });
			const last = harness.posted[harness.posted.length - 1];
			expect(last).toEqual({
				step: bogus,
				error: `${bogus} is no step of this worker`,
			});
		}
	});

	it("captures load() and step execution errors into Answer.error and stays alive for subsequent steps", async () => {
		const harness = await mountBenchGpuWorker();

		harness.loadMock.mockRejectedValueOnce(new Error("WebGPU adapter lost"));
		await harness.dispatch({ step: "info" });
		expect(harness.posted[0]).toEqual({ step: "info", error: "WebGPU adapter lost" });

		harness.checkMock.mockRejectedValueOnce("non-error failure");
		await harness.dispatch({ step: "check" });
		expect(harness.posted[1]).toEqual({ step: "check", error: "non-error failure" });

		// Worker remains responsive after errors
		await harness.dispatch({ step: "info" });
		expect(harness.posted[2]).toEqual({
			step: "info",
			result: {
				adapter: "mock-gpu",
				features: ["shader-f16"],
				limits: { maxBufferSize: 268435456 },
			},
		});
	});

	it("handles bridge() zero rounds, multi-round Atomics.waitAsync handshakes, and missing waitAsync fallback", async () => {
		const harness = await mountBenchGpuWorker();

		// Zero rounds completes immediately without waiting
		const sabZero = new SharedArrayBuffer(16);
		await harness.dispatch({ step: "bridge", memory: sabZero, rounds: 0 });
		expect(harness.posted[0]).toEqual({ step: "bridge", result: { waitAsync: true } });

		// 3-round handshake across Atomics.waitAsync
		const sab = new SharedArrayBuffer(16);
		const words = new Int32Array(sab);
		const bridgePromise = harness.dispatch({ step: "bridge", memory: sab, rounds: 3 });

		for (let round = 1; round <= 3; round += 1) {
			Atomics.store(words, 0, round);
			Atomics.notify(words, 0);
			await new Promise((r) => setTimeout(r, 5));
		}
		await bridgePromise;
		expect(Atomics.load(words, 1)).toBe(3);
		expect(harness.posted[1]).toEqual({ step: "bridge", result: { waitAsync: true } });

		// Fail-closed { waitAsync: false } when Atomics.waitAsync is unavailable
		const originalWaitAsync = Atomics.waitAsync;
		Object.defineProperty(Atomics, "waitAsync", {
			configurable: true,
			writable: true,
			value: undefined,
		});
		try {
			await harness.dispatch({ step: "bridge", memory: sabZero, rounds: 2 });
			expect(harness.posted[2]).toEqual({ step: "bridge", result: { waitAsync: false } });
		} finally {
			Object.defineProperty(Atomics, "waitAsync", {
				configurable: true,
				writable: true,
				value: originalWaitAsync,
			});
		}
	});

	it("preserves numerical accuracy and edge-case semantics in exported pure f16 helpers", async () => {
		const harness = await mountBenchGpuWorker();
		const { toHalf, fromHalf, farthest, heldHalves, halvesSaid } = harness.mod;

		// Exact IEEE-754 binary16 round-trips
		for (const value of [0, 1, -1.5, 0.25, 65504, -65504]) {
			expect(fromHalf(toHalf(value))).toBe(value);
		}
		expect(Object.is(fromHalf(toHalf(-0)), -0)).toBe(true);
		expect(fromHalf(toHalf(Number.POSITIVE_INFINITY))).toBe(Number.POSITIVE_INFINITY);
		expect(fromHalf(toHalf(Number.NEGATIVE_INFINITY))).toBe(Number.NEGATIVE_INFINITY);
		// fromHalf decodes IEEE-754 f16 quiet NaN (exponent 31, non-zero mantissa)
		expect(Number.isNaN(fromHalf(0x7e00))).toBe(true);

		// farthest computes max(|got[i] - want[i]|) / max(|want[i]|)
		expect(farthest(new Float32Array([1, 2, 3]), new Float32Array([1, 2, 3]))).toBe(0);
		expect(farthest(new Float32Array([1, -2, 3.5]), new Float32Array([1.25, -2.5, 3.5]))).toBeCloseTo(
			0.5 / 3.5,
			6,
		);

		// heldHalves(x, got) classifies exact round-trip f16 cache entries with zero far deviations
		const src = new Float32Array([0.1, -0.3, 1.25, -4.5, 12.75]);
		const packed = new Uint16Array(Array.from(src, (v) => toHalf(v)));
		const counts = heldHalves(src, packed);
		expect(counts.same).toBe(src.length);
		expect(counts.far).toBe(0);
		expect(halvesSaid([counts])).toBe("K and V 5 to the nearest float16");
	});
});
