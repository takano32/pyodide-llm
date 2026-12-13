import { describe, expect, it, vi } from "vitest";
import { benchVitEncoder } from "../../src/runtime/benchmark/nextgen-cases.ts";

vi.mock("../../src/runtime/worker/runtime.ts", () => ({
	hasWebGpu: false,
	pyodide: undefined,
}));

import {
	encodeVisionPreferWebGpu,
	type PreparedVision,
	shouldUseVisionWebGpu,
	VIT_GPU_THRESHOLDS,
} from "../../src/runtime/worker/vision.ts";

interface MultimodalLatencyInput {
	readonly model: string;
	readonly visionBackend: "cpu" | "webgpu";
	readonly imageTokens: number;
	readonly promptTokens: number;
	readonly decodeTokens: number;
	readonly vitEncodeMs: number;
	readonly prefillMs: number;
	readonly decodeMs: number;
}

interface MultimodalE2EReport {
	readonly schemaVersion: 1;
	readonly model: string;
	readonly visionBackend: "cpu" | "webgpu";
	readonly tokens: {
		readonly image: number;
		readonly prompt: number;
		readonly prefillTotal: number;
		readonly decode: number;
	};
	readonly latencyMs: {
		readonly vitEncode: number;
		readonly prefill: number;
		readonly decode: number;
		readonly ttft: number;
		readonly total: number;
	};
	readonly throughput: {
		readonly prefillTokPerSec: number | null;
		readonly decodeTokPerSec: number | null;
	};
	readonly shares: {
		readonly vitEncode: number;
		readonly prefill: number;
		readonly decode: number;
	};
}

function assertNonNegativeFinite(name: string, value: number): void {
	if (!Number.isFinite(value) || value < 0) {
		throw new Error(`${name} must be a non-negative finite number, got ${value}`);
	}
}

function assertNonNegativeInteger(name: string, value: number): void {
	if (!Number.isInteger(value) || value < 0) {
		throw new Error(`${name} must be a non-negative integer, got ${value}`);
	}
}

function summarizeMultimodalE2E(input: MultimodalLatencyInput): MultimodalE2EReport {
	assertNonNegativeInteger("imageTokens", input.imageTokens);
	assertNonNegativeInteger("promptTokens", input.promptTokens);
	assertNonNegativeInteger("decodeTokens", input.decodeTokens);
	assertNonNegativeFinite("vitEncodeMs", input.vitEncodeMs);
	assertNonNegativeFinite("prefillMs", input.prefillMs);
	assertNonNegativeFinite("decodeMs", input.decodeMs);

	const prefillTotal = input.imageTokens + input.promptTokens;
	const ttft = input.vitEncodeMs + input.prefillMs;
	const total = ttft + input.decodeMs;

	const prefillTokPerSec =
		prefillTotal > 0 && input.prefillMs > 0 ? prefillTotal / (input.prefillMs / 1000) : null;
	const decodeTokPerSec =
		input.decodeTokens > 0 && input.decodeMs > 0
			? input.decodeTokens / (input.decodeMs / 1000)
			: null;

	const shares =
		total > 0
			? {
					vitEncode: input.vitEncodeMs / total,
					prefill: input.prefillMs / total,
					decode: input.decodeMs / total,
				}
			: { vitEncode: 0, prefill: 0, decode: 0 };

	return {
		schemaVersion: 1,
		model: input.model,
		visionBackend: input.visionBackend,
		tokens: {
			image: input.imageTokens,
			prompt: input.promptTokens,
			prefillTotal,
			decode: input.decodeTokens,
		},
		latencyMs: {
			vitEncode: input.vitEncodeMs,
			prefill: input.prefillMs,
			decode: input.decodeMs,
			ttft,
			total,
		},
		throughput: {
			prefillTokPerSec,
			decodeTokPerSec,
		},
		shares,
	};
}

function makeMinimalPreparedVision(gh: number, gw: number, embedDim: number): PreparedVision {
	const numPatches = gh * gw;
	const patchDim = 12;
	return {
		patches: new Float32Array(numPatches * patchDim),
		gh,
		gw,
		weights: {
			config: {
				embedDim,
				nHeads: 4,
				headDim: embedDim / 4,
				ffnDim: embedDim * 2,
				patchDim,
				spatialMergeSize: 2,
				projectionDim: embedDim,
				eps: 1e-6,
				nLayers: 1,
			},
			patchWeight: new Float32Array(embedDim * patchDim),
			patchBias: new Float32Array(embedDim),
			posEmbed: new Float32Array(numPatches * embedDim),
			layers: [],
			postNormWeight: new Float32Array(embedDim),
			postNormBias: new Float32Array(embedDim),
			mergerFc1Weight: new Float32Array(embedDim * embedDim),
			mergerFc1Bias: new Float32Array(embedDim),
			mergerFc2Weight: new Float32Array(embedDim * embedDim),
			mergerFc2Bias: new Float32Array(embedDim),
		},
	};
}

describe("Multimodal E2E latency benchmark & audit contract (T2399)", () => {
	it("measures ViT patch + attention CPU latency via benchVitEncoder and produces a valid benchmark row", async () => {
		const row = await benchVitEncoder({
			handle: null,
			gpuNoneReason: "cpu-only-test",
			rounds: 1,
			now: () => performance.now(),
			timeoutMs: 5_000,
		});
		expect(row.kernel).toBe("vit");
		expect(row.label).toBe("ViT patch + attn");
		expect(row.shape).toBe("64 patches · 256d");
		expect(row.cpuMs).toBeDefined();
		expect(typeof row.cpuMs).toBe("number");
		if (typeof row.cpuMs === "number") {
			expect(Number.isFinite(row.cpuMs)).toBe(true);
			expect(row.cpuMs).toBeGreaterThan(0);
			expect(row.cpuTokPerSec).toBeCloseTo(1000 / row.cpuMs, 6);
		}
		expect(row.cpuGflops).toBeGreaterThan(0);
		expect(row.cpuError).toBeUndefined();
		expect(row.gpuNone).toBe("cpu-only-test");

		// Benchmark row must round-trip cleanly through JSON
		const roundTripped = JSON.parse(JSON.stringify(row));
		expect(roundTripped).toEqual(row);
	});

	it("enforces Policy-9 ViT CPU/WebGPU routing thresholds and graceful fallback when GPU is unavailable", async () => {
		expect(VIT_GPU_THRESHOLDS).toEqual({
			minPatches: 128,
			minPatchElements: 65536,
			minGpuSpeedupRatio: 1.0,
		});

		// Small 64-patch / 256d input stays on CPU (below minPatches & minPatchElements)
		expect(shouldUseVisionWebGpu({ numPatches: 64, embedDim: 256 }).useGpu).toBe(false);
		// Large 256-patch / 512d input routes to WebGPU when ratio >= 1.0
		expect(shouldUseVisionWebGpu({ numPatches: 256, embedDim: 512 }).useGpu).toBe(true);
		// Measured GPU/CPU ratio < 1.0 falls back to CPU even for large patch counts
		expect(
			shouldUseVisionWebGpu({ numPatches: 256, embedDim: 512, measuredGpuToCpuRatio: 0.72 }).useGpu,
		).toBe(false);
		// Explicit force overrides
		expect(
			shouldUseVisionWebGpu({ numPatches: 16, embedDim: 64, forceBackend: "gpu" }).useGpu,
		).toBe(true);
		expect(
			shouldUseVisionWebGpu({ numPatches: 512, embedDim: 1024, forceBackend: "cpu" }).useGpu,
		).toBe(false);

		// Auto-routing short-circuits before requesting GPUDevice when patch count is below threshold
		const smallPrepared = makeMinimalPreparedVision(4, 4, 64);
		const requestDeviceSmall = vi.fn(async () => null);
		const smallOutcome = await encodeVisionPreferWebGpu(smallPrepared, {
			autoRoute: true,
			provider: { requestDevice: requestDeviceSmall },
		});
		expect(smallOutcome).toBeNull();
		expect(requestDeviceSmall).not.toHaveBeenCalled();

		// Above threshold, unavailable GPU device falls back cleanly to null (CPU path)
		const largePrepared = makeMinimalPreparedVision(16, 16, 256);
		const requestDeviceLarge = vi.fn(async () => null);
		const largeOutcome = await encodeVisionPreferWebGpu(largePrepared, {
			autoRoute: true,
			provider: { requestDevice: requestDeviceLarge },
		});
		expect(largeOutcome).toBeNull();
		expect(requestDeviceLarge).toHaveBeenCalledTimes(1);
	});

	it("computes 3-stage E2E latency breakdown (ViT + prefill + decode), TTFT, tok/s, shares, and JSON schema", async () => {
		const vitRow = await benchVitEncoder({
			handle: null,
			gpuNoneReason: "no-gpu",
			rounds: 1,
			now: () => performance.now(),
			timeoutMs: 5_000,
		});
		const vitEncodeMs = vitRow.cpuMs ?? 12.5;

		const report = summarizeMultimodalE2E({
			model: "Ternary-Bonsai-2-27B",
			visionBackend: "cpu",
			imageTokens: 64,
			promptTokens: 36,
			decodeTokens: 50,
			vitEncodeMs,
			prefillMs: 250,
			decodeMs: 1_250,
		});

		expect(report.schemaVersion).toBe(1);
		expect(report.tokens.prefillTotal).toBe(100);
		expect(report.latencyMs.ttft).toBeCloseTo(vitEncodeMs + 250, 6);
		expect(report.latencyMs.total).toBeCloseTo(vitEncodeMs + 1_500, 6);
		expect(report.throughput.prefillTokPerSec).toBeCloseTo(400, 6);
		expect(report.throughput.decodeTokPerSec).toBeCloseTo(40, 6);
		expect(
			report.shares.vitEncode + report.shares.prefill + report.shares.decode,
		).toBeCloseTo(1.0, 10);

		const roundTripped = JSON.parse(JSON.stringify(report));
		expect(roundTripped).toEqual(report);
	});

	it("handles zero-length inputs safely without NaN/Infinity and rejects invalid negative/non-finite metrics", () => {
		const zeroReport = summarizeMultimodalE2E({
			model: "tiny-vlm",
			visionBackend: "webgpu",
			imageTokens: 0,
			promptTokens: 0,
			decodeTokens: 0,
			vitEncodeMs: 0,
			prefillMs: 0,
			decodeMs: 0,
		});

		expect(zeroReport.latencyMs.ttft).toBe(0);
		expect(zeroReport.latencyMs.total).toBe(0);
		expect(zeroReport.throughput.prefillTokPerSec).toBeNull();
		expect(zeroReport.throughput.decodeTokPerSec).toBeNull();
		expect(zeroReport.shares).toEqual({ vitEncode: 0, prefill: 0, decode: 0 });
		expect(JSON.parse(JSON.stringify(zeroReport))).toEqual(zeroReport);

		// Reject negative durations, NaN, Infinity, and fractional/negative token counts
		expect(() =>
			summarizeMultimodalE2E({
				model: "tiny-vlm",
				visionBackend: "cpu",
				imageTokens: 16,
				promptTokens: 8,
				decodeTokens: 4,
				vitEncodeMs: -1,
				prefillMs: 10,
				decodeMs: 20,
			}),
		).toThrow(/vitEncodeMs/);

		expect(() =>
			summarizeMultimodalE2E({
				model: "tiny-vlm",
				visionBackend: "cpu",
				imageTokens: 16,
				promptTokens: 8,
				decodeTokens: 4,
				vitEncodeMs: Number.NaN,
				prefillMs: 10,
				decodeMs: 20,
			}),
		).toThrow(/vitEncodeMs/);

		expect(() =>
			summarizeMultimodalE2E({
				model: "tiny-vlm",
				visionBackend: "cpu",
				imageTokens: 16,
				promptTokens: 8,
				decodeTokens: 4,
				vitEncodeMs: 5,
				prefillMs: Number.POSITIVE_INFINITY,
				decodeMs: 20,
			}),
		).toThrow(/prefillMs/);

		expect(() =>
			summarizeMultimodalE2E({
				model: "tiny-vlm",
				visionBackend: "cpu",
				imageTokens: -4,
				promptTokens: 8,
				decodeTokens: 4,
				vitEncodeMs: 5,
				prefillMs: 10,
				decodeMs: 20,
			}),
		).toThrow(/imageTokens/);
	});
});
