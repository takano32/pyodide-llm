import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
	BATCH,
	BLOCK,
	BLOCK_TABLES,
	CONTROL_BYTES,
	GPU_DONE,
	GPU_WANTED,
	JOB,
	JOB_TABLE,
	SCRATCH,
	SPREAD_THREADS,
	spreadBytes,
	WORK,
} from "../../src/runtime/jobs.ts";

const BUILT_DIR = resolve(process.cwd(), "src/runtime/built");
const SIMD_PLAIN_PATH = resolve(BUILT_DIR, "simdkernel_plain.wasm");
const SIMD_RELAXED_PATH = resolve(BUILT_DIR, "simdkernel_relaxed_plain.wasm");
const BLOCK_PLAIN_PATH = resolve(BUILT_DIR, "blockkernel_plain.wasm");
const BLOCK_RELAXED_PATH = resolve(BUILT_DIR, "blockkernel_relaxed_plain.wasm");

const PREFILL_BATCH_SIZES = [1, 16, 17, 32, 33, 64] as const;

interface WasmRunner {
	call: (name: string, ...args: number[]) => unknown;
}

function makeRunner(instance: WebAssembly.Instance): WasmRunner {
	return {
		call: (name: string, ...args: number[]): unknown => {
			const fn = instance.exports[name];
			if (typeof fn !== "function") {
				throw new Error(`Missing exported WASM function: ${name}`);
			}
			return Reflect.apply(fn, undefined, args);
		},
	};
}

function exportNames(bytes: Uint8Array): Set<string> {
	const mod = new WebAssembly.Module(bytes);
	return new Set(WebAssembly.Module.exports(mod).map((entry) => entry.name));
}

describe("WASM prompt prefill batch sizes & tiled matmul configuration (T1995)", () => {
	const simdPlainBytes = new Uint8Array(readFileSync(SIMD_PLAIN_PATH));
	const simdRelaxedBytes = new Uint8Array(readFileSync(SIMD_RELAXED_PATH));
	const blockPlainBytes = new Uint8Array(readFileSync(BLOCK_PLAIN_PATH));
	const blockRelaxedBytes = new Uint8Array(readFileSync(BLOCK_RELAXED_PATH));

	it("validates prefill BATCH, tiled block constants, and shared control-area capacity bounds", () => {
		expect(BATCH).toBe(16);
		expect(BLOCK).toBe(256);
		expect(BLOCK_TABLES).toBe(34992);
		expect(SPREAD_THREADS).toBe(64);
		expect(WORK.matmul_q8r.tileRows).toBe(4);
		expect(typeof WORK.matmul_q8r.tile).toBe("function");
		expect(typeof WORK.matmul_t2r.tile).toBe("function");
		expect(typeof WORK.matmul_sbr.tile).toBe("function");

		// Control-area invariants enforced by jobs.ts for BATCH = 16
		const jobSlotBytes = JOB * 8;
		expect(JOB_TABLE % 8).toBe(0);
		expect(JOB_TABLE + BATCH * jobSlotBytes).toBeLessThanOrEqual(SCRATCH);
		expect(SCRATCH + 448).toBeLessThanOrEqual(GPU_DONE * 4);
		expect((GPU_WANTED + 1) * 4).toBeLessThanOrEqual(CONTROL_BYTES);

		// Larger prefill batches (32 / 64) exceed the current SCRATCH / CONTROL_BYTES table slots
		expect(JOB_TABLE + 32 * jobSlotBytes).toBeGreaterThan(SCRATCH);
		expect(JOB_TABLE + 64 * jobSlotBytes).toBeGreaterThan(CONTROL_BYTES);

		for (const dim of [256, 512, 1024, 2048, 4096]) {
			const bytes = spreadBytes(dim);
			expect(bytes % 64).toBe(0);
			expect(bytes).toBeGreaterThanOrEqual(dim);
		}
		expect(() => spreadBytes(-1)).toThrow(/non-negative/);
		expect(() => spreadBytes(Number.NaN)).toThrow(/non-negative/);
	});

	it("verifies tiled prefill and superblock GEMM exports across plain and relaxed WASM binaries", () => {
		for (const filePath of [
			SIMD_PLAIN_PATH,
			SIMD_RELAXED_PATH,
			BLOCK_PLAIN_PATH,
			BLOCK_RELAXED_PATH,
		]) {
			expect(existsSync(filePath)).toBe(true);
		}

		const simdPlainExports = exportNames(simdPlainBytes);
		const simdRelaxedExports = exportNames(simdRelaxedBytes);
		const blockPlainExports = exportNames(blockPlainBytes);
		const blockRelaxedExports = exportNames(blockRelaxedBytes);

		for (const name of ["quantize_x", "int8_sums", "mul_mat_vec_q8", "mul_mat_vec_f32"]) {
			expect(simdPlainExports.has(name)).toBe(true);
		}
		for (const name of [
			"mul_mat_q8",
			"mul_mat_vec_q8",
			"mul_mat_t2",
			"mul_mat_b1",
			"mul_mat_t2_i16",
		]) {
			expect(simdRelaxedExports.has(name)).toBe(true);
		}
		for (const name of ["sb_tables", "sums_x", "mul_mat_vec_sb", "sb_row"]) {
			expect(blockPlainExports.has(name)).toBe(true);
		}
		for (const name of ["mul_mat_vec_sb", "mul_mat_sb", "mul_mat_sb_wide", "signed_dots"]) {
			expect(blockRelaxedExports.has(name)).toBe(true);
		}
	});

	it("matches tiled mul_mat_q8 bit-for-bit against mul_mat_vec_q8 across batch sizes 1, 16, 17, 32, 33, 64", () => {
		const memory = new WebAssembly.Memory({ initial: 16 });
		const plain = makeRunner(
			new WebAssembly.Instance(new WebAssembly.Module(simdPlainBytes), { env: { memory } }),
		);
		const relaxed = makeRunner(
			new WebAssembly.Instance(new WebAssembly.Module(simdRelaxedBytes), { env: { memory } }),
		);

		const n = 64; // 2 groups of 32
		const groupsPerRow = n / 32;
		const rows = 10; // 2 full 4-row tiles + 2-row tail
		const maxTokens = 64;

		// Deterministic memory layout (all 16-byte aligned)
		const wqPtr = 0; // rows * n = 640 bytes
		const wsPtr = 1024; // rows * groupsPerRow * 4 = 80 bytes
		const wcPtr = 2048; // rows * groupsPerRow * 4 = 80 bytes
		const xFloatPtr = 4096; // maxTokens * n * 4 = 16384 bytes
		// Per-token frame holds [xq (64 bytes), xs (8 bytes), padding -> 96 bytes]
		const frameBytes = 96;
		const xFrameBase = 24576; // maxTokens * 96 = 6144 bytes
		const xsOffsetInFrame = n; // 64
		const outStride = rows * 4; // 40 bytes per token
		const tiledOutPtr = 40960; // maxTokens * 40 = 2560 bytes
		const refOutPtr = 49152; // maxTokens * 40 = 2560 bytes

		const wqView = new Int8Array(memory.buffer, wqPtr, rows * n);
		for (let r = 0; r < rows; r += 1) {
			for (let c = 0; c < n; c += 1) {
				const raw = ((r * 37 + c * 17) % 121) - 60;
				wqView[r * n + c] = raw;
			}
		}

		const wsView = new Float32Array(memory.buffer, wsPtr, rows * groupsPerRow);
		for (let i = 0; i < wsView.length; i += 1) {
			wsView[i] = 0.01 * ((i % 7) + 1);
		}
		plain.call("int8_sums", wcPtr, wqPtr, rows * groupsPerRow);

		const xFloatView = new Float32Array(memory.buffer, xFloatPtr, maxTokens * n);
		for (let t = 0; t < maxTokens; t += 1) {
			for (let c = 0; c < n; c += 1) {
				xFloatView[t * n + c] = Math.sin((t + 1) * 0.31 + c * 0.17) * 1.75;
			}
			const xqTok = xFrameBase + t * frameBytes;
			const xsTok = xqTok + xsOffsetInFrame;
			plain.call("quantize_x", xqTok, xsTok, xFloatPtr + t * n * 4, n, 64);
		}

		for (const count of PREFILL_BATCH_SIZES) {
			new Float32Array(memory.buffer, tiledOutPtr, count * rows).fill(-999);
			new Float32Array(memory.buffer, refOutPtr, count * rows).fill(-888);

			relaxed.call(
				"mul_mat_q8",
				tiledOutPtr,
				xFrameBase,
				xFrameBase + xsOffsetInFrame,
				wqPtr,
				wsPtr,
				wcPtr,
				n,
				0,
				rows,
				count,
				outStride,
				frameBytes,
			);

			for (let t = 0; t < count; t += 1) {
				relaxed.call(
					"mul_mat_vec_q8",
					refOutPtr + t * outStride,
					xFrameBase + t * frameBytes,
					xFrameBase + t * frameBytes + xsOffsetInFrame,
					wqPtr,
					wsPtr,
					wcPtr,
					n,
					0,
					rows,
				);
			}

			const tiledOut = Array.from(new Float32Array(memory.buffer, tiledOutPtr, count * rows));
			const refOut = Array.from(new Float32Array(memory.buffer, refOutPtr, count * rows));
			expect(tiledOut).toEqual(refOut);

			// Spot-check first and last token against pure JS dequantized dot product
			for (const tok of [0, count - 1]) {
				const xqTok = new Uint8Array(memory.buffer, xFrameBase + tok * frameBytes, n);
				const xsTok = new Float32Array(
					memory.buffer,
					xFrameBase + tok * frameBytes + xsOffsetInFrame,
					groupsPerRow,
				);
				for (let r = 0; r < rows; r += 1) {
					let jsDot = 0;
					for (let g = 0; g < groupsPerRow; g += 1) {
						let groupAcc = 0;
						for (let k = 0; k < 32; k += 1) {
							const idx = g * 32 + k;
							groupAcc += (xqTok[idx] - 64) * wqView[r * n + idx];
						}
						jsDot += groupAcc * xsTok[g] * wsView[r * groupsPerRow + g];
					}
					expect(tiledOut[tok * rows + r]).toBeCloseTo(jsDot, 4);
				}
			}
		}
	});

	it("preserves row-slice boundaries (r0 = 2, r1 = 9) on non-multiple batch size 33", () => {
		const memory = new WebAssembly.Memory({ initial: 16 });
		const plain = makeRunner(
			new WebAssembly.Instance(new WebAssembly.Module(simdPlainBytes), { env: { memory } }),
		);
		const relaxed = makeRunner(
			new WebAssembly.Instance(new WebAssembly.Module(simdRelaxedBytes), { env: { memory } }),
		);

		const n = 64;
		const groupsPerRow = n / 32;
		const rows = 12;
		const count = 33;
		const r0 = 2;
		const r1 = 9;

		const wqPtr = 0;
		const wsPtr = 1024;
		const wcPtr = 2048;
		const xFloatPtr = 4096;
		const frameBytes = 96;
		const xFrameBase = 24576;
		const xsOffsetInFrame = n;
		const outStride = rows * 4;
		const tiledOutPtr = 40960;
		const refOutPtr = 49152;

		const wqView = new Int8Array(memory.buffer, wqPtr, rows * n);
		for (let i = 0; i < wqView.length; i += 1) {
			wqView[i] = ((i * 29) % 101) - 50;
		}
		const wsView = new Float32Array(memory.buffer, wsPtr, rows * groupsPerRow);
		for (let i = 0; i < wsView.length; i += 1) {
			wsView[i] = 0.02 * ((i % 5) + 1);
		}
		plain.call("int8_sums", wcPtr, wqPtr, rows * groupsPerRow);

		const xFloatView = new Float32Array(memory.buffer, xFloatPtr, count * n);
		for (let t = 0; t < count; t += 1) {
			for (let c = 0; c < n; c += 1) {
				xFloatView[t * n + c] = Math.cos((t + 2) * 0.23 - c * 0.11);
			}
			const xqTok = xFrameBase + t * frameBytes;
			plain.call("quantize_x", xqTok, xqTok + xsOffsetInFrame, xFloatPtr + t * n * 4, n, 64);
		}

		const sentinel = 42.5;
		new Float32Array(memory.buffer, tiledOutPtr, count * rows).fill(sentinel);
		new Float32Array(memory.buffer, refOutPtr, count * rows).fill(sentinel);

		relaxed.call(
			"mul_mat_q8",
			tiledOutPtr,
			xFrameBase,
			xFrameBase + xsOffsetInFrame,
			wqPtr,
			wsPtr,
			wcPtr,
			n,
			r0,
			r1,
			count,
			outStride,
			frameBytes,
		);
		for (let t = 0; t < count; t += 1) {
			relaxed.call(
				"mul_mat_vec_q8",
				refOutPtr + t * outStride,
				xFrameBase + t * frameBytes,
				xFrameBase + t * frameBytes + xsOffsetInFrame,
				wqPtr,
				wsPtr,
				wcPtr,
				n,
				r0,
				r1,
			);
		}

		const tiledOut = Array.from(new Float32Array(memory.buffer, tiledOutPtr, count * rows));
		const refOut = Array.from(new Float32Array(memory.buffer, refOutPtr, count * rows));
		expect(tiledOut).toEqual(refOut);

		// Rows outside [r0, r1) must remain untouched for every token
		for (let t = 0; t < count; t += 1) {
			for (let r = 0; r < rows; r += 1) {
				if (r < r0 || r >= r1) {
					expect(tiledOut[t * rows + r]).toBe(sentinel);
				}
			}
		}
	});
});
