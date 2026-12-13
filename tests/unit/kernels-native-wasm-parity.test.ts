import { existsSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const BUILT_DIR = resolve(process.cwd(), "src/runtime/built");
const SO_PATH = resolve(BUILT_DIR, "simdkernel.so");
const PLAIN_PATH = resolve(BUILT_DIR, "simdkernel_plain.wasm");

const WASM_MAGIC = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00] as const;
const MIN_KERNEL_BYTES = 15_000;
const MAX_KERNEL_BYTES = 51_000;

const REQUIRED_EXPORTS = [
	"mul_mat_vec_f32",
	"mul_mat_vec_q8",
	"quantize_x",
	"rms_norm",
	"rope",
	"flash_attn",
	"swiglu",
	"add",
	"argmax",
	"to_f16",
	"from_f16",
	"ergo_sigmoid_probs",
	"gated_residual_mix",
	"to_q8_0_kv",
	"from_q8_0_kv",
	"flash_attn_q8_0",
] as const;

interface KernelHarness {
	memory: WebAssembly.Memory;
	instance: WebAssembly.Instance;
	call: (name: string, ...args: number[]) => unknown;
}

function listWasmSectionIds(bytes: Uint8Array): number[] {
	const ids: number[] = [];
	let offset = 8;
	while (offset < bytes.length) {
		const sectionId = bytes[offset];
		offset += 1;
		let size = 0;
		let shift = 0;
		while (offset < bytes.length) {
			const byte = bytes[offset];
			offset += 1;
			size |= (byte & 0x7f) << shift;
			if ((byte & 0x80) === 0) break;
			shift += 7;
		}
		ids.push(sectionId);
		offset += size;
	}
	return ids;
}

function instantiateKernel(bytes: Uint8Array): KernelHarness {
	const memory = new WebAssembly.Memory({ initial: 4 });
	const mod = new WebAssembly.Module(bytes);
	const instance = new WebAssembly.Instance(mod, { env: { memory } });
	const call = (name: string, ...args: number[]): unknown => {
		const fn = instance.exports[name];
		if (typeof fn !== "function") {
			throw new Error(`Missing exported WASM function: ${name}`);
		}
		return Reflect.apply(fn, undefined, args);
	};
	return { memory, instance, call };
}

function writeF32(memory: WebAssembly.Memory, byteOffset: number, values: readonly number[]): void {
	const view = new Float32Array(memory.buffer, byteOffset, values.length);
	for (let i = 0; i < values.length; i += 1) {
		view[i] = values[i];
	}
}

function readF32(memory: WebAssembly.Memory, byteOffset: number, count: number): number[] {
	const view = new Float32Array(memory.buffer, byteOffset, count);
	return Array.from(view);
}

describe("simdkernel.so vs simdkernel_plain.wasm parity contract (T1985)", () => {
	const soBytes = new Uint8Array(readFileSync(SO_PATH));
	const plainBytes = new Uint8Array(readFileSync(PLAIN_PATH));
	const soModule = new WebAssembly.Module(soBytes);
	const plainModule = new WebAssembly.Module(plainBytes);

	it("both built artifacts exist, are within size budgets, and have valid WASM v1 headers", () => {
		expect(existsSync(SO_PATH)).toBe(true);
		expect(existsSync(PLAIN_PATH)).toBe(true);

		const soSize = statSync(SO_PATH).size;
		const plainSize = statSync(PLAIN_PATH).size;
		expect(soSize).toBeGreaterThan(MIN_KERNEL_BYTES);
		expect(soSize).toBeLessThanOrEqual(MAX_KERNEL_BYTES);
		expect(plainSize).toBeGreaterThan(MIN_KERNEL_BYTES);
		expect(plainSize).toBeLessThanOrEqual(MAX_KERNEL_BYTES);

		expect(Array.from(soBytes.subarray(0, 8))).toEqual([...WASM_MAGIC]);
		expect(Array.from(plainBytes.subarray(0, 8))).toEqual([...WASM_MAGIC]);
	});

	it("simdkernel.so carries a dylink.0 side-module section and no static data section", () => {
		expect(WebAssembly.Module.customSections(soModule, "dylink.0").length).toBe(1);
		expect(WebAssembly.Module.customSections(plainModule, "dylink.0").length).toBe(0);

		const soSections = listWasmSectionIds(soBytes);
		// Section ID 11 is the WASM Data section; side modules must stay relocation-free for Pyodide dlopen.
		expect(soSections).not.toContain(11);
	});

	it("imports and export surfaces match identically between simdkernel.so and simdkernel_plain.wasm", () => {
		const soImports = WebAssembly.Module.imports(soModule);
		const plainImports = WebAssembly.Module.imports(plainModule);
		expect(soImports).toEqual([{ module: "env", name: "memory", kind: "memory" }]);
		expect(plainImports).toEqual(soImports);

		const soExports = WebAssembly.Module.exports(soModule);
		const plainExports = WebAssembly.Module.exports(plainModule);
		expect(soExports).toEqual(plainExports);
		expect(soExports.length).toBeGreaterThanOrEqual(50);

		const exportNames = new Set(soExports.map((entry) => entry.name));
		for (const name of REQUIRED_EXPORTS) {
			expect(exportNames.has(name)).toBe(true);
		}
		for (const entry of soExports) {
			expect(entry.kind).toBe("function");
		}
	});

	it("produces bit-exact add and argmax parity between both modules and JS references", () => {
		const so = instantiateKernel(soBytes);
		const plain = instantiateKernel(plainBytes);

		const xVals = [-3.5, 0.25, 4.75, -1.0, 2.5, 9.125, -0.5, 6.0, 1.25, -2.25, 3.0];
		const yVals = [1.5, -0.25, 2.25, 4.0, -2.5, 0.875, 1.5, -1.0, 0.75, 2.25, -0.5];
		const n = xVals.length;
		const xPtr = 0;
		const yPtr = 64;

		for (const harness of [so, plain]) {
			writeF32(harness.memory, xPtr, xVals);
			writeF32(harness.memory, yPtr, yVals);
			harness.call("add", xPtr, yPtr, n);
		}

		const soOut = readF32(so.memory, xPtr, n);
		const plainOut = readF32(plain.memory, xPtr, n);
		const jsExpected = xVals.map((v, i) => Math.fround(v + yVals[i]));

		expect(soOut).toEqual(plainOut);
		expect(soOut).toEqual(jsExpected);

		const soArgmax = so.call("argmax", xPtr, n);
		const plainArgmax = plain.call("argmax", xPtr, n);
		expect(soArgmax).toBe(5);
		expect(plainArgmax).toBe(soArgmax);
	});

	it("produces bit-exact rms_norm, swiglu, mul_mat_vec_f32, f16, and ergo_sigmoid_probs parity", () => {
		const so = instantiateKernel(soBytes);
		const plain = instantiateKernel(plainBytes);

		// 1. rms_norm
		const rmsX = [1, -2, 3, -4, 0.5, -1.5, 2.5, -0.25, 1.25, -0.75, 2.0, -1.0, 0.25, 0.75, -0.5, 1.5];
		const rmsW = rmsX.map((_, i) => 0.5 + i * 0.05);
		const eps = 1e-5;
		for (const harness of [so, plain]) {
			writeF32(harness.memory, 0, rmsX);
			writeF32(harness.memory, 128, rmsW);
			harness.call("rms_norm", 256, 0, 128, rmsX.length, eps);
		}
		const soRms = readF32(so.memory, 256, rmsX.length);
		const plainRms = readF32(plain.memory, 256, rmsX.length);
		expect(soRms).toEqual(plainRms);

		const meanSq = rmsX.reduce((acc, v) => acc + v * v, 0) / rmsX.length;
		const invRms = 1 / Math.sqrt(meanSq + eps);
		for (let i = 0; i < rmsX.length; i += 1) {
			expect(soRms[i]).toBeCloseTo(rmsX[i] * invRms * rmsW[i], 4);
		}

		// 2. swiglu
		const h1 = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, -1.5, 1.5, 0.25, -0.25];
		const h3 = [1.0, 2.0, -1.0, 0.5, -0.5, 1.5, -2.0, 0.25, 1.25, -0.75, 2.5, -1.25];
		for (const harness of [so, plain]) {
			writeF32(harness.memory, 512, h1);
			writeF32(harness.memory, 640, h3);
			harness.call("swiglu", 768, 512, 640, h1.length);
		}
		const soSwiglu = readF32(so.memory, 768, h1.length);
		const plainSwiglu = readF32(plain.memory, 768, h1.length);
		expect(soSwiglu).toEqual(plainSwiglu);
		for (let i = 0; i < h1.length; i += 1) {
			const expected = (h1[i] / (1 + Math.exp(-h1[i]))) * h3[i];
			expect(soSwiglu[i]).toBeCloseTo(expected, 4);
		}

		// 3. mul_mat_vec_f32 (3 rows x 8 cols)
		const vecX = [1, -1, 2, -2, 0.5, -0.5, 1.5, -1.5];
		const matW = [
			1, 2, 3, 4, 5, 6, 7, 8, -1, 0.5, -0.5, 1, 2, -2, 0.25, -0.25, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1,
		];
		for (const harness of [so, plain]) {
			writeF32(harness.memory, 1024, vecX);
			writeF32(harness.memory, 1152, matW);
			harness.call("mul_mat_vec_f32", 1408, 1024, 1152, 8, 0, 3);
		}
		const soMatvec = readF32(so.memory, 1408, 3);
		const plainMatvec = readF32(plain.memory, 1408, 3);
		expect(soMatvec).toEqual(plainMatvec);
		for (let r = 0; r < 3; r += 1) {
			let sum = 0;
			for (let c = 0; c < 8; c += 1) {
				sum += matW[r * 8 + c] * vecX[c];
			}
			expect(soMatvec[r]).toBeCloseTo(sum, 4);
		}

		// 4. to_f16 -> from_f16 round-trip
		const f16Src = [0, 1, -1, 0.5, -0.25, 3.5, -7.25, 16.0, 0.125, -64.0];
		writeF32(so.memory, 1792, f16Src);
		writeF32(plain.memory, 1792, f16Src);
		const soRet = so.call("to_f16", 2048, 1792, f16Src.length);
		const plainRet = plain.call("to_f16", 2048, 1792, f16Src.length);
		expect(soRet).toBe(plainRet);
		expect(typeof soRet).toBe("number");
		so.call("from_f16", 2176, 2048, f16Src.length);
		plain.call("from_f16", 2176, 2048, f16Src.length);
		const soRoundTrip = readF32(so.memory, 2176, f16Src.length);
		const plainRoundTrip = readF32(plain.memory, 2176, f16Src.length);
		expect(soRoundTrip).toEqual(plainRoundTrip);
		expect(soRoundTrip).toEqual(f16Src);

		// 5. ergo_sigmoid_probs
		const logits = [-4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 5.0];
		for (const harness of [so, plain]) {
			writeF32(harness.memory, 2560, logits);
			harness.call("ergo_sigmoid_probs", 2688, 2560, logits.length);
		}
		const soProbs = readF32(so.memory, 2688, logits.length);
		const plainProbs = readF32(plain.memory, 2688, logits.length);
		expect(soProbs).toEqual(plainProbs);
		for (let i = 0; i < logits.length; i += 1) {
			expect(soProbs[i]).toBeCloseTo(1 / (1 + Math.exp(-logits[i])), 4);
		}
	});
});
