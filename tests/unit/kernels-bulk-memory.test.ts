// tests/unit/kernels-bulk-memory.test.ts (T1982):
// Verifies WASM bulk-memory enablement in kernels/build.py, prebuilt .wasm validity/instantiation,
// and runtime WebAssembly bulk-memory (memory.fill / memory.copy) support.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const BUILD_PY = fs.readFileSync(path.join(ROOT, "kernels/build.py"), "utf8");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function parseSectionIds(wasm: Uint8Array): number[] {
  const ids: number[] = [];
  let pos = 8; // skip \0asm + version
  while (pos < wasm.byteLength) {
    const id = wasm[pos++];
    if (id === undefined) break;
    let size = 0;
    let shift = 0;
    while (pos < wasm.byteLength) {
      const byte = wasm[pos++] ?? 0;
      size |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) break;
      shift += 7;
    }
    ids.push(id);
    pos += size;
  }
  return ids;
}

describe("WASM bulk-memory configuration and prebuilt artifacts (T1982)", () => {
  it("enables --enable-bulk-memory in kernels/build.py wasm-opt pipeline without disabling it in asc", () => {
    expect(BUILD_PY).toContain('"--enable-bulk-memory"');
    expect(BUILD_PY).toContain('"--enable-simd"');
    expect(BUILD_PY).not.toContain("--disable-bulk-memory");
    expect(BUILD_PY).not.toContain("--disable bulk-memory");
  });

  it("validates and compiles all prebuilt .wasm modules under Node WebAssembly.Module with zero data sections", () => {
    const wasmFiles = fs
      .readdirSync(BUILT_DIR)
      .filter((name) => name.endsWith(".wasm"))
      .sort();

    expect(wasmFiles.length).toBeGreaterThanOrEqual(20);
    expect(wasmFiles).toContain("simdkernel_plain.wasm");
    expect(wasmFiles).toContain("blockkernel_plain.wasm");

    for (const file of wasmFiles) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
      expect(WebAssembly.validate(bytes)).toBe(true);
      const mod = new WebAssembly.Module(bytes);
      expect(WebAssembly.Module.exports(mod).length).toBeGreaterThan(0);

      // Section 11 (data) must be absent across all kernel artifacts (safe for shared/Pyodide memory)
      const sections = parseSectionIds(bytes);
      expect(sections).not.toContain(11);
    }
  });

  it("instantiates simdkernel_plain.wasm and blockkernel_plain.wasm with imported WebAssembly.Memory", async () => {
    const simdBytes = fs.readFileSync(path.join(BUILT_DIR, "simdkernel_plain.wasm"));
    const blockBytes = fs.readFileSync(path.join(BUILT_DIR, "blockkernel_plain.wasm"));

    const simdMem = new WebAssembly.Memory({ initial: 1 });
    const blockMem = new WebAssembly.Memory({ initial: 1 });

    const simdInst = await WebAssembly.instantiate(simdBytes, { env: { memory: simdMem } });
    const blockInst = await WebAssembly.instantiate(blockBytes, { env: { memory: blockMem } });

    expect(Object.keys(simdInst.instance.exports).length).toBeGreaterThanOrEqual(50);
    expect(Object.keys(blockInst.instance.exports).length).toBeGreaterThanOrEqual(5);
    expect(typeof simdInst.instance.exports.ergo_sigmoid_probs).toBe("function");
    expect(typeof blockInst.instance.exports.mul_mat_vec_mxfp4).toBe("function");
  });

  it("executes a minimal WASM bulk-memory module (memory.fill + memory.copy) in the Node runtime", async () => {
    // Minimal valid WASM module importing env.memory and exporting run():
    //   memory.fill(0, 0x2a, 4)   -> 41 00 41 2a 41 04 fc 0b 00
    //   memory.copy(8, 0, 4)      -> 41 08 41 00 41 04 fc 0a 00 00
    const bulkWasm = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      // Type section: () -> ()
      0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
      // Import section: env.memory (min 1 page)
      0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00, 0x01,
      // Function section: 1 func of type 0
      0x03, 0x02, 0x01, 0x00,
      // Export section: "run" -> func 0
      0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x00,
      // Code section: memory.fill(0, 0x2a, 4); memory.copy(8, 0, 4); end
      0x0a, 0x17, 0x01, 0x15, 0x00,
      0x41, 0x00, 0x41, 0x2a, 0x41, 0x04, 0xfc, 0x0b, 0x00,
      0x41, 0x08, 0x41, 0x00, 0x41, 0x04, 0xfc, 0x0a, 0x00, 0x00,
      0x0b,
    ]);

    expect(WebAssembly.validate(bulkWasm)).toBe(true);
    const memory = new WebAssembly.Memory({ initial: 1 });
    const { instance } = await WebAssembly.instantiate(bulkWasm, { env: { memory } });
    const run = instance.exports.run;
    expect(typeof run).toBe("function");
    if (typeof run === "function") {
      Reflect.apply(run, undefined, []);
    }
    const view = new Uint8Array(memory.buffer, 0, 12);
    expect([...view]).toEqual([0x2a, 0x2a, 0x2a, 0x2a, 0, 0, 0, 0, 0x2a, 0x2a, 0x2a, 0x2a]);
  });
});
