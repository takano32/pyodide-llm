// tests/unit/wasm-instantiate-fallback.test.ts (T1991):
// Audits src/runtime/ WebAssembly loaders for MIME-type-safe ArrayBuffer compilation/instantiation
// and verifies streaming-rejection fallback using real src/runtime/built/ceilings_plain.wasm.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { compileBlocks, compileKernels } from "../../src/runtime/forward.ts";

const ROOT = process.cwd();
const RUNTIME_DIR = path.resolve(ROOT, "src/runtime");
const CEILINGS_WASM_PATH = path.resolve(ROOT, "src/runtime/built/ceilings_plain.wasm");
const ceilingsBytes = fs.readFileSync(CEILINGS_WASM_PATH);

function listTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...listTsFiles(full));
    else if (entry.isFile() && entry.name.endsWith(".ts")) out.push(full);
  }
  return out.sort();
}

function stripComments(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

async function instantiateWithStreamingFallback(
  fetchResponse: () => Promise<Response>,
  imports: WebAssembly.Imports,
): Promise<{ instance: WebAssembly.Instance; usedFallback: boolean }> {
  const res = await fetchResponse();
  if (typeof WebAssembly.instantiateStreaming === "function") {
    try {
      const streamed = await WebAssembly.instantiateStreaming(res.clone(), imports);
      return { instance: streamed.instance, usedFallback: false };
    } catch (err: unknown) {
      // Fall back to ArrayBuffer when streaming fails (e.g. non-application/wasm MIME type)
      if (!(err instanceof Error)) throw new Error(`Unexpected streaming error: ${String(err)}`);
    }
  }
  const buf = await res.arrayBuffer();
  const mod = await WebAssembly.compile(buf);
  const instance = await WebAssembly.instantiate(mod, imports);
  return { instance, usedFallback: true };
}

describe("WebAssembly MIME-type & ArrayBuffer fallback audit (T1991)", () => {
  it("src/runtime/ never calls instantiateStreaming/compileStreaming directly and uses arrayBuffer() loaders", () => {
    const files = listTsFiles(RUNTIME_DIR);
    expect(files.length).toBeGreaterThan(20);

    const streamingCallHits: string[] = [];
    for (const file of files) {
      const rel = path.relative(ROOT, file);
      const code = stripComments(fs.readFileSync(file, "utf8"));
      if (/\b(?:instantiateStreaming|compileStreaming)\s*\(/.test(code)) {
        streamingCallHits.push(rel);
      }
    }
    expect(streamingCallHits).toEqual([]);

    // Confirm all runtime .wasm loaders read via Response.arrayBuffer()
    for (const rel of [
      "src/runtime/worker/runtime.ts",
      "src/runtime/benchmark/gpu/matvec.ts",
      "src/runtime/benchmark/sections.ts",
      "src/runtime/benchmark/sections-ceilings.ts",
    ] as const) {
      const code = stripComments(fs.readFileSync(path.resolve(ROOT, rel), "utf8"));
      expect(code, rel).toContain(".arrayBuffer()");
    }
  });

  it("compiles and instantiates ceilings_plain.wasm via ArrayBuffer fallback when MIME type is wrong", async () => {
    const memory = new WebAssembly.Memory({ initial: 1 });
    const imports: WebAssembly.Imports = { env: { memory } };

    for (const mime of ["text/plain", "application/octet-stream", ""] as const) {
      const headers = mime ? { "Content-Type": mime } : undefined;
      const { instance, usedFallback } = await instantiateWithStreamingFallback(
        async () => new Response(ceilingsBytes, { status: 200, headers }),
        imports,
      );
      expect(usedFallback, `mime=${mime || "(missing)"}`).toBe(true);
      expect(typeof instance.exports.read).toBe("function");
      expect(typeof instance.exports.fma).toBe("function");
    }

    // Direct ArrayBuffer path via WebAssembly.compile + WebAssembly.instantiate also works cleanly
    const ab = ceilingsBytes.buffer.slice(ceilingsBytes.byteOffset, ceilingsBytes.byteOffset + ceilingsBytes.byteLength);
    const mod = await WebAssembly.compile(ab);
    const inst = await WebAssembly.instantiate(mod, imports);
    expect(typeof inst.exports.read).toBe("function");
    expect(typeof inst.exports.fma).toBe("function");
  });

  it("forward.ts compileKernels and compileBlocks compile ArrayBuffer modules and degrade cleanly on invalid relaxed bytes", () => {
    const validBuf = new Uint8Array(ceilingsBytes);
    const invalidRelaxed = new Uint8Array([0x00, 0x01, 0x02, 0x03]);

    const compiled = compileKernels(validBuf, invalidRelaxed, false);
    expect(compiled.plain).toBeInstanceOf(WebAssembly.Module);
    expect(compiled.relaxed).toBeNull();
    expect(compiled.wide).toBe(false);

    const blocks = compileBlocks(validBuf, invalidRelaxed);
    expect(blocks.plain).toBeInstanceOf(WebAssembly.Module);
    expect(blocks.relaxed).toBeNull();
  });
});
