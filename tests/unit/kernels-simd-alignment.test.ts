import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const KERNELS_DIR = join(ROOT, "kernels");
const BUILT_DIR = join(ROOT, "src/runtime/built");

const VALID_V128_MEM_OPS = new Set([
  "load",
  "store",
  "load8x8_s",
  "load8x8_u",
  "load16x4_s",
  "load16x4_u",
  "load32x2_s",
  "load32x2_u",
  "load8_splat",
  "load16_splat",
  "load32_splat",
  "load64_splat",
  "load32_zero",
  "load64_zero",
  "load8_lane",
  "load16_lane",
  "load32_lane",
  "load64_lane",
  "store8_lane",
  "store16_lane",
  "store32_lane",
  "store64_lane",
]);

interface V128MemCall {
  file: string;
  line: number;
  op: string;
  args: string[];
}

function listTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listTsFiles(full));
    } else if (entry.isFile() && entry.name.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

function splitTopLevelArgs(argStr: string): string[] {
  const args: string[] = [];
  let current = "";
  let parenDepth = 0;
  let angleDepth = 0;
  for (let i = 0; i < argStr.length; i++) {
    const ch = argStr[i];
    if (ch === "(") parenDepth++;
    else if (ch === ")") parenDepth--;
    else if (ch === "<") angleDepth++;
    else if (ch === ">" && angleDepth > 0) angleDepth--;

    if (ch === "," && parenDepth === 0 && angleDepth === 0) {
      args.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  const tail = current.trim();
  if (tail.length > 0) args.push(tail);
  return args;
}

function collectV128MemCalls(files: string[]): V128MemCall[] {
  const calls: V128MemCall[] = [];
  const pattern = /v128\.(load\w*|store\w*)\s*\(/g;

  for (const absPath of files) {
    const relPath = relative(ROOT, absPath);
    const lines = readFileSync(absPath, "utf8").split("\n");

    for (let idx = 0; idx < lines.length; idx++) {
      const code = lines[idx].split("//")[0];
      pattern.lastIndex = 0;
      let match = pattern.exec(code);
      while (match !== null) {
        const op = match[1];
        const start = match.index + match[0].length;
        let depth = 1;
        let cursor = start;
        while (cursor < code.length && depth > 0) {
          if (code[cursor] === "(") depth++;
          else if (code[cursor] === ")") depth--;
          cursor++;
        }
        const argStr = code.slice(start, cursor - 1);
        calls.push({
          file: relPath,
          line: idx + 1,
          op,
          args: splitTopLevelArgs(argStr),
        });
        match = pattern.exec(code);
      }
    }
  }

  return calls;
}

describe("T1983: WASM SIMD v128.load / v128.store alignment audit", () => {
  const kernelFiles = listTsFiles(KERNELS_DIR);
  const memCalls = collectV128MemCalls(kernelFiles);

  it("audits all kernels/**/*.ts files and verifies valid v128 memory intrinsics", () => {
    expect(kernelFiles.length).toBeGreaterThanOrEqual(30);
    expect(memCalls.length).toBeGreaterThan(300);

    const loads = memCalls.filter((c) => c.op === "load");
    const stores = memCalls.filter((c) => c.op === "store");
    expect(loads.length).toBeGreaterThan(200);
    expect(stores.length).toBeGreaterThan(50);

    for (const call of memCalls) {
      expect(VALID_V128_MEM_OPS.has(call.op), `${call.file}:${call.line} unknown v128.${call.op}`).toBe(true);
    }
  });

  it("uses natural AssemblyScript alignment defaults and 16B-multiple immediate offsets (except Q8_0 +2/+18)", () => {
    const explicitAlignCalls: V128MemCall[] = [];
    const non16BImmediateOffsets: Array<{ file: string; line: number; op: string; offset: number }> = [];

    for (const call of memCalls) {
      if (call.op === "load") {
        // v128.load(ptr, immOffset?, immAlign?)
        if (call.args.length >= 3) {
          explicitAlignCalls.push(call);
        }
        if (call.args.length >= 2) {
          const parsed = Number(call.args[1]);
          expect(Number.isInteger(parsed) && parsed >= 0, `${call.file}:${call.line} non-integer load offset`).toBe(
            true,
          );
          if (parsed % 16 !== 0) {
            non16BImmediateOffsets.push({ file: call.file, line: call.line, op: call.op, offset: parsed });
          }
        }
      } else if (call.op === "store") {
        // v128.store(ptr, value, immOffset?, immAlign?)
        if (call.args.length >= 4) {
          explicitAlignCalls.push(call);
        }
        if (call.args.length >= 3) {
          const parsed = Number(call.args[2]);
          expect(Number.isInteger(parsed) && parsed >= 0, `${call.file}:${call.line} non-integer store offset`).toBe(
            true,
          );
          if (parsed % 16 !== 0) {
            non16BImmediateOffsets.push({ file: call.file, line: call.line, op: call.op, offset: parsed });
          }
        }
      }
    }

    // AssemblyScript emits natural 16B alignment hints for v128.load/v128.store when immAlign is omitted
    expect(explicitAlignCalls).toEqual([]);

    // The only intentional non-16B immediate offsets are Q8_0's 2-byte f16 scale header (+2, +18) in quantize.ts
    expect(non16BImmediateOffsets).toHaveLength(2);
    for (const item of non16BImmediateOffsets) {
      expect(item.file).toBe("kernels/kernel/quantize.ts");
      expect(item.op).toBe("load");
      expect([2, 18]).toContain(item.offset);
    }
  });

  it("preserves 16B/4B/2B stride-multiple access patterns in hot unrolled kernels", () => {
    const rowSrc = readFileSync(join(KERNELS_DIR, "blocks/row.ts"), "utf8");
    expect(rowSrc).toContain("v128.store(to, v0)");
    expect(rowSrc).toContain("v128.store(to, v1, 16)");
    expect(rowSrc).toContain("v128.store(to, v2, 32)");
    expect(rowSrc).toContain("v128.store(to, v3, 48)");

    const mathSrc = readFileSync(join(KERNELS_DIR, "kernel/math.ts"), "utf8");
    for (const offset of [16, 32, 48, 64, 80, 96, 112]) {
      expect(mathSrc).toContain(`v128.load(a, ${offset})`);
    }

    const halvesSrc = readFileSync(join(KERNELS_DIR, "kernel/halves.ts"), "utf8");
    expect(halvesSrc).toContain("v128.load16x4_s(p)");
    expect(halvesSrc).toContain("v128.store(out + (<usize>i << 2), halves4(x + (<usize>i << 1)))");
  });

  it("validates built simdkernel_plain.wasm and blockkernel_plain.wasm cleanly with WebAssembly.validate", async () => {
    for (const filename of ["simdkernel_plain.wasm", "blockkernel_plain.wasm"]) {
      const bytes = readFileSync(join(BUILT_DIR, filename));
      expect(bytes.byteLength).toBeGreaterThan(20_000);
      // Standard WASM v1 magic + version header: \0asm\x01\0\0\0
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
      expect(WebAssembly.validate(bytes)).toBe(true);

      const compiled = await WebAssembly.compile(bytes);
      expect(compiled).toBeInstanceOf(WebAssembly.Module);
    }
  });

  it("executes unaligned Q8_0 v128.load (+2/+18) and 16B-aligned v128.store in simdkernel_plain.wasm without trapping", async () => {
    const bytes = readFileSync(join(BUILT_DIR, "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });

    const widenQ80 = instance.exports.widen_q8_0;
    expect(typeof widenQ80).toBe("function");
    if (typeof widenQ80 !== "function") return;

    const view = new DataView(memory.buffer);
    const u8 = new Uint8Array(memory.buffer);
    const f32 = new Float32Array(memory.buffer);

    // Place 2 packed 34-byte Q8_0 blocks at offset 64 (block 0 quants at 66..97, block 1 quants at 100..131)
    const rawOffset = 64;
    const outOffset = 256; // 16-byte aligned output for 64 f32 values
    const f16Half = 0x3800; // 0.5 in IEEE-754 float16
    const f16Two = 0x4000; // 2.0 in IEEE-754 float16

    view.setUint16(rawOffset, f16Half, true);
    for (let i = 0; i < 32; i++) {
      u8[rawOffset + 2 + i] = (i - 16) & 0xff;
    }

    view.setUint16(rawOffset + 34, f16Two, true);
    for (let i = 0; i < 32; i++) {
      u8[rawOffset + 34 + 2 + i] = (15 - i) & 0xff;
    }

    widenQ80(outOffset, rawOffset, 2);

    const outBase = outOffset >> 2;
    for (let i = 0; i < 32; i++) {
      expect(f32[outBase + i]).toBe((i - 16) * 0.5);
      expect(f32[outBase + 32 + i]).toBe((15 - i) * 2.0);
    }
  });
});
