// tests/unit/kernels-div-mod-audit.test.ts (T1981):
// Source and WASM bytecode audit ensuring AssemblyScript kernels avoid 64-bit integer division/modulo
// (i64.div_s, i64.div_u, i64.rem_s, i64.rem_u) and use power-of-two shifts/masks in hot loops.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const KERNELS_DIR = path.resolve(ROOT, "kernels");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const WASM_DIS = path.resolve(ROOT, "node_modules/.bin/wasm-dis");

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
  const withoutBlock = text.replace(/\/\*[\s\S]*?\*\//g, "");
  return withoutBlock
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

function disassemble(wasmFile: string): string {
  return execFileSync(WASM_DIS, [wasmFile], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
}

describe("kernels 64-bit div/mod audit (T1981)", () => {
  it("contains zero modulo (%) operators and zero direct 64-bit/usize divisions across kernels/**/*.ts", () => {
    const files = listTsFiles(KERNELS_DIR);
    expect(files.length).toBeGreaterThanOrEqual(30);

    const moduloHits: string[] = [];
    const directWideDivHits: string[] = [];

    for (const file of files) {
      const rel = path.relative(ROOT, file);
      const code = stripComments(fs.readFileSync(file, "utf8"));
      const lines = code.split("\n");
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (/%/.test(line)) {
          moduloHits.push(`${rel}:${i + 1}: ${line.trim()}`);
        }
        // Flag explicit <usize>/<u64>/<i64> casts or 64-bit literals directly divided with /
        if (/(?:<(?:usize|u64|i64)>\s*\w+\s*\/|\/\s*<(?:usize|u64|i64)>|\bi64\.(?:div|rem)_[su]\b)/.test(line)) {
          directWideDivHits.push(`${rel}:${i + 1}: ${line.trim()}`);
        }
      }
    }

    expect(moduloHits).toEqual([]);
    expect(directWideDivHits).toEqual([]);
  });

  it("uses power-of-two shift and bitmask arithmetic in hot kernel loops", () => {
    const shiftChecked = [
      "kernels/kernel/math.ts",
      "kernels/binary.ts",
      "kernels/kernel/matmul.ts",
      "kernels/relaxed/signs.ts",
    ] as const;

    for (const rel of shiftChecked) {
      const code = stripComments(fs.readFileSync(path.resolve(ROOT, rel), "utf8"));
      expect(/<<|>>|shr_u|shl/.test(code), `${rel} uses shift arithmetic`).toBe(true);
    }

    // Verify block kernels use bitmask/shift operations rather than modulo
    const blockFiles = listTsFiles(path.join(KERNELS_DIR, "blocks"));
    expect(blockFiles.length).toBeGreaterThan(0);
    const hasMaskOrShift = blockFiles.some((f) => /<<|>>|&/.test(stripComments(fs.readFileSync(f, "utf8"))));
    expect(hasMaskOrShift).toBe(true);
  });

  it("emits zero i64.div_s / i64.div_u / i64.rem_s / i64.rem_u across all prebuilt .wasm binaries", { timeout: 90_000 }, () => {
    const wasmFiles = fs
      .readdirSync(BUILT_DIR)
      .filter((name) => name.endsWith(".wasm"))
      .sort();
    expect(wasmFiles.length).toBeGreaterThanOrEqual(20);

    const i64DivRemPattern = /\bi64\.(?:div|rem)_[su]\b/g;
    const i32DivRemPattern = /\bi32\.(?:div|rem)_[su]\b/g;

    for (const name of wasmFiles) {
      const wat = disassemble(path.join(BUILT_DIR, name));
      const i64Hits = wat.match(i64DivRemPattern) ?? [];
      expect(i64Hits, `${name} must contain zero i64 div/rem instructions`).toEqual([]);

      // Block and ceiling kernels must also contain zero i32 div/rem instructions
      if (name.startsWith("blockkernel_") || name.startsWith("ceilings_")) {
        const i32Hits = wat.match(i32DivRemPattern) ?? [];
        expect(i32Hits, `${name} must contain zero i32 div/rem instructions`).toEqual([]);
      }

      // WASM64 binaries use i64.shl for power-of-two pointer scaling
      if (name.endsWith("64.wasm")) {
        expect(wat.includes("i64.shl"), `${name} uses i64.shl for power-of-two pointer scaling`).toBe(true);
      }
    }
  }, 30_000);
});
