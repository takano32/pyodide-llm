// tests/checks/wasm64-pointer-lint-check.ts (T1958):
// Static lint & binary contract check preventing u32/i32 implicit pointer truncation
// (>> 0, >>> 0, | 0, & 0xffffffff, <i32>ptr, <u32>ptr) in WASM64 i64 pointer arithmetic:
// 1) Synthetic positive/negative self-test of the static lint rules
// 2) AssemblyScript kernels/**/*.ts usize pointer narrowing & address-expression scan
// 3) TypeScript runtime WASM64 bridge BigInt(...) pointer truncation scan
// 4) Compiled *64.wasm binary inspection: Memory64 import flag + exact i64 param index match
//    against src/runtime/jobs.ts ADDRESSES / RELAXED_ADDRESSES across all 8 WASM64 binaries.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { assertBuiltFileExists } from "../lib/built-guard.ts";
import { ADDRESSES, RELAXED_ADDRESSES } from "../../src/runtime/jobs.ts";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const kernelsDir = resolve(root, "kernels");
const runtimeDir = resolve(root, "src/runtime");
const builtDir = resolve(root, "src/runtime/built");

interface LintViolation {
  file: string;
  line: number;
  rule: string;
  snippet: string;
}

function walkTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkTsFiles(full));
    } else if (entry.isFile() && entry.name.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

function stripLineComment(line: string): string {
  const idx = line.indexOf("//");
  return idx === -1 ? line : line.slice(0, idx);
}

/**
 * Scan an AssemblyScript kernel source for u32/i32 truncations of usize pointers.
 * Tracks all identifiers declared with type `usize` in the file and flags:
 *  - `<i32>ptr` / `<u32>ptr` (narrowing cast of a usize identifier)
 *  - `ptr >> 0` / `ptr >>> 0` / `ptr | 0` / `ptr & 0xffffffff`
 *  - `load<...>(...)`, `store<...>(...)`, `v128.load(...)`, `v128.store(...)` whose address
 *    argument contains `>> 0`, `>>> 0`, `| 0`, `& 0xffffffff`, or `<i32>`/`<u32>` cast.
 */
function lintAssemblyScriptPointers(fileLabel: string, source: string): LintViolation[] {
  const violations: LintViolation[] = [];
  const lines = source.split("\n");
  const usizeVars = new Set<string>();

  // Pass 1: collect usize pointer parameters and locals (excluding small for-loop indices `for (let i: usize = 0; ...)`)
  const usizeDeclRe = /\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*usize\b/g;
  const forLoopIdxRe = /\bfor\s*\(\s*let\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*usize\s*=\s*0\b/g;
  const loopIndices = new Set<string>();
  for (const raw of lines) {
    const code = stripLineComment(raw);
    for (const m of code.matchAll(forLoopIdxRe)) loopIndices.add(m[1]);
  }
  for (const raw of lines) {
    const code = stripLineComment(raw);
    for (const m of code.matchAll(usizeDeclRe)) {
      if (!loopIndices.has(m[1])) usizeVars.add(m[1]);
    }
  }

  // Pass 2: check each line for truncations of usize variables or load/store address expressions
  for (let i = 0; i < lines.length; i++) {
    const code = stripLineComment(lines[i]);
    if (!code.trim()) continue;

    // Rule A: narrowing cast `<i32>var` or `<u32>var` where var is a usize pointer
    const narrowCastRe = /(?<![A-Za-z0-9_])<(i32|u32)>\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\b/g;
    for (const m of code.matchAll(narrowCastRe)) {
      const target = m[2];
      if (usizeVars.has(target)) {
        violations.push({
          file: fileLabel,
          line: i + 1,
          rule: `as-usize-narrow-cast(<${m[1]}>${target})`,
          snippet: code.trim(),
        });
      }
    }

    // Rule B: 32-bit bitwise truncation on a usize pointer variable
    const bitTruncRe = /\b([A-Za-z_][A-Za-z0-9_]*)\s*(>>>?\s*0\b|\|\s*0\b|&\s*0x[fF]{8}\b)/g;
    for (const m of code.matchAll(bitTruncRe)) {
      if (usizeVars.has(m[1])) {
        violations.push({
          file: fileLabel,
          line: i + 1,
          rule: `as-usize-bit-trunc(${m[1]} ${m[2].trim()})`,
          snippet: code.trim(),
        });
      }
    }

    // Rule C: load/store address expression containing >> 0, >>> 0, | 0, or & 0xffffffff
    const memOpRe = /\b(?:v128\.load(?:32_zero|64_zero|8_splat|16_splat|32_splat|64_splat)?|v128\.store(?:32_lane|64_lane)?|load<[^>]+>|store<[^>]+>)\s*\(([^,)]+)/g;
    for (const m of code.matchAll(memOpRe)) {
      const addrExpr = m[1];
      if (/(>>>?\s*0\b|\|\s*0\b|&\s*0x[fF]{8}\b|<(?:i32|u32)>)/.test(addrExpr)) {
        violations.push({
          file: fileLabel,
          line: i + 1,
          rule: "as-mem-addr-32bit-trunc",
          snippet: addrExpr.trim(),
        });
      }
    }
  }
  return violations;
}

/**
 * Scan TypeScript runtime WASM64 bridge sources for 32-bit truncation inside BigInt(...)
 * pointer conversions (e.g., `BigInt(offset >>> 0)`, `BigInt(ptr | 0)`, `BigInt(addr >> 0)`).
 * Explicit token-ID unsigned coercions (`tokens[i] >>> 0`) are excluded.
 */
function lintRuntimeBigIntPointers(fileLabel: string, source: string): LintViolation[] {
  const violations: LintViolation[] = [];
  const lines = source.split("\n");
  const bigIntTruncRe = /\bBigInt\s*\(([^)]*(?:>>>?\s*0\b|\|\s*0\b|&\s*0x[fF]{8}\b)[^)]*)\)/g;
  for (let i = 0; i < lines.length; i++) {
    const code = stripLineComment(lines[i]);
    for (const m of code.matchAll(bigIntTruncRe)) {
      const inner = m[1].trim();
      // Allow explicit 32-bit vocabulary token ID coercion (not a memory pointer)
      if (/^tokens\[[^\]]+\]\s*>>>\s*0$/.test(inner)) continue;
      violations.push({
        file: fileLabel,
        line: i + 1,
        rule: "ts-bigint-pointer-32bit-trunc",
        snippet: m[0],
      });
    }
  }
  return violations;
}

// 1) Self-test the static lint rules on synthetic positive & negative samples
{
  const badAs = [
    "export function bad(out: usize, ptr: usize, n: i32): void {",
    "  const a = <i32>ptr;",
    "  const b = <u32>out;",
    "  const c = ptr >>> 0;",
    "  const d = out >> 0;",
    "  const e = ptr | 0;",
    "  const f = ptr & 0xffffffff;",
    "  store<f32>(out + (<i32>n), load<f32>(ptr >>> 0));",
    "}",
  ].join("\n");
  const badAsHits = lintAssemblyScriptPointers("<synthetic-bad-as>", badAs);
  assert.equal(badAsHits.length, 9, `expected 9 synthetic AS violations, got ${badAsHits.length}`);

  const goodAs = [
    "export function good(out: usize, ptr: usize, n: i32): void {",
    "  const v = <i32>load<u8>(ptr + <usize>n);",
    "  const u = <u32>load<u16>(ptr, 2);",
    "  store<i32>(out + (<usize>n << 2), v + <i32>u);",
    "}",
  ].join("\n");
  assert.deepEqual(lintAssemblyScriptPointers("<synthetic-good-as>", goodAs), []);

  const badTs = [
    "const a = BigInt(offset >>> 0);",
    "const b = BigInt(ptr | 0);",
    "const c = BigInt(addr >> 0);",
    "const d = BigInt(base & 0xffffffff);",
  ].join("\n");
  const badTsHits = lintRuntimeBigIntPointers("<synthetic-bad-ts>", badTs);
  assert.equal(badTsHits.length, 4, `expected 4 synthetic TS violations, got ${badTsHits.length}`);

  const goodTs = [
    "const a = BigInt(args[i]);",
    "const tok = BigInt(tokens[i] >>> 0);",
  ].join("\n");
  assert.deepEqual(lintRuntimeBigIntPointers("<synthetic-good-ts>", goodTs), []);
}

// 2) Lint all AssemblyScript kernel sources
const kernelFiles = walkTsFiles(kernelsDir).filter((f) => !f.endsWith("wasm64.ts"));
const asViolations: LintViolation[] = [];
for (const file of kernelFiles) {
  const rel = relative(root, file);
  asViolations.push(...lintAssemblyScriptPointers(rel, readFileSync(file, "utf8")));
}
assert.equal(
  asViolations.length,
  0,
  `WASM64 AssemblyScript pointer truncation violations:\n${asViolations.map((v) => `  ${v.file}:${v.line} [${v.rule}] ${v.snippet}`).join("\n")}`,
);

// 3) Lint TypeScript runtime WASM64 bridge files
const runtimeFiles = [
  resolve(runtimeDir, "jobs.ts"),
  ...walkTsFiles(resolve(runtimeDir, "forward")),
];
const tsViolations: LintViolation[] = [];
for (const file of runtimeFiles) {
  const rel = relative(root, file);
  tsViolations.push(...lintRuntimeBigIntPointers(rel, readFileSync(file, "utf8")));
}
assert.equal(
  tsViolations.length,
  0,
  `WASM64 runtime BigInt pointer truncation violations:\n${tsViolations.map((v) => `  ${v.file}:${v.line} [${v.rule}] ${v.snippet}`).join("\n")}`,
);

// 4) Inspect all 8 compiled *64.wasm binaries: verify Memory64 flag + exact i64 param indices
function readU32Leb(buf: Uint8Array, pos: number): [number, number] {
  let val = 0;
  let shift = 0;
  let p = pos;
  while (true) {
    const b = buf[p++];
    val |= (b & 0x7f) << shift;
    shift += 7;
    if ((b & 0x80) === 0) return [val, p];
  }
}

function readU64Leb(buf: Uint8Array, pos: number): [bigint, number] {
  let val = 0n;
  let shift = 0n;
  let p = pos;
  while (true) {
    const b = buf[p++];
    val |= BigInt(b & 0x7f) << shift;
    shift += 7n;
    if ((b & 0x80) === 0) return [val, p];
  }
}

interface BinarySummary {
  memoryFlags: number;
  exportsI64Params: Map<string, number[]>;
}

function inspectWasm64Exports(buf: Uint8Array): BinarySummary {
  let pos = 8;
  let memoryFlags = -1;
  const typeParams: number[][] = [];
  const funcTypes: number[] = [];
  const exportsI64Params = new Map<string, number[]>();

  while (pos < buf.length) {
    const secId = buf[pos++];
    const [secSize, secStart] = readU32Leb(buf, pos);
    const secEnd = secStart + secSize;
    let p = secStart;
    if (secId === 1) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        assert.equal(buf[p++], 0x60);
        const [nParams, p2] = readU32Leb(buf, p);
        p = p2;
        const params: number[] = [];
        for (let j = 0; j < nParams; j++) params.push(buf[p++]);
        const [nRes, p3] = readU32Leb(buf, p);
        p = p3 + nRes;
        typeParams.push(params);
      }
    } else if (secId === 2) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [modLen, p2] = readU32Leb(buf, p);
        p = p2 + modLen;
        const [nameLen, p3] = readU32Leb(buf, p);
        p = p3 + nameLen;
        const kind = buf[p++];
        if (kind === 0x02) {
          memoryFlags = buf[p++];
          const is64 = (memoryFlags & 0x04) !== 0;
          if (is64) {
            [, p] = readU64Leb(buf, p);
            if ((memoryFlags & 0x01) !== 0) [, p] = readU64Leb(buf, p);
          } else {
            [, p] = readU32Leb(buf, p);
            if ((memoryFlags & 0x01) !== 0) [, p] = readU32Leb(buf, p);
          }
        } else {
          break;
        }
      }
    } else if (secId === 3) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [tIdx, p2] = readU32Leb(buf, p);
        p = p2;
        funcTypes.push(tIdx);
      }
    } else if (secId === 7) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [nameLen, p2] = readU32Leb(buf, p);
        const name = Buffer.from(buf.subarray(p2, p2 + nameLen)).toString("utf8");
        p = p2 + nameLen;
        const kind = buf[p++];
        const [idx, p3] = readU32Leb(buf, p);
        p = p3;
        if (kind === 0x00) {
          const params = typeParams[funcTypes[idx]] ?? [];
          const i64Indices: number[] = [];
          for (let k = 0; k < params.length; k++) {
            if (params[k] === 0x7e) i64Indices.push(k);
          }
          exportsI64Params.set(name, i64Indices);
        }
      }
    }
    pos = secEnd;
  }
  return { memoryFlags, exportsI64Params };
}

const WASM64_BINARIES = [
  { name: "simdkernel_plain64.wasm", relaxed: false },
  { name: "simdkernel_shared64.wasm", relaxed: false },
  { name: "simdkernel_relaxed_plain64.wasm", relaxed: true },
  { name: "simdkernel_relaxed_shared64.wasm", relaxed: true },
  { name: "blockkernel_plain64.wasm", relaxed: false },
  { name: "blockkernel_shared64.wasm", relaxed: false },
  { name: "blockkernel_relaxed_plain64.wasm", relaxed: true },
  { name: "blockkernel_relaxed_shared64.wasm", relaxed: true },
];

let totalExportsVerified = 0;
for (const bin of WASM64_BINARIES) {
  const wasmPath = resolve(builtDir, bin.name);
  assertBuiltFileExists(wasmPath);
  const bytes = new Uint8Array(readFileSync(wasmPath));
  const info = inspectWasm64Exports(bytes);
  assert.ok((info.memoryFlags & 0x04) !== 0, `${bin.name} missing Memory64 flag (0x04)`);
  for (const [expName, gotI64] of info.exportsI64Params.entries()) {
    const relaxedExpected = bin.relaxed ? Reflect.get(RELAXED_ADDRESSES, expName) : undefined;
    const baseExpected = Reflect.get(ADDRESSES, expName);
    const expected = relaxedExpected ?? baseExpected;
    assert.ok(
      Array.isArray(expected),
      `${bin.name} exports '${expName}' with i64 params [${gotI64.join(",")}] but it is missing from src/runtime/jobs.ts ADDRESSES`,
    );
    assert.deepEqual(
      gotI64,
      expected,
      `${bin.name} export '${expName}' i64 param indices [${gotI64.join(",")}] != jobs.ts ADDRESSES [${expected.join(",")}]`,
    );
    totalExportsVerified++;
  }
}

console.log(
  `wasm64-pointer-lint-check: ok (${kernelFiles.length} AS kernel sources, ${runtimeFiles.length} runtime TS sources, ${WASM64_BINARIES.length} WASM64 binaries, ${totalExportsVerified} i64 export signatures verified, 0 truncations)`,
);
