// tests/contracts/kernel-exports-parity-check.ts (T1090):
// Build-time gate verifying 1-to-1 parity between:
//   (1) Public exports & parameter signatures of kernels/kernel.ts, kernel_relaxed.ts, blocks.ts, blocks_relaxed.ts
//   (2) Compiled WASM module export tables (32-bit & 64-bit) in src/runtime/built/
//   (3) src/runtime/jobs.ts ADDRESSES / RELAXED_ADDRESSES (usize pointer indices) & Arguments required/total arity
//   (4) src/runtime/forward/**/*.ts direct kernel invocations
//
//   node tests/contracts/kernel-exports-parity-check.ts

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { assertBuiltFileExists } from "../lib/built-guard.ts";
import { ADDRESSES, RELAXED_ADDRESSES, KERNEL_REGISTRY_EXHAUSTIVE, JOB_REGISTRY, validateJobRegistry, KIND, WORK, assertValidKind, runner, spreadBytes, weightBytes, PACKED, packingOf } from "../../src/runtime/jobs.ts";

type ParamSpec = { name: string; type: string; isPtr: boolean };
type KernelSig = { name: string; source: string; params: ParamSpec[]; ptrIndices: number[] };
type AritySpec = { required: number; total: number };

const ROOT = process.cwd();
const KERNELS_DIR = path.join(ROOT, "kernels");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function parseReExports(windowFile: string): Map<string, string> {
  const full = path.join(KERNELS_DIR, windowFile);
  const src = fs.readFileSync(full, "utf8");
  const map = new Map<string, string>();
  for (const m of src.matchAll(/export\s*\{([^}]+)\}\s*from\s*["']([^"']+)["']/g)) {
    const relTarget = m[2].endsWith(".ts") ? m[2] : `${m[2]}.ts`;
    const targetPath = path.resolve(path.dirname(full), relTarget);
    for (const rawName of m[1].split(",")) {
      const cleaned = rawName.trim();
      if (!cleaned) continue;
      const [orig, alias] = cleaned.split(/\s+as\s+/);
      map.set((alias ?? orig).trim(), targetPath);
    }
  }
  return map;
}

function parseAsFunctionSig(filePath: string, fnName: string): KernelSig {
  const src = fs.readFileSync(filePath, "utf8");
  const re = new RegExp(`export\\s+function\\s+${fnName}(?:<[^>]+>)?\\s*\\(([^)]*)\\)`, "m");
  const m = src.match(re);
  assert.ok(m, `Could not find 'export function ${fnName}(...)' in ${path.relative(ROOT, filePath)}`);
  const rawParams = m[1].trim();
  const params: ParamSpec[] = [];
  if (rawParams.length > 0) {
    for (const part of rawParams.split(",")) {
      const cleaned = part.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*/g, "").trim();
      if (!cleaned) continue;
      const colonIdx = cleaned.indexOf(":");
      assert.ok(colonIdx > 0, `Malformed param '${cleaned}' in ${fnName} (${filePath})`);
      const pName = cleaned.slice(0, colonIdx).trim();
      const pType = cleaned.slice(colonIdx + 1).split("=")[0].trim();
      params.push({ name: pName, type: pType, isPtr: pType === "usize" });
    }
  }
  const ptrIndices = params.flatMap((p, idx) => (p.isPtr ? [idx] : []));
  return { name: fnName, source: path.relative(ROOT, filePath), params, ptrIndices };
}

function collectWindowSigs(windowFile: string): Map<string, KernelSig> {
  const exportsMap = parseReExports(windowFile);
  const sigs = new Map<string, KernelSig>();
  for (const [fnName, targetPath] of exportsMap) {
    sigs.set(fnName, parseAsFunctionSig(targetPath, fnName));
  }
  return sigs;
}

function parseJobsArgumentsArity(): Map<string, AritySpec> {
  const jobsSrc = fs.readFileSync(path.join(ROOT, "src/runtime/jobs.ts"), "utf8");
  const start = jobsSrc.indexOf("type Arguments = {");
  assert.ok(start >= 0, "Could not locate 'type Arguments = {' in src/runtime/jobs.ts");
  let depth = 0;
  let end = -1;
  for (let i = jobsSrc.indexOf("{", start); i < jobsSrc.length; i++) {
    if (jobsSrc[i] === "{") depth++;
    else if (jobsSrc[i] === "}") {
      depth--;
      if (depth === 0) {
        end = i;
        break;
      }
    }
  }
  assert.ok(end > start, "Unterminated Arguments type in src/runtime/jobs.ts");
  const body = jobsSrc.slice(jobsSrc.indexOf("{", start) + 1, end);
  const arities = new Map<string, AritySpec>();
  for (const m of body.matchAll(/(\w+)\s*:\s*\[([^\]]*)\]/g)) {
    const fn = m[1];
    const items = m[2]
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    const required = items.filter((s) => !/\?\s*:/.test(s)).length;
    arities.set(fn, { required, total: items.length });
  }
  return arities;
}

// 1. Parse all 4 AssemblyScript kernel entry windows
const kernelSigs = collectWindowSigs("kernel.ts");
const relaxedSigs = collectWindowSigs("kernel_relaxed.ts");
const blockSigs = collectWindowSigs("blocks.ts");
const blockRelaxedSigs = collectWindowSigs("blocks_relaxed.ts");

const allPlainSigs = new Map<string, KernelSig>([...kernelSigs, ...blockSigs]);
const allRelaxedSigs = new Map<string, KernelSig>([...relaxedSigs, ...blockRelaxedSigs]);
assert.ok(kernelSigs.size >= 35, `Expected >= 35 exports in kernels/kernel.ts, got ${kernelSigs.size}`);

// 2. Verify compiled WASM export tables (32-bit and 64-bit) match AssemblyScript window exports
const wasmPairs: Array<[string, Map<string, KernelSig>]> = [
  ["simdkernel_plain.wasm", kernelSigs],
  ["simdkernel_plain64.wasm", kernelSigs],
  ["simdkernel_relaxed_plain.wasm", relaxedSigs],
  ["simdkernel_relaxed_plain64.wasm", relaxedSigs],
  ["blockkernel_plain.wasm", blockSigs],
  ["blockkernel_plain64.wasm", blockSigs],
  ["blockkernel_relaxed_plain.wasm", blockRelaxedSigs],
  ["blockkernel_relaxed_plain64.wasm", blockRelaxedSigs],
];
for (const [wasmName, expectedMap] of wasmPairs) {
  const wasmPath = path.join(BUILT_DIR, wasmName);
  assertBuiltFileExists(wasmPath);
  const mod = new WebAssembly.Module(fs.readFileSync(wasmPath));
  const exportedFns = new Set(
    WebAssembly.Module.exports(mod)
      .filter((e) => e.kind === "function")
      .map((e) => e.name),
  );
  for (const fn of expectedMap.keys()) {
    assert.ok(exportedFns.has(fn), `${wasmName} is missing declared export '${fn}'`);
  }
}

// 3. Verify src/runtime/jobs.ts ADDRESSES & RELAXED_ADDRESSES pointer indices and Arguments arity
const jobsArities = parseJobsArgumentsArity();
let checkedPlain = 0;
for (const [fn, ptrList] of Object.entries(ADDRESSES)) {
  const sig = allPlainSigs.get(fn) ?? allRelaxedSigs.get(fn);
  assert.ok(sig, `src/runtime/jobs.ts ADDRESSES['${fn}'] is not exported by kernel/blocks (plain or relaxed)`);
  assert.deepEqual(
    [...ptrList],
    sig.ptrIndices,
    `ADDRESSES['${fn}'] pointer indices [${ptrList.join(",")}] != AS usize indices [${sig.ptrIndices.join(",")}] (${sig.source})`,
  );
  const arity = jobsArities.get(fn);
  assert.ok(arity, `src/runtime/jobs.ts Arguments is missing '${fn}'`);
  assert.equal(
    arity.required,
    sig.params.length,
    `src/runtime/jobs.ts Arguments['${fn}'] has ${arity.required} required params, AS plain '${fn}' has ${sig.params.length} (${sig.source})`,
  );
  if (!(fn in RELAXED_ADDRESSES)) {
    assert.equal(
      arity.total,
      sig.params.length,
      `src/runtime/jobs.ts Arguments['${fn}'] has ${arity.total} total params, expected ${sig.params.length}`,
    );
  }
  checkedPlain += 1;
}

let checkedRelaxed = 0;
for (const [fn, ptrList] of Object.entries(RELAXED_ADDRESSES)) {
  assert.ok(ptrList, `RELAXED_ADDRESSES['${fn}'] must be defined`);
  const sig = allRelaxedSigs.get(fn);
  assert.ok(sig, `src/runtime/jobs.ts RELAXED_ADDRESSES['${fn}'] is not exported by kernel_relaxed.ts or blocks_relaxed.ts`);
  assert.deepEqual(
    [...ptrList],
    sig.ptrIndices,
    `RELAXED_ADDRESSES['${fn}'] pointer indices [${ptrList.join(",")}] != AS usize indices [${sig.ptrIndices.join(",")}] (${sig.source})`,
  );
  const arity = jobsArities.get(fn);
  assert.ok(arity, `src/runtime/jobs.ts Arguments is missing '${fn}'`);
  assert.equal(
    arity.total,
    sig.params.length,
    `src/runtime/jobs.ts Arguments['${fn}'] has ${arity.total} total params, AS relaxed '${fn}' has ${sig.params.length} (${sig.source})`,
  );
  checkedRelaxed += 1;
}

// 4. Verify every k.<fn>(...) call in src/runtime/forward/ references a known ADDRESSES kernel
const forwardDir = path.join(ROOT, "src/runtime/forward");
const forwardFiles = fs
  .readdirSync(forwardDir)
  .filter((f) => f.endsWith(".ts"))
  .sort();
let verifiedCalls = 0;
const JS_METHODS = new Set([
  "includes", "fill", "set", "get", "has", "slice", "subarray", "map", "forEach",
  "filter", "join", "split", "startsWith", "endsWith", "trim", "toLowerCase", "toUpperCase",
]);
for (const file of forwardFiles) {
  const src = fs.readFileSync(path.join(forwardDir, file), "utf8");
  for (const m of src.matchAll(/(?<![.\w])k\.([a-z][a-z0-9_]*)\s*\(/g)) {
    const fn = m[1];
    if (JS_METHODS.has(fn)) continue;
    assert.ok(
      fn in ADDRESSES,
      `src/runtime/forward/${file}: calls k.${fn}() which is missing from ADDRESSES / kernels exports`,
    );
    verifiedCalls += 1;
  }
}
assert.ok(verifiedCalls >= 20, `Expected >= 20 k.<fn>() calls in src/runtime/forward/, found ${verifiedCalls}`);

console.log(
  `kernel-exports-parity-check: ok (kernel.ts=${kernelSigs.size}, relaxed=${relaxedSigs.size}, blocks=${blockSigs.size}, blocks_relaxed=${blockRelaxedSigs.size}; 8 wasm modules verified; ADDRESSES=${checkedPlain}, RELAXED=${checkedRelaxed}, forward calls=${verifiedCalls})`,
);

// ---- T1326: Declarative job-kind registration & compile-time/runtime registry parity
{
  assert.equal(KERNEL_REGISTRY_EXHAUSTIVE, true, "ADDRESSES and Arguments are exhaustively paired at compile time");
  const summary = validateJobRegistry();
  assert.equal(summary.kernels, Object.keys(ADDRESSES).length, "validated kernel count matches ADDRESSES");
  assert.equal(summary.kinds, Object.keys(WORK).length, "validated job kind count matches WORK");
  assert.equal(JOB_REGISTRY.length, Object.keys(KIND).length, "JOB_REGISTRY covers every KIND entry");
  const stub = new Proxy({}, { get: () => () => 0 });
  const runJob = runner(stub, null);
  assert.throws(() => assertValidKind(-1), /Unknown job kind: -1/);
  assert.throws(() => assertValidKind(JOB_REGISTRY.length + 5), /Unknown job kind/);
  assert.throws(() => runJob([JOB_REGISTRY.length + 5, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], 0, 1), TypeError);
  console.log(`T1326 declarative job registry parity verified (${summary.kernels} kernels, ${summary.kinds} job kinds)`);
}

// ---- T1771: jobs.ts runner bounds/NaN-rowBytes fallback, spreadBytes/weightBytes guards, and packingOf safety
{
  assert.throws(() => spreadBytes(-1), /non-negative and finite/);
  assert.throws(() => spreadBytes(Number.NaN), /non-negative and finite/);
  assert.equal(spreadBytes(0), 0);
  assert.throws(() => weightBytes({ ...PACKED.int8, group: 0 }), /positive and finite/);
  assert.throws(() => weightBytes({ ...PACKED.int8, group: -32 }), /positive and finite/);
  assert.equal(packingOf(undefined), null);
  assert.equal(packingOf("toString"), null);
  assert.equal(packingOf("nonexistent"), null);

  // Non-finite or zero rowBytes (e.g., unknown block type in matmul_sb with count > 1) must still cover [r0, r1) cleanly without NaN loop skip
  const ranges: [number, number][] = [];
  const rec = new Proxy({}, {
    get: () => (...args: number[]) => { ranges.push([args[6], args[7]]); return 0; },
  });
  const runSb = runner(rec as never, null);
  // KIND.matmul_sb with invalid block type a6=999 -> blockRow returns NaN -> step falls back to r1 - r0
  runSb([KIND.matmul_sb, 0, 0, 0, 0, 0, 999, 256, 0, 4, 2, 16, 16, 16], 0, 4);
  assert.deepEqual(ranges, [[0, 4], [0, 4]], "runner must cover [r0, r1) for each token even when rowBytes is NaN");

  assert.throws(() => runSb([-1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], 0, 1), TypeError);
  assert.throws(() => runSb([Number.NaN, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], 0, 1), TypeError);
  console.log("T1771 jobs.ts runner/spreadBytes/weightBytes/packingOf guards verified");
}
