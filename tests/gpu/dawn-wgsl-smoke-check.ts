// tests/gpu/dawn-wgsl-smoke-check.ts (T1058):
// Real Dawn/Tint compilation & smoke-dispatch verification for ALL .wgsl modules under
// src/runtime/shaders/wgsl/ (both standalone compute shaders and library modules).
//
// Usage:
//   node tests/gpu/dawn-wgsl-smoke-check.ts --static-only
//   node tests/gpu/dawn-wgsl-smoke-check.ts <path-to-dawn-webgpu-package>

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "../unit/wgsl-minify-helper.ts";

type BindingInfo = {
  group: number;
  binding: number;
  kind: "uniform" | "storage-read" | "storage-rw";
  name: string;
};

type ModulePlan = {
  file: string;
  key: string;
  code: string;
  enables: string[];
  entryPoint: string | null;
  bindings: BindingInfo[];
};

const WGSL_DIR = path.resolve("src/runtime/shaders/wgsl");
const SMOKE_STORAGE_BYTES = 16384;
const SMOKE_UNIFORM_BYTES = 64;

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function inspectWgslModule(file: string, code: string): ModulePlan {
  const clean = stripComments(code);
  const enables: string[] = [];
  for (const m of clean.matchAll(/^\s*enable\s+([^;]+);/gm)) {
    for (const feat of m[1].split(",")) {
      const trimmed = feat.trim();
      if (trimmed) enables.push(trimmed);
    }
  }
  const entryMatch = clean.match(/@compute\b[\s\S]{0,160}?fn\s+(\w+)\s*\(/);
  const entryPoint = entryMatch ? entryMatch[1] : null;
  const bindings: BindingInfo[] = [];
  for (const m of clean.matchAll(/@group\((\d+)\)\s+@binding\((\d+)\)\s+var<([^>]+)>\s+(\w+)\s*:/g)) {
    const group = Number(m[1]);
    const binding = Number(m[2]);
    const addr = m[3].replace(/\s+/g, "");
    const kind: BindingInfo["kind"] =
      addr === "uniform"
        ? "uniform"
        : addr.includes("read_write")
          ? "storage-rw"
          : "storage-read";
    bindings.push({ group, binding, kind, name: m[4] });
  }
  bindings.sort((a, b) => a.group - b.group || a.binding - b.binding);
  return { file, key: file.replace(/\.wgsl$/, ""), code, enables, entryPoint, bindings };
}

function discoverModules(): ModulePlan[] {
  const files = fs
    .readdirSync(WGSL_DIR)
    .filter((f) => f.endsWith(".wgsl"))
    .sort();
  assert.ok(files.length >= 21, `expected >= 21 .wgsl modules under ${WGSL_DIR}, found ${files.length}`);

  const bundleKeys = Object.keys(WGSL_MODULES).sort();
  const diskKeys = files.map((f) => f.replace(/\.wgsl$/, "")).sort();
  assert.deepEqual(bundleKeys, diskKeys, "wgsl-bundle.ts keys must match src/runtime/shaders/wgsl/*.wgsl");

  const plans: ModulePlan[] = [];
  for (const file of files) {
    const code = fs.readFileSync(path.join(WGSL_DIR, file), "utf8");
    const key = file.replace(/\.wgsl$/, "") as keyof typeof WGSL_MODULES;
    assert.equal(WGSL_MODULES[key].trim(), minifyWgsl(code), `wgsl-bundle.ts entry '${key}' is out of sync with ${file}`);
    const plan = inspectWgslModule(file, code);
    // Validate group 0 bindings are unique and dense for compute shaders
    if (plan.entryPoint) {
      const g0 = plan.bindings.filter((b) => b.group === 0);
      assert.ok(g0.length > 0, `${file}: compute shader '${plan.entryPoint}' must declare >= 1 @group(0) binding`);
      for (let i = 0; i < g0.length; i++) {
        assert.equal(g0[i].binding, i, `${file}: @group(0) bindings must be contiguous 0..N-1 (missing ${i})`);
      }
    }
    plans.push(plan);
  }
  return plans;
}

const [arg] = process.argv.slice(2);
const plans = discoverModules();
const computeCount = plans.filter((p) => p.entryPoint !== null).length;
const libCount = plans.length - computeCount;

if (!arg || arg === "--static-only") {
  console.log(
    `dawn-wgsl-smoke-check: ok (static: ${plans.length} .wgsl modules synced with wgsl-bundle.ts; ${computeCount} compute shaders + ${libCount} library modules verified; dawn=skipped)`,
  );
  process.exit(0);
}

// Live Dawn / Tint compilation and smoke-dispatch verification
const webgpuEntry = ["index.js", "dist/index.cjs", "index.cjs"].map((f) => path.resolve(arg, f)).find((c) => fs.existsSync(c)) ?? path.resolve(arg, "index.js");
const webgpuMod = await import(pathToFileURL(webgpuEntry).href);
const create = webgpuMod.create ?? webgpuMod.default?.create;
const globals = webgpuMod.globals ?? webgpuMod.default?.globals;
assert.ok(typeof create === "function", `webgpu package at ${arg} does not export create()`);
if (globals) Object.assign(globalThis, globals);

const gpu = create([]);
const adapter = await gpu.requestAdapter();
assert.ok(adapter, "Dawn requestAdapter() returned null");

const requiredFeatures: GPUFeatureName[] = [];
for (const feat of ["shader-f16", "subgroups"] as const) {
  if (adapter.features.has(feat)) requiredFeatures.push(feat);
}
const device: GPUDevice = await adapter.requestDevice({ requiredFeatures });

const STORAGE = 0x80;
const UNIFORM = 0x40;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;

let compiled = 0;
let dispatched = 0;
let skippedOptionalFeature = 0;

try {
  for (const plan of plans) {
    const missing = plan.enables.filter((feat) => {
      if (feat === "f16") return !device.features.has("shader-f16");
      return !device.features.has(feat);
    });
    if (missing.length > 0) {
      skippedOptionalFeature += 1;
      console.log(`  skip ${plan.file} (adapter lacks ${missing.join(", ")})`);
      continue;
    }

    const codeToCompile = plan.entryPoint
      ? plan.code
      : `${plan.code}\n@compute @workgroup_size(1) fn _dawn_smoke_noop() {}\n`;
    const entryPoint = plan.entryPoint ?? "_dawn_smoke_noop";

    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    const mod = device.createShaderModule({ label: plan.file, code: codeToCompile });
    const info = await mod.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    assert.equal(
      errors.length,
      0,
      `${plan.file}: Tint compilation errors:\n${errors.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`,
    );

    const pipeline = await device.createComputePipelineAsync({
      label: `${plan.file}:${entryPoint}`,
      layout: "auto",
      compute: { module: mod, entryPoint },
    });

    const bufs: GPUBuffer[] = [];
    try {
      const encoder = device.createCommandEncoder({ label: `smoke:${plan.file}` });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      if (plan.entryPoint) {
        const g0 = plan.bindings.filter((b) => b.group === 0);
        const entries: GPUBindGroupEntry[] = g0.map((b) => {
          const isUniform = b.kind === "uniform";
          const buf = device.createBuffer({
            size: isUniform ? SMOKE_UNIFORM_BYTES : SMOKE_STORAGE_BYTES,
            usage: isUniform ? UNIFORM | COPY_DST : STORAGE | COPY_DST | COPY_SRC,
          });
          if (isUniform && plan.file === "ergo_residual.wgsl") {
            device.queue.writeBuffer(buf, 0, new Uint32Array([1, 0x3727c5ac, 0, 0]));
          }
          bufs.push(buf);
          return { binding: b.binding, resource: { buffer: buf } };
        });
        const bg = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries,
        });
        pass.setBindGroup(0, bg);
      }
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      for (const b of bufs) b.destroy();
    }

    const [valErr, oomErr] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
    assert.equal(valErr, null, `${plan.file}: Dawn validation error: ${valErr?.message}`);
    assert.equal(oomErr, null, `${plan.file}: Dawn OOM error: ${oomErr?.message}`);

    compiled += 1;
    dispatched += 1;
  }
} finally {
  device.destroy();
}

console.log(
  `dawn-wgsl-smoke-check: ok (dawn: compiled=${compiled}/${plans.length}, dispatched=${dispatched}, skippedFeature=${skippedOptionalFeature}, features=[${requiredFeatures.join(",")}])`,
);
