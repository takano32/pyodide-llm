// scripts/validate_wgsl.ts (T791.3): static WGSL shader validation across all shaders produced by
// src/runtime/shaders/ and all primitive modules under src/runtime/shaders/wgsl/.
//
// Usage:
//   node scripts/validate_wgsl.ts
//
// Runs strict built-in structural WGSL validation on every generated shader and .wgsl module,
// and additionally invokes the `naga` CLI validator whenever `naga` (or NAGA_BIN) is available.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as shaders from "../src/runtime/shaders.ts";

const root = fileURLToPath(new URL("..", import.meta.url));
const wgslDir = path.join(root, "src/runtime/shaders/wgsl");

interface ShaderItem {
  name: string;
  code: string;
  kind: "shader" | "module";
}

interface ValidationError {
  name: string;
  message: string;
}

/** Strip WGSL line comments and nested block comments while preserving line breaks. */
function stripComments(source: string): string {
  let out = "";
  let i = 0;
  let blockDepth = 0;
  while (i < source.length) {
    const ch = source[i];
    const next = source[i + 1];
    if (blockDepth > 0) {
      if (ch === "/" && next === "*") {
        blockDepth += 1;
        i += 2;
        continue;
      }
      if (ch === "*" && next === "/") {
        blockDepth -= 1;
        i += 2;
        continue;
      }
      if (ch === "\n") out += "\n";
      i += 1;
      continue;
    }
    if (ch === "/" && next === "/") {
      while (i < source.length && source[i] !== "\n") i += 1;
      continue;
    }
    if (ch === "/" && next === "*") {
      blockDepth = 1;
      i += 2;
      continue;
    }
    out += ch;
    i += 1;
  }
  return out;
}

/** Check balanced {}, (), and [] delimiters. */
function checkBalancedDelimiters(clean: string): string[] {
  const errors: string[] = [];
  const stack: { ch: string; line: number }[] = [];
  const pairs: Record<string, string> = { "}": "{", ")": "(", "]": "[" };
  let line = 1;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === "\n") {
      line += 1;
      continue;
    }
    if (ch === "{" || ch === "(" || ch === "[") {
      stack.push({ ch, line });
    } else if (ch === "}" || ch === ")" || ch === "]") {
      const top = stack.pop();
      if (!top) {
        errors.push(`unmatched closing '${ch}' at line ${line}`);
      } else if (top.ch !== pairs[ch]) {
        errors.push(`mismatched '${top.ch}' (line ${top.line}) closed by '${ch}' (line ${line})`);
      }
    }
  }
  for (const unclosed of stack) {
    errors.push(`unclosed '${unclosed.ch}' opened at line ${unclosed.line}`);
  }
  return errors;
}

/** Detect accidental JS template interpolation leaks in generated WGSL. */
function checkTemplateLeaks(clean: string): string[] {
  const errors: string[] = [];
  if (/\bundefined\b/.test(clean)) errors.push("contains leaked 'undefined' token");
  if (/\bNaN\b/.test(clean)) errors.push("contains leaked 'NaN' token");
  if (/\[object\s+Object\]/.test(clean)) errors.push("contains leaked '[object Object]' string");
  if (/\$\{/.test(clean)) errors.push("contains unexpanded '${...}' template placeholder");
  return errors;
}

/** Validate @group(N) / @binding(M) syntax and uniqueness. */
function checkBindings(clean: string): string[] {
  const errors: string[] = [];
  const groupMatches = [...clean.matchAll(/@group\s*\(([^)]*)\)/g)];
  const bindingMatches = [...clean.matchAll(/@binding\s*\(([^)]*)\)/g)];

  for (const m of groupMatches) {
    if (!/^\s*\d+u?\s*$/.test(m[1])) {
      errors.push(`invalid @group argument: '${m[1].trim()}'`);
    }
  }
  for (const m of bindingMatches) {
    if (!/^\s*\d+u?\s*$/.test(m[1])) {
      errors.push(`invalid @binding argument: '${m[1].trim()}'`);
    }
  }
  if (groupMatches.length !== bindingMatches.length) {
    errors.push(`mismatched @group (${groupMatches.length}) and @binding (${bindingMatches.length}) counts`);
  }

  const seen = new Set<string>();
  const paired = clean.matchAll(/@group\s*\(\s*(\d+)u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)|@binding\s*\(\s*(\d+)u?\s*\)\s*@group\s*\(\s*(\d+)u?\s*\)/g);
  for (const m of paired) {
    const group = m[1] ?? m[4];
    const binding = m[2] ?? m[3];
    const key = `${group}:${binding}`;
    if (seen.has(key)) {
      errors.push(`duplicate @group(${group}) @binding(${binding}) declaration`);
    }
    seen.add(key);
  }
  return errors;
}

/** Validate @compute, @workgroup_size(...), and compute entry point functions. */
function checkEntryPoints(clean: string): string[] {
  const errors: string[] = [];
  const computeCount = (clean.match(/@compute\b/g) ?? []).length;
  if (computeCount === 0) {
    errors.push("missing @compute entry point");
    return errors;
  }

  const wgSizes = [...clean.matchAll(/@workgroup_size\s*\(([^)]*)\)/g)];
  if (wgSizes.length < computeCount) {
    errors.push(`found ${computeCount} @compute attribute(s) but only ${wgSizes.length} @workgroup_size(...) attribute(s)`);
  }
  for (const m of wgSizes) {
    const dims = m[1].split(",").map((part) => part.trim()).filter(Boolean);
    if (dims.length < 1 || dims.length > 3) {
      errors.push(`@workgroup_size must have 1 to 3 dimensions, got '${m[1].trim()}'`);
    }
    for (const dim of dims) {
      if (!/^[A-Za-z0-9_+\-*/\s]+$/.test(dim)) {
        errors.push(`invalid @workgroup_size dimension expression: '${dim}'`);
      }
    }
  }

  const entryRegex = /@compute[\s\S]{0,160}?\bfn\s+([A-Za-z_]\w*)\s*\(/g;
  const entryNames = new Set<string>();
  let matchedEntries = 0;
  for (const m of clean.matchAll(entryRegex)) {
    matchedEntries += 1;
    const fnName = m[1];
    if (entryNames.has(fnName)) {
      errors.push(`duplicate compute entry point name '${fnName}'`);
    }
    entryNames.add(fnName);
  }
  if (matchedEntries !== computeCount) {
    errors.push(`found ${computeCount} @compute attribute(s) but only ${matchedEntries} valid entry point fn declaration(s)`);
  }
  return errors;
}

/** Validate a single shader or WGSL primitive module structurally. */
function validateStatic(item: ShaderItem): ValidationError[] {
  const errors: string[] = [];
  if (typeof item.code !== "string" || item.code.trim().length === 0) {
    return [{ name: item.name, message: "empty WGSL source" }];
  }

  const clean = stripComments(item.code);
  errors.push(...checkTemplateLeaks(clean));
  errors.push(...checkBalancedDelimiters(clean));
  errors.push(...checkBindings(clean));

  if (item.kind === "shader") {
    errors.push(...checkEntryPoints(clean));
  } else {
    const stem = path.basename(item.name, ".wgsl");
    const moduleHeader = item.code.match(/^\/\/\s*@module\s+([A-Za-z_]\w*)/m);
    if (!moduleHeader) {
      errors.push("missing '// @module <name>' header");
    } else if (moduleHeader[1] !== stem) {
      errors.push(`@module name '${moduleHeader[1]}' does not match filename '${stem}.wgsl'`);
    }
    if (!/\b(?:fn|struct|const|alias|var)\b/.test(clean)) {
      errors.push("module declares no WGSL items (fn/struct/const/alias/var)");
    }
  }

  return errors.map((message) => ({ name: item.name, message }));
}

/** Enumerate all shaders produced by src/runtime/shaders/ and all .wgsl modules. */
function collectAllShaders(): ShaderItem[] {
  const items: ShaderItem[] = [];
  const seenNames = new Set<string>();
  const add = (name: string, code: string, kind: "shader" | "module" = "shader") => {
    if (seenNames.has(name)) return;
    seenNames.add(name);
    items.push({ name, code, kind });
  };

  // 1. Catalogue rows (ENGINE_SHADERS, TERNARY_SHADERS, BLOCK_SHADERS)
  const catalogueRows = [...shaders.ENGINE_SHADERS, ...shaders.TERNARY_SHADERS, ...shaders.BLOCK_SHADERS];
  for (const row of catalogueRows) {
    const label = "given" in row && row.given
      ? `${row.name}(${Object.entries(row.given).map(([k, v]) => `${k}=${String(v)}`).join(", ")})`
      : row.name;
    add(`catalogue:${label}`, row.text());
  }

  // 2. Prompt tile forms across feature sets and model packings
  const limits = {
    maxComputeWorkgroupStorageSize: 1e9,
    maxComputeInvocationsPerWorkgroup: 1e9,
    maxComputeWorkgroupSizeX: 1e9,
  };
  const featureSets = [
    { label: "f16+sg+dp4a", half: true, shuffles: true, subgroups: true, packed: true },
    { label: "plain", half: false, shuffles: false, subgroups: false, packed: false },
  ];
  for (const own of [null, "ternary", "blocks"] as const) {
    for (const feat of featureSets) {
      const forms = shaders.devicePromptForms(feat, limits, own);
      for (const form of forms) {
        add(`prompt:${own ?? "default"}:${feat.label}:${form.name}`, form.code);
        if (form.blocks) {
          for (const [packing, code] of Object.entries(form.blocks)) {
            add(`prompt:${own ?? "default"}:${feat.label}:${form.name}:${packing}`, code);
          }
        }
      }
    }
  }

  // 3. Standalone exported WGSL string constants (benchmark, matvec, sampler stages, etc.)
  for (const [exportName, value] of Object.entries(shaders)) {
    if (typeof value === "string" && value.includes("@compute")) {
      add(`export:${exportName}`, value);
    }
  }

  // 4. Makers apart from the engine catalogue
  for (const half of [false, true]) {
    add(`maker:regTile(half=${half})`, shaders.regTile(half));
    add(`maker:nanShader(half=${half})`, shaders.nanShader(half));
    for (const shape of ["square", "affine"] as const) {
      add(`maker:fmaCeiling(half=${half}, shape=${shape})`, shaders.fmaCeiling(half, shape));
    }
  }
  for (const subgroups of [false, true]) {
    add(`maker:mulMatVec(subgroups=${subgroups})`, shaders.mulMatVec({ subgroups }));
    for (const weights of ["int8", "ternary", ...shaders.BLOCK_PACKINGS] as const) {
      add(`maker:dp4a(subgroups=${subgroups}, weights=${weights})`, shaders.dp4a({ subgroups, weights }));
    }
  }
  add("maker:matvecMlx4(group=64)", shaders.matvecMlx4(64));

  // 5. Extracted reusable WGSL primitive modules under src/runtime/shaders/wgsl/
  if (fs.existsSync(wgslDir)) {
    const files = fs.readdirSync(wgslDir).filter((f) => f.endsWith(".wgsl")).sort();
    for (const file of files) {
      const fullPath = path.join(wgslDir, file);
      add(`wgsl/${file}`, fs.readFileSync(fullPath, "utf8"), "module");
    }
  }

  return items;
}

/** Detect naga CLI binary if installed. */
function detectNaga(): { bin: string; version: string } | null {
  const bin = process.env.NAGA_BIN || "naga";
  const probe = spawnSync(bin, ["--version"], { encoding: "utf8" });
  if (probe.error || probe.status !== 0) return null;
  return { bin, version: `${probe.stdout}${probe.stderr}`.trim() };
}

/** Validate items with naga CLI when available. */
function validateWithNaga(bin: string, items: ShaderItem[]): ValidationError[] {
  const errors: ValidationError[] = [];
  let skippedSubgroups = 0;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "validate-wgsl-"));
  try {
    let idx = 0;
    for (const item of items) {
      const tmpFile = path.join(tmpDir, `shader_${idx++}.wgsl`);
      fs.writeFileSync(tmpFile, item.code, "utf8");
      const res = spawnSync(bin, [tmpFile], { encoding: "utf8" });
      if (res.status !== 0) {
        const detail = `${res.stderr}${res.stdout}`.trim() || `naga exited with status ${res.status}`;
        if (detail.includes("the `subgroups` enable-extension is not yet supported")) {
          skippedSubgroups += 1;
          continue;
        }
        errors.push({ name: item.name, message: `naga: ${detail}` });
      }
    }
    if (skippedSubgroups > 0) {
      console.log(`validate_wgsl: skipped ${skippedSubgroups} shader(s) using 'enable subgroups;' (unsupported by naga)`);
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
  return errors;
}

function main() {
  const items = collectAllShaders();
  const shadersCount = items.filter((item) => item.kind === "shader").length;
  const modulesCount = items.filter((item) => item.kind === "module").length;

  const allErrors: ValidationError[] = [];
  for (const item of items) {
    allErrors.push(...validateStatic(item));
  }

  const strictNaga = process.argv.includes("--strict-naga");
  const naga = detectNaga();
  if (naga) {
    console.log(`validate_wgsl: found ${naga.bin} (${naga.version}); running naga on ${items.length} WGSL inputs`);
    allErrors.push(...validateWithNaga(naga.bin, items));
  } else if (strictNaga) {
    allErrors.push({ name: "naga", message: "--strict-naga set, but naga CLI was not found on PATH or NAGA_BIN" });
  } else {
    console.log("validate_wgsl: naga CLI not found on PATH; running built-in static structural WGSL validation");
  }

  if (allErrors.length > 0) {
    for (const err of allErrors) {
      console.error(`validate_wgsl: FAIL [${err.name}]: ${err.message}`);
    }
    console.error(`validate_wgsl: ${allErrors.length} error(s) across ${shadersCount} shaders and ${modulesCount} .wgsl modules`);
    process.exit(1);
  }

  console.log(`validate_wgsl: ok (${shadersCount} generated shaders + ${modulesCount} .wgsl modules, 0 errors)`);
}

main();
