// scripts/validate_wgsl.ts (T791.3, T913): static WGSL shader validation across all shaders
// produced by src/runtime/shaders/ and all primitive modules under src/runtime/shaders/wgsl/.
//
// Usage:
//   node scripts/validate_wgsl.ts [--strict-naga]
//
// Runs strict built-in structural WGSL validation (including `enable subgroups;` directive and
// subgroup builtin checks) on every generated shader and .wgsl module, and additionally invokes
// the `naga` CLI validator whenever `naga` (or NAGA_BIN) is available with 0 skipped shaders.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as shaders from "../src/runtime/shaders.ts";

const root = fileURLToPath(new URL("..", import.meta.url));
const wgslDir = path.join(root, "src/runtime/shaders/wgsl");

export interface ShaderItem {
  name: string;
  code: string;
  kind: "shader" | "module";
}

export interface ValidationError {
  name: string;
  message: string;
}

export interface NagaValidationResult {
  errors: ValidationError[];
  validated: number;
  skipped: number;
  subgroupsRevalidated: number;
}

const VALID_WGSL_EXTENSIONS = new Set([
  "f16",
  "subgroups",
  "clip_distances",
  "dual_source_blending",
  "primitive_index",
]);

const VALID_WGSL_LANGUAGE_EXTENSIONS = new Set([
  "readonly_and_readwrite_storage_textures",
  "packed_4x8_integer_dot_product",
  "unrestricted_pointer_parameters",
  "pointer_composite_access",
  "subgroup_id",
]);

const SUBGROUP_BUILTIN_ATTR_RE =
  /@builtin\s*\(\s*(?:subgroup_size|subgroup_invocation_id|subgroup_id|num_subgroups)\s*\)/;

const SUBGROUP_FN_CALL_RE =
  /\b(?:subgroup(?:Add|All|And|Any|Ballot|Broadcast|BroadcastFirst|Elect|ExclusiveAdd|ExclusiveMul|InclusiveAdd|InclusiveMul|Max|Min|Mul|Or|Shuffle|ShuffleDown|ShuffleUp|ShuffleXor|Xor)|quadBroadcast|quadSwapDiagonal|quadSwapX|quadSwapY)\s*\(/;

const FIRST_DECL_RE = /\b(?:fn|struct|var|const|alias|override)\b/;

/** Strip WGSL line comments and nested block comments while preserving line breaks. */
export function stripComments(source: string): string {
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

/**
 * Validate WGSL `enable` directives (including `enable subgroups;`) and ensure subgroup
 * builtins/functions are only used when `enable subgroups;` is validly declared at top-of-file.
 */
export function checkSubgroupsExtension(clean: string, kind: "shader" | "module" = "shader"): string[] {
  const errors: string[] = [];
  let hasSubgroupsEnable = false;
  const firstDeclIdx = clean.search(FIRST_DECL_RE);

  const lines = clean.split("\n");
  let offset = 0;
  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
    const lineNo = idx + 1;
    const trimmed = line.trim();
    if (/^enable\b/.test(trimmed)) {
      if (firstDeclIdx !== -1 && offset > firstDeclIdx) {
        errors.push(`enable directive at line ${lineNo} must appear before module declarations`);
      }
      const m = trimmed.match(/^enable\s+([^;]+);$/);
      if (!m) {
        errors.push(`malformed enable directive at line ${lineNo}: '${trimmed}'`);
      } else {
        const rawParts = m[1].split(",");
        for (const part of rawParts) {
          const ext = part.trim();
          if (!ext) {
            errors.push(`empty extension name in enable directive at line ${lineNo}: '${trimmed}'`);
            continue;
          }
          if (!VALID_WGSL_EXTENSIONS.has(ext)) {
            errors.push(`unknown or invalid WGSL enable extension '${ext}' at line ${lineNo}`);
            continue;
          }
          if (ext === "subgroups") hasSubgroupsEnable = true;
        }
      }
    }
    offset += line.length + 1;
  }

  if (kind === "shader") {
    const usesSubgroupBuiltin = SUBGROUP_BUILTIN_ATTR_RE.test(clean);
    const usesSubgroupFn = SUBGROUP_FN_CALL_RE.test(clean);
    if ((usesSubgroupBuiltin || usesSubgroupFn) && !hasSubgroupsEnable) {
      errors.push("uses subgroup builtins or functions without declaring 'enable subgroups;'");
    }
  }

  return errors;
}

/**
 * Remove only a valid `subgroups` entry from top-level `enable` directive(s) while preserving
 * line numbers so naga-cli (which tracks gfx-rs/wgpu#5555/#8202 and intentionally rejects the
 * `enable subgroups;` header while natively type-checking subgroup builtins) validates the full
 * shader body. Returns null if no valid `enable subgroups;` directive was present.
 */
/**
 * Validate WGSL `requires` language-extension directives (e.g. `subgroup_id`,
 * `packed_4x8_integer_dot_product`) for placement, syntax, and known extension names (T1047).
 */
export function checkRequiresDirectives(clean: string): string[] {
  const errors: string[] = [];
  const firstDeclIdx = clean.search(FIRST_DECL_RE);
  const lines = clean.split("\n");
  let offset = 0;
  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
    const lineNo = idx + 1;
    const trimmed = line.trim();
    if (/^requires\b/.test(trimmed)) {
      if (firstDeclIdx !== -1 && offset > firstDeclIdx) {
        errors.push(`requires directive at line ${lineNo} must appear before module declarations`);
      }
      const m = trimmed.match(/^requires\s+([^;]+);$/);
      if (!m) {
        errors.push(`malformed requires directive at line ${lineNo}: '${trimmed}'`);
      } else {
        for (const part of m[1].split(",")) {
          const ext = part.trim();
          if (!ext) {
            errors.push(`empty extension name in requires directive at line ${lineNo}: '${trimmed}'`);
            continue;
          }
          if (!VALID_WGSL_LANGUAGE_EXTENSIONS.has(ext)) {
            errors.push(`unknown or invalid WGSL language extension '${ext}' at line ${lineNo}`);
          }
        }
      }
    }
    offset += line.length + 1;
  }
  return errors;
}

/**
 * Reject `ptr<storage, ...>` function parameters unless `unrestricted_pointer_parameters` is
 * explicitly required (T1048 / kv_q8_0_attn.wgsl naga regression guard).
 */
export function checkStoragePointerParams(clean: string): string[] {
  if (/^\s*requires\b[^;]*\bunrestricted_pointer_parameters\b[^;]*;/m.test(clean)) {
    return [];
  }
  const errors: string[] = [];
  const fnRe = /\bfn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)/g;
  for (const m of clean.matchAll(fnRe)) {
    const fnName = m[1];
    const params = m[2];
    if (/\bptr\s*<\s*storage\b/.test(params)) {
      errors.push(
        `function '${fnName}' passes ptr<storage, ...> parameter without 'requires unrestricted_pointer_parameters;'`,
      );
    }
  }
  return errors;
}

export function stripValidSubgroupsEnable(source: string): string | null {
  let changed = false;
  const out = source.split("\n").map((line) => {
    const enableMatch = line.match(/^(\s*)enable\s+([^;]+);(\s*(?:\/\/.*)?)$/);
    if (enableMatch) {
      const [, indent, list, trailing] = enableMatch;
      const exts = list.split(",").map((part) => part.trim());
      if (exts.some((ext) => !VALID_WGSL_EXTENSIONS.has(ext))) return line;
      if (!exts.includes("subgroups")) return line;
      changed = true;
      const remaining = exts.filter((ext) => ext !== "subgroups");
      if (remaining.length === 0) {
        return `${indent}// enable subgroups;${trailing}`;
      }
      return `${indent}enable ${remaining.join(", ")};${trailing}`;
    }
    const reqMatch = line.match(/^(\s*)requires\s+([^;]+);(\s*(?:\/\/.*)?)$/);
    if (reqMatch) {
      const [, indent, list, trailing] = reqMatch;
      const exts = list.split(",").map((part) => part.trim());
      if (!exts.includes("subgroup_id")) return line;
      changed = true;
      const remaining = exts.filter((ext) => ext !== "subgroup_id");
      if (remaining.length === 0) {
        return `${indent}// requires subgroup_id;${trailing}`;
      }
      return `${indent}requires ${remaining.join(", ")};${trailing}`;
    }
    return line;
  });
  return changed ? out.join("\n") : null;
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

/** Split a WGSL struct body into field declarations, respecting nested <...> generics. */
function splitWgslFields(body: string): string[] {
  const fields: string[] = [];
  let cur = "";
  let depth = 0;
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch === "<") depth += 1;
    else if (ch === ">") depth = Math.max(0, depth - 1);
    if (ch === "," && depth === 0) {
      if (cur.trim()) fields.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) fields.push(cur.trim());
  return fields;
}

/** Return { align, size } in bytes for a WGSL uniform type (std140), or an error string. */
function wgslUniformTypeLayout(
  rawType: string,
  structs: Map<string, string>,
  visiting = new Set<string>(),
): { align: number; size: number } | { error: string } {
  const ty = rawType.replace(/\s+/g, "");
  if (/^(?:u32|i32|f32)$/.test(ty)) return { align: 4, size: 4 };
  if (/^(?:vec2<[uif]32>|vec2[uif])$/.test(ty)) return { align: 8, size: 8 };
  if (/^(?:vec3<[uif]32>|vec3[uif])$/.test(ty)) return { align: 16, size: 12 };
  if (/^(?:vec4<[uif]32>|vec4[uif])$/.test(ty)) return { align: 16, size: 16 };
  if (/^(?:mat4x4<f32>|mat4x4f)$/.test(ty)) return { align: 16, size: 64 };
  if (/^(?:f16|vec[234]<f16>|vec[234]h)$/.test(ty)) {
    return { error: `f16 type '${ty}' is disallowed in portable uniform structs` };
  }
  const arrMatch = ty.match(/^array<(.+),(\d+)u?>$/);
  if (arrMatch) {
    const elem = wgslUniformTypeLayout(arrMatch[1], structs, visiting);
    if ("error" in elem) return elem;
    const count = Number(arrMatch[2]);
    if (!Number.isInteger(count) || count < 1) {
      return { error: `invalid uniform array length in '${ty}'` };
    }
    const stride = Math.ceil(elem.size / elem.align) * elem.align;
    if (stride % 16 !== 0) {
      return { error: `uniform array '${ty}' element stride (${stride}B) must be a multiple of 16B (std140)` };
    }
    return { align: Math.max(16, elem.align), size: stride * count };
  }
  if (/^array<.+>$/.test(ty)) {
    return { error: `runtime-sized array '${ty}' is not allowed in uniform address space` };
  }
  const body = structs.get(ty);
  if (body !== undefined) {
    if (visiting.has(ty)) return { error: `recursive uniform struct '${ty}'` };
    visiting.add(ty);
    const fields = splitWgslFields(body);
    if (fields.length === 0) {
      visiting.delete(ty);
      return { error: `empty uniform struct '${ty}'` };
    }
    let offset = 0;
    let maxAlign = 4;
    for (const field of fields) {
      const cleaned = field.replace(/@[A-Za-z_]\w*(?:\([^)]*\))?\s*/g, "").trim();
      const colon = cleaned.indexOf(":");
      if (colon < 0) continue;
      const fieldName = cleaned.slice(0, colon).trim();
      const fieldType = cleaned.slice(colon + 1).trim();
      const layout = wgslUniformTypeLayout(fieldType, structs, visiting);
      if ("error" in layout) {
        visiting.delete(ty);
        return { error: `struct ${ty}.${fieldName}: ${layout.error}` };
      }
      const fieldAlign = structs.has(fieldType.replace(/\s+/g, "")) ? Math.max(16, layout.align) : layout.align;
      offset = Math.ceil(offset / fieldAlign) * fieldAlign;
      offset += layout.size;
      if (fieldAlign > maxAlign) maxAlign = fieldAlign;
    }
    visiting.delete(ty);
    const size = Math.ceil(offset / maxAlign) * maxAlign;
    return { align: maxAlign, size };
  }
  return { error: `unknown uniform type '${ty}'` };
}

/**
 * Validate 16-byte std140 alignment for all `var<uniform>` types and uniform parameter structs
 * across generated shaders and `.wgsl` modules (T1876).
 */
export function checkUniformStd140Alignment(clean: string, kind: "shader" | "module" = "shader"): string[] {
  const errors: string[] = [];
  const structs = new Map<string, string>();
  for (const m of clean.matchAll(/\bstruct\s+([A-Za-z_]\w*)\s*\{([^}]*)\}/g)) {
    structs.set(m[1], m[2].trim());
  }
  const checked = new Set<string>();
  for (const m of clean.matchAll(/var\s*<\s*uniform\s*>\s*[A-Za-z_]\w*\s*:\s*([A-Za-z_]\w*(?:<[^>]+>)?)\s*;/g)) {
    const ty = m[1].replace(/\s+/g, "");
    if (checked.has(ty)) continue;
    checked.add(ty);
    const layout = wgslUniformTypeLayout(ty, structs);
    if ("error" in layout) {
      errors.push(`uniform type '${ty}': ${layout.error}`);
    } else if (layout.size % 16 !== 0) {
      errors.push(`uniform type '${ty}' size (${layout.size}B) is not a multiple of 16 bytes (std140)`);
    }
  }
  if (kind === "module") {
    for (const [name] of structs) {
      if (checked.has(name)) continue;
      if (name === "Step" || name === "Norm" || name === "Size" || name.endsWith("Params")) {
        checked.add(name);
        const layout = wgslUniformTypeLayout(name, structs);
        if ("error" in layout) {
          errors.push(`uniform struct '${name}': ${layout.error}`);
        } else if (layout.size % 16 !== 0) {
          errors.push(`uniform struct '${name}' size (${layout.size}B) is not a multiple of 16 bytes (std140)`);
        }
      }
    }
  }
  return errors;
}

/**
 * Validate storage buffer access modes and disallow writes to read-only storage buffers
 * or conflicting read / read_write storage declarations (T1877).
 */
export function checkStorageAliasing(clean: string): string[] {
  const errors: string[] = [];
  const storageDeclRe =
    /@group\s*\(\s*(\d+)u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)\s*var\s*<\s*storage(?:\s*,\s*([A-Za-z_]\w*))?\s*>\s*([A-Za-z_]\w*)\s*:/g;
  const readOnlyVars = new Set<string>();
  const seenNames = new Map<string, string>();
  const slotAccess = new Map<string, string>();

  for (const m of clean.matchAll(storageDeclRe)) {
    const group = m[1];
    const binding = m[2];
    const access = (m[3] ?? "read").trim();
    const name = m[4];
    const slotKey = `${group}:${binding}`;

    if (access !== "read" && access !== "read_write") {
      errors.push(`storage binding @group(${group}) @binding(${binding}) '${name}' has invalid access mode '${access}'`);
    }
    const prevSlotAccess = slotAccess.get(slotKey);
    if (prevSlotAccess && prevSlotAccess !== access) {
      errors.push(`storage binding @group(${group}) @binding(${binding}) aliases ${prevSlotAccess} and ${access}`);
    }
    slotAccess.set(slotKey, access);

    const prevNameAccess = seenNames.get(name);
    if (prevNameAccess) {
      errors.push(`duplicate storage binding name '${name}' (${prevNameAccess} and ${access})`);
    }
    seenNames.set(name, access);
    if (access === "read") readOnlyVars.add(name);
  }

  for (const name of readOnlyVars) {
    const writeRe = new RegExp(`\\b${name}\\s*(?:\\[[^\\]]*\\]|\\.[A-Za-z_]\\w*)+\\s*(?:[+\\-*/%&|^]?=)(?!=)`);
    if (writeRe.test(clean)) {
      errors.push(`read-only storage buffer '${name}' is written to`);
    }
    const atomicWriteRe = new RegExp(`\\batomic(?:Store|Add|Sub|Max|Min|And|Or|Xor|Exchange|CompareExchangeWeak)\\s*\\(\\s*&\\s*${name}\\b`);
    if (atomicWriteRe.test(clean)) {
      errors.push(`read-only storage buffer '${name}' is mutated via atomic operation`);
    }
  }
  return errors;
}

/**
 * Runtime/bind-group check: given a WGSL shader and the bound buffer array for @group(0),
 * detect if any underlying buffer is bound both as read and read_write (or twice as read_write) (T1877).
 */
export function detectBindGroupStorageAliasing(code: string, boundBuffers: Array<unknown | null>): string[] {
  const clean = stripComments(code);
  const errors: string[] = [];
  const storageDeclRe =
    /@group\s*\(\s*0u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)\s*var\s*<\s*storage(?:\s*,\s*([A-Za-z_]\w*))?\s*>\s*([A-Za-z_]\w*)\s*:/g;
  const readMap = new Map<unknown, number[]>();
  const rwMap = new Map<unknown, number[]>();

  for (const m of clean.matchAll(storageDeclRe)) {
    const binding = Number(m[1]);
    const access = (m[2] ?? "read").trim();
    const entry = boundBuffers[binding];
    if (entry === null || entry === undefined) continue;
    const underlying = typeof entry === "object" && entry !== null && "buffer" in entry
      ? (entry as { buffer: unknown }).buffer
      : entry;
    const target = access === "read_write" ? rwMap : readMap;
    const list = target.get(underlying) ?? [];
    list.push(binding);
    target.set(underlying, list);
  }

  for (const [buf, rwBindings] of rwMap) {
    if (rwBindings.length > 1) {
      errors.push(`buffer bound to multiple read_write storage bindings: [${rwBindings.join(", ")}]`);
    }
    const readBindings = readMap.get(buf);
    if (readBindings && readBindings.length > 0) {
      errors.push(`buffer aliased between read bindings [${readBindings.join(", ")}] and read_write bindings [${rwBindings.join(", ")}]`);
    }
  }
  return errors;
}

/**
 * Audit Apple GPU (Metal / Safari) compatibility: workgroup_size bounds (x<=256, y<=256, z<=64,
 * total invocations <= 256), no >=32-bit constant shifts, and no 64-bit scalar types (T1878).
 */
export function checkAppleMetalLimits(clean: string, maxInvocations = 256): string[] {
  const errors: string[] = [];
  const rawConsts = new Map<string, string>();
  for (const m of clean.matchAll(/\b(?:const|override)\s+([A-Za-z_]\w*)(?:\s*:\s*[A-Za-z0-9_<>]+)?\s*=\s*([^;]+);/g)) {
    rawConsts.set(m[1], m[2].trim());
  }
  const resolved = new Map<string, number>();
  const evalExpr = (expr: string): number | null => {
    const cleaned = expr.replace(/\b(\d+)u\b/g, "$1").trim();
    const replaced = cleaned.replace(/\b([A-Za-z_]\w*)\b/g, (_, id) => (resolved.has(id) ? String(resolved.get(id)) : id));
    if (/^[\d+\-*/()\s]+$/.test(replaced)) {
      try {
        const val = Function(`"use strict"; return (${replaced});`)() as number;
        if (Number.isFinite(val)) return Math.trunc(val);
      } catch {
        return null;
      }
    }
    return null;
  };
  for (let pass = 0; pass < 4; pass++) {
    let progress = false;
    for (const [k, expr] of rawConsts) {
      if (resolved.has(k)) continue;
      const val = evalExpr(expr);
      if (val !== null) {
        resolved.set(k, val);
        progress = true;
      }
    }
    if (!progress) break;
  }

  for (const m of clean.matchAll(/@workgroup_size\s*\(([^)]*)\)/g)) {
    const rawDims = m[1].split(",").map((d) => d.trim()).filter(Boolean);
    const vals = rawDims.map((d) => evalExpr(d));
    if (vals.some((v) => v === null)) {
      errors.push(`unresolved @workgroup_size(${m[1].trim()}) expression for Metal/Safari limit audit`);
      continue;
    }
    const [x, y = 1, z = 1] = vals as number[];
    if (x < 1 || y < 1 || z < 1) {
      errors.push(`non-positive @workgroup_size(${x}, ${y}, ${z})`);
    }
    if (x > 256 || y > 256 || z > 64) {
      errors.push(`@workgroup_size(${x}, ${y}, ${z}) exceeds Metal/WebGPU baseline per-axis limits (256, 256, 64)`);
    }
    if (x * y * z > maxInvocations) {
      errors.push(`@workgroup_size(${x}, ${y}, ${z}) total invocations (${x * y * z}) exceeds ${maxInvocations}`);
    }
  }

  // Flag constant bit-shifts >= 32 (invalid in WGSL / UB on Apple Metal 32-bit integer ALU)
  for (const m of clean.matchAll(/(?:<<|>>)\s*(?:vec\d+<[ui]32>\s*\(\s*)?(\d+)u?\b/g)) {
    const shift = Number(m[1]);
    if (shift >= 32) {
      errors.push(`32-bit integer shift amount ${shift} >= 32 is invalid on Metal/WGSL`);
    }
  }
  if (/\b(?:i64|u64|f64)\b/.test(clean)) {
    errors.push("uses unsupported 64-bit scalar type (i64/u64/f64)");
  }
  return errors;
}

/** Validate a single shader or WGSL primitive module structurally. */
// T1880: Adreno (Qualcomm) shader compile-time spike & register-pressure budget guard
export function checkAdrenoCompileBudget(
  code: string,
  maxChars = 32768,
  maxForLoops = 32,
  maxFnArrayLen = 256,
): string[] {
  const errors: string[] = [];
  if (code.length > maxChars) {
    errors.push(`shader source length ${code.length} exceeds Adreno compile budget (${maxChars} chars)`);
  }
  const forCount = (code.match(/\bfor\s*\(/g) ?? []).length;
  if (forCount > maxForLoops) {
    errors.push(`shader contains ${forCount} for-loops, exceeding Adreno compile budget (${maxForLoops})`);
  }
  for (const m of code.matchAll(/\bvar\s+(\w+)\s*:\s*array<[^,>]+,\s*(\d+)>/g)) {
    const len = Number(m[2]);
    if (len > maxFnArrayLen) {
      errors.push(`function-scope array  length ${len} exceeds Adreno register-spill budget (${maxFnArrayLen})`);
    }
  }
  return errors;
}

// T1881: Windows Direct3D 12 (FXC/DXC) loop unroll timeout & f16 safety guard
export function checkD3d12Safety(code: string, maxConstLoopBound = 128): string[] {
  const errors: string[] = [];
  for (const m of code.matchAll(/\bfor\s*\([^;]*;[^;]*<=?\s*(\d+)u?\s*;/g)) {
    const bound = Number(m[1]);
    if (bound > maxConstLoopBound) {
      errors.push(`constant loop bound ${bound} exceeds D3D12 FXC/DXC unroll budget (${maxConstLoopBound})`);
    }
  }
  const hasEnableF16 = /\benable\s+f16\s*;/.test(code);
  if (!hasEnableF16 && /\b(?:f16|vec[234]<f16>|mat[234]x[234]<f16>)\b/.test(code)) {
    errors.push("uses f16 type without enable f16 directive (rejected by DXC)");
  }
  for (const m of code.matchAll(/\b(\d+(?:\.\d+)?)h\b/g)) {
    const val = Number(m[1]);
    if (val > 65504) {
      errors.push(`f16 literal ${m[0]} exceeds f16 max (65504)`);
    }
  }
  return errors;
}

export interface UnusedWgslSymbols {
  unusedFunctions: string[];
  unusedBindings: string[];
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function hasExternalIdentifierReference(clean: string, name: string, declStart: number, declEnd: number): boolean {
  const re = new RegExp(`\\b${escapeRegExp(name)}\\b`, "g");
  for (const m of clean.matchAll(re)) {
    const idx = m.index;
    if (idx === undefined) continue;
    if (idx === declStart && idx + name.length === declEnd) continue;
    // Ignore member accesses like `obj.<name>` so struct fields do not mask unused bindings/helpers.
    let prev = idx - 1;
    while (prev >= 0 && /\s/.test(clean[prev])) prev -= 1;
    if (prev >= 0 && clean[prev] === ".") continue;
    return true;
  }
  return false;
}

/**
 * T1895: Static analyzer helper detecting unused WGSL helper functions and unused
 * `@group/@binding` declarations. Strips WGSL line/block comments and exempts
 * `@compute`, `@vertex`, and `@fragment` entry points.
 */
function maskStructBodies(clean: string): string {
  return clean.replace(/\bstruct\s+[A-Za-z_]\w*\s*\{[^}]*\}/g, (match) => " ".repeat(match.length));
}

export function findUnusedWgslSymbols(source: string): UnusedWgslSymbols {
  const clean = stripComments(source);
  const searchable = maskStructBodies(clean);
  const unusedFunctions: string[] = [];
  const unusedBindings: string[] = [];
  const seenFunctions = new Set<string>();
  const seenBindings = new Set<string>();

  const fnRe = /\bfn\s+([A-Za-z_]\w*)\s*\(/g;
  for (const m of clean.matchAll(fnRe)) {
    const fnIndex = m.index;
    if (fnIndex === undefined) continue;
    const name = m[1];
    // Inspect attributes between the previous statement/block boundary and `fn`.
    let boundary = Math.max(clean.lastIndexOf(";", fnIndex), clean.lastIndexOf("}", fnIndex));
    if (boundary < 0) boundary = 0;
    else boundary += 1;
    const header = clean.slice(boundary, fnIndex);
    if (/@(?:compute|vertex|fragment)\b/.test(header)) continue;

    if (seenFunctions.has(name)) continue;
    seenFunctions.add(name);
    const nameOffset = m[0].indexOf(name);
    const declStart = fnIndex + nameOffset;
    const declEnd = declStart + name.length;
    if (!hasExternalIdentifierReference(searchable, name, declStart, declEnd)) {
      unusedFunctions.push(name);
    }
  }

  const bindingRe =
    /(?:@group\s*\([^)]*\)\s*@binding\s*\([^)]*\)|@binding\s*\([^)]*\)\s*@group\s*\([^)]*\))\s*var(?:\s*<[^>]*>)?\s+([A-Za-z_]\w*)\b/g;
  for (const m of clean.matchAll(bindingRe)) {
    const matchIndex = m.index;
    if (matchIndex === undefined) continue;
    const name = m[1];
    if (seenBindings.has(name)) continue;
    seenBindings.add(name);
    const nameOffset = m[0].lastIndexOf(name);
    const declStart = matchIndex + nameOffset;
    const declEnd = declStart + name.length;
    if (!hasExternalIdentifierReference(searchable, name, declStart, declEnd)) {
      unusedBindings.push(name);
    }
  }

  return { unusedFunctions, unusedBindings };
}

export function validateStatic(item: ShaderItem): ValidationError[] {
  const errors: string[] = [];
  if (typeof item.code !== "string" || item.code.trim().length === 0) {
    return [{ name: item.name, message: "empty WGSL source" }];
  }

  const clean = stripComments(item.code);
  errors.push(...checkTemplateLeaks(clean));
  errors.push(...checkBalancedDelimiters(clean));
  errors.push(...checkSubgroupsExtension(clean, item.kind));
  errors.push(...checkRequiresDirectives(clean));
  errors.push(...checkStoragePointerParams(clean));
  errors.push(...checkBindings(clean));
  errors.push(...checkUniformStd140Alignment(clean, item.kind));
  errors.push(...checkStorageAliasing(clean));

  if (item.kind === "shader") {
    errors.push(...checkEntryPoints(clean));
    errors.push(...checkAppleMetalLimits(clean));
  errors.push(...checkAdrenoCompileBudget(clean));
  errors.push(...checkD3d12Safety(clean));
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
export function collectAllShaders(): ShaderItem[] {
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
export function detectNaga(): { bin: string; version: string } | null {
  const bin = process.env.NAGA_BIN || "naga";
  const probe = spawnSync(bin, ["--version"], { encoding: "utf8" });
  if (probe.error || probe.status !== 0) return null;
  return { bin, version: `${probe.stdout}${probe.stderr}`.trim() };
}

/**
 * Validate all items with naga CLI when available. Zero shaders are skipped: if upstream naga-cli
 * rejects only the `enable subgroups;` header (gfx-rs/wgpu#5555, #8202), re-run naga on the full
 * shader body with that single validated directive commented out so all subgroup builtins, types,
 * bindings, and control flow are type-checked by naga.
 */
export function validateWithNaga(bin: string, items: ShaderItem[]): NagaValidationResult {
  const errors: ValidationError[] = [];
  let validated = 0;
  let skipped = 0;
  let subgroupsRevalidated = 0;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "validate-wgsl-"));
  try {
    let idx = 0;
    for (const item of items) {
      const tmpFile = path.join(tmpDir, `shader_${idx++}.wgsl`);
      fs.writeFileSync(tmpFile, item.code, "utf8");
      const res = spawnSync(bin, [tmpFile], { encoding: "utf8", timeout: 30_000 });
      if (res.status === 0) {
        validated += 1;
        continue;
      }
      const detail = `${res.stderr}${res.stdout}`.trim() || `naga exited with status ${res.status}`;
      if (
        detail.includes("the `subgroups` enable-extension is not yet supported") ||
        detail.includes("unknown language extension `subgroup_id`")
      ) {
        const bodyForNaga = stripValidSubgroupsEnable(item.code);
        if (bodyForNaga !== null) {
          fs.writeFileSync(tmpFile, bodyForNaga, "utf8");
          const resBody = spawnSync(bin, [tmpFile], { encoding: "utf8", timeout: 30_000 });
          if (resBody.status === 0) {
            validated += 1;
            subgroupsRevalidated += 1;
            continue;
          }
          const bodyDetail = `${resBody.stderr}${resBody.stdout}`.trim() || `naga exited with status ${resBody.status}`;
          errors.push({ name: item.name, message: `naga (subgroups body): ${bodyDetail}` });
          continue;
        }
      }
      errors.push({ name: item.name, message: `naga: ${detail}` });
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
  return { errors, validated, skipped, subgroupsRevalidated };
}

export type CliOptions = {
  strictNaga: boolean;
  help: boolean;
  json: boolean;
};

export function parseCliArgs(argv: readonly string[]): CliOptions {
  let strictNaga = false;
  let help = false;
  let json = false;
  for (const arg of argv) {
    if (arg === "--strict-naga") strictNaga = true;
    else if (arg === "--help" || arg === "-h") help = true;
    else if (arg === "--json") json = true;
    else throw new Error(`unknown argument: ${arg}`);
  }
  return { strictNaga, help, json };
}

const USAGE = "Usage: node scripts/validate_wgsl.ts [--strict-naga] [--json] [--help]";

function main(argv: readonly string[] = process.argv.slice(2)): void {
  let opts: CliOptions;
  try {
    opts = parseCliArgs(argv);
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    console.error(`validate_wgsl: ERROR: ${msg}
${USAGE}`);
    process.exit(2);
  }
  if (opts.help) {
    console.log(USAGE);
    return;
  }

  const items = collectAllShaders();
  const shadersCount = items.filter((item) => item.kind === "shader").length;
  const modulesCount = items.filter((item) => item.kind === "module").length;

  const allErrors: ValidationError[] = [];
  for (const item of items) {
    allErrors.push(...validateStatic(item));
  }

  const naga = detectNaga();
  let nagaSkipped = 0;
  let nagaSubgroupsRevalidated = 0;
  if (naga) {
    if (!opts.json) {
      console.log(`validate_wgsl: found ${naga.bin} (${naga.version}); running naga on ${items.length} WGSL inputs`);
    }
    const nagaResult = validateWithNaga(naga.bin, items);
    nagaSkipped = nagaResult.skipped;
    nagaSubgroupsRevalidated = nagaResult.subgroupsRevalidated;
    allErrors.push(...nagaResult.errors);
    if (nagaSkipped !== 0) {
      allErrors.push({
        name: "naga",
        message: `strict skip check failed: expected 0 skipped shaders, got ${nagaSkipped}`,
      });
    }
    if (!opts.json && nagaSubgroupsRevalidated > 0) {
      console.log(
        `validate_wgsl: naga validated ${nagaSubgroupsRevalidated} 'enable subgroups;' shader body/bodies (0 skipped)`,
      );
    }
  } else if (opts.strictNaga) {
    allErrors.push({ name: "naga", message: "--strict-naga set, but naga CLI was not found on PATH or NAGA_BIN" });
  } else if (!opts.json) {
    console.log("validate_wgsl: naga CLI not found on PATH; running built-in static structural WGSL validation");
  }

  if (opts.json) {
    console.log(
      JSON.stringify({
        ok: allErrors.length === 0,
        shaders: shadersCount,
        modules: modulesCount,
        skipped: nagaSkipped,
        subgroupsRevalidated: nagaSubgroupsRevalidated,
        errors: allErrors,
      }),
    );
    if (allErrors.length > 0) process.exit(1);
    return;
  }

  if (allErrors.length > 0) {
    for (const err of allErrors) {
      console.error(`validate_wgsl: FAIL [${err.name}]: ${err.message}`);
    }
    console.error(
      `validate_wgsl: ${allErrors.length} error(s), ${nagaSkipped} skipped across ${shadersCount} shaders and ${modulesCount} .wgsl modules`,
    );
    process.exit(1);
  }

  console.log(
    `validate_wgsl: ok (${shadersCount} generated shaders + ${modulesCount} .wgsl modules, 0 errors, ${nagaSkipped} skipped)`,
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
