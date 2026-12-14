// src/page/json-schema-ui.ts (T1282, T2840): JSON Schema preset selector (table extraction, classification, summary),
// instant pre-send syntax/structure error highlighting, and sample JSON / TypeScript type schema inference.

export type JsonSchemaPresetId = "none" | "table_extraction" | "classification" | "summary";

export interface JsonSchemaPreset {
  id: JsonSchemaPresetId;
  label: string;
  schema: Record<string, unknown> | null;
}

export const JSON_SCHEMA_PRESETS: Record<JsonSchemaPresetId, JsonSchemaPreset> = {
  none: {
    id: "none",
    label: "None (free-form)",
    schema: null,
  },
  table_extraction: {
    id: "table_extraction",
    label: "Table extraction (JSON)",
    schema: {
      type: "object",
      properties: {
        title: { type: "string" },
        columns: { type: "array", items: { type: "string" } },
        rows: {
          type: "array",
          items: { type: "array", items: { type: "string" } },
        },
      },
      required: ["columns", "rows"],
      additionalProperties: false,
    },
  },
  classification: {
    id: "classification",
    label: "Classification (JSON)",
    schema: {
      type: "object",
      properties: {
        label: { type: "string" },
        confidence: { type: "number", minimum: 0, maximum: 1 },
        rationale: { type: "string" },
      },
      required: ["label", "confidence"],
      additionalProperties: false,
    },
  },
  summary: {
    id: "summary",
    label: "Summary & action items (JSON)",
    schema: {
      type: "object",
      properties: {
        summary: { type: "string" },
        key_points: { type: "array", items: { type: "string" } },
        action_items: { type: "array", items: { type: "string" } },
      },
      required: ["summary", "key_points"],
      additionalProperties: false,
    },
  },
};

const VALID_JSON_SCHEMA_TYPES = new Set([
  "object",
  "array",
  "string",
  "number",
  "integer",
  "boolean",
  "null",
]);

export type JsonSchemaValidationResult =
  | { ok: true; schema: Record<string, unknown> | null }
  | { ok: false; error: string; line?: number; column?: number };

export type JsonSchemaInferResult =
  | { ok: true; source: "json" | "typescript"; schema: Record<string, unknown> }
  | { ok: false; error: string };

function isSchemaPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function lineColumnFromOffset(text: string, offset: number): { line: number; column: number } {
  const clamped = Math.max(0, Math.min(offset, text.length));
  let line = 1;
  let lastNewline = -1;
  for (let i = 0; i < clamped; i += 1) {
    if (text.charCodeAt(i) === 10) {
      line += 1;
      lastNewline = i;
    }
  }
  return { line, column: clamped - lastNewline };
}

/** T1282: Validate JSON Schema text before send with line/column syntax reporting. */
export function validateJsonSchemaText(raw: string): JsonSchemaValidationResult {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { ok: true, schema: null };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const lineColMatch = msg.match(/line\s+(\d+)\s+column\s+(\d+)/i);
    if (lineColMatch?.[1] && lineColMatch[2]) {
      const line = Number.parseInt(lineColMatch[1], 10);
      const column = Number.parseInt(lineColMatch[2], 10);
      return {
        ok: false,
        error: `JSON syntax error (line ${line}, col ${column}): ${msg}`,
        line,
        column,
      };
    }
    const posMatch = msg.match(/position\s+(\d+)/i);
    if (posMatch?.[1]) {
      const offset = Number.parseInt(posMatch[1], 10);
      const loc = lineColumnFromOffset(trimmed, offset);
      return {
        ok: false,
        error: `JSON syntax error (line ${loc.line}, col ${loc.column}): ${msg}`,
        line: loc.line,
        column: loc.column,
      };
    }
    const snippetMatch = msg.match(/\.\.\."([\s\S]+)" is not valid JSON/);
    if (snippetMatch?.[1]) {
      const idx = trimmed.indexOf(snippetMatch[1]);
      if (idx >= 0) {
        const loc = lineColumnFromOffset(trimmed, idx);
        return {
          ok: false,
          error: `JSON syntax error (line ${loc.line}, col ${loc.column}): ${msg}`,
          line: loc.line,
          column: loc.column,
        };
      }
    }
    return { ok: false, error: `JSON syntax error: ${msg}` };
  }
  if (!isSchemaPlainRecord(parsed)) {
    return { ok: false, error: "JSON Schema root must be a JSON object ({ ... })." };
  }
  if ("type" in parsed && parsed.type !== undefined) {
    const t = parsed.type;
    if (typeof t === "string") {
      if (!VALID_JSON_SCHEMA_TYPES.has(t)) {
        return { ok: false, error: `Invalid JSON Schema type: "${t}".` };
      }
    } else if (Array.isArray(t)) {
      const bad = t.find((item) => typeof item !== "string" || !VALID_JSON_SCHEMA_TYPES.has(item));
      if (bad !== undefined) {
        return { ok: false, error: `Invalid JSON Schema type entry: ${String(bad)}.` };
      }
    } else {
      return { ok: false, error: 'JSON Schema "type" must be a string or array of type names.' };
    }
  }
  if ("properties" in parsed && parsed.properties !== undefined && !isSchemaPlainRecord(parsed.properties)) {
    return { ok: false, error: 'JSON Schema "properties" must be an object.' };
  }
  if ("required" in parsed && parsed.required !== undefined) {
    if (!Array.isArray(parsed.required) || !parsed.required.every((item) => typeof item === "string")) {
      return { ok: false, error: 'JSON Schema "required" must be an array of strings.' };
    }
  }
  return { ok: true, schema: parsed };
}

function mergeSchemas(schemas: Record<string, unknown>[]): Record<string, unknown> {
  const unique: Record<string, unknown>[] = [];
  const seen = new Set<string>();
  for (const s of schemas) {
    const key = JSON.stringify(s);
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(s);
    }
  }
  if (unique.length === 0) {
    return {};
  }
  if (unique.length === 1) {
    const first = unique[0];
    return first !== undefined ? first : {};
  }
  const simpleTypes: string[] = [];
  let allSimple = true;
  for (const s of unique) {
    const keys = Object.keys(s);
    if (keys.length === 1 && typeof s.type === "string") {
      simpleTypes.push(s.type);
    } else {
      allSimple = false;
      break;
    }
  }
  if (allSimple) {
    return { type: Array.from(new Set(simpleTypes)) };
  }
  return { anyOf: unique };
}

function inferSchemaFromJsonValue(value: unknown): Record<string, unknown> {
  if (value === null) {
    return { type: "null" };
  }
  if (typeof value === "boolean") {
    return { type: "boolean" };
  }
  if (typeof value === "number") {
    return { type: Number.isInteger(value) ? "integer" : "number" };
  }
  if (typeof value === "string") {
    return { type: "string" };
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return { type: "array", items: {} };
    }
    if (value.every((item) => isSchemaPlainRecord(item))) {
      const mergedProps: Record<string, Record<string, unknown>[]> = {};
      const keyCounts = new Map<string, number>();
      for (const item of value) {
        if (!isSchemaPlainRecord(item)) {
          continue;
        }
        for (const [k, v] of Object.entries(item)) {
          keyCounts.set(k, (keyCounts.get(k) ?? 0) + 1);
          const list = mergedProps[k] ?? [];
          list.push(inferSchemaFromJsonValue(v));
          mergedProps[k] = list;
        }
      }
      const properties: Record<string, unknown> = {};
      const required: string[] = [];
      for (const [k, schemas] of Object.entries(mergedProps)) {
        properties[k] = mergeSchemas(schemas);
        if (keyCounts.get(k) === value.length) {
          required.push(k);
        }
      }
      return {
        type: "array",
        items: {
          type: "object",
          properties,
          required,
          additionalProperties: false,
        },
      };
    }
    const itemSchemas = value.map((item) => inferSchemaFromJsonValue(item));
    return {
      type: "array",
      items: mergeSchemas(itemSchemas),
    };
  }
  if (isSchemaPlainRecord(value)) {
    const properties: Record<string, unknown> = {};
    const required: string[] = [];
    for (const [k, v] of Object.entries(value)) {
      properties[k] = inferSchemaFromJsonValue(v);
      required.push(k);
    }
    return {
      type: "object",
      properties,
      required,
      additionalProperties: false,
    };
  }
  return {};
}

function stripTypeScriptComments(input: string): string {
  let out = "";
  let i = 0;
  let quote: string | null = null;
  while (i < input.length) {
    const ch = input[i];
    const next = input[i + 1];
    if (quote !== null) {
      out += ch;
      if (ch === "\\" && next !== undefined) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      i += 1;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      out += ch;
      i += 1;
      continue;
    }
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < input.length && input[i] !== "\n") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < input.length && !(input[i] === "*" && input[i + 1] === "/")) {
        i += 1;
      }
      i += 2;
      out += " ";
      continue;
    }
    out += ch;
    i += 1;
  }
  return out;
}

function findMatchingBrace(text: string, openIndex: number): number {
  let depth = 0;
  let quote: string | null = null;
  for (let i = openIndex; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === "\\") {
        i += 1;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return i;
      }
    }
  }
  return -1;
}

function splitTopLevel(text: string, delimiters: Set<string>): string[] {
  const parts: string[] = [];
  let braceDepth = 0;
  let bracketDepth = 0;
  let parenDepth = 0;
  let angleDepth = 0;
  let quote: string | null = null;
  let start = 0;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === "\\") {
        i += 1;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "{") braceDepth += 1;
    else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    else if (ch === "[") bracketDepth += 1;
    else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
    else if (ch === "(") parenDepth += 1;
    else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
    else if (ch === "<") angleDepth += 1;
    else if (ch === ">") angleDepth = Math.max(0, angleDepth - 1);

    if (
      braceDepth === 0 &&
      bracketDepth === 0 &&
      parenDepth === 0 &&
      angleDepth === 0 &&
      ch !== undefined &&
      delimiters.has(ch)
    ) {
      const piece = text.slice(start, i).trim();
      if (piece.length > 0) {
        parts.push(piece);
      }
      start = i + 1;
    }
  }
  const tail = text.slice(start).trim();
  if (tail.length > 0) {
    parts.push(tail);
  }
  return parts;
}

function extractBalancedTypeDeclEnd(text: string, startIndex: number): number {
  let braceDepth = 0;
  let bracketDepth = 0;
  let parenDepth = 0;
  let angleDepth = 0;
  let quote: string | null = null;

  for (let i = startIndex; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === "\\") {
        i += 1;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "{") braceDepth += 1;
    else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    else if (ch === "[") bracketDepth += 1;
    else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
    else if (ch === "(") parenDepth += 1;
    else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
    else if (ch === "<") angleDepth += 1;
    else if (ch === ">") angleDepth = Math.max(0, angleDepth - 1);

    if (braceDepth === 0 && bracketDepth === 0 && parenDepth === 0 && angleDepth === 0 && ch === ";") {
      return i;
    }
  }
  return text.length;
}

function parseTsTypeExpr(
  rawExpr: string,
  env: Map<string, string>,
  visiting: Set<string>,
): Record<string, unknown> {
  let expr = rawExpr.trim();
  if (!expr) {
    throw new Error("Empty TypeScript type expression.");
  }

  if (expr.startsWith("readonly ")) {
    expr = expr.slice("readonly ".length).trim();
  }

  // Strip outer parentheses if balanced across the entire expression
  if (expr.startsWith("(") && expr.endsWith(")")) {
    const inner = expr.slice(1, -1);
    if (splitTopLevel(inner, new Set(["|"])).length >= 1) {
      let depth = 0;
      let balanced = true;
      for (let i = 0; i < expr.length - 1; i += 1) {
        if (expr[i] === "(") depth += 1;
        else if (expr[i] === ")") depth -= 1;
        if (depth === 0 && i < expr.length - 1) {
          balanced = false;
          break;
        }
      }
      if (balanced) {
        expr = inner.trim();
      }
    }
  }

  const unionParts = splitTopLevel(expr, new Set(["|"]));
  if (unionParts.length > 1) {
    const literalStrings: string[] = [];
    const literalNumbers: number[] = [];
    let allStrings = true;
    let allNumbers = true;

    for (const part of unionParts) {
      const strMatch = part.match(/^"(.*)"$|^'(.*)'$/);
      if (strMatch) {
        literalStrings.push(strMatch[1] ?? strMatch[2] ?? "");
      } else {
        allStrings = false;
      }
      if (/^-?\d+(?:\.\d+)?$/.test(part)) {
        literalNumbers.push(Number(part));
      } else {
        allNumbers = false;
      }
    }
    if (allStrings) {
      return { type: "string", enum: literalStrings };
    }
    if (allNumbers) {
      return {
        type: literalNumbers.every((n) => Number.isInteger(n)) ? "integer" : "number",
        enum: literalNumbers,
      };
    }
    const branchSchemas = unionParts.map((part) => parseTsTypeExpr(part, env, visiting));
    return mergeSchemas(branchSchemas);
  }

  if (expr.endsWith("[]")) {
    const elemExpr = expr.slice(0, -2).trim();
    return {
      type: "array",
      items: parseTsTypeExpr(elemExpr, env, visiting),
    };
  }

  const arrayGeneric = expr.match(/^(?:Array|ReadonlyArray)<([\s\S]+)>$/);
  if (arrayGeneric?.[1]) {
    return {
      type: "array",
      items: parseTsTypeExpr(arrayGeneric[1], env, visiting),
    };
  }

  const recordGeneric = expr.match(/^Record<([\s\S]+)>$/);
  if (recordGeneric?.[1]) {
    const args = splitTopLevel(recordGeneric[1], new Set([","]));
    if (args.length === 2 && args[1] !== undefined) {
      return {
        type: "object",
        additionalProperties: parseTsTypeExpr(args[1], env, visiting),
      };
    }
  }

  if (expr.startsWith("{") && expr.endsWith("}")) {
    const body = expr.slice(1, -1).trim();
    const properties: Record<string, unknown> = {};
    const required: string[] = [];
    if (body.length > 0) {
      const entries = splitTopLevel(body, new Set([";", ",", "\n"]));
      for (const entry of entries) {
        const cleaned = entry.replace(/^readonly\s+/, "").trim();
        const colonIdx = cleaned.indexOf(":");
        if (colonIdx <= 0) {
          throw new Error(`Invalid TypeScript property declaration: "${entry}".`);
        }
        let rawKey = cleaned.slice(0, colonIdx).trim();
        const rawType = cleaned.slice(colonIdx + 1).trim();
        let isOptional = false;
        if (rawKey.endsWith("?")) {
          isOptional = true;
          rawKey = rawKey.slice(0, -1).trim();
        }
        const quotedKey = rawKey.match(/^"(.*)"$|^'(.*)'$/);
        const key = quotedKey ? (quotedKey[1] ?? quotedKey[2] ?? "") : rawKey;
        if (!key) {
          throw new Error(`Invalid TypeScript property name in: "${entry}".`);
        }
        properties[key] = parseTsTypeExpr(rawType, env, visiting);
        if (!isOptional) {
          required.push(key);
        }
      }
    }
    return {
      type: "object",
      properties,
      required,
      additionalProperties: false,
    };
  }

  const strLit = expr.match(/^"(.*)"$|^'(.*)'$/);
  if (strLit) {
    return { type: "string", enum: [strLit[1] ?? strLit[2] ?? ""] };
  }
  if (expr === "true" || expr === "false") {
    return { type: "boolean", enum: [expr === "true"] };
  }
  if (/^-?\d+(?:\.\d+)?$/.test(expr)) {
    const num = Number(expr);
    return { type: Number.isInteger(num) ? "integer" : "number", enum: [num] };
  }

  if (expr === "string") return { type: "string" };
  if (expr === "number") return { type: "number" };
  if (expr === "integer") return { type: "integer" };
  if (expr === "boolean") return { type: "boolean" };
  if (expr === "null" || expr === "undefined") return { type: "null" };
  if (expr === "Date") return { type: "string", format: "date-time" };
  if (expr === "object") return { type: "object" };
  if (expr === "unknown" || expr === "any") return {};

  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(expr)) {
    const referenced = env.get(expr);
    if (referenced !== undefined) {
      if (visiting.has(expr)) {
        return { type: "object" };
      }
      visiting.add(expr);
      const resolved = parseTsTypeExpr(referenced, env, visiting);
      visiting.delete(expr);
      return resolved;
    }
  }

  throw new Error(`Unsupported TypeScript type expression: "${expr}".`);
}

function inferSchemaFromTypeScript(raw: string): Record<string, unknown> {
  const cleaned = stripTypeScriptComments(raw).trim();
  const env = new Map<string, string>();
  let rootName: string | null = null;
  let pos = 0;

  while (pos < cleaned.length) {
    while (pos < cleaned.length && /\s|;/.test(cleaned[pos] ?? "")) {
      pos += 1;
    }
    if (pos >= cleaned.length) {
      break;
    }
    const rest = cleaned.slice(pos);
    const ifaceMatch = rest.match(/^(?:export\s+)?interface\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:extends\s+[^{]+)?\{/);
    if (ifaceMatch?.[1]) {
      const openIdx = pos + ifaceMatch[0].length - 1;
      const closeIdx = findMatchingBrace(cleaned, openIdx);
      if (closeIdx < 0) {
        throw new Error(`Unclosed brace in interface "${ifaceMatch[1]}".`);
      }
      env.set(ifaceMatch[1], cleaned.slice(openIdx, closeIdx + 1));
      rootName = ifaceMatch[1];
      pos = closeIdx + 1;
      continue;
    }
    const typeMatch = rest.match(/^(?:export\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=/);
    if (typeMatch?.[1]) {
      const exprStart = pos + typeMatch[0].length;
      const exprEnd = extractBalancedTypeDeclEnd(cleaned, exprStart);
      const exprBody = cleaned.slice(exprStart, exprEnd).trim();
      if (!exprBody) {
        throw new Error(`Empty type alias "${typeMatch[1]}".`);
      }
      env.set(typeMatch[1], exprBody);
      rootName = typeMatch[1];
      pos = exprEnd + 1;
      continue;
    }
    if (env.size === 0 && rest.startsWith("{")) {
      const closeIdx = findMatchingBrace(cleaned, pos);
      if (closeIdx < 0) {
        throw new Error("Unclosed brace in object type definition.");
      }
      return parseTsTypeExpr(cleaned.slice(pos, closeIdx + 1), env, new Set());
    }
    throw new Error("Could not parse input as JSON or TypeScript interface/type definition.");
  }

  if (rootName === null) {
    throw new Error("No TypeScript interface or type definition found.");
  }
  const rootExpr = env.get(rootName);
  if (rootExpr === undefined) {
    throw new Error(`Missing root type "${rootName}".`);
  }
  return parseTsTypeExpr(rootExpr, env, new Set([rootName]));
}

/** T2840: Infer a JSON Schema from either a sample JSON value or a TypeScript interface/type definition. */
export function inferJsonSchemaFromSample(input: string): JsonSchemaInferResult {
  const trimmed = input.trim();
  if (!trimmed) {
    return { ok: false, error: "Provide a sample JSON snippet or TypeScript interface/type." };
  }

  const looksLikeTsDecl = /^(?:export\s+)?(?:interface|type)\s+[A-Za-z_]/m.test(trimmed);
  if (!looksLikeTsDecl) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      return {
        ok: true,
        source: "json",
        schema: inferSchemaFromJsonValue(parsed),
      };
    } catch {
      // Fall through to TypeScript type parser when input is not valid JSON.
    }
  }

  try {
    return {
      ok: true,
      source: "typescript",
      schema: inferSchemaFromTypeScript(trimmed),
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, error: msg };
  }
}

export function formatJsonSchemaPreset(presetId: JsonSchemaPresetId): string {
  const preset = JSON_SCHEMA_PRESETS[presetId];
  return preset.schema ? JSON.stringify(preset.schema, null, 2) : "";
}

let activeSchema: Record<string, unknown> | null = null;
let activeSyntaxError = "";

export function getActiveJsonSchema(): Record<string, unknown> | null {
  return activeSchema;
}

export function hasJsonSchemaSyntaxError(): boolean {
  return activeSyntaxError.length > 0;
}

/** Mount JSON Schema preset selector & instant syntax error highlight in #settings. */
export function mountJsonSchemaUI(): void {
  const presetEl = document.getElementById("json-schema-preset");
  const inputEl = document.getElementById("json-schema-input");
  const errorEl = document.getElementById("json-schema-error");

  if (!(presetEl instanceof HTMLSelectElement) || !(inputEl instanceof HTMLTextAreaElement) || !errorEl) {
    return;
  }

  const syncValidation = () => {
    const result = validateJsonSchemaText(inputEl.value);
    if (result.ok) {
      activeSchema = result.schema;
      activeSyntaxError = "";
      inputEl.removeAttribute("aria-invalid");
      inputEl.classList.remove("json-schema-invalid");
      errorEl.textContent = "";
      errorEl.hidden = true;
    } else {
      activeSchema = null;
      activeSyntaxError = result.error;
      inputEl.setAttribute("aria-invalid", "true");
      inputEl.classList.add("json-schema-invalid");
      errorEl.textContent = result.error;
      errorEl.hidden = false;
    }
  };

  presetEl.addEventListener("change", () => {
    const v = presetEl.value;
    if (v === "none" || v === "table_extraction" || v === "classification" || v === "summary") {
      inputEl.value = formatJsonSchemaPreset(v);
      syncValidation();
    }
  });

  inputEl.addEventListener("input", () => {
    syncValidation();
  });

  const sampleEl = document.getElementById("json-schema-sample");
  const inferBtnEl = document.getElementById("json-schema-infer-btn");
  if (sampleEl instanceof HTMLTextAreaElement && inferBtnEl instanceof HTMLButtonElement) {
    inferBtnEl.addEventListener("click", () => {
      const inferred = inferJsonSchemaFromSample(sampleEl.value);
      if (inferred.ok) {
        inputEl.value = JSON.stringify(inferred.schema, null, 2);
        syncValidation();
      } else {
        errorEl.textContent = inferred.error;
        errorEl.hidden = false;
      }
    });
  }

  syncValidation();
}


export interface StructuredTablePreview {
  columns: string[];
  rows: string[][];
  title?: string;
}

function formatTableCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  try {
    return JSON.stringify(value) ?? "";
  } catch {
    return String(value);
  }
}

function normalizeStructuredInput(data: unknown): unknown {
  if (typeof data !== "string") {
    return data;
  }
  const trimmed = data.trim();
  if (!trimmed) {
    return "";
  }
  if (
    trimmed.startsWith("{") ||
    trimmed.startsWith("[") ||
    trimmed === "null" ||
    trimmed === "true" ||
    trimmed === "false" ||
    /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(trimmed)
  ) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return data;
    }
  }
  return data;
}

/** T2841: Project structured JSON output (object arrays, single objects, or table_extraction) into table columns and rows. */
export function structuredResultToTableRows(data: unknown): StructuredTablePreview {
  const value = normalizeStructuredInput(data);

  if (isSchemaPlainRecord(value)) {
    const rawCols = value.columns;
    const rawRows = value.rows;
    if (
      Array.isArray(rawCols) &&
      Array.isArray(rawRows) &&
      rawCols.every((c) => typeof c === "string")
    ) {
      const columns = [...rawCols];
      const rows = rawRows.map((row) => {
        if (Array.isArray(row)) {
          return columns.map((_, idx) => formatTableCell(row[idx]));
        }
        if (isSchemaPlainRecord(row)) {
          return columns.map((col) => formatTableCell(row[col]));
        }
        return columns.map((_, idx) => (idx === 0 ? formatTableCell(row) : ""));
      });
      return typeof value.title === "string"
        ? { title: value.title, columns, rows }
        : { columns, rows };
    }

    const columns = Object.keys(value);
    if (columns.length === 0) {
      return { columns: [], rows: [] };
    }
    const row = columns.map((col) => formatTableCell(value[col]));
    return { columns, rows: [row] };
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return { columns: [], rows: [] };
    }

    if (value.some((item) => isSchemaPlainRecord(item))) {
      const columns: string[] = [];
      const seen = new Set<string>();
      for (const item of value) {
        if (!isSchemaPlainRecord(item)) {
          continue;
        }
        for (const key of Object.keys(item)) {
          if (!seen.has(key)) {
            seen.add(key);
            columns.push(key);
          }
        }
      }
      const rows = value.map((item) => {
        if (isSchemaPlainRecord(item)) {
          return columns.map((col) => formatTableCell(item[col]));
        }
        return columns.map((_, idx) => (idx === 0 ? formatTableCell(item) : ""));
      });
      return { columns, rows };
    }

    if (value.every((item) => Array.isArray(item))) {
      let maxCols = 0;
      for (const row of value) {
        if (Array.isArray(row) && row.length > maxCols) {
          maxCols = row.length;
        }
      }
      const columns = Array.from({ length: maxCols }, (_, idx) => `col_${idx + 1}`);
      const rows = value.map((row) =>
        Array.isArray(row)
          ? columns.map((_, idx) => formatTableCell(row[idx]))
          : columns.map(() => ""),
      );
      return { columns, rows };
    }

    return {
      columns: ["value"],
      rows: value.map((item) => [formatTableCell(item)]),
    };
  }

  return {
    columns: ["value"],
    rows: [[formatTableCell(value)]],
  };
}

/** T2841: Escape a single CSV cell according to RFC 4180. */
export function escapeCsvCell(cell: string): string {
  if (cell.includes('"') || cell.includes(",") || cell.includes("\n") || cell.includes("\r")) {
    return `"${cell.replaceAll('"', '""')}"`;
  }
  return cell;
}

/** T2841: Serialize structured output to RFC 4180 CSV with CRLF line endings. */
export function structuredResultToCsv(data: unknown): string {
  const table = structuredResultToTableRows(data);
  if (table.columns.length === 0 && table.rows.length === 0) {
    return "";
  }
  const headerLine = table.columns.map(escapeCsvCell).join(",");
  const rowLines = table.rows.map((row) => row.map(escapeCsvCell).join(","));
  return [headerLine, ...rowLines].join("\r\n");
}

/** T2841: Format structured output as deterministic, pretty-printed JSON for download. */
export function formatStructuredJsonExport(data: unknown): string {
  if (data === undefined) {
    return "";
  }
  const normalized = normalizeStructuredInput(data);
  return `${JSON.stringify(normalized, null, 2) ?? ""}\n`;
}

export interface StructuredExportOptions {
  baseFilename?: string;
  onDownload?: (filename: string, content: string, mimeType: string) => void;
}

function triggerBrowserDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/** T2841: Build a DOM table preview with one-click JSON and CSV download buttons. */
export function buildStructuredPreviewPanel(
  data: unknown,
  options: StructuredExportOptions = {},
): HTMLElement {
  const container = document.createElement("div");
  container.className = "structured-output-preview";

  const baseName = (options.baseFilename ?? "structured-output").replace(/[^A-Za-z0-9._-]+/g, "-") || "structured-output";
  const dispatchDownload = options.onDownload ?? triggerBrowserDownload;
  const tableData = structuredResultToTableRows(data);

  if (tableData.title) {
    const heading = document.createElement("div");
    heading.className = "structured-output-title";
    heading.textContent = tableData.title;
    container.appendChild(heading);
  }

  const actions = document.createElement("div");
  actions.className = "structured-output-actions";

  const jsonBtn = document.createElement("button");
  jsonBtn.type = "button";
  jsonBtn.className = "structured-export-json";
  jsonBtn.textContent = "Download JSON";
  jsonBtn.addEventListener("click", () => {
    dispatchDownload(`${baseName}.json`, formatStructuredJsonExport(data), "application/json;charset=utf-8");
  });

  const csvBtn = document.createElement("button");
  csvBtn.type = "button";
  csvBtn.className = "structured-export-csv";
  csvBtn.textContent = "Download CSV";
  csvBtn.addEventListener("click", () => {
    dispatchDownload(`${baseName}.csv`, structuredResultToCsv(data), "text/csv;charset=utf-8");
  });

  actions.appendChild(jsonBtn);
  actions.appendChild(csvBtn);
  container.appendChild(actions);

  if (tableData.columns.length > 0) {
    const table = document.createElement("table");
    table.className = "structured-output-table";

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const col of tableData.columns) {
      const th = document.createElement("th");
      th.textContent = col;
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    for (const row of tableData.rows) {
      const tr = document.createElement("tr");
      for (const cell of row) {
        const td = document.createElement("td");
        td.textContent = cell;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    container.appendChild(table);
  }

  return container;
}


export type LiveJsonValidationState = "streaming" | "valid" | "invalid";

export interface LiveJsonValidationResult {
  state: LiveJsonValidationState;
  bracketDepth: number;
  completePercent: number;
  badgeLabel: string;
  error?: string;
}

export interface LiveJsonValidationOptions {
  isComplete?: boolean;
}

function matchesJsonSchemaType(value: unknown, expectedType: string): boolean {
  if (expectedType === "null") return value === null;
  if (expectedType === "boolean") return typeof value === "boolean";
  if (expectedType === "string") return typeof value === "string";
  if (expectedType === "number") return typeof value === "number" && Number.isFinite(value);
  if (expectedType === "integer") return typeof value === "number" && Number.isInteger(value);
  if (expectedType === "array") return Array.isArray(value);
  if (expectedType === "object") return isSchemaPlainRecord(value);
  return true;
}

function validateValueAgainstSchema(
  value: unknown,
  schema: Record<string, unknown>,
  pathLabel: string,
): string | null {
  if ("enum" in schema && Array.isArray(schema.enum)) {
    const matched = schema.enum.some((entry) => Object.is(entry, value));
    if (!matched) {
      return `${pathLabel} must match one of the allowed enum values.`;
    }
  }

  if ("type" in schema && schema.type !== undefined) {
    if (typeof schema.type === "string") {
      if (!matchesJsonSchemaType(value, schema.type)) {
        return `${pathLabel} expected type "${schema.type}".`;
      }
    } else if (Array.isArray(schema.type)) {
      const ok = schema.type.some(
        (t) => typeof t === "string" && matchesJsonSchemaType(value, t),
      );
      if (!ok) {
        return `${pathLabel} did not match any allowed type.`;
      }
    }
  }

  if (typeof value === "number") {
    if (typeof schema.minimum === "number" && value < schema.minimum) {
      return `${pathLabel} must be >= ${schema.minimum}.`;
    }
    if (typeof schema.maximum === "number" && value > schema.maximum) {
      return `${pathLabel} must be <= ${schema.maximum}.`;
    }
  }

  if (Array.isArray(value) && isSchemaPlainRecord(schema.items)) {
    for (let i = 0; i < value.length; i += 1) {
      const itemErr = validateValueAgainstSchema(value[i], schema.items, `${pathLabel}[${i}]`);
      if (itemErr !== null) {
        return itemErr;
      }
    }
  }

  if (isSchemaPlainRecord(value)) {
    if (Array.isArray(schema.required)) {
      for (const reqKey of schema.required) {
        if (typeof reqKey === "string" && !(reqKey in value)) {
          return `${pathLabel} is missing required property "${reqKey}".`;
        }
      }
    }
    const props = isSchemaPlainRecord(schema.properties) ? schema.properties : null;
    if (props !== null) {
      for (const [k, propSchema] of Object.entries(props)) {
        if (k in value && isSchemaPlainRecord(propSchema)) {
          const propErr = validateValueAgainstSchema(value[k], propSchema, `${pathLabel}.${k}`);
          if (propErr !== null) {
            return propErr;
          }
        }
      }
      if (schema.additionalProperties === false) {
        for (const key of Object.keys(value)) {
          if (!(key in props)) {
            return `${pathLabel} contains unexpected property "${key}".`;
          }
        }
      }
    }
  }

  return null;
}

function estimateStreamingPercent(
  trimmed: string,
  bracketDepth: number,
  maxDepth: number,
  schema?: Record<string, unknown> | null,
): number {
  if (schema && Array.isArray(schema.required) && schema.required.length > 0) {
    let found = 0;
    let total = 0;
    for (const key of schema.required) {
      if (typeof key === "string") {
        total += 1;
        if (trimmed.includes(`"${key}"`)) {
          found += 1;
        }
      }
    }
    if (total > 0) {
      const ratio = found / total;
      return Math.max(10, Math.min(95, Math.round(15 + ratio * 75)));
    }
  }
  const closedRatio = maxDepth > 0 ? (maxDepth - bracketDepth) / maxDepth : 0;
  return Math.max(10, Math.min(95, Math.round(25 + closedRatio * 65)));
}

/** T2844: Validate partial/streaming JSON and emit a completion conformance badge state. */
export function validateStreamingJson(
  chunk: string,
  schema: Record<string, unknown> | null = null,
  options: LiveJsonValidationOptions = {},
): LiveJsonValidationResult {
  const trimmed = chunk.trim();
  const isComplete = options.isComplete === true;

  if (!trimmed) {
    if (isComplete) {
      return {
        state: "invalid",
        bracketDepth: 0,
        completePercent: 0,
        badgeLabel: "Invalid JSON",
        error: "Empty JSON output.",
      };
    }
    return {
      state: "streaming",
      bracketDepth: 0,
      completePercent: 0,
      badgeLabel: "Streaming JSON (0%)",
    };
  }

  const stack: string[] = [];
  let inString = false;
  let escaped = false;
  let maxDepth = 0;

  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (inString) {
      if (escaped) {
        escaped = false;
        continue;
      }
      if (ch === "\\") {
        escaped = true;
        continue;
      }
      if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }
    if (ch === "{") {
      stack.push("}");
      if (stack.length > maxDepth) maxDepth = stack.length;
      continue;
    }
    if (ch === "[") {
      stack.push("]");
      if (stack.length > maxDepth) maxDepth = stack.length;
      continue;
    }
    if (ch === "}" || ch === "]") {
      const expected = stack.pop();
      if (expected !== ch) {
        return {
          state: "invalid",
          bracketDepth: stack.length,
          completePercent: 0,
          badgeLabel: "Invalid JSON",
          error: `Unexpected closing token "${ch}" at position ${i}.`,
        };
      }
    }
  }

  const bracketDepth = stack.length;

  if (bracketDepth === 0 && !inString) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return {
        state: "invalid",
        bracketDepth: 0,
        completePercent: 0,
        badgeLabel: "Invalid JSON",
        error: msg,
      };
    }

    if (schema !== null) {
      const schemaError = validateValueAgainstSchema(parsed, schema, "$");
      if (schemaError !== null) {
        return {
          state: "invalid",
          bracketDepth: 0,
          completePercent: 100,
          badgeLabel: "Schema mismatch",
          error: schemaError,
        };
      }
      return {
        state: "valid",
        bracketDepth: 0,
        completePercent: 100,
        badgeLabel: "100% Schema Valid",
      };
    }

    return {
      state: "valid",
      bracketDepth: 0,
      completePercent: 100,
      badgeLabel: "100% Valid JSON",
    };
  }

  const partialPercent = estimateStreamingPercent(trimmed, bracketDepth, maxDepth, schema);
  if (isComplete) {
    return {
      state: "invalid",
      bracketDepth,
      completePercent: partialPercent,
      badgeLabel: "Incomplete JSON",
      error: "Stream ended before JSON closed.",
    };
  }

  return {
    state: "streaming",
    bracketDepth,
    completePercent: partialPercent,
    badgeLabel: `Streaming JSON (${partialPercent}%)`,
  };
}

/** T2844: Map a LiveJsonValidationResult to badge presentation tone and text. */
export function formatLiveValidationBadge(result: LiveJsonValidationResult): {
  text: string;
  tone: "neutral" | "success" | "error";
} {
  if (result.state === "valid") {
    return { text: result.badgeLabel, tone: "success" };
  }
  if (result.state === "invalid") {
    return { text: result.badgeLabel, tone: "error" };
  }
  return { text: result.badgeLabel, tone: "neutral" };
}
