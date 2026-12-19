// src/page/json-schema-ui.ts (T1282, T2840, T2841, T2844, T3157.1.1):
// Thin DOM glue & synchronous TS parity wrappers for src/python/ui/json_schema_ui.py.
import { getDomElement } from "./dom-registry.ts";

export type JsonSchemaPresetId = "none" | "table_extraction" | "classification" | "summary";

export interface JsonSchemaPreset {
  id: JsonSchemaPresetId;
  label: string;
  schema: Record<string, unknown> | null;
}

export const JSON_SCHEMA_PRESETS: Record<JsonSchemaPresetId, JsonSchemaPreset> = {
  none: { id: "none", label: "None (free-form)", schema: null },
  table_extraction: {
    id: "table_extraction",
    label: "Table extraction (JSON)",
    schema: {
      type: "object",
      properties: {
        title: { type: "string" },
        columns: { type: "array", items: { type: "string" } },
        rows: { type: "array", items: { type: "array", items: { type: "string" } } },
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

const VALID_JSON_SCHEMA_TYPES = new Set(["object", "array", "string", "number", "integer", "boolean", "null"]);
const NUM_RE = /^-?\d+(?:\.\d+)?$/;
const JSON_NUM_RE = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/;
const STR_LIT_RE = /^"(.*)"$|^'(.*)'$/;
const IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

const PRIMITIVE_TS_TYPES = new Map<string, Record<string, unknown>>([
  ["string", { type: "string" }],
  ["number", { type: "number" }],
  ["integer", { type: "integer" }],
  ["boolean", { type: "boolean" }],
  ["null", { type: "null" }],
  ["undefined", { type: "null" }],
  ["Date", { type: "string", format: "date-time" }],
  ["object", { type: "object" }],
  ["unknown", {}],
  ["any", {}],
]);

export type JsonSchemaValidationResult =
  | { ok: true; schema: Record<string, unknown> | null }
  | { ok: false; error: string; line?: number; column?: number };

export type JsonSchemaInferResult =
  | { ok: true; source: "json" | "typescript"; schema: Record<string, unknown> }
  | { ok: false; error: string };

export interface StructuredTablePreview {
  columns: string[];
  rows: string[][];
  title?: string;
}

export interface StructuredExportOptions {
  baseFilename?: string;
  onDownload?: (filename: string, content: string, mimeType: string) => void;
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

function isJsonSchemaRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function lineColumnFromOffset(text: string, offset: number): { line: number; column: number } {
  const clamped = Math.max(0, Math.min(offset, text.length));
  const prefix = text.slice(0, clamped);
  const lastNl = prefix.lastIndexOf("\n");
  let line = 1;
  for (let i = 0; i < prefix.length; i += 1) {
    if (prefix.charCodeAt(i) === 10) line += 1;
  }
  return { line, column: clamped - lastNl };
}

function syntaxError(trimmed: string, err: unknown): JsonSchemaValidationResult {
  const msg = err instanceof Error ? err.message : String(err);
  const lc = msg.match(/line\s+(\d+)\s+column\s+(\d+)/i);
  if (lc?.[1] && lc[2]) {
    const line = Number.parseInt(lc[1], 10);
    const column = Number.parseInt(lc[2], 10);
    return { ok: false, error: `JSON syntax error (line ${line}, col ${column}): ${msg}`, line, column };
  }
  const pos = msg.match(/position\s+(\d+)/i);
  if (pos?.[1]) {
    const loc = lineColumnFromOffset(trimmed, Number.parseInt(pos[1], 10));
    return { ok: false, error: `JSON syntax error (line ${loc.line}, col ${loc.column}): ${msg}`, ...loc };
  }
  const snip = msg.match(/\.\.\."([\s\S]+)" is not valid JSON/);
  const idx = snip?.[1] ? trimmed.indexOf(snip[1]) : -1;
  if (idx >= 0) {
    const loc = lineColumnFromOffset(trimmed, idx);
    return { ok: false, error: `JSON syntax error (line ${loc.line}, col ${loc.column}): ${msg}`, ...loc };
  }
  return { ok: false, error: `JSON syntax error: ${msg}` };
}

/** T1282: Validate JSON Schema text before send with line/column syntax reporting. */
export function validateJsonSchemaText(raw: string): JsonSchemaValidationResult {
  const trimmed = raw.trim();
  if (!trimmed) return { ok: true, schema: null };
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    return syntaxError(trimmed, err);
  }
  if (!isJsonSchemaRecord(parsed)) {
    return { ok: false, error: "JSON Schema root must be a JSON object ({ ... })." };
  }
  if ("type" in parsed && parsed.type !== undefined) {
    const t = parsed.type;
    if (typeof t === "string") {
      if (!VALID_JSON_SCHEMA_TYPES.has(t)) return { ok: false, error: `Invalid JSON Schema type: "${t}".` };
    } else if (Array.isArray(t)) {
      const bad = t.find((item) => typeof item !== "string" || !VALID_JSON_SCHEMA_TYPES.has(item));
      if (bad !== undefined) return { ok: false, error: `Invalid JSON Schema type entry: ${String(bad)}.` };
    } else {
      return { ok: false, error: 'JSON Schema "type" must be a string or array of type names.' };
    }
  }
  if ("properties" in parsed && parsed.properties !== undefined && !isJsonSchemaRecord(parsed.properties)) {
    return { ok: false, error: 'JSON Schema "properties" must be an object.' };
  }
  if (
    "required" in parsed &&
    parsed.required !== undefined &&
    (!Array.isArray(parsed.required) || !parsed.required.every((item) => typeof item === "string"))
  ) {
    return { ok: false, error: 'JSON Schema "required" must be an array of strings.' };
  }
  return { ok: true, schema: parsed };
}

function mergeSchemas(schemas: Record<string, unknown>[]): Record<string, unknown> {
  const seen = new Set<string>();
  const unique = schemas.filter((s) => {
    const key = JSON.stringify(s);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  if (unique.length === 0) return {};
  if (unique.length === 1) return unique[0] ?? {};
  const simpleTypes: string[] = [];
  for (const s of unique) {
    if (Object.keys(s).length === 1 && typeof s.type === "string") simpleTypes.push(s.type);
    else return { anyOf: unique };
  }
  return { type: Array.from(new Set(simpleTypes)) };
}

function inferFromJson(value: unknown): Record<string, unknown> {
  if (value === null) return { type: "null" };
  if (typeof value === "boolean") return { type: "boolean" };
  if (typeof value === "number") return { type: Number.isInteger(value) ? "integer" : "number" };
  if (typeof value === "string") return { type: "string" };
  if (Array.isArray(value)) {
    if (value.length === 0) return { type: "array", items: {} };
    if (value.every(isJsonSchemaRecord)) {
      const mergedProps: Record<string, Record<string, unknown>[]> = {};
      const counts = new Map<string, number>();
      for (const item of value) {
        if (!isJsonSchemaRecord(item)) continue;
        for (const [k, v] of Object.entries(item)) {
          counts.set(k, (counts.get(k) ?? 0) + 1);
          const list = mergedProps[k] ?? [];
          list.push(inferFromJson(v));
          mergedProps[k] = list;
        }
      }
      const properties: Record<string, unknown> = {};
      const required: string[] = [];
      for (const [k, list] of Object.entries(mergedProps)) {
        properties[k] = mergeSchemas(list);
        if (counts.get(k) === value.length) required.push(k);
      }
      return { type: "array", items: { type: "object", properties, required, additionalProperties: false } };
    }
    return { type: "array", items: mergeSchemas(value.map(inferFromJson)) };
  }
  if (isJsonSchemaRecord(value)) {
    const properties: Record<string, unknown> = {};
    const required = Object.keys(value);
    for (const k of required) properties[k] = inferFromJson(value[k]);
    return { type: "object", properties, required, additionalProperties: false };
  }
  return {};
}

function scanBalanced(
  text: string,
  start: number,
  stop: (ch: string, depths: number[], idx: number) => boolean,
): number {
  const depths = [0, 0, 0, 0];
  let quote: string | null = null;
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i];
    if (quote !== null) {
      if (ch === "\\") i += 1;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "{") depths[0] = (depths[0] ?? 0) + 1;
    else if (ch === "}") depths[0] = Math.max(0, (depths[0] ?? 0) - 1);
    else if (ch === "[") depths[1] = (depths[1] ?? 0) + 1;
    else if (ch === "]") depths[1] = Math.max(0, (depths[1] ?? 0) - 1);
    else if (ch === "(") depths[2] = (depths[2] ?? 0) + 1;
    else if (ch === ")") depths[2] = Math.max(0, (depths[2] ?? 0) - 1);
    else if (ch === "<") depths[3] = (depths[3] ?? 0) + 1;
    else if (ch === ">") depths[3] = Math.max(0, (depths[3] ?? 0) - 1);
    if (ch !== undefined && stop(ch, depths, i)) return i;
  }
  return -1;
}

const isDepthZero = (d: number[]): boolean => d[0] === 0 && d[1] === 0 && d[2] === 0 && d[3] === 0;

function stripTsComments(input: string): string {
  let out = "";
  let quote: string | null = null;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    const next = input[i + 1];
    if (quote !== null) {
      out += ch;
      if (ch === "\\" && next !== undefined) {
        out += next;
        i += 1;
      } else if (ch === quote) {
        quote = null;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      out += ch;
    } else if (ch === "/" && next === "/") {
      while (i < input.length && input[i] !== "\n") i += 1;
      if (i < input.length) out += "\n";
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < input.length && !(input[i] === "*" && input[i + 1] === "/")) i += 1;
      i += 1;
      out += " ";
    } else {
      out += ch;
    }
  }
  return out;
}

function splitTopLevel(text: string, delimiters: Set<string>): string[] {
  const parts: string[] = [];
  let pos = 0;
  while (pos < text.length) {
    const next = scanBalanced(text, pos, (ch, depths) => isDepthZero(depths) && delimiters.has(ch));
    const end = next < 0 ? text.length : next;
    const piece = text.slice(pos, end).trim();
    if (piece) parts.push(piece);
    pos = end + 1;
  }
  return parts;
}

function parseTsTypeExpr(rawExpr: string, env: Map<string, string>, visiting: Set<string>): Record<string, unknown> {
  let expr = rawExpr.trim();
  if (!expr) throw new Error("Empty TypeScript type expression.");
  if (expr.startsWith("readonly ")) expr = expr.slice(9).trim();
  if (expr.startsWith("(") && expr.endsWith(")")) {
    let depth = 0;
    let balanced = true;
    for (let i = 0; i < expr.length - 1; i += 1) {
      depth += expr[i] === "(" ? 1 : expr[i] === ")" ? -1 : 0;
      if (depth === 0) {
        balanced = false;
        break;
      }
    }
    if (balanced) expr = expr.slice(1, -1).trim();
  }

  const unionParts = splitTopLevel(expr, new Set(["|"]));
  if (unionParts.length > 1) {
    const strs: string[] = [];
    const nums: number[] = [];
    let allStr = true;
    let allNum = true;
    for (const part of unionParts) {
      const sm = part.match(STR_LIT_RE);
      if (sm) strs.push(sm[1] ?? sm[2] ?? "");
      else allStr = false;
      if (NUM_RE.test(part)) nums.push(Number(part));
      else allNum = false;
    }
    if (allStr) return { type: "string", enum: strs };
    if (allNum) return { type: nums.every(Number.isInteger) ? "integer" : "number", enum: nums };
    return mergeSchemas(unionParts.map((part) => parseTsTypeExpr(part, env, visiting)));
  }

  if (expr.endsWith("[]")) return { type: "array", items: parseTsTypeExpr(expr.slice(0, -2), env, visiting) };
  const arrMatch = expr.match(/^(?:Array|ReadonlyArray)<([\s\S]+)>$/);
  if (arrMatch?.[1]) return { type: "array", items: parseTsTypeExpr(arrMatch[1], env, visiting) };
  const recMatch = expr.match(/^Record<([\s\S]+)>$/);
  if (recMatch?.[1]) {
    const args = splitTopLevel(recMatch[1], new Set([","]));
    if (args.length === 2 && args[1] !== undefined) {
      return { type: "object", additionalProperties: parseTsTypeExpr(args[1], env, visiting) };
    }
  }
  if (expr.startsWith("{") && expr.endsWith("}")) {
    const properties: Record<string, unknown> = {};
    const required: string[] = [];
    const body = expr.slice(1, -1).trim();
    if (body) {
      for (const entry of splitTopLevel(body, new Set([";", ",", "\n"]))) {
        const cleaned = entry.replace(/^readonly\s+/, "").trim();
        const colonIdx = cleaned.indexOf(":");
        if (colonIdx <= 0) throw new Error(`Invalid TypeScript property declaration: "${entry}".`);
        let rawKey = cleaned.slice(0, colonIdx).trim();
        const optional = rawKey.endsWith("?");
        if (optional) rawKey = rawKey.slice(0, -1).trim();
        const qk = rawKey.match(STR_LIT_RE);
        const key = qk ? (qk[1] ?? qk[2] ?? "") : rawKey;
        if (!key) throw new Error(`Invalid TypeScript property name in: "${entry}".`);
        properties[key] = parseTsTypeExpr(cleaned.slice(colonIdx + 1), env, visiting);
        if (!optional) required.push(key);
      }
    }
    return { type: "object", properties, required, additionalProperties: false };
  }

  const strLit = expr.match(STR_LIT_RE);
  if (strLit) return { type: "string", enum: [strLit[1] ?? strLit[2] ?? ""] };
  if (expr === "true" || expr === "false") return { type: "boolean", enum: [expr === "true"] };
  if (NUM_RE.test(expr)) {
    const num = Number(expr);
    return { type: Number.isInteger(num) ? "integer" : "number", enum: [num] };
  }
  const primitive = PRIMITIVE_TS_TYPES.get(expr);
  if (primitive) return { ...primitive };
  if (IDENT_RE.test(expr)) {
    const ref = env.get(expr);
    if (ref !== undefined) {
      if (visiting.has(expr)) return { type: "object" };
      visiting.add(expr);
      const resolved = parseTsTypeExpr(ref, env, visiting);
      visiting.delete(expr);
      return resolved;
    }
  }
  throw new Error(`Unsupported TypeScript type expression: "${expr}".`);
}

function inferFromTs(raw: string): Record<string, unknown> {
  const cleaned = stripTsComments(raw).trim();
  const env = new Map<string, string>();
  let rootName: string | null = null;
  let pos = 0;
  while (pos < cleaned.length) {
    while (pos < cleaned.length && /\s|;/.test(cleaned[pos] ?? "")) pos += 1;
    if (pos >= cleaned.length) break;
    const rest = cleaned.slice(pos);
    const iface = rest.match(/^(?:export\s+)?interface\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:extends\s+[^{]+)?\{/);
    if (iface?.[1]) {
      const openIdx = pos + iface[0].length - 1;
      const closeIdx = scanBalanced(cleaned, openIdx, (ch, depths) => ch === "}" && depths[0] === 0);
      if (closeIdx < 0) throw new Error(`Unclosed brace in interface "${iface[1]}".`);
      env.set(iface[1], cleaned.slice(openIdx, closeIdx + 1));
      rootName = iface[1];
      pos = closeIdx + 1;
      continue;
    }
    const alias = rest.match(/^(?:export\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=/);
    if (alias?.[1]) {
      const start = pos + alias[0].length;
      const found = scanBalanced(cleaned, start, (ch, depths) => isDepthZero(depths) && ch === ";");
      const end = found < 0 ? cleaned.length : found;
      const body = cleaned.slice(start, end).trim();
      if (!body) throw new Error(`Empty type alias "${alias[1]}".`);
      env.set(alias[1], body);
      rootName = alias[1];
      pos = end + 1;
      continue;
    }
    if (env.size === 0 && rest.startsWith("{")) {
      const closeIdx = scanBalanced(cleaned, pos, (ch, depths) => ch === "}" && depths[0] === 0);
      if (closeIdx < 0) throw new Error("Unclosed brace in object type definition.");
      return parseTsTypeExpr(cleaned.slice(pos, closeIdx + 1), env, new Set());
    }
    throw new Error("Could not parse input as JSON or TypeScript interface/type definition.");
  }
  const rootExpr = rootName !== null ? env.get(rootName) : undefined;
  if (rootName === null || rootExpr === undefined) {
    throw new Error("No TypeScript interface or type definition found.");
  }
  return parseTsTypeExpr(rootExpr, env, new Set([rootName]));
}

/** T2840: Infer a JSON Schema from a sample JSON value or TypeScript interface/type definition. */
export function inferJsonSchemaFromSample(input: string): JsonSchemaInferResult {
  const trimmed = input.trim();
  if (!trimmed) return { ok: false, error: "Provide a sample JSON snippet or TypeScript interface/type." };
  if (!/^(?:export\s+)?(?:interface|type)\s+[A-Za-z_]/m.test(trimmed)) {
    try {
      return { ok: true, source: "json", schema: inferFromJson(JSON.parse(trimmed)) };
    } catch {
      // Fall through to TypeScript type parser when input is not valid JSON.
    }
  }
  try {
    return { ok: true, source: "typescript", schema: inferFromTs(trimmed) };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export function formatJsonSchemaPreset(presetId: JsonSchemaPresetId): string {
  const schema = JSON_SCHEMA_PRESETS[presetId].schema;
  return schema ? JSON.stringify(schema, null, 2) : "";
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
  const presetEl = getDomElement("json-schema-preset");
  const inputEl = getDomElement("json-schema-input");
  const errorEl = getDomElement("json-schema-error");
  if (!(presetEl instanceof HTMLSelectElement) || !(inputEl instanceof HTMLTextAreaElement) || !errorEl) {
    return;
  }
  const syncValidation = () => {
    const result = validateJsonSchemaText(inputEl.value);
    activeSchema = result.ok ? result.schema : null;
    activeSyntaxError = result.ok ? "" : result.error;
    if (result.ok) inputEl.removeAttribute("aria-invalid");
    else inputEl.setAttribute("aria-invalid", "true");
    inputEl.classList.toggle("json-schema-invalid", !result.ok);
    errorEl.textContent = activeSyntaxError;
    errorEl.hidden = result.ok;
  };
  presetEl.addEventListener("change", () => {
    const v = presetEl.value;
    if (v === "none" || v === "table_extraction" || v === "classification" || v === "summary") {
      inputEl.value = formatJsonSchemaPreset(v);
      syncValidation();
    }
  });
  inputEl.addEventListener("input", syncValidation);
  const sampleEl = getDomElement("json-schema-sample");
  const inferBtnEl = getDomElement("json-schema-infer-btn");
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

function formatTableCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value) ?? "";
  } catch {
    return String(value);
  }
}

function normalizeStructuredInput(data: unknown): unknown {
  if (typeof data !== "string") return data;
  const trimmed = data.trim();
  if (!trimmed) return "";
  if (
    trimmed.startsWith("{") ||
    trimmed.startsWith("[") ||
    trimmed === "null" ||
    trimmed === "true" ||
    trimmed === "false" ||
    JSON_NUM_RE.test(trimmed)
  ) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return data;
    }
  }
  return data;
}

/** T2841: Project structured JSON output into table columns and rows. */
export function structuredResultToTableRows(data: unknown): StructuredTablePreview {
  const value = normalizeStructuredInput(data);
  if (isJsonSchemaRecord(value)) {
    const { columns: rawCols, rows: rawRows, title } = value;
    if (Array.isArray(rawCols) && Array.isArray(rawRows) && rawCols.every((c) => typeof c === "string")) {
      const columns = [...rawCols];
      const rows = rawRows.map((row) =>
        Array.isArray(row)
          ? columns.map((_, i) => formatTableCell(row[i]))
          : isJsonSchemaRecord(row)
            ? columns.map((c) => formatTableCell(row[c]))
            : columns.map((_, i) => (i === 0 ? formatTableCell(row) : "")),
      );
      return typeof title === "string" ? { title, columns, rows } : { columns, rows };
    }
    const columns = Object.keys(value);
    return columns.length === 0 ? { columns: [], rows: [] } : { columns, rows: [columns.map((c) => formatTableCell(value[c]))] };
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return { columns: [], rows: [] };
    if (value.some(isJsonSchemaRecord)) {
      const columns: string[] = [];
      const seen = new Set<string>();
      for (const item of value) {
        if (!isJsonSchemaRecord(item)) continue;
        for (const k of Object.keys(item)) {
          if (!seen.has(k)) {
            seen.add(k);
            columns.push(k);
          }
        }
      }
      const rows = value.map((item) =>
        isJsonSchemaRecord(item)
          ? columns.map((c) => formatTableCell(item[c]))
          : columns.map((_, i) => (i === 0 ? formatTableCell(item) : "")),
      );
      return { columns, rows };
    }
    if (value.every(Array.isArray)) {
      const maxCols = value.reduce((m, r) => (Array.isArray(r) ? Math.max(m, r.length) : m), 0);
      const columns = Array.from({ length: maxCols }, (_, i) => `col_${i + 1}`);
      return {
        columns,
        rows: value.map((r) => (Array.isArray(r) ? columns.map((_, i) => formatTableCell(r[i])) : columns.map(() => ""))),
      };
    }
    return { columns: ["value"], rows: value.map((item) => [formatTableCell(item)]) };
  }
  return { columns: ["value"], rows: [[formatTableCell(value)]] };
}

/** T2841: Escape a single CSV cell according to RFC 4180. */
export function escapeCsvCell(cell: string): string {
  return cell.includes('"') || cell.includes(",") || cell.includes("\n") || cell.includes("\r")
    ? `"${cell.replaceAll('"', '""')}"`
    : cell;
}

/** T2841: Serialize structured output to RFC 4180 CSV with CRLF line endings. */
export function structuredResultToCsv(data: unknown): string {
  const table = structuredResultToTableRows(data);
  if (table.columns.length === 0 && table.rows.length === 0) return "";
  return [table.columns.map(escapeCsvCell).join(","), ...table.rows.map((r) => r.map(escapeCsvCell).join(","))].join("\r\n");
}

/** T2841: Format structured output as deterministic, pretty-printed JSON for download. */
export function formatStructuredJsonExport(data: unknown): string {
  return data === undefined ? "" : `${JSON.stringify(normalizeStructuredInput(data), null, 2) ?? ""}\n`;
}

function triggerBrowserDownload(filename: string, content: string, mimeType: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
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
export function buildStructuredPreviewPanel(data: unknown, options: StructuredExportOptions = {}): HTMLElement {
  const container = document.createElement("div");
  container.className = "structured-output-preview";
  const baseName = (options.baseFilename ?? "structured-output").replace(/[^A-Za-z0-9._-]+/g, "-") || "structured-output";
  const dispatch = options.onDownload ?? triggerBrowserDownload;
  const tableData = structuredResultToTableRows(data);
  if (tableData.title) {
    const heading = document.createElement("div");
    heading.className = "structured-output-title";
    heading.textContent = tableData.title;
    container.appendChild(heading);
  }
  const actions = document.createElement("div");
  actions.className = "structured-output-actions";
  const addBtn = (cls: string, label: string, ext: string, mime: string, fn: () => string) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = cls;
    btn.textContent = label;
    btn.addEventListener("click", () => dispatch(`${baseName}.${ext}`, fn(), mime));
    actions.appendChild(btn);
  };
  addBtn("structured-export-json", "Download JSON", "json", "application/json;charset=utf-8", () => formatStructuredJsonExport(data));
  addBtn("structured-export-csv", "Download CSV", "csv", "text/csv;charset=utf-8", () => structuredResultToCsv(data));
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
    table.append(thead, tbody);
    container.appendChild(table);
  }
  return container;
}

function matchesType(value: unknown, expected: string): boolean {
  if (expected === "null") return value === null;
  if (expected === "boolean" || expected === "string") return typeof value === expected;
  if (expected === "number") return typeof value === "number" && Number.isFinite(value);
  if (expected === "integer") return typeof value === "number" && Number.isInteger(value);
  if (expected === "array") return Array.isArray(value);
  if (expected === "object") return isJsonSchemaRecord(value);
  return true;
}

function validateValue(value: unknown, schema: Record<string, unknown>, pathLabel: string): string | null {
  if (Array.isArray(schema.enum) && !schema.enum.some((entry) => Object.is(entry, value))) {
    return `${pathLabel} must match one of the allowed enum values.`;
  }
  if (typeof schema.type === "string" && !matchesType(value, schema.type)) {
    return `${pathLabel} expected type "${schema.type}".`;
  }
  if (Array.isArray(schema.type) && !schema.type.some((t) => typeof t === "string" && matchesType(value, t))) {
    return `${pathLabel} did not match any allowed type.`;
  }
  if (typeof value === "number") {
    if (typeof schema.minimum === "number" && value < schema.minimum) return `${pathLabel} must be >= ${schema.minimum}.`;
    if (typeof schema.maximum === "number" && value > schema.maximum) return `${pathLabel} must be <= ${schema.maximum}.`;
  }
  if (Array.isArray(value) && isJsonSchemaRecord(schema.items)) {
    for (let i = 0; i < value.length; i += 1) {
      const err = validateValue(value[i], schema.items, `${pathLabel}[${i}]`);
      if (err !== null) return err;
    }
  }
  if (isJsonSchemaRecord(value)) {
    if (Array.isArray(schema.required)) {
      for (const reqKey of schema.required) {
        if (typeof reqKey === "string" && !(reqKey in value)) return `${pathLabel} is missing required property "${reqKey}".`;
      }
    }
    const props = isJsonSchemaRecord(schema.properties) ? schema.properties : null;
    if (props !== null) {
      for (const [k, propSchema] of Object.entries(props)) {
        if (k in value && isJsonSchemaRecord(propSchema)) {
          const err = validateValue(value[k], propSchema, `${pathLabel}.${k}`);
          if (err !== null) return err;
        }
      }
      if (schema.additionalProperties === false) {
        for (const key of Object.keys(value)) {
          if (!(key in props)) return `${pathLabel} contains unexpected property "${key}".`;
        }
      }
    }
  }
  return null;
}

function estimatePercent(trimmed: string, depth: number, maxDepth: number, schema: Record<string, unknown> | null): number {
  if (schema && Array.isArray(schema.required) && schema.required.length > 0) {
    const keys = schema.required.filter((k): k is string => typeof k === "string");
    if (keys.length > 0) {
      const found = keys.filter((k) => trimmed.includes(`"${k}"`)).length;
      return Math.max(10, Math.min(95, Math.round(15 + (found / keys.length) * 75)));
    }
  }
  const closedRatio = maxDepth > 0 ? (maxDepth - depth) / maxDepth : 0;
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
    return isComplete
      ? { state: "invalid", bracketDepth: 0, completePercent: 0, badgeLabel: "Invalid JSON", error: "Empty JSON output." }
      : { state: "streaming", bracketDepth: 0, completePercent: 0, badgeLabel: "Streaming JSON (0%)" };
  }
  const stack: string[] = [];
  let inString = false;
  let escaped = false;
  let maxDepth = 0;
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') inString = false;
    } else if (ch === '"') {
      inString = true;
    } else if (ch === "{" || ch === "[") {
      stack.push(ch === "{" ? "}" : "]");
      maxDepth = Math.max(maxDepth, stack.length);
    } else if (ch === "}" || ch === "]") {
      if (stack.pop() !== ch) {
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
      return {
        state: "invalid",
        bracketDepth: 0,
        completePercent: 0,
        badgeLabel: "Invalid JSON",
        error: err instanceof Error ? err.message : String(err),
      };
    }
    if (schema !== null) {
      const schemaError = validateValue(parsed, schema, "$");
      return schemaError !== null
        ? { state: "invalid", bracketDepth: 0, completePercent: 100, badgeLabel: "Schema mismatch", error: schemaError }
        : { state: "valid", bracketDepth: 0, completePercent: 100, badgeLabel: "100% Schema Valid" };
    }
    return { state: "valid", bracketDepth: 0, completePercent: 100, badgeLabel: "100% Valid JSON" };
  }
  const pct = estimatePercent(trimmed, bracketDepth, maxDepth, schema);
  return isComplete
    ? { state: "invalid", bracketDepth, completePercent: pct, badgeLabel: "Incomplete JSON", error: "Stream ended before JSON closed." }
    : { state: "streaming", bracketDepth, completePercent: pct, badgeLabel: `Streaming JSON (${pct}%)` };
}

/** T2844: Map a LiveJsonValidationResult to badge presentation tone and text. */
export function formatLiveValidationBadge(result: LiveJsonValidationResult): {
  text: string;
  tone: "neutral" | "success" | "error";
} {
  const tone = result.state === "valid" ? "success" : result.state === "invalid" ? "error" : "neutral";
  return { text: result.badgeLabel, tone };
}
