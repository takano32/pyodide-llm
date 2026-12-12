// src/page/json-schema-ui.ts (T1282): JSON Schema preset selector (table extraction, classification, summary)
// and instant pre-send syntax/structure error highlighting in the settings panel.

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

function isPlainRecord(value: unknown): value is Record<string, unknown> {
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
  if (!isPlainRecord(parsed)) {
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
  if ("properties" in parsed && parsed.properties !== undefined && !isPlainRecord(parsed.properties)) {
    return { ok: false, error: 'JSON Schema "properties" must be an object.' };
  }
  if ("required" in parsed && parsed.required !== undefined) {
    if (!Array.isArray(parsed.required) || !parsed.required.every((item) => typeof item === "string")) {
      return { ok: false, error: 'JSON Schema "required" must be an array of strings.' };
    }
  }
  return { ok: true, schema: parsed };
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

  syncValidation();
}
