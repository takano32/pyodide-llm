// T1282: Verify JSON Schema preset selection (table extraction, classification, summary) and instant syntax error highlighting.

import { describe, expect, it } from "vitest";
import {
  JSON_SCHEMA_PRESETS,
  formatJsonSchemaPreset,
  validateJsonSchemaText,
} from "../../src/page/json-schema-ui.ts";

describe("settings panel JSON Schema presets & instant syntax error validation (T1282)", () => {
  it("provides valid table_extraction, classification, and summary presets", () => {
    for (const id of ["table_extraction", "classification", "summary"] as const) {
      expect(JSON_SCHEMA_PRESETS[id].schema).not.toBeNull();
      const text = formatJsonSchemaPreset(id);
      const res = validateJsonSchemaText(text);
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.schema?.type).toBe("object");
      }
    }
    expect(formatJsonSchemaPreset("none")).toBe("");
    expect(validateJsonSchemaText("   ")).toEqual({ ok: true, schema: null });
  });

  it("reports JSON syntax errors with line/column info immediately", () => {
    const broken = '{\n  "type": "object",\n  "required": ["a",]\n}';
    const res = validateJsonSchemaText(broken);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error).toContain("JSON syntax error");
      expect(res.line).toBeGreaterThanOrEqual(1);
    }
  });

  it("rejects non-object roots, invalid type names, and malformed properties/required fields", () => {
    expect(validateJsonSchemaText("[1, 2, 3]").ok).toBe(false);
    expect(validateJsonSchemaText('{"type": "bogus"}').ok).toBe(false);
    expect(validateJsonSchemaText('{"type": "object", "properties": []}').ok).toBe(false);
    expect(validateJsonSchemaText('{"type": "object", "required": [123]}').ok).toBe(false);
  });
});
