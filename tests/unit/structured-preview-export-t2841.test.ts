// T2841: Unit tests for structured output table preview projection and RFC 4180 CSV / JSON export.

import { describe, expect, it } from "vitest";
import {
  escapeCsvCell,
  formatStructuredJsonExport,
  structuredResultToCsv,
  structuredResultToTableRows,
} from "../../src/page/json-schema-ui.ts";

describe("structured output table preview & CSV/JSON export (T2841)", () => {
  it("projects table_extraction preset payloads with title, columns, and normalized rows", () => {
    const payload = {
      title: "Quarterly Results",
      columns: ["Quarter", "Revenue", "Notes"],
      rows: [
        ["Q1", 1200, "Strong launch"],
        ["Q2", 1450],
      ],
    };

    expect(structuredResultToTableRows(payload)).toEqual({
      title: "Quarterly Results",
      columns: ["Quarter", "Revenue", "Notes"],
      rows: [
        ["Q1", "1200", "Strong launch"],
        ["Q2", "1450", ""],
      ],
    });
  });

  it("projects arrays of objects with heterogeneous keys in first-seen column order", () => {
    const data = [
      { id: 1, name: "Alpha", active: true },
      { id: 2, name: "Beta", tags: ["fast", "local"], extra: null },
    ];

    expect(structuredResultToTableRows(data)).toEqual({
      columns: ["id", "name", "active", "tags", "extra"],
      rows: [
        ["1", "Alpha", "true", "", ""],
        ["2", "Beta", "", '["fast","local"]', ""],
      ],
    });
  });

  it("projects single objects, primitive arrays, raw JSON strings, and empty inputs cleanly", () => {
    expect(structuredResultToTableRows({ label: "positive", confidence: 0.92 })).toEqual({
      columns: ["label", "confidence"],
      rows: [["positive", "0.92"]],
    });

    expect(structuredResultToTableRows(JSON.stringify([{ a: 1, b: "two" }]))).toEqual({
      columns: ["a", "b"],
      rows: [["1", "two"]],
    });

    expect(structuredResultToTableRows(["one", "two"])).toEqual({
      columns: ["value"],
      rows: [["one"], ["two"]],
    });

    expect(structuredResultToTableRows([])).toEqual({ columns: [], rows: [] });
    expect(structuredResultToTableRows({})).toEqual({ columns: [], rows: [] });
  });

  it("escapes CSV cells strictly per RFC 4180 and formats CRLF CSV output", () => {
    expect(escapeCsvCell("plain")).toBe("plain");
    expect(escapeCsvCell("hello, world")).toBe('"hello, world"');
    expect(escapeCsvCell('say "hi"')).toBe('"say ""hi"""');
    expect(escapeCsvCell("line1\nline2")).toBe('"line1\nline2"');
    expect(escapeCsvCell("cr\rhere")).toBe('"cr\rhere"');

    const csv = structuredResultToCsv([
      { item: 'Widget "A"', price: "1,200", note: "line1\nline2" },
      { item: "Widget B", price: "500", note: "ok" },
    ]);

    expect(csv).toBe(
      [
        "item,price,note",
        '"Widget ""A""","1,200","line1\nline2"',
        "Widget B,500,ok",
      ].join("\r\n"),
    );

    expect(structuredResultToCsv([])).toBe("");
  });

  it("formats pretty-printed JSON exports deterministically for objects and raw JSON strings", () => {
    const obj = { summary: "Done", key_points: ["fast", "offline"] };
    const fromObj = formatStructuredJsonExport(obj);
    const fromJsonString = formatStructuredJsonExport(JSON.stringify(obj));

    expect(fromObj).toBe(`${JSON.stringify(obj, null, 2)}\n`);
    expect(fromJsonString).toBe(fromObj);
    expect(formatStructuredJsonExport(undefined)).toBe("");
  });
});
