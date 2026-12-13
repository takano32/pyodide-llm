// T2840: Unit tests for JSON Schema inference from sample JSON and TypeScript definitions.

import { describe, expect, it } from "vitest";
import {
  inferJsonSchemaFromSample,
  validateJsonSchemaText,
} from "../../src/page/json-schema-ui.ts";

describe("inferJsonSchemaFromSample (T2840)", () => {
  it("infers a valid JSON Schema from a nested sample JSON object", () => {
    const sample = JSON.stringify({
      id: 42,
      score: 0.95,
      title: "Report",
      published: true,
      tags: ["rag", "webgpu"],
      note: null,
      meta: {
        author: "alice",
        version: 1,
      },
    });

    const res = inferJsonSchemaFromSample(sample);
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    expect(res.source).toBe("json");
    expect(res.schema).toEqual({
      type: "object",
      properties: {
        id: { type: "integer" },
        score: { type: "number" },
        title: { type: "string" },
        published: { type: "boolean" },
        tags: { type: "array", items: { type: "string" } },
        note: { type: "null" },
        meta: {
          type: "object",
          properties: {
            author: { type: "string" },
            version: { type: "integer" },
          },
          required: ["author", "version"],
          additionalProperties: false,
        },
      },
      required: ["id", "score", "title", "published", "tags", "note", "meta"],
      additionalProperties: false,
    });

    const validation = validateJsonSchemaText(JSON.stringify(res.schema));
    expect(validation.ok).toBe(true);
  });

  it("merges array-of-objects schemas and marks partially present keys optional", () => {
    const sample = JSON.stringify([
      { id: 1, name: "Alpha", note: "first" },
      { id: 2, name: "Beta", count: 3.5 },
    ]);

    const res = inferJsonSchemaFromSample(sample);
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    expect(res.source).toBe("json");
    expect(res.schema).toEqual({
      type: "array",
      items: {
        type: "object",
        properties: {
          id: { type: "integer" },
          name: { type: "string" },
          note: { type: "string" },
          count: { type: "number" },
        },
        required: ["id", "name"],
        additionalProperties: false,
      },
    });
  });

  it("handles empty arrays and mixed primitive arrays in JSON", () => {
    const emptyRes = inferJsonSchemaFromSample("[]");
    expect(emptyRes).toEqual({
      ok: true,
      source: "json",
      schema: { type: "array", items: {} },
    });

    const mixedRes = inferJsonSchemaFromSample('[1, "two", true]');
    expect(mixedRes).toEqual({
      ok: true,
      source: "json",
      schema: {
        type: "array",
        items: { type: ["integer", "string", "boolean"] },
      },
    });
  });

  it("infers JSON Schema from a TypeScript interface with optional fields, unions, and arrays", () => {
    const tsInput = `
      // User record for structured output
      export interface UserProfile {
        id: number;
        name: string;
        email?: string | null;
        role: "admin" | "member" | "guest";
        tags: string[];
        scores: Array<number>;
        settings: {
          darkMode: boolean;
          fontSize?: number;
        };
      }
    `;

    const res = inferJsonSchemaFromSample(tsInput);
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    expect(res.source).toBe("typescript");
    expect(res.schema).toEqual({
      type: "object",
      properties: {
        id: { type: "number" },
        name: { type: "string" },
        email: { type: ["string", "null"] },
        role: { type: "string", enum: ["admin", "member", "guest"] },
        tags: { type: "array", items: { type: "string" } },
        scores: { type: "array", items: { type: "number" } },
        settings: {
          type: "object",
          properties: {
            darkMode: { type: "boolean" },
            fontSize: { type: "number" },
          },
          required: ["darkMode"],
          additionalProperties: false,
        },
      },
      required: ["id", "name", "role", "tags", "scores", "settings"],
      additionalProperties: false,
    });

    const validation = validateJsonSchemaText(JSON.stringify(res.schema));
    expect(validation.ok).toBe(true);
  });

  it("resolves referenced local TypeScript interfaces/types, Record, and Date", () => {
    const tsInput = `
      interface Address {
        city: string;
        postalCode?: string;
      }

      export type OrderSummary = {
        orderId: string;
        createdAt: Date;
        shipping: Address;
        metrics: Record<string, number>;
      };
    `;

    const res = inferJsonSchemaFromSample(tsInput);
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    expect(res.source).toBe("typescript");
    expect(res.schema).toEqual({
      type: "object",
      properties: {
        orderId: { type: "string" },
        createdAt: { type: "string", format: "date-time" },
        shipping: {
          type: "object",
          properties: {
            city: { type: "string" },
            postalCode: { type: "string" },
          },
          required: ["city"],
          additionalProperties: false,
        },
        metrics: {
          type: "object",
          additionalProperties: { type: "number" },
        },
      },
      required: ["orderId", "createdAt", "shipping", "metrics"],
      additionalProperties: false,
    });
  });

  it("returns deterministic errors for empty or malformed inputs", () => {
    const emptyRes = inferJsonSchemaFromSample("   \n  ");
    expect(emptyRes.ok).toBe(false);

    const unclosedRes = inferJsonSchemaFromSample("interface Broken { a: string");
    expect(unclosedRes.ok).toBe(false);

    const garbageRes = inferJsonSchemaFromSample("not valid json or typescript !!!");
    expect(garbageRes.ok).toBe(false);
  });

  it("produces deterministic output across repeated calls", () => {
    const tsInput = "type Item = { id: number; labels: string[]; active?: boolean };";
    const first = inferJsonSchemaFromSample(tsInput);
    const second = inferJsonSchemaFromSample(tsInput);
    expect(first).toEqual(second);
  });
});
