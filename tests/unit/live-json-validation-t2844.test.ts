// T2844: Unit tests for streaming partial JSON live validation and 100% conformance badge states.

import { describe, expect, it } from "vitest";
import {
  formatLiveValidationBadge,
  JSON_SCHEMA_PRESETS,
  validateStreamingJson,
} from "../../src/page/json-schema-ui.ts";

describe("live streaming JSON validation & completion badge (T2844)", () => {
  it("tracks streaming progress, bracket depth, and 100% valid JSON badge without schema", () => {
    const empty = validateStreamingJson("   ");
    expect(empty.state).toBe("streaming");
    expect(empty.bracketDepth).toBe(0);
    expect(empty.completePercent).toBe(0);
    expect(formatLiveValidationBadge(empty).tone).toBe("neutral");

    const openObj = validateStreamingJson('{"items": [1, ');
    expect(openObj.state).toBe("streaming");
    expect(openObj.bracketDepth).toBe(2);
    expect(openObj.completePercent).toBeGreaterThan(0);
    expect(openObj.completePercent).toBeLessThan(100);
    expect(openObj.badgeLabel).toContain("Streaming JSON");

    const closed = validateStreamingJson('{"items": [1, 2]}');
    expect(closed).toEqual({
      state: "valid",
      bracketDepth: 0,
      completePercent: 100,
      badgeLabel: "100% Valid JSON",
    });
    expect(formatLiveValidationBadge(closed)).toEqual({
      text: "100% Valid JSON",
      tone: "success",
    });
  });

  it("validates partial and complete JSON against a JSON Schema and emits 100% Schema Valid badge", () => {
    const schema = JSON_SCHEMA_PRESETS.classification.schema;
    expect(schema).not.toBeNull();

    const partial1 = validateStreamingJson('{"label": "positive"', schema);
    expect(partial1.state).toBe("streaming");
    expect(partial1.bracketDepth).toBe(1);

    const partial2 = validateStreamingJson('{"label": "positive", "confidence": 0.9', schema);
    expect(partial2.state).toBe("streaming");
    expect(partial2.completePercent).toBeGreaterThanOrEqual(partial1.completePercent);

    const validFull = validateStreamingJson(
      '{"label": "positive", "confidence": 0.95, "rationale": "Clear"}',
      schema,
      { isComplete: true },
    );
    expect(validFull).toEqual({
      state: "valid",
      bracketDepth: 0,
      completePercent: 100,
      badgeLabel: "100% Schema Valid",
    });
    expect(formatLiveValidationBadge(validFull).tone).toBe("success");
  });

  it("ignores brackets inside string literals and handles escaped quotes while streaming", () => {
    const partial = validateStreamingJson('{"note": "escaped \\" } ] brace inside string"');
    expect(partial.state).toBe("streaming");
    expect(partial.bracketDepth).toBe(1);

    const complete = validateStreamingJson('{"note": "escaped \\" } ] brace inside string"}');
    expect(complete.state).toBe("valid");
    expect(complete.bracketDepth).toBe(0);
    expect(complete.completePercent).toBe(100);
  });

  it("detects bracket mismatches, invalid syntax, truncated streams, and schema violations", () => {
    const mismatch = validateStreamingJson('{"a": [1, 2}');
    expect(mismatch.state).toBe("invalid");
    expect(mismatch.badgeLabel).toBe("Invalid JSON");
    expect(formatLiveValidationBadge(mismatch).tone).toBe("error");

    const truncated = validateStreamingJson('{"a": 1', null, { isComplete: true });
    expect(truncated.state).toBe("invalid");
    expect(truncated.badgeLabel).toBe("Incomplete JSON");

    const schema = JSON_SCHEMA_PRESETS.classification.schema;
    const outOfRange = validateStreamingJson(
      '{"label": "positive", "confidence": 1.5}',
      schema,
      { isComplete: true },
    );
    expect(outOfRange.state).toBe("invalid");
    expect(outOfRange.badgeLabel).toBe("Schema mismatch");
    expect(outOfRange.error).toContain("<= 1");

    const unexpectedProp = validateStreamingJson(
      '{"label": "positive", "confidence": 0.8, "extra": true}',
      schema,
      { isComplete: true },
    );
    expect(unexpectedProp.state).toBe("invalid");
    expect(unexpectedProp.error).toContain("unexpected property");

    const missingReq = validateStreamingJson('{"label": "positive"}', schema, {
      isComplete: true,
    });
    expect(missingReq.state).toBe("invalid");
    expect(missingReq.error).toContain('missing required property "confidence"');
  });
});
