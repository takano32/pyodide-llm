import { describe, expect, it } from "vitest";
import { AMBIENT, AMBIENT_LIST, auditAmbientUsage } from "../types.ts";

describe("T1427 AMBIENT periodic audit contract", () => {
  it("keeps AMBIENT_LIST sorted, duplicate-free, and within ceiling", () => {
    const sorted = [...AMBIENT_LIST].sort();
    expect([...AMBIENT_LIST]).toEqual(sorted);
    expect(AMBIENT.size).toBe(AMBIENT_LIST.length);
    expect(AMBIENT.size).toBeLessThanOrEqual(61);
  });

  it("has zero unused ambient entries and zero unlisted ambient references in src/runtime", () => {
    const audit = auditAmbientUsage();
    expect(audit.unused).toEqual([]);
    expect(audit.unknown).toEqual([]);
  });
});
