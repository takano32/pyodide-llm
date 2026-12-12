import { describe, expect, it } from "vitest";
import { DEFAULT_MODEL } from "../../src/models.ts";
import {
  askedFirst,
  CELLULAR_WARN_BYTES,
  cellularDownloadWarning,
  isMeteredOrSlowConnection,
} from "../../src/page/choosing.ts";

describe("T1003: mobile cellular / Save-Data model download confirmation", () => {
  it("detects Save-Data, cellular type, and slow effectiveType links", () => {
    expect(isMeteredOrSlowConnection({ saveData: true })).toBe(true);
    expect(isMeteredOrSlowConnection({ type: "cellular", effectiveType: "4g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "3g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "2g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "slow-2g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ type: "wifi", effectiveType: "4g", saveData: false })).toBe(false);
    expect(isMeteredOrSlowConnection(undefined)).toBe(false);
  });

  it("warns on uncached large downloads over metered/slow links and skips cached or small ones", () => {
    const warn = cellularDownloadWarning("TestModel", 379 * 1024 * 1024, { saveData: true });
    expect(warn).toContain("379 MB");
    expect(warn).toContain("Data Saver");
    expect(cellularDownloadWarning("TinyModel", CELLULAR_WARN_BYTES - 1, { saveData: true })).toBeUndefined();
    expect(cellularDownloadWarning("TestModel", 379 * 1024 * 1024, { type: "wifi", effectiveType: "4g" })).toBeUndefined();
  });

  it("integrates cellular warning into askedFirst unless model is already kept", () => {
    const model = { ...DEFAULT_MODEL, download: 379 * 1024 * 1024 };
    const uncached = askedFirst(model, false, 8, true, { type: "cellular", effectiveType: "4g" });
    expect(uncached).toContain("cellular");
    expect(uncached).toContain("Go on?");
    const cached = askedFirst(model, true, 8, true, { type: "cellular", effectiveType: "4g" });
    expect(cached).toBeUndefined();
  });
});
