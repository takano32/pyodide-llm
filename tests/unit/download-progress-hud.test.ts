// tests/unit/download-progress-hud.test.ts (T1307): download MB/s speed, ETA, and stall handling
import { describe, expect, it } from "vitest";
import { progressLine } from "../../src/page/lines.ts";
import {
  STILL_MS,
  advanced,
  formatEta,
  formatSpeedMb,
  leftSaid,
  secondsLeft,
  speedBytesPerSecond,
} from "../../src/page/remaining.ts";

describe("T1307 model download progress HUD (MB/s + ETA)", () => {
  it("computes smoothed MB/s and ETA after warmup and suppresses them when stalled", () => {
    const total = 100_000_000; // 100 MB
    let state = advanced(undefined, 0, 0);
    state = advanced(state, 20_000_000, 4000); // 5 MB/s over 4s

    const speed = speedBytesPerSecond(state, 4000);
    expect(speed).toBeDefined();
    expect(formatSpeedMb(speed)).toBe("5.0 MB/s");

    const etaSec = secondsLeft(state, total, 4000);
    expect(etaSec).toBeCloseTo(16, 1);
    expect(formatEta(etaSec)).toBe("16s");
    expect(leftSaid(etaSec)).toContain("15 s left");

    const line = progressLine({
      name: "Qwen3.5-0.8B",
      received: 20_000_000,
      total,
      perSecond: speed,
    });
    expect(line).toContain("20.0 / 100.0 MB");
    expect(line).toContain("5.0 MB/s");

    // After STILL_MS with no new bytes, both speed and ETA drop cleanly
    expect(speedBytesPerSecond(state, 4000 + STILL_MS)).toBeUndefined();
    expect(secondsLeft(state, total, 4000 + STILL_MS)).toBeUndefined();
  });

  it("formats multi-minute ETA cleanly and handles invalid inputs", () => {
    expect(formatEta(130)).toBe("2m 10s");
    expect(formatEta(65)).toBe("1m 05s");
    expect(formatEta(0)).toBe("");
    expect(formatEta(undefined)).toBe("");
    expect(formatSpeedMb(0)).toBe("");
    expect(formatSpeedMb(undefined)).toBe("");
  });
});
