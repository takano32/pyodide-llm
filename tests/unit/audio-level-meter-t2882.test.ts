// T2882: Unit tests for audio recording level meter and silence/muted-mic detection.

import { describe, expect, it } from "vitest";
import {
  computeAudioLevel,
  createAudioLevelMeter,
  DEFAULT_SILENCE_CONSECUTIVE_FRAMES,
  detectSilenceOrMute,
} from "../../src/page/audio.ts";

describe("computeAudioLevel (T2882)", () => {
  it("returns zeroed floor metrics for empty or all-zero samples", () => {
    expect(computeAudioLevel(new Float32Array(0))).toEqual({
      rms: 0,
      peak: 0,
      dbfs: -120,
      normalizedPercent: 0,
      clipping: false,
    });

    expect(computeAudioLevel(new Float32Array(256))).toEqual({
      rms: 0,
      peak: 0,
      dbfs: -120,
      normalizedPercent: 0,
      clipping: false,
    });
  });

  it("computes accurate RMS, peak, dBFS, and normalized percentage for a sine wave", () => {
    const n = 1024;
    const amp = 0.5;
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      samples[i] = amp * Math.sin((2 * Math.PI * 8 * i) / n);
    }

    const level = computeAudioLevel(samples);
    expect(level.rms).toBeCloseTo(amp / Math.SQRT2, 3);
    expect(level.peak).toBeCloseTo(amp, 3);
    expect(level.dbfs).toBeCloseTo(20 * Math.log10(amp / Math.SQRT2), 1);
    expect(level.normalizedPercent).toBeGreaterThan(75);
    expect(level.normalizedPercent).toBeLessThanOrEqual(100);
    expect(level.clipping).toBe(false);
  });

  it("flags clipping and clamps non-finite or out-of-range samples safely", () => {
    const samples = new Float32Array([0.99, -1.0, Number.NaN, Number.POSITIVE_INFINITY]);
    const level = computeAudioLevel(samples);
    expect(level.clipping).toBe(true);
    expect(level.peak).toBe(1);
    expect(Number.isFinite(level.rms)).toBe(true);
    expect(level.normalizedPercent).toBeGreaterThan(0);
    expect(level.normalizedPercent).toBeLessThanOrEqual(100);
  });
});

describe("detectSilenceOrMute (T2882)", () => {
  it("reports active before reaching the consecutive silent frame threshold", () => {
    const shortSilence = Array.from({ length: DEFAULT_SILENCE_CONSECUTIVE_FRAMES - 1 }, () => 0);
    const res = detectSilenceOrMute(shortSilence);
    expect(res).toEqual({
      status: "active",
      isSilent: false,
      isMuted: false,
      consecutiveSilentFrames: DEFAULT_SILENCE_CONSECUTIVE_FRAMES - 1,
      warningMessage: "",
    });
  });

  it("detects a muted microphone when trailing frames are near-zero", () => {
    const muted = Array.from({ length: DEFAULT_SILENCE_CONSECUTIVE_FRAMES }, () => 0);
    const res = detectSilenceOrMute(muted);
    expect(res.status).toBe("muted");
    expect(res.isSilent).toBe(true);
    expect(res.isMuted).toBe(true);
    expect(res.consecutiveSilentFrames).toBe(DEFAULT_SILENCE_CONSECUTIVE_FRAMES);
    expect(res.warningMessage.toLowerCase()).toContain("muted");
  });

  it("detects low-level silence distinct from complete mute", () => {
    const quiet = Array.from({ length: DEFAULT_SILENCE_CONSECUTIVE_FRAMES }, () => 0.002);
    const res = detectSilenceOrMute(quiet);
    expect(res.status).toBe("silent");
    expect(res.isSilent).toBe(true);
    expect(res.isMuted).toBe(false);
    expect(res.warningMessage.toLowerCase()).toContain("low");
  });

  it("resets consecutive silent streak when active speech resumes", () => {
    const history = [
      ...Array.from({ length: 20 }, () => 0),
      0.08,
      0,
      0,
    ];
    const res = detectSilenceOrMute(history);
    expect(res.status).toBe("active");
    expect(res.isSilent).toBe(false);
    expect(res.isMuted).toBe(false);
    expect(res.consecutiveSilentFrames).toBe(2);
    expect(res.warningMessage).toBe("");
  });
});

describe("createAudioLevelMeter (T2882)", () => {
  it("tracks rolling RMS history, transitions active <-> muted, and resets cleanly", () => {
    const meter = createAudioLevelMeter({
      minConsecutiveFrames: 3,
      maxHistory: 5,
    });

    const silentFrame = new Float32Array(64);
    const loudFrame = new Float32Array(64).fill(0.2);

    expect(meter.pushSamples(silentFrame).detection.status).toBe("active");
    expect(meter.pushSamples(silentFrame).detection.status).toBe("active");
    const third = meter.pushSamples(silentFrame);
    expect(third.detection.status).toBe("muted");
    expect(third.detection.isMuted).toBe(true);

    // Speech immediately clears mute/silence warning
    const recovered = meter.pushSamples(loudFrame);
    expect(recovered.level.normalizedPercent).toBeGreaterThan(50);
    expect(recovered.detection.status).toBe("active");
    expect(recovered.detection.warningMessage).toBe("");

    // History is bounded by maxHistory
    for (let i = 0; i < 6; i += 1) {
      meter.pushSamples(silentFrame);
    }
    expect(meter.getHistory().length).toBe(5);
    expect(meter.getLastDetection().status).toBe("muted");

    meter.reset();
    expect(meter.getHistory()).toEqual([]);
    expect(meter.getLastDetection().status).toBe("active");
  });
});
