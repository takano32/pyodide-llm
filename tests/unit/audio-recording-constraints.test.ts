// T1257: Verify echoCancellation / noiseSuppression / autoGainControl toggles and ASR signal quality evaluation.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  AUDIO_CAPTURE_PRESETS,
  buildMediaAudioConstraints,
  evaluateAsrSignalQuality,
  getAudioCaptureConstraints,
  setAudioCaptureConstraints,
  setAudioCaptureProfile,
} from "../../src/page/audio.ts";

function makeFakeStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
    removeItem: (k: string) => {
      store.delete(k);
    },
    clear: () => store.clear(),
  };
}

describe("audio recording echoCancellation / noiseSuppression / AGC controls & ASR quality (T1257)", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("defaults to noisy_speech profile and persists individual constraint toggles", () => {
    vi.stubGlobal("localStorage", makeFakeStorage());
    setAudioCaptureProfile("noisy_speech");

    expect(getAudioCaptureConstraints()).toEqual(AUDIO_CAPTURE_PRESETS.noisy_speech);
    expect(buildMediaAudioConstraints()).toEqual({
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    });

    const updated = setAudioCaptureConstraints({ noiseSuppression: false, autoGainControl: false });
    expect(updated).toEqual({
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: false,
    });
    expect(getAudioCaptureConstraints()).toEqual(updated);

    const raw = setAudioCaptureProfile("studio_raw");
    expect(raw).toEqual({
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    });
    expect(buildMediaAudioConstraints(raw)).toEqual({
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    });
  });

  it("recommends studio_raw for clean high-SNR speech and noisy_speech for noisy or clipped recordings", () => {
    const sr = 16_000;
    const total = sr; // 1 second

    // Clean speech: 0.3s near-silence + 0.7s clean 440Hz tone at 0.35 amplitude
    const clean = new Float32Array(total);
    for (let i = Math.floor(sr * 0.3); i < total; i++) {
      clean[i] = 0.35 * Math.sin((2 * Math.PI * 440 * i) / sr);
    }
    const cleanReport = evaluateAsrSignalQuality(clean, sr);
    expect(cleanReport.estimatedSnrDb).toBeGreaterThan(20);
    expect(cleanReport.clippingRatio).toBe(0);
    expect(cleanReport.recommendedProfile).toBe("studio_raw");

    // Noisy speech: steady 0.15 background noise + 0.25 speech
    const noisy = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      const noise = ((i * 1103515245 + 12345) % 2000 - 1000) / 1000 * 0.15;
      const speech = i >= Math.floor(sr * 0.3) ? 0.25 * Math.sin((2 * Math.PI * 300 * i) / sr) : 0;
      noisy[i] = Math.max(-0.95, Math.min(0.95, noise + speech));
    }
    const noisyReport = evaluateAsrSignalQuality(noisy, sr);
    expect(noisyReport.estimatedSnrDb).toBeLessThan(15);
    expect(noisyReport.recommendedProfile).toBe("noisy_speech");

    // Clipped signal: triggers noisy_speech (AGC needed)
    const clipped = new Float32Array(total);
    for (let i = Math.floor(sr * 0.3); i < total; i++) {
      clipped[i] = i % 2 === 0 ? 1.0 : -1.0;
    }
    const clippedReport = evaluateAsrSignalQuality(clipped, sr);
    expect(clippedReport.clippingRatio).toBeGreaterThan(0.5);
    expect(clippedReport.recommendedProfile).toBe("noisy_speech");
  });
});
