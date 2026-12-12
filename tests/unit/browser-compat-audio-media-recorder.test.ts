// tests/unit/browser-compat-audio-media-recorder.test.ts (T2783):
// Cross-browser compatibility tests for MediaRecorder MIME negotiation & AudioContext.decodeAudioData.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  decodeAudioBlobToPcm,
  negotiateRecorderFormat,
  TARGET_AUDIO_SAMPLE_RATE,
} from "../../src/page/audio.ts";

let restoreAudioCtx: (() => void) | null = null;
afterEach(() => {
  restoreAudioCtx?.();
  restoreAudioCtx = null;
});

describe("Cross-browser MediaRecorder MIME negotiation & decodeAudioData (T2783)", () => {
  it("negotiates Chromium webm/opus, Safari mp4/m4a, Firefox ogg/opus, and empty fallback", () => {
    // Chromium
    expect(negotiateRecorderFormat((m) => m.startsWith("audio/webm"))).toEqual({
      mimeType: "audio/webm;codecs=opus",
      extension: ".webm",
      filename: "recording.webm",
    });
    // Safari / WebKit (no webm, supports mp4)
    expect(negotiateRecorderFormat((m) => m === "audio/mp4")).toEqual({
      mimeType: "audio/mp4",
      extension: ".m4a",
      filename: "recording.m4a",
    });
    // Firefox ogg-only fallback
    expect(negotiateRecorderFormat((m) => m === "audio/ogg;codecs=opus")).toEqual({
      mimeType: "audio/ogg;codecs=opus",
      extension: ".ogg",
      filename: "recording.ogg",
    });
    // Browser with no MediaRecorder.isTypeSupported match
    expect(negotiateRecorderFormat(() => false)).toEqual({
      mimeType: "",
      extension: ".webm",
      filename: "recording.webm",
    });
  });

  it("decodes stereo 48 kHz audio to mono 16 kHz Float32 PCM and always closes AudioContext", async () => {
    const closeSpy = vi.fn(async () => {});
    const decodeSpy = vi.fn(async (_buf: ArrayBuffer) => ({
      duration: 0.5,
      sampleRate: 48_000,
      numberOfChannels: 2,
      getChannelData: (ch: number) => {
        const arr = new Float32Array(24_000);
        arr.fill(ch === 0 ? 0.5 : -0.1);
        return arr;
      },
    }));

    const desc = Object.getOwnPropertyDescriptor(globalThis, "AudioContext");
    Object.defineProperty(globalThis, "AudioContext", {
      configurable: true,
      value: class FakeAudioContext {
        decodeAudioData = decodeSpy;
        close = closeSpy;
      },
    });
    restoreAudioCtx = () => {
      if (desc) Object.defineProperty(globalThis, "AudioContext", desc);
      else Reflect.deleteProperty(globalThis, "AudioContext");
    };

    const blob = new Blob([new Uint8Array([0x52, 0x49, 0x46, 0x46])], { type: "audio/wav" });
    const decoded = await decodeAudioBlobToPcm(blob, "sample.wav");

    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(closeSpy).toHaveBeenCalledTimes(1);
    expect(decoded.sampleRate).toBe(TARGET_AUDIO_SAMPLE_RATE);
    expect(decoded.pcm.length).toBe(8_000);
    // Stereo (0.5, -0.1) averaged to mono -> 0.2
    expect(decoded.pcm[0]).toBeCloseTo(0.2, 4);
    expect(decoded.peaks.length).toBeGreaterThan(0);
  });

  it("rejects audio exceeding max duration and still closes AudioContext", async () => {
    const closeSpy = vi.fn(async () => {});
    const desc = Object.getOwnPropertyDescriptor(globalThis, "AudioContext");
    Object.defineProperty(globalThis, "AudioContext", {
      configurable: true,
      value: class FakeAudioContext {
        decodeAudioData = async () => ({
          duration: 45,
          sampleRate: 16_000,
          numberOfChannels: 1,
          getChannelData: () => new Float32Array(16_000),
        });
        close = closeSpy;
      },
    });
    restoreAudioCtx = () => {
      if (desc) Object.defineProperty(globalThis, "AudioContext", desc);
      else Reflect.deleteProperty(globalThis, "AudioContext");
    };

    const blob = new Blob([new Uint8Array([1, 2, 3, 4])], { type: "audio/mp4" });
    await expect(decodeAudioBlobToPcm(blob, "too_long.m4a", 30)).rejects.toThrow();
    expect(closeSpy).toHaveBeenCalledTimes(1);
  });
});
