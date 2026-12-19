// src/page/audio-pcm.ts (T945.2, T1252, T3163.2.1):
// Audio file validation, mono mixdown, linear PCM resampling, waveform peaks, Web Audio decoding, and preview keydown logic.
import type { AudioInput } from "../runtime/contracts/messages.ts";
import { MAX_AUDIO_SECONDS, TARGET_AUDIO_SAMPLE_RATE } from "./audio-constraints.ts";
import { ALLOWED_AUDIO_EXTENSIONS, ALLOWED_AUDIO_MIME_PREFIXES } from "./audio-recorder.ts";

export type AudioValidationResult =
  | { ok: true }
  | { ok: false; code: "unsupported_format" | "invalid_duration" | "duration_exceeded"; error: string };

export function validateAudioFile(
  filename: string,
  mimeType: string,
  durationSeconds?: number,
  maxSeconds: number = MAX_AUDIO_SECONDS,
): AudioValidationResult {
  const lowerName = filename.trim().toLowerCase();
  const lowerMime = (mimeType.split(";")[0] ?? "").trim().toLowerCase();
  const extOk = ALLOWED_AUDIO_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const mimeOk = lowerMime.length > 0 && ALLOWED_AUDIO_MIME_PREFIXES.some((prefix) => lowerMime.startsWith(prefix));
  if (!extOk && !mimeOk) {
    return {
      ok: false,
      code: "unsupported_format",
      error: `Unsupported audio format (${filename || mimeType || "unknown"}). Supported: ${ALLOWED_AUDIO_EXTENSIONS.join(", ")}`,
    };
  }
  if (durationSeconds !== undefined) {
    if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) {
      return {
        ok: false,
        code: "invalid_duration",
        error: "Audio duration must be a positive finite number of seconds.",
      };
    }
    if (durationSeconds > maxSeconds) {
      return {
        ok: false,
        code: "duration_exceeded",
        error: `Audio duration ${durationSeconds.toFixed(1)}s exceeds the ${maxSeconds}s limit.`,
      };
    }
  }
  return { ok: true };
}

export function mixToMonoFloat32(channels: readonly Float32Array[]): Float32Array {
  if (channels.length === 0) return new Float32Array(0);
  const first = channels[0];
  if (!first) return new Float32Array(0);
  if (channels.length === 1) return new Float32Array(first);
  const length = first.length;
  const out = new Float32Array(length);
  const scale = 1 / channels.length;
  for (let i = 0; i < length; i += 1) {
    let sum = 0;
    for (let ch = 0; ch < channels.length; ch += 1) {
      const channel = channels[ch];
      if (channel) sum += channel[i] ?? 0;
    }
    out[i] = Math.max(-1, Math.min(1, sum * scale));
  }
  return out;
}

export function resamplePcmFloat32(
  pcm: Float32Array,
  fromRate: number,
  toRate: number = TARGET_AUDIO_SAMPLE_RATE,
): Float32Array {
  if (!Number.isFinite(fromRate) || fromRate <= 0 || !Number.isFinite(toRate) || toRate <= 0) {
    throw new Error(`Invalid audio sample rate: from=${fromRate}, to=${toRate}`);
  }
  if (pcm.length === 0) return new Float32Array(0);
  if (fromRate === toRate) return new Float32Array(pcm);
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLength);
  const lastIdx = pcm.length - 1;
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = pcm[Math.min(idx, lastIdx)] ?? 0;
    const s1 = pcm[Math.min(idx + 1, lastIdx)] ?? s0;
    out[i] = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
  }
  return out;
}

export function computeWaveformPeaks(pcm: Float32Array, bars: number = 36): number[] {
  if (pcm.length === 0 || bars <= 0) return [];
  const step = Math.max(1, Math.floor(pcm.length / bars));
  const peaks: number[] = [];
  let maxPeak = 0;
  for (let b = 0; b < bars; b += 1) {
    const start = b * step;
    const end = Math.min(pcm.length, start + step);
    let peak = 0;
    for (let i = start; i < end; i += 1) {
      const v = Math.abs(pcm[i] ?? 0);
      if (v > peak) peak = v;
    }
    peaks.push(peak);
    if (peak > maxPeak) maxPeak = peak;
  }
  if (maxPeak <= 1e-6) return peaks.map(() => 0.1);
  return peaks.map((p) => Math.max(0.1, Math.min(1, p / maxPeak)));
}

export interface DecodedAudioAttachment extends AudioInput {
  peaks: number[];
}

export async function decodeAudioBlobToPcm(
  blob: Blob,
  filename: string,
  maxSeconds: number = MAX_AUDIO_SECONDS,
  targetSampleRate: number = TARGET_AUDIO_SAMPLE_RATE,
): Promise<DecodedAudioAttachment> {
  const preCheck = validateAudioFile(filename, blob.type, undefined, maxSeconds);
  if (!preCheck.ok) {
    throw new Error(preCheck.error);
  }
  const AudioCtx = globalThis.AudioContext;
  if (typeof AudioCtx !== "function") {
    throw new Error("Web Audio API (AudioContext) is not available in this browser.");
  }
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new AudioCtx();
  try {
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const duration = audioBuffer.duration;
    const durCheck = validateAudioFile(filename, blob.type, duration, maxSeconds);
    if (!durCheck.ok) {
      throw new Error(durCheck.error);
    }
    const channels: Float32Array[] = [];
    for (let c = 0; c < audioBuffer.numberOfChannels; c += 1) {
      channels.push(audioBuffer.getChannelData(c));
    }
    const mono = mixToMonoFloat32(channels);
    const pcm = resamplePcmFloat32(mono, audioBuffer.sampleRate, targetSampleRate);
    return {
      pcm,
      sampleRate: targetSampleRate,
      duration,
      name: filename,
      peaks: computeWaveformPeaks(pcm),
    };
  } finally {
    await ctx.close();
  }
}

export interface AudioPreviewKeyAction {
  handled: boolean;
  action: "toggle" | "seek" | "none";
  playing: boolean;
  seekSec: number;
}

export const AUDIO_PREVIEW_MIN_TAP_PX = 44;
export const AUDIO_SEEK_STEP_SECONDS = 5;

export function handleAudioPreviewKeydown(
  key: string,
  currentTimeSec: number,
  durationSec: number,
  isPlaying: boolean,
): AudioPreviewKeyAction {
  const safeDuration = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;
  const clampedNow = Math.max(0, Math.min(safeDuration, Number.isFinite(currentTimeSec) ? currentTimeSec : 0));
  if (key === " " || key === "Spacebar" || key === "Enter") {
    return { handled: true, action: "toggle", playing: !isPlaying, seekSec: clampedNow };
  }
  if (key === "ArrowLeft") {
    return {
      handled: true,
      action: "seek",
      playing: isPlaying,
      seekSec: Math.max(0, clampedNow - AUDIO_SEEK_STEP_SECONDS),
    };
  }
  if (key === "ArrowRight") {
    return {
      handled: true,
      action: "seek",
      playing: isPlaying,
      seekSec: Math.min(safeDuration, clampedNow + AUDIO_SEEK_STEP_SECONDS),
    };
  }
  if (key === "Home") {
    return { handled: true, action: "seek", playing: isPlaying, seekSec: 0 };
  }
  if (key === "End") {
    return { handled: true, action: "seek", playing: isPlaying, seekSec: safeDuration };
  }
  return { handled: false, action: "none", playing: isPlaying, seekSec: clampedNow };
}
