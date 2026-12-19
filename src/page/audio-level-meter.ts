// src/page/audio-level-meter.ts (T2882, T3163.2.1):
// Real-time microphone RMS/peak/dBFS level metering and silence/mute detection.

export const DEFAULT_SILENCE_RMS_THRESHOLD = 0.005;
export const DEFAULT_MUTE_PEAK_THRESHOLD = 1e-4;
export const DEFAULT_SILENCE_CONSECUTIVE_FRAMES = 15;

export interface AudioLevelMetrics {
  rms: number;
  peak: number;
  dbfs: number;
  normalizedPercent: number;
  clipping: boolean;
}

export function computeAudioLevel(samples: Float32Array): AudioLevelMetrics {
  if (samples.length === 0) {
    return {
      rms: 0,
      peak: 0,
      dbfs: -120,
      normalizedPercent: 0,
      clipping: false,
    };
  }
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const raw = samples[i] ?? 0;
    const v = Number.isFinite(raw) ? raw : 0;
    const abs = Math.abs(v);
    sumSq += v * v;
    if (abs > peak) peak = abs;
  }
  const rms = Math.min(1, Math.sqrt(sumSq / samples.length));
  const clampedPeak = Math.min(1, peak);
  const dbfs = rms <= 1e-6 ? -120 : Math.max(-120, 20 * Math.log10(rms));
  const normalizedPercent =
    rms <= 1e-6 ? 0 : Math.max(0, Math.min(100, Math.round(((dbfs + 60) / 60) * 100)));
  return {
    rms,
    peak: clampedPeak,
    dbfs,
    normalizedPercent,
    clipping: clampedPeak >= 0.98,
  };
}

export type SilenceOrMuteStatus = "active" | "silent" | "muted";

export interface SilenceOrMuteDetection {
  status: SilenceOrMuteStatus;
  isSilent: boolean;
  isMuted: boolean;
  consecutiveSilentFrames: number;
  warningMessage: string;
}

export interface SilenceDetectionOptions {
  silenceThreshold?: number;
  muteThreshold?: number;
  minConsecutiveFrames?: number;
}

export function detectSilenceOrMute(
  rmsHistory: readonly number[],
  options: SilenceDetectionOptions = {},
): SilenceOrMuteDetection {
  const silenceThreshold = options.silenceThreshold ?? DEFAULT_SILENCE_RMS_THRESHOLD;
  const muteThreshold = options.muteThreshold ?? DEFAULT_MUTE_PEAK_THRESHOLD;
  const minConsecutiveFrames = Math.max(
    1,
    Math.floor(options.minConsecutiveFrames ?? DEFAULT_SILENCE_CONSECUTIVE_FRAMES),
  );

  let consecutiveSilentFrames = 0;
  let allMuted = true;
  for (let i = rmsHistory.length - 1; i >= 0; i -= 1) {
    const raw = rmsHistory[i] ?? 0;
    const val = Number.isFinite(raw) && raw > 0 ? raw : 0;
    if (val > silenceThreshold) {
      break;
    }
    consecutiveSilentFrames += 1;
    if (val > muteThreshold) {
      allMuted = false;
    }
  }

  if (consecutiveSilentFrames < minConsecutiveFrames) {
    return {
      status: "active",
      isSilent: false,
      isMuted: false,
      consecutiveSilentFrames,
      warningMessage: "",
    };
  }

  if (allMuted) {
    return {
      status: "muted",
      isSilent: true,
      isMuted: true,
      consecutiveSilentFrames,
      warningMessage: "No audio signal detected — microphone may be muted or disconnected.",
    };
  }

  return {
    status: "silent",
    isSilent: true,
    isMuted: false,
    consecutiveSilentFrames,
    warningMessage: "Very low microphone input detected — check if your mic is muted or speak closer.",
  };
}

export interface AudioLevelMeterController {
  pushSamples(samples: Float32Array): { level: AudioLevelMetrics; detection: SilenceOrMuteDetection };
  reset(): void;
  getHistory(): readonly number[];
  getLastDetection(): SilenceOrMuteDetection;
}

export function createAudioLevelMeter(
  options: SilenceDetectionOptions & { maxHistory?: number } = {},
): AudioLevelMeterController {
  const maxHistory = Math.max(1, Math.floor(options.maxHistory ?? 60));
  const history: number[] = [];
  let lastDetection: SilenceOrMuteDetection = detectSilenceOrMute(history, options);

  return {
    pushSamples(samples: Float32Array) {
      const level = computeAudioLevel(samples);
      history.push(level.rms);
      if (history.length > maxHistory) {
        history.shift();
      }
      lastDetection = detectSilenceOrMute(history, options);
      return { level, detection: lastDetection };
    },
    reset() {
      history.length = 0;
      lastDetection = detectSilenceOrMute(history, options);
    },
    getHistory: () => [...history],
    getLastDetection: () => lastDetection,
  };
}
