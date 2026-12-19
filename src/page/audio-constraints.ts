// src/page/audio-constraints.ts (T1257, T3163.2.1):
// Microphone capture preprocessing constraints, localStorage persistence, and ASR signal quality evaluation.

export const MAX_AUDIO_SECONDS = 30;
export const TARGET_AUDIO_SAMPLE_RATE = 16_000;

/** T1257: Configurable microphone preprocessing constraints for ASR accuracy in noisy vs quiet environments. */
export interface AudioCaptureConstraints {
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
}

export type AudioCaptureProfile = "noisy_speech" | "studio_raw";

export const AUDIO_CAPTURE_PRESETS: Record<AudioCaptureProfile, AudioCaptureConstraints> = {
  noisy_speech: {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  },
  studio_raw: {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  },
};

const AUDIO_CONSTRAINTS_STORAGE_KEY = "pyodide-llm:audio-capture-constraints";

let activeCaptureConstraints: AudioCaptureConstraints = { ...AUDIO_CAPTURE_PRESETS.noisy_speech };

function loadStoredCaptureConstraints(): AudioCaptureConstraints {
  if (typeof localStorage === "undefined") return { ...activeCaptureConstraints };
  try {
    const raw = localStorage.getItem(AUDIO_CONSTRAINTS_STORAGE_KEY);
    if (!raw) return { ...activeCaptureConstraints };
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null) return { ...activeCaptureConstraints };
    const rec = parsed;
    return {
      echoCancellation:
        "echoCancellation" in rec && typeof rec.echoCancellation === "boolean"
          ? rec.echoCancellation
          : activeCaptureConstraints.echoCancellation,
      noiseSuppression:
        "noiseSuppression" in rec && typeof rec.noiseSuppression === "boolean"
          ? rec.noiseSuppression
          : activeCaptureConstraints.noiseSuppression,
      autoGainControl:
        "autoGainControl" in rec && typeof rec.autoGainControl === "boolean"
          ? rec.autoGainControl
          : activeCaptureConstraints.autoGainControl,
    };
  } catch (err) {
    console.warn("[audio] failed to read stored capture constraints", err);
    return { ...activeCaptureConstraints };
  }
}

export function getAudioCaptureConstraints(): AudioCaptureConstraints {
  activeCaptureConstraints = loadStoredCaptureConstraints();
  return { ...activeCaptureConstraints };
}

export function setAudioCaptureConstraints(
  patch: Partial<AudioCaptureConstraints>,
): AudioCaptureConstraints {
  const current = getAudioCaptureConstraints();
  const next: AudioCaptureConstraints = {
    echoCancellation: patch.echoCancellation ?? current.echoCancellation,
    noiseSuppression: patch.noiseSuppression ?? current.noiseSuppression,
    autoGainControl: patch.autoGainControl ?? current.autoGainControl,
  };
  activeCaptureConstraints = next;
  if (typeof localStorage !== "undefined") {
    try {
      localStorage.setItem(AUDIO_CONSTRAINTS_STORAGE_KEY, JSON.stringify(next));
    } catch (err) {
      console.warn("[audio] failed to persist capture constraints", err);
    }
  }
  return { ...next };
}

export function setAudioCaptureProfile(profile: AudioCaptureProfile): AudioCaptureConstraints {
  return setAudioCaptureConstraints(AUDIO_CAPTURE_PRESETS[profile]);
}

export function buildMediaAudioConstraints(
  opts: AudioCaptureConstraints = getAudioCaptureConstraints(),
): MediaTrackConstraints {
  return {
    echoCancellation: opts.echoCancellation,
    noiseSuppression: opts.noiseSuppression,
    autoGainControl: opts.autoGainControl,
    channelCount: 1,
  };
}

export interface AsrSignalQualityReport {
  rms: number;
  noiseFloorRms: number;
  estimatedSnrDb: number;
  clippingRatio: number;
  recommendedProfile: AudioCaptureProfile;
}

/** T1257: Evaluate recorded 16kHz PCM signal quality to guide echoCancellation/noiseSuppression/AGC choice. */
export function evaluateAsrSignalQuality(
  samples: Float32Array,
  sampleRate = TARGET_AUDIO_SAMPLE_RATE,
): AsrSignalQualityReport {
  if (samples.length === 0) {
    return {
      rms: 0,
      noiseFloorRms: 0,
      estimatedSnrDb: 0,
      clippingRatio: 0,
      recommendedProfile: "noisy_speech",
    };
  }
  let sumSq = 0;
  let clipped = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] ?? 0;
    sumSq += v * v;
    if (Math.abs(v) >= 0.98) clipped += 1;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  const clippingRatio = clipped / samples.length;

  const frameSize = Math.max(1, Math.floor(sampleRate * 0.02));
  const frameRms: number[] = [];
  for (let off = 0; off < samples.length; off += frameSize) {
    const end = Math.min(samples.length, off + frameSize);
    let fSq = 0;
    for (let i = off; i < end; i++) {
      const v = samples[i] ?? 0;
      fSq += v * v;
    }
    frameRms.push(Math.sqrt(fSq / Math.max(1, end - off)));
  }
  frameRms.sort((a, b) => a - b);
  const p20Idx = Math.min(frameRms.length - 1, Math.floor(frameRms.length * 0.2));
  const p90Idx = Math.min(frameRms.length - 1, Math.floor(frameRms.length * 0.9));
  const noiseFloorRms = frameRms[p20Idx] ?? 0;
  const speechRms = frameRms[p90Idx] ?? rms;
  const estimatedSnrDb =
    noiseFloorRms <= 1e-6
      ? speechRms > 1e-4
        ? 40
        : 0
      : 20 * Math.log10(Math.max(speechRms, 1e-6) / noiseFloorRms);

  const recommendedProfile: AudioCaptureProfile =
    estimatedSnrDb < 15 || clippingRatio > 0.01 ? "noisy_speech" : "studio_raw";

  return {
    rms,
    noiseFloorRms,
    estimatedSnrDb,
    clippingRatio,
    recommendedProfile,
  };
}
