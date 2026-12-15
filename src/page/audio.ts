// src/page/audio.ts (T945.2, T1235, T1236): Thin Web Audio API + MediaRecorder glue for native audio input
// (Safari/Chrome MIME negotiation, 16kHz Float32 PCM decoding, 30s duration cap, mic lifecycle & track cleanup).
import type { AudioInput } from "../runtime/contracts/messages.ts";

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
export const PREFERRED_RECORDER_MIMES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4",
  "audio/ogg;codecs=opus",
] as const;
export const ALLOWED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".webm", ".ogg", ".flac", ".m4a"] as const;
export const ALLOWED_AUDIO_MIME_PREFIXES = [
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/mpeg",
  "audio/mp3",
  "audio/webm",
  "audio/ogg",
  "audio/flac",
  "audio/mp4",
  "audio/x-m4a",
] as const;

export interface NegotiatedRecorderFormat {
  mimeType: string;
  extension: string;
  filename: string;
}

export function extensionForAudioMime(mimeType: string): string {
  const base = (mimeType.split(";")[0] ?? "").trim().toLowerCase();
  if (base === "audio/mp4" || base === "audio/x-m4a") return ".m4a";
  if (base === "audio/ogg") return ".ogg";
  if (base === "audio/wav" || base === "audio/x-wav" || base === "audio/wave") return ".wav";
  if (base === "audio/mpeg" || base === "audio/mp3") return ".mp3";
  if (base === "audio/flac") return ".flac";
  return ".webm";
}

export function negotiateRecorderFormat(
  isTypeSupported?: (mimeType: string) => boolean,
): NegotiatedRecorderFormat {
  const checker =
    isTypeSupported ??
    (typeof MediaRecorder === "function" && typeof MediaRecorder.isTypeSupported === "function"
      ? (mime: string) => MediaRecorder.isTypeSupported(mime)
      : () => false);
  for (const candidate of PREFERRED_RECORDER_MIMES) {
    if (checker(candidate)) {
      const extension = extensionForAudioMime(candidate);
      return {
        mimeType: candidate,
        extension,
        filename: `recording${extension}`,
      };
    }
  }
  return {
    mimeType: "",
    extension: ".webm",
    filename: "recording.webm",
  };
}

export type MicErrorCode =
  | "permission_denied"
  | "device_not_found"
  | "device_busy"
  | "aborted"
  | "unsupported"
  | "unknown";

export interface MicErrorInfo {
  code: MicErrorCode;
  message: string;
}

export function classifyMicrophoneError(error: unknown): MicErrorInfo {
  const name =
    typeof error === "object" && error !== null && "name" in error && typeof error.name === "string"
      ? error.name
      : "";
  const rawMessage =
    error instanceof Error
      ? error.message
      : typeof error === "object" && error !== null && "message" in error && typeof error.message === "string"
        ? error.message
        : typeof error === "string"
          ? error
          : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return {
      code: "permission_denied",
      message: "Microphone permission was denied. Allow microphone access in browser settings and try again.",
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
    return {
      code: "device_not_found",
      message: "No microphone device was found. Connect a microphone and try again.",
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return {
      code: "device_busy",
      message: "Microphone is currently in use by another application or could not be read.",
    };
  }
  if (name === "AbortError") {
    return {
      code: "aborted",
      message: "Microphone recording was interrupted.",
    };
  }
  return {
    code: "unknown",
    message: rawMessage || "Could not access microphone.",
  };
}

export interface TrackLike {
  stop(): void;
  onended: (() => void) | null;
}

export interface StreamLike {
  getTracks(): readonly TrackLike[];
}

export function releaseMediaStream(stream: StreamLike | null): number {
  if (!stream) return 0;
  let stopped = 0;
  for (const track of stream.getTracks()) {
    track.onended = null;
    track.stop();
    stopped += 1;
  }
  return stopped;
}

export interface RecorderLike {
  state: string;
  mimeType: string;
  ondataavailable: ((ev: { data: Blob | null }) => void) | null;
  onstop: (() => void) | null;
  onerror: ((ev: unknown) => void) | null;
  start(): void;
  stop(): void;
}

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

export type RecordingStopReason = "user" | "timeout" | "background" | "pagehide" | "track_ended" | "error";

export interface RecordingSessionCallbacks {
  onStateChange?: (recording: boolean) => void;
  onRecorded?: (blob: Blob, mimeType: string, filename: string) => void | Promise<void>;
  onError?: (info: MicErrorInfo) => void;
}

export interface RecordingSessionDeps {
  getUserMedia: () => Promise<StreamLike>;
  createRecorder: (stream: StreamLike, mimeType: string) => RecorderLike;
  isTypeSupported?: (mimeType: string) => boolean;
  maxSeconds?: number;
  setTimeoutFn?: (fn: () => void, ms: number) => number;
  clearTimeoutFn?: (id: number) => void;
}

export interface RecordingLifecycleHandle {
  isRecording(): boolean;
  start(): Promise<boolean>;
  stop(reason?: RecordingStopReason): number;
  handleVisibilityChange(hidden: boolean): number;
  handlePageHide(): number;
}

export function createRecordingSession(
  deps: RecordingSessionDeps,
  callbacks: RecordingSessionCallbacks = {},
): RecordingLifecycleHandle {
  const maxSeconds = deps.maxSeconds ?? MAX_AUDIO_SECONDS;
  const setTimer = deps.setTimeoutFn ?? ((fn: () => void, ms: number) => globalThis.setTimeout(fn, ms));
  const clearTimer = deps.clearTimeoutFn ?? ((id: number) => globalThis.clearTimeout(id));

  let activeRecorder: RecorderLike | null = null;
  let activeStream: StreamLike | null = null;
  let stopTimer: number | null = null;
  let lastStopReason: RecordingStopReason = "user";

  const clearStopTimer = () => {
    if (stopTimer !== null) {
      clearTimer(stopTimer);
      stopTimer = null;
    }
  };

  const stop = (reason: RecordingStopReason = "user"): number => {
    lastStopReason = reason;
    clearStopTimer();
    const streamToRelease = activeStream;
    activeStream = null;
    const stoppedTracks = releaseMediaStream(streamToRelease);
    const recorder = activeRecorder;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
    if (!recorder || recorder.state === "inactive") {
      activeRecorder = null;
    }
    callbacks.onStateChange?.(false);
    return stoppedTracks;
  };

  const start = async (): Promise<boolean> => {
    let stream: StreamLike | null = null;
    try {
      stream = await deps.getUserMedia();
      activeStream = stream;
      const chunks: Blob[] = [];
      const negotiated = negotiateRecorderFormat(deps.isTypeSupported);
      const recorder = deps.createRecorder(stream, negotiated.mimeType);
      activeRecorder = recorder;

      for (const track of stream.getTracks()) {
        track.onended = () => {
          stop("track_ended");
          callbacks.onError?.({
            code: "device_not_found",
            message: "Microphone disconnected during recording.",
          });
        };
      }

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onerror = () => {
        stop("error");
        callbacks.onError?.({
          code: "aborted",
          message: "Microphone recording failed unexpectedly.",
        });
      };
      recorder.onstop = async () => {
        activeRecorder = null;
        clearStopTimer();
        releaseMediaStream(activeStream);
        activeStream = null;
        callbacks.onStateChange?.(false);
        if (lastStopReason === "error" || (lastStopReason === "track_ended" && chunks.length === 0)) {
          return;
        }
        const mime = recorder.mimeType || negotiated.mimeType || "audio/webm";
        const filename = `recording${extensionForAudioMime(mime)}`;
        const blob = new Blob(chunks, { type: mime });
        await callbacks.onRecorded?.(blob, mime, filename);
      };

      recorder.start();
      callbacks.onStateChange?.(true);
      stopTimer = setTimer(() => {
        stop("timeout");
      }, maxSeconds * 1000);
      return true;
    } catch (error) {
      clearStopTimer();
      releaseMediaStream(activeStream ?? stream);
      activeStream = null;
      activeRecorder = null;
      callbacks.onStateChange?.(false);
      callbacks.onError?.(classifyMicrophoneError(error));
      return false;
    }
  };

  return {
    isRecording: () => activeRecorder !== null && activeRecorder.state !== "inactive",
    start,
    stop,
    handleVisibilityChange: (hidden: boolean) => {
      if (!hidden) return 0;
      if (activeRecorder === null && activeStream === null) return 0;
      return stop("background");
    },
    handlePageHide: () => {
      if (activeRecorder === null && activeStream === null) return 0;
      return stop("pagehide");
    },
  };
}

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

let attachedAudio: DecodedAudioAttachment | null = null;
const listeners = new Set<() => void>();

function notifyListeners(): void {
  for (const fn of listeners) fn();
}

export function getAttachedAudio(): AudioInput | null {
  if (!attachedAudio) return null;
  return {
    pcm: attachedAudio.pcm,
    sampleRate: attachedAudio.sampleRate,
    duration: attachedAudio.duration,
    name: attachedAudio.name,
  };
}

export function clearAttachedAudio(): void {
  attachedAudio = null;
  notifyListeners();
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

export function mountAudioInputUI(): void {
  if (typeof document === "undefined") return;
  const composer = document.getElementById("composer");
  const footer = composer?.parentElement;
  if (!composer || !footer || document.getElementById("audio-attach-bar")) return;

  const bar = document.createElement("div");
  bar.id = "audio-attach-bar";
  bar.className = "audio-attach-bar";
  bar.dataset.hasItems = "false";

  const fileInput = document.createElement("input");
  fileInput.id = "audio-file-input";
  fileInput.type = "file";
  fileInput.accept = ALLOWED_AUDIO_EXTENSIONS.join(",");
  fileInput.hidden = true;

  const pickBtn = document.createElement("button");
  pickBtn.id = "audio-pick-btn";
  pickBtn.type = "button";
  pickBtn.className = "audio-attach-btn";
  pickBtn.textContent = "Attach audio";
  pickBtn.title = `Attach audio (${ALLOWED_AUDIO_EXTENSIONS.join(", ")}, max ${MAX_AUDIO_SECONDS}s)`;

  const recBtn = document.createElement("button");
  recBtn.id = "audio-rec-btn";
  recBtn.type = "button";
  recBtn.className = "audio-attach-btn";
  recBtn.setAttribute("aria-pressed", "false");
  recBtn.textContent = "Record";
  recBtn.title = `Record microphone audio (max ${MAX_AUDIO_SECONDS}s)`;

  const preview = document.createElement("div");
  preview.id = "audio-preview";
  preview.className = "audio-preview";
  preview.hidden = true;

  const playBtn = document.createElement("button");
  playBtn.id = "audio-play-btn";
  playBtn.type = "button";
  playBtn.className = "audio-play-btn";
  playBtn.setAttribute("aria-label", "Play attached audio");
  playBtn.setAttribute("aria-pressed", "false");
  playBtn.textContent = "▶";

  const wave = document.createElement("div");
  wave.id = "audio-wave";
  wave.className = "audio-wave";
  wave.tabIndex = 0;
  wave.setAttribute("role", "slider");
  wave.setAttribute("aria-label", "Audio preview seek bar");
  wave.setAttribute("aria-valuemin", "0");
  wave.setAttribute("aria-valuemax", "0");
  wave.setAttribute("aria-valuenow", "0");

  const meta = document.createElement("span");
  meta.className = "audio-meta";

  const removeBtn = document.createElement("button");
  removeBtn.id = "audio-remove-btn";
  removeBtn.type = "button";
  removeBtn.className = "audio-remove-btn";
  removeBtn.setAttribute("aria-label", "Remove attached audio");
  removeBtn.textContent = "✕";

  preview.append(playBtn, wave, meta, removeBtn);

  const meterWrap = document.createElement("div");
  meterWrap.id = "audio-level-meter";
  meterWrap.className = "audio-level-meter";
  meterWrap.hidden = true;

  const meterTrack = document.createElement("div");
  meterTrack.className = "audio-level-track";
  meterTrack.setAttribute("role", "progressbar");
  meterTrack.setAttribute("aria-label", "Microphone input level");
  meterTrack.setAttribute("aria-valuemin", "0");
  meterTrack.setAttribute("aria-valuemax", "100");
  meterTrack.setAttribute("aria-valuenow", "0");

  const meterFill = document.createElement("div");
  meterFill.id = "audio-level-fill";
  meterFill.className = "audio-level-fill";
  meterFill.style.width = "0%";
  meterTrack.appendChild(meterFill);

  const meterStatus = document.createElement("span");
  meterStatus.id = "audio-level-status";
  meterStatus.className = "audio-level-status";
  meterStatus.setAttribute("aria-live", "polite");

  meterWrap.append(meterTrack, meterStatus);

  const errEl = document.createElement("span");
  errEl.id = "audio-error";
  errEl.className = "audio-error";
  errEl.setAttribute("role", "alert");
  errEl.hidden = true;

  bar.append(fileInput, pickBtn, recBtn, meterWrap, preview, errEl);
  footer.insertBefore(bar, composer);

  const showError = (message: string) => {
    errEl.textContent = message;
    errEl.hidden = message.length === 0;
  };

  let previewCtx: AudioContext | null = null;
  let previewSource: AudioBufferSourceNode | null = null;
  let previewPlaying = false;
  let previewOffsetSec = 0;
  let previewStartedAt = 0;

  const currentPlaybackSec = (): number => {
    if (!attachedAudio) return 0;
    if (!previewPlaying || !previewCtx) return previewOffsetSec;
    return Math.min(attachedAudio.duration, previewOffsetSec + Math.max(0, previewCtx.currentTime - previewStartedAt));
  };

  const syncPlaybackUi = () => {
    const dur = attachedAudio ? attachedAudio.duration : 0;
    const now = currentPlaybackSec();
    playBtn.textContent = previewPlaying ? "⏸" : "▶";
    playBtn.setAttribute("aria-label", previewPlaying ? "Pause attached audio" : "Play attached audio");
    playBtn.setAttribute("aria-pressed", previewPlaying ? "true" : "false");
    wave.setAttribute("aria-valuemax", dur.toFixed(1));
    wave.setAttribute("aria-valuenow", now.toFixed(1));
    wave.setAttribute("aria-valuetext", `${now.toFixed(1)}s / ${dur.toFixed(1)}s`);
  };

  const stopPreviewPlayback = (resetOffset: boolean) => {
    if (previewSource) {
      previewSource.onended = null;
      try {
        previewSource.stop();
      } catch (error) {
        console.warn(`audio preview stop skipped (${error instanceof Error ? error.message : String(error)})`);
      }
      previewSource.disconnect();
      previewSource = null;
    }
    if (resetOffset) {
      previewOffsetSec = 0;
    } else if (previewPlaying && previewCtx && attachedAudio) {
      previewOffsetSec = Math.min(
        attachedAudio.duration,
        previewOffsetSec + Math.max(0, previewCtx.currentTime - previewStartedAt),
      );
    }
    previewPlaying = false;
    syncPlaybackUi();
  };

  const startPreviewPlayback = (offsetSec: number) => {
    if (!attachedAudio || typeof AudioContext === "undefined") return;
    stopPreviewPlayback(false);
    const ctx = previewCtx ?? new AudioContext({ sampleRate: attachedAudio.sampleRate });
    previewCtx = ctx;
    const buffer = ctx.createBuffer(1, attachedAudio.pcm.length, attachedAudio.sampleRate);
    buffer.copyToChannel(new Float32Array(attachedAudio.pcm), 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    previewOffsetSec = Math.max(0, Math.min(attachedAudio.duration, offsetSec));
    if (previewOffsetSec >= attachedAudio.duration) {
      previewOffsetSec = 0;
    }
    previewStartedAt = ctx.currentTime;
    previewSource = source;
    previewPlaying = true;
    source.onended = () => {
      if (previewSource === source) {
        previewSource = null;
        previewPlaying = false;
        previewOffsetSec = 0;
        syncPlaybackUi();
      }
    };
    source.start(0, previewOffsetSec);
    syncPlaybackUi();
  };

  const togglePreviewPlayback = () => {
    if (!attachedAudio) return;
    if (previewPlaying) {
      stopPreviewPlayback(false);
    } else {
      startPreviewPlayback(previewOffsetSec);
    }
  };

  const seekPreviewTo = (sec: number) => {
    if (!attachedAudio) return;
    const clamped = Math.max(0, Math.min(attachedAudio.duration, sec));
    const wasPlaying = previewPlaying;
    stopPreviewPlayback(false);
    previewOffsetSec = clamped;
    if (wasPlaying) {
      startPreviewPlayback(clamped);
    } else {
      syncPlaybackUi();
    }
  };

  playBtn.addEventListener("click", togglePreviewPlayback);

  wave.addEventListener("click", (event) => {
    if (!attachedAudio) return;
    const rect = wave.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    seekPreviewTo(ratio * attachedAudio.duration);
  });

  const onPreviewKeydown = (event: KeyboardEvent) => {
    if (!attachedAudio) return;
    const result = handleAudioPreviewKeydown(
      event.key,
      currentPlaybackSec(),
      attachedAudio.duration,
      previewPlaying,
    );
    if (!result.handled) return;
    event.preventDefault();
    if (result.action === "toggle") {
      togglePreviewPlayback();
    } else if (result.action === "seek") {
      seekPreviewTo(result.seekSec);
    }
  };

  wave.addEventListener("keydown", onPreviewKeydown);
  preview.addEventListener("keydown", (event) => {
    if (event.target === removeBtn) return;
    if (event.key === " " || event.key === "Spacebar") {
      onPreviewKeydown(event);
    }
  });

  const renderPreview = () => {
    stopPreviewPlayback(true);
    if (!attachedAudio) {
      preview.hidden = true;
      wave.replaceChildren();
      meta.textContent = "";
      return;
    }
    preview.hidden = false;
    meta.textContent = `${attachedAudio.name} (${attachedAudio.duration.toFixed(1)}s)`;
    wave.replaceChildren();
    for (const peak of attachedAudio.peaks) {
      const span = document.createElement("span");
      span.className = "audio-wave-bar";
      span.style.height = `${Math.round(peak * 100)}%`;
      wave.appendChild(span);
    }
    syncPlaybackUi();
  };

  listeners.add(renderPreview);

  pickBtn.addEventListener("click", () => {
    showError("");
    fileInput.click();
  });

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (!file) return;
    showError("");
    try {
      attachedAudio = await decodeAudioBlobToPcm(file, file.name, MAX_AUDIO_SECONDS);
      notifyListeners();
    } catch (error) {
      showError(error instanceof Error ? error.message : String(error));
    }
  });

  removeBtn.addEventListener("click", () => {
    showError("");
    clearAttachedAudio();
  });

  let browserStream: MediaStream | null = null;
  let meterCtx: AudioContext | null = null;
  let meterSource: MediaStreamAudioSourceNode | null = null;
  let meterTimer: number | null = null;
  const levelMeter = createAudioLevelMeter();

  const stopLevelMeter = () => {
    if (meterTimer !== null) {
      window.clearInterval(meterTimer);
      meterTimer = null;
    }
    if (meterSource) {
      meterSource.disconnect();
      meterSource = null;
    }
    if (meterCtx) {
      void meterCtx.close().catch((err) => {
        console.warn("[audio] failed to close level meter AudioContext", err);
      });
      meterCtx = null;
    }
    levelMeter.reset();
    meterFill.style.width = "0%";
    meterTrack.setAttribute("aria-valuenow", "0");
    meterStatus.textContent = "";
    meterWrap.hidden = true;
  };

  const startLevelMeter = (stream: MediaStream) => {
    stopLevelMeter();
    meterWrap.hidden = false;
    if (typeof AudioContext !== "function") return;
    try {
      const ctx = new AudioContext();
      if (typeof ctx.createMediaStreamSource !== "function" || typeof ctx.createAnalyser !== "function") {
        void ctx.close();
        return;
      }
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      meterCtx = ctx;
      meterSource = source;
      meterTimer = window.setInterval(() => {
        analyser.getFloatTimeDomainData(buf);
        const { level, detection } = levelMeter.pushSamples(buf);
        meterFill.style.width = `${level.normalizedPercent}%`;
        meterTrack.setAttribute("aria-valuenow", String(level.normalizedPercent));
        meterStatus.textContent = detection.warningMessage;
      }, 100);
    } catch (err) {
      console.warn("[audio] level meter unavailable", err);
    }
  };

  const session = createRecordingSession(
    {
      getUserMedia: async () => {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: buildMediaAudioConstraints() });
        browserStream = stream;
        return {
          getTracks: () =>
            stream.getTracks().map((track) => ({
              stop: () => track.stop(),
              get onended(): (() => void) | null {
                return null;
              },
              set onended(fn: (() => void) | null) {
                track.onended = fn ? () => fn() : null;
              },
            })),
        };
      },
      createRecorder: (_stream, mimeType) => {
        if (!browserStream) {
          throw new Error("Microphone stream is not initialized.");
        }
        const recorder = mimeType
          ? new MediaRecorder(browserStream, { mimeType })
          : new MediaRecorder(browserStream);
        return {
          get state() {
            return recorder.state;
          },
          get mimeType() {
            return recorder.mimeType;
          },
          get ondataavailable() {
            return null;
          },
          set ondataavailable(fn: ((ev: { data: Blob | null }) => void) | null) {
            recorder.ondataavailable = fn ? (ev) => fn({ data: ev.data }) : null;
          },
          get onstop() {
            return null;
          },
          set onstop(fn: (() => void) | null) {
            recorder.onstop = fn ? () => fn() : null;
          },
          get onerror() {
            return null;
          },
          set onerror(fn: ((ev: unknown) => void) | null) {
            recorder.onerror = fn ? (ev) => fn(ev) : null;
          },
          start: () => recorder.start(),
          stop: () => recorder.stop(),
        };
      },
      maxSeconds: MAX_AUDIO_SECONDS,
      setTimeoutFn: (fn, ms) => window.setTimeout(fn, ms),
      clearTimeoutFn: (id) => window.clearTimeout(id),
    },
    {
      onStateChange: (recording) => {
        recBtn.setAttribute("aria-pressed", recording ? "true" : "false");
        recBtn.textContent = recording ? `Stop (max ${MAX_AUDIO_SECONDS}s)` : "Record";
        if (recording && browserStream) {
          startLevelMeter(browserStream);
        } else if (!recording) {
          stopLevelMeter();
          browserStream = null;
        }
      },
      onRecorded: async (blob, _mimeType, filename) => {
        try {
          attachedAudio = await decodeAudioBlobToPcm(blob, filename, MAX_AUDIO_SECONDS);
          notifyListeners();
        } catch (error) {
          showError(error instanceof Error ? error.message : String(error));
        }
      },
      onError: (info) => {
        showError(info.message);
      },
    },
  );

  document.addEventListener("visibilitychange", () => {
    session.handleVisibilityChange(document.hidden);
  });
  window.addEventListener("pagehide", () => {
    session.handlePageHide();
  });

  recBtn.addEventListener("click", async () => {
    showError("");
    if (session.isRecording()) {
      session.stop("user");
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function" || typeof MediaRecorder !== "function") {
      showError("Microphone recording is not supported in this browser.");
      return;
    }
    await session.start();
  });
}
