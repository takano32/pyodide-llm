// src/page/audio-recorder.ts (T945.2, T1235, T1236, T3163.2.1):
// MediaRecorder MIME negotiation, microphone error classification, track cleanup, and recording session lifecycle.
import { MAX_AUDIO_SECONDS } from "./audio-constraints.ts";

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
