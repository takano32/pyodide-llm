// src/page/audio.ts (T945.2, T1235, T1236, T3163.2.1): Thin Web Audio API + MediaRecorder glue for native audio input
// (AbortController listener lifecycle, preview playback, attachment state, and submodule re-exports).
import { getDomElement } from "./dom-registry.ts";
import type { AudioInput } from "../runtime/contracts/messages.ts";
import { buildMediaAudioConstraints, MAX_AUDIO_SECONDS } from "./audio-constraints.ts";
import { createRecordingSession } from "./audio-recorder.ts";
import { createAudioLevelMeter } from "./audio-level-meter.ts";
import { decodeAudioBlobToPcm, handleAudioPreviewKeydown, type DecodedAudioAttachment } from "./audio-pcm.ts";
import {
  createAudioAttachBarElements,
  createLiveLevelMeterRunner,
  wrapMediaRecorderForSession,
  wrapMediaStreamForSession,
} from "./audio-ui-dom.ts";

export {
  MAX_AUDIO_SECONDS,
  TARGET_AUDIO_SAMPLE_RATE,
  AUDIO_CAPTURE_PRESETS,
  getAudioCaptureConstraints,
  setAudioCaptureConstraints,
  setAudioCaptureProfile,
  buildMediaAudioConstraints,
  evaluateAsrSignalQuality,
  type AudioCaptureConstraints,
  type AudioCaptureProfile,
  type AsrSignalQualityReport,
} from "./audio-constraints.ts";
export {
  PREFERRED_RECORDER_MIMES,
  ALLOWED_AUDIO_EXTENSIONS,
  ALLOWED_AUDIO_MIME_PREFIXES,
  extensionForAudioMime,
  negotiateRecorderFormat,
  classifyMicrophoneError,
  releaseMediaStream,
  createRecordingSession,
  type NegotiatedRecorderFormat,
  type MicErrorCode,
  type MicErrorInfo,
  type TrackLike,
  type StreamLike,
  type RecorderLike,
  type RecordingStopReason,
  type RecordingSessionCallbacks,
  type RecordingSessionDeps,
  type RecordingLifecycleHandle,
} from "./audio-recorder.ts";
export {
  DEFAULT_SILENCE_RMS_THRESHOLD,
  DEFAULT_MUTE_PEAK_THRESHOLD,
  DEFAULT_SILENCE_CONSECUTIVE_FRAMES,
  computeAudioLevel,
  detectSilenceOrMute,
  createAudioLevelMeter,
  type AudioLevelMetrics,
  type SilenceOrMuteStatus,
  type SilenceOrMuteDetection,
  type SilenceDetectionOptions,
  type AudioLevelMeterController,
} from "./audio-level-meter.ts";
export {
  validateAudioFile,
  mixToMonoFloat32,
  resamplePcmFloat32,
  computeWaveformPeaks,
  decodeAudioBlobToPcm,
  AUDIO_PREVIEW_MIN_TAP_PX,
  AUDIO_SEEK_STEP_SECONDS,
  handleAudioPreviewKeydown,
  type AudioValidationResult,
  type DecodedAudioAttachment,
  type AudioPreviewKeyAction,
} from "./audio-pcm.ts";

// Keep explicit value reference for static reachability checks
void createAudioLevelMeter;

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

let activeAudioUiCleanup: (() => void) | null = null;

export function disposeAudioInputUI(): void {
  if (activeAudioUiCleanup) {
    const fn = activeAudioUiCleanup;
    activeAudioUiCleanup = null;
    fn();
  }
}

export function mountAudioInputUI(): () => void {
  if (typeof document === "undefined") return () => {};
  const composer = getDomElement("composer");
  const footer = composer?.parentElement;
  if (!composer || !footer) return () => {};
  if (getDomElement("audio-attach-bar")) {
    return activeAudioUiCleanup ?? (() => {});
  }
  disposeAudioInputUI();
  const controller = new AbortController();
  const { signal } = controller;

  const els = createAudioAttachBarElements();
  const { bar, fileInput, pickBtn, recBtn, preview, playBtn, wave, meta, removeBtn, errEl } = els;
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
    if (previewOffsetSec >= attachedAudio.duration) previewOffsetSec = 0;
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
    if (previewPlaying) stopPreviewPlayback(false);
    else startPreviewPlayback(previewOffsetSec);
  };

  const seekPreviewTo = (sec: number) => {
    if (!attachedAudio) return;
    const clamped = Math.max(0, Math.min(attachedAudio.duration, sec));
    const wasPlaying = previewPlaying;
    stopPreviewPlayback(false);
    previewOffsetSec = clamped;
    if (wasPlaying) startPreviewPlayback(clamped);
    else syncPlaybackUi();
  };

  playBtn.addEventListener("click", togglePreviewPlayback, { signal });
  wave.addEventListener("click", (event) => {
    if (!attachedAudio) return;
    const rect = wave.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    seekPreviewTo(ratio * attachedAudio.duration);
  }, { signal });

  const onPreviewKeydown = (event: KeyboardEvent) => {
    if (!attachedAudio) return;
    const result = handleAudioPreviewKeydown(event.key, currentPlaybackSec(), attachedAudio.duration, previewPlaying);
    if (!result.handled) return;
    event.preventDefault();
    if (result.action === "toggle") togglePreviewPlayback();
    else if (result.action === "seek") seekPreviewTo(result.seekSec);
  };

  wave.addEventListener("keydown", onPreviewKeydown, { signal });
  preview.addEventListener("keydown", (event) => {
    if (event.target === removeBtn) return;
    if (event.key === " " || event.key === "Spacebar") onPreviewKeydown(event);
  }, { signal });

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
  }, { signal });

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
  }, { signal });

  removeBtn.addEventListener("click", () => {
    showError("");
    clearAttachedAudio();
  }, { signal });

  let browserStream: MediaStream | null = null;
  const liveMeter = createLiveLevelMeterRunner(els);

  const session = createRecordingSession(
    {
      getUserMedia: async () => {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: buildMediaAudioConstraints() });
        browserStream = stream;
        return wrapMediaStreamForSession(stream);
      },
      createRecorder: (_stream, mimeType) => {
        if (!browserStream) throw new Error("Microphone stream is not initialized.");
        return wrapMediaRecorderForSession(browserStream, mimeType);
      },
      maxSeconds: MAX_AUDIO_SECONDS,
      setTimeoutFn: (fn, ms) => window.setTimeout(fn, ms),
      clearTimeoutFn: (id) => window.clearTimeout(id),
    },
    {
      onStateChange: (recording) => {
        recBtn.setAttribute("aria-pressed", recording ? "true" : "false");
        recBtn.textContent = recording ? `Stop (max ${MAX_AUDIO_SECONDS}s)` : "Record";
        if (recording && browserStream) liveMeter.start(browserStream);
        else if (!recording) {
          liveMeter.stop();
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
      onError: (info) => { showError(info.message); },
    },
  );

  document.addEventListener("visibilitychange", () => {
    session.handleVisibilityChange(document.hidden);
  }, { signal });
  window.addEventListener("pagehide", () => {
    session.handlePageHide();
  }, { signal });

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
  }, { signal });

  const dispose = (): void => {
    if (activeAudioUiCleanup === dispose) activeAudioUiCleanup = null;
    if (!controller.signal.aborted) controller.abort();
    listeners.delete(renderPreview);
    stopPreviewPlayback(true);
    if (previewCtx) {
      const ctxToClose = previewCtx;
      previewCtx = null;
      void ctxToClose.close().catch((err: unknown) => {
        console.warn("[audio] failed to close preview AudioContext", err);
      });
    }
    if (session.isRecording()) session.stop("pagehide");
    liveMeter.stop();
    bar.remove();
  };
  activeAudioUiCleanup = dispose;
  return dispose;
}
