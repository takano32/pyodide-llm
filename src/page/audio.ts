// src/page/audio.ts (T945.2): Thin Web Audio API + MediaRecorder glue for native audio input
// (Float32 PCM decoding, 30s duration cap, waveform preview, and remove UI).
import type { AudioInput } from "../runtime/contracts/messages.ts";

export const MAX_AUDIO_SECONDS = 30;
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
): Promise<DecodedAudioAttachment> {
  const preCheck = validateAudioFile(filename, blob.type, undefined, maxSeconds);
  if (!preCheck.ok) {
    throw new Error(preCheck.error);
  }
  const AudioCtx = window.AudioContext;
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
    const pcm = mixToMonoFloat32(channels);
    return {
      pcm,
      sampleRate: audioBuffer.sampleRate,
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

export function mountAudioInputUI(): void {
  if (typeof document === "undefined") return;
  const composer = document.getElementById("composer");
  const footer = composer?.parentElement;
  if (!composer || !footer || document.getElementById("audio-attach-bar")) return;

  const bar = document.createElement("div");
  bar.id = "audio-attach-bar";
  bar.className = "audio-attach-bar";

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

  const wave = document.createElement("div");
  wave.className = "audio-wave";
  wave.setAttribute("aria-hidden", "true");

  const meta = document.createElement("span");
  meta.className = "audio-meta";

  const removeBtn = document.createElement("button");
  removeBtn.id = "audio-remove-btn";
  removeBtn.type = "button";
  removeBtn.className = "audio-remove-btn";
  removeBtn.setAttribute("aria-label", "Remove attached audio");
  removeBtn.textContent = "✕";

  preview.append(wave, meta, removeBtn);

  const errEl = document.createElement("span");
  errEl.id = "audio-error";
  errEl.className = "audio-error";
  errEl.setAttribute("role", "alert");
  errEl.hidden = true;

  bar.append(fileInput, pickBtn, recBtn, preview, errEl);
  footer.insertBefore(bar, composer);

  const showError = (message: string) => {
    errEl.textContent = message;
    errEl.hidden = message.length === 0;
  };

  const renderPreview = () => {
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

  let activeRecorder: MediaRecorder | null = null;
  let activeStream: MediaStream | null = null;
  let stopTimer: number | null = null;

  const stopRecording = () => {
    if (stopTimer !== null) {
      window.clearTimeout(stopTimer);
      stopTimer = null;
    }
    if (activeRecorder && activeRecorder.state !== "inactive") {
      activeRecorder.stop();
    }
    if (activeStream) {
      for (const track of activeStream.getTracks()) track.stop();
      activeStream = null;
    }
    recBtn.setAttribute("aria-pressed", "false");
    recBtn.textContent = "Record";
  };

  recBtn.addEventListener("click", async () => {
    showError("");
    if (activeRecorder && activeRecorder.state !== "inactive") {
      stopRecording();
      return;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function" || typeof MediaRecorder !== "function") {
      showError("Microphone recording is not supported in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      activeStream = stream;
      const chunks: Blob[] = [];
      const recorder = new MediaRecorder(stream);
      activeRecorder = recorder;
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.onstop = async () => {
        activeRecorder = null;
        const mime = recorder.mimeType || "audio/webm";
        const blob = new Blob(chunks, { type: mime });
        try {
          attachedAudio = await decodeAudioBlobToPcm(blob, "recording.webm", MAX_AUDIO_SECONDS);
          notifyListeners();
        } catch (error) {
          showError(error instanceof Error ? error.message : String(error));
        }
      };
      recorder.start();
      recBtn.setAttribute("aria-pressed", "true");
      recBtn.textContent = `Stop (max ${MAX_AUDIO_SECONDS}s)`;
      stopTimer = window.setTimeout(() => {
        stopRecording();
      }, MAX_AUDIO_SECONDS * 1000);
    } catch (error) {
      stopRecording();
      showError(error instanceof Error ? error.message : "Could not access microphone.");
    }
  });
}
