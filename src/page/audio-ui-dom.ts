// src/page/audio-ui-dom.ts (T945.2, T2882, T3163.2.1):
// DOM builders for the audio attachment bar, live microphone level meter runner, and MediaStream/MediaRecorder adapters.
import { MAX_AUDIO_SECONDS } from "./audio-constraints.ts";
import { createAudioLevelMeter } from "./audio-level-meter.ts";
import { ALLOWED_AUDIO_EXTENSIONS, type RecorderLike, type StreamLike } from "./audio-recorder.ts";

export interface AudioBarElements {
  bar: HTMLDivElement;
  fileInput: HTMLInputElement;
  pickBtn: HTMLButtonElement;
  recBtn: HTMLButtonElement;
  preview: HTMLDivElement;
  playBtn: HTMLButtonElement;
  wave: HTMLDivElement;
  meta: HTMLSpanElement;
  removeBtn: HTMLButtonElement;
  meterWrap: HTMLDivElement;
  meterTrack: HTMLDivElement;
  meterFill: HTMLDivElement;
  meterStatus: HTMLSpanElement;
  errEl: HTMLSpanElement;
}

export function createAudioAttachBarElements(): AudioBarElements {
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
  return {
    bar,
    fileInput,
    pickBtn,
    recBtn,
    preview,
    playBtn,
    wave,
    meta,
    removeBtn,
    meterWrap,
    meterTrack,
    meterFill,
    meterStatus,
    errEl,
  };
}

export interface LiveLevelMeterHandle {
  start(stream: MediaStream): void;
  stop(): void;
}

export function createLiveLevelMeterRunner(
  els: Pick<AudioBarElements, "meterWrap" | "meterTrack" | "meterFill" | "meterStatus">,
): LiveLevelMeterHandle {
  let meterCtx: AudioContext | null = null;
  let meterSource: MediaStreamAudioSourceNode | null = null;
  let meterTimer: number | null = null;
  const levelMeter = createAudioLevelMeter();

  const stop = (): void => {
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
    els.meterFill.style.width = "0%";
    els.meterTrack.setAttribute("aria-valuenow", "0");
    els.meterStatus.textContent = "";
    els.meterWrap.hidden = true;
  };

  const start = (stream: MediaStream): void => {
    stop();
    els.meterWrap.hidden = false;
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
        els.meterFill.style.width = `${level.normalizedPercent}%`;
        els.meterTrack.setAttribute("aria-valuenow", String(level.normalizedPercent));
        els.meterStatus.textContent = detection.warningMessage;
      }, 100);
    } catch (err) {
      console.warn("[audio] level meter unavailable", err);
    }
  };

  return { start, stop };
}

export function wrapMediaStreamForSession(stream: MediaStream): StreamLike {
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
}

export function wrapMediaRecorderForSession(stream: MediaStream, mimeType: string): RecorderLike {
  const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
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
}
