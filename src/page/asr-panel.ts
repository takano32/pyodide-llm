// src/page/asr-panel.ts (T958.2): Thin browser UI glue for offline Whisper/Moonshine ASR
// (audio drop / mic recording trigger, timestamped transcript display, .srt/.vtt download,
// and direct handoff to T955 structured subtitle translation).
import { validateAudioFile } from "./audio.ts";

export type AsrSegmentView = {
  readonly startSec: number;
  readonly endSec: number;
  readonly text: string;
};

export type SubtitleHandoffPayload = {
  readonly format: "srt" | "vtt";
  readonly filename: string;
  readonly content: string;
};

export type AsrPanelOptions = {
  readonly onTranscribeFile?: (file: File) => Promise<readonly AsrSegmentView[]>;
  readonly onRecordToggle?: () => Promise<readonly AsrSegmentView[] | null>;
  readonly onTranslateSubtitle?: (payload: SubtitleHandoffPayload) => void;
};

export function formatSubtitleTimestamp(seconds: number, separator: "," | "."): string {
  const totalMs = Math.max(0, Math.round(seconds * 1000));
  const hours = Math.floor(totalMs / 3_600_000);
  const remH = totalMs % 3_600_000;
  const minutes = Math.floor(remH / 60_000);
  const remM = remH % 60_000;
  const secs = Math.floor(remM / 1000);
  const ms = remM % 1000;
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const pad3 = (n: number) => String(n).padStart(3, "0");
  return `${pad2(hours)}:${pad2(minutes)}:${pad2(secs)}${separator}${pad3(ms)}`;
}

export function renderSrt(segments: readonly AsrSegmentView[]): string {
  if (segments.length === 0) return "";
  return `${segments
    .map(
      (seg, idx) =>
        `${idx + 1}\n${formatSubtitleTimestamp(seg.startSec, ",")} --> ${formatSubtitleTimestamp(seg.endSec, ",")}\n${seg.text.trim()}`,
    )
    .join("\n\n")}\n`;
}

export function renderVtt(segments: readonly AsrSegmentView[]): string {
  const cues = segments.map(
    (seg) =>
      `${formatSubtitleTimestamp(seg.startSec, ".")} --> ${formatSubtitleTimestamp(seg.endSec, ".")}\n${seg.text.trim()}`,
  );
  return `${["WEBVTT", ...cues].join("\n\n")}\n`;
}

export function buildSubtitleHandoff(
  segments: readonly AsrSegmentView[],
  format: "srt" | "vtt" = "srt",
  baseName = "transcript",
): SubtitleHandoffPayload {
  const content = format === "srt" ? renderSrt(segments) : renderVtt(segments);
  return {
    format,
    filename: `${baseName}.${format}`,
    content,
  };
}

export function createSubtitleBlob(payload: SubtitleHandoffPayload): Blob {
  const mime = payload.format === "srt" ? "application/x-subrip;charset=utf-8" : "text/vtt;charset=utf-8";
  return new Blob([payload.content], { type: mime });
}

export function mountAsrPanelUI(
  root: HTMLElement,
  options: AsrPanelOptions = {},
): {
  setSegments: (segments: readonly AsrSegmentView[]) => void;
  getSegments: () => readonly AsrSegmentView[];
  setStatus: (text: string) => void;
} {
  let currentSegments: readonly AsrSegmentView[] = [];

  root.innerHTML = [
    '<section class="asr-panel" aria-label="Offline speech transcription">',
    '  <div class="asr-controls">',
    '    <label class="asr-dropzone" id="asr-dropzone">',
    '      <input id="asr-file-input" type="file" accept="audio/*" />',
    '      <span>Drop audio file or click to transcribe offline</span>',
    "    </label>",
    '    <button type="button" id="asr-record-btn">Record Mic</button>',
    '    <button type="button" id="asr-download-srt" disabled>Download .srt</button>',
    '    <button type="button" id="asr-download-vtt" disabled>Download .vtt</button>',
    '    <button type="button" id="asr-translate-subtitles" disabled>Translate Subtitles (T955)</button>',
    "  </div>",
    '  <div id="asr-status" class="asr-status" role="status">Ready for offline transcription.</div>',
    '  <ol id="asr-segments" class="asr-segments"></ol>',
    "</section>",
  ].join("\n");

  const fileInput = root.querySelector("#asr-file-input");
  const recordBtn = root.querySelector("#asr-record-btn");
  const srtBtn = root.querySelector("#asr-download-srt");
  const vttBtn = root.querySelector("#asr-download-vtt");
  const translateBtn = root.querySelector("#asr-translate-subtitles");
  const statusEl = root.querySelector("#asr-status");
  const listEl = root.querySelector("#asr-segments");

  const setStatus = (text: string): void => {
    if (statusEl) statusEl.textContent = text;
  };

  const setSegments = (segments: readonly AsrSegmentView[]): void => {
    currentSegments = segments;
    const hasSegments = segments.length > 0;
    if (srtBtn instanceof HTMLButtonElement) srtBtn.disabled = !hasSegments;
    if (vttBtn instanceof HTMLButtonElement) vttBtn.disabled = !hasSegments;
    if (translateBtn instanceof HTMLButtonElement) translateBtn.disabled = !hasSegments;
    if (listEl) {
      listEl.innerHTML = "";
      for (const seg of segments) {
        const li = document.createElement("li");
        li.textContent = `[${formatSubtitleTimestamp(seg.startSec, ".")} -> ${formatSubtitleTimestamp(seg.endSec, ".")}] ${seg.text}`;
        listEl.appendChild(li);
      }
    }
  };

  const triggerDownload = (format: "srt" | "vtt"): void => {
    if (currentSegments.length === 0) return;
    const payload = buildSubtitleHandoff(currentSegments, format);
    const blob = createSubtitleBlob(payload);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = payload.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (fileInput instanceof HTMLInputElement) {
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      const check = validateAudioFile(file.name, file.type);
      if (!check.ok) {
        setStatus(check.error);
        return;
      }
      if (!options.onTranscribeFile) return;
      setStatus(`Transcribing ${file.name} offline...`);
      void options
        .onTranscribeFile(file)
        .then((segs) => {
          setSegments(segs);
          setStatus(`Transcribed ${segs.length} segment(s) offline.`);
        })
        .catch((err: unknown) => {
          setStatus(`Transcription failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    });
  }

  if (recordBtn instanceof HTMLButtonElement) {
    recordBtn.addEventListener("click", () => {
      if (!options.onRecordToggle) return;
      void options
        .onRecordToggle()
        .then((segs) => {
          if (segs) {
            setSegments(segs);
            setStatus(`Transcribed ${segs.length} recorded segment(s) offline.`);
          }
        })
        .catch((err: unknown) => {
          setStatus(`Recording failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    });
  }

  if (srtBtn instanceof HTMLButtonElement) {
    srtBtn.addEventListener("click", () => triggerDownload("srt"));
  }
  if (vttBtn instanceof HTMLButtonElement) {
    vttBtn.addEventListener("click", () => triggerDownload("vtt"));
  }
  if (translateBtn instanceof HTMLButtonElement) {
    translateBtn.addEventListener("click", () => {
      if (currentSegments.length === 0 || !options.onTranslateSubtitle) return;
      options.onTranslateSubtitle(buildSubtitleHandoff(currentSegments, "srt"));
    });
  }

  return {
    setSegments,
    getSegments: () => currentSegments,
    setStatus,
  };
}
