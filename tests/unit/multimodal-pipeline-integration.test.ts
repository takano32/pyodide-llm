// T1260: Fast end-to-end multimodal integration test suite across image, video, audio, PDF, and TTS paths using mock media.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildMediaAudioConstraints,
  createRecordingSession,
  evaluateAsrSignalQuality,
  negotiateRecorderFormat,
  setAudioCaptureProfile,
  type RecorderLike,
  type StreamLike,
  type TrackLike,
} from "../../src/page/audio.ts";
import {
  computeExifResizeDimensions,
  estimateImagePatchBudget,
  validateAttachmentFile,
} from "../../src/page/image-decode.ts";
import {
  checkVideoCodecSupport,
  computeVideoSampleTimestamps,
  formatVideoDecodeError,
} from "../../src/page/image-video.ts";
import { decidePdfIngestMode, extractPdfPlainText } from "../../src/page/rag-panel.ts";
import { SpeechQueueController, type SpeechUtteranceLike, type VoiceEnv } from "../../src/page/voice.ts";

describe("multimodal full-path fast integration suite with mock media (T1260)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("image path: validates MIME/size, computes EXIF resize & patch budget, rejects HEIC", () => {
    expect(validateAttachmentFile({ name: "photo.jpg", type: "image/jpeg", size: 500_000 })).toEqual({
      ok: true,
      kind: "image",
    });
    const heic = validateAttachmentFile({ name: "IMG_001.HEIC", type: "image/heic", size: 200_000 });
    expect(heic.ok).toBe(false);

    // Orientation 6 rotates 90 deg CW: 1600x800 -> 800x1600 -> scaled to max 768
    const dims = computeExifResizeDimensions(1600, 800, 6, 768);
    expect(dims.width).toBe(384);
    expect(dims.height).toBe(768);

    const budget = estimateImagePatchBudget(dims.width, dims.height);
    expect(budget.tokens).toBeGreaterThan(0);
    expect(budget.estimatedMemoryMb).toBeGreaterThan(0);
  });

  it("video path: samples timestamps deterministically and reports unsupported WebM/MP4 codecs", () => {
    const timestamps = computeVideoSampleTimestamps(12.0, 4);
    expect(timestamps).toHaveLength(4);
    expect(timestamps[0]).toBe(0);
    expect(timestamps[3]).toBeCloseTo(11.99, 2);

    const unsupported = checkVideoCodecSupport(
      { name: "clip.webm", type: "video/webm" },
      { canPlayType: () => "" },
    );
    expect(unsupported.supported).toBe(false);
    expect(unsupported.reason).toContain("clip.webm");
    expect(formatVideoDecodeError({ name: "hevc.mp4", type: "video/mp4" }, 3)).toContain("HEVC/AV1");
  });

  it("audio/ASR path: runs mock MediaRecorder session lifecycle, stops tracks, and evaluates ASR SNR", async () => {
    setAudioCaptureProfile("noisy_speech");
    const constraints = buildMediaAudioConstraints();
    expect(constraints.echoCancellation).toBe(true);
    expect(constraints.noiseSuppression).toBe(true);

    const format = negotiateRecorderFormat((m) => m === "audio/webm;codecs=opus");
    expect(format.mimeType).toBe("audio/webm;codecs=opus");

    let trackStopped = false;
    const track: TrackLike = {
      stop: () => {
        trackStopped = true;
      },
      onended: null,
    };
    const stream: StreamLike = { getTracks: () => [track] };

    let recorderRef: RecorderLike | null = null;
    const recorded: Array<{ size: number; mime: string; name: string }> = [];

    const session = createRecordingSession(
      {
        getUserMedia: async () => stream,
        isTypeSupported: (m) => m === "audio/webm;codecs=opus",
        createRecorder: (_s, mimeType) => {
          const rec: RecorderLike = {
            state: "inactive",
            mimeType,
            ondataavailable: null,
            onstop: null,
            onerror: null,
            start() {
              rec.state = "recording";
              rec.ondataavailable?.({ data: new Blob([new Uint8Array([1, 2, 3, 4])], { type: mimeType }) });
            },
            stop() {
              rec.state = "inactive";
              rec.onstop?.();
            },
          };
          recorderRef = rec;
          return rec;
        },
      },
      {
        onRecorded: (blob, mime, name) => {
          recorded.push({ size: blob.size, mime, name });
        },
      },
    );

    expect(await session.start()).toBe(true);
    expect(session.isRecording()).toBe(true);
    expect(recorderRef).not.toBeNull();
    expect(session.stop("user")).toBe(1);
    expect(trackStopped).toBe(true);
    expect(recorded).toEqual([{ size: 4, mime: "audio/webm;codecs=opus", name: "recording.webm" }]);

    // Verify ASR signal quality evaluator on mock 16kHz PCM
    const pcm = new Float32Array(16_000);
    for (let i = 4_000; i < 16_000; i++) {
      pcm[i] = 0.3 * Math.sin((2 * Math.PI * 350 * i) / 16_000);
    }
    const report = evaluateAsrSignalQuality(pcm, 16_000);
    expect(report.estimatedSnrDb).toBeGreaterThan(20);
    expect(report.recommendedProfile).toBe("studio_raw");
  });

  it("PDF & TTS paths: routes scanned PDF to Vision and speaks queued response with persisted settings", () => {
    const scanBytes = new TextEncoder().encode("%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n");
    const extracted = extractPdfPlainText(scanBytes);
    const decision = decidePdfIngestMode(extracted.text, extracted.pageCount, { hasVisionModel: true });
    expect(decision.selectedMode).toBe("vision");
    expect(decision.isScanned).toBe(true);

    const spoken: SpeechUtteranceLike[] = [];
    class MockUtterance implements SpeechUtteranceLike {
      text: string;
      lang = "";
      rate?: number;
      onend: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(text: string) {
        this.text = text;
      }
    }
    const env: VoiceEnv = {
      lang: "ja-JP",
      SpeechSynthesisUtterance: MockUtterance,
      speechSynthesis: {
        speak(u) {
          spoken.push(u);
          u.onend?.();
        },
        cancel() {},
      },
    };
    const tts = new SpeechQueueController(env, { enabled: true, rate: 1.5, voiceName: "" });
    expect(tts.enqueue("テスト読み上げ。")).toBe(true);
    expect(spoken).toHaveLength(1);
    expect(spoken[0]?.rate).toBe(1.5);
  });
});
