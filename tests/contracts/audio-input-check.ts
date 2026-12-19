// tests/contracts/audio-input-check.ts (T945.3.3, T1235, T1236):
// Verifies browser audio attachment validation, Safari/Chrome MediaRecorder MIME negotiation,
// 16kHz PCM resampling & decodeAudioBlobToPcm, mic permission/device/background/disconnect
// lifecycle with guaranteed MediaStreamTrack.stop() cleanup, stereo-to-mono mixing,
// waveform peaks, and composer/worker/CSS wiring.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  MAX_AUDIO_SECONDS,
  PREFERRED_RECORDER_MIMES,
  TARGET_AUDIO_SAMPLE_RATE,
  classifyMicrophoneError,
  computeWaveformPeaks,
  createRecordingSession,
  decodeAudioBlobToPcm,
  extensionForAudioMime,
  mixToMonoFloat32,
  negotiateRecorderFormat,
  releaseMediaStream,
  resamplePcmFloat32,
  validateAudioFile,
  type MicErrorInfo,
  type RecorderLike,
  type StreamLike,
  type TrackLike,
} from "../../src/page/audio.ts";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. Format & duration validation (T945.3.3)
assert.equal(MAX_AUDIO_SECONDS, 30, "MAX_AUDIO_SECONDS must default to 30s");
assert.equal(TARGET_AUDIO_SAMPLE_RATE, 16_000, "TARGET_AUDIO_SAMPLE_RATE must be 16kHz");
assert.equal(validateAudioFile("sample.wav", "audio/wav", 4.5).ok, true, ".wav must be accepted");
assert.equal(validateAudioFile("song.mp3", "audio/mpeg", 29.5).ok, true, ".mp3 must be accepted");
assert.equal(validateAudioFile("recording.webm", "audio/webm;codecs=opus", 10.0).ok, true, ".webm must be accepted");
assert.equal(validateAudioFile("recording.m4a", "audio/mp4;codecs=mp4a.40.2", 8.0).ok, true, "Safari audio/mp4 must be accepted");

const unsupported = validateAudioFile("document.pdf", "application/pdf", 3.0);
assert.equal(unsupported.ok, false, "unsupported format must be rejected");
if (!unsupported.ok) {
  assert.equal(unsupported.code, "unsupported_format");
  assert.match(unsupported.error, /Unsupported audio format/);
}

const overDuration = validateAudioFile("long.wav", "audio/wav", 31.2);
assert.equal(overDuration.ok, false, "audio longer than 30s must be rejected");
if (!overDuration.ok) {
  assert.equal(overDuration.code, "duration_exceeded");
  assert.match(overDuration.error, /exceeds the 30s limit/);
}

const zeroDuration = validateAudioFile("zero.wav", "audio/wav", 0);
assert.equal(zeroDuration.ok, false, "zero duration must be rejected");
if (!zeroDuration.ok) {
  assert.equal(zeroDuration.code, "invalid_duration");
}

// 2. Safari vs Chrome/Android MediaRecorder MIME negotiation (T1235)
assert.ok(PREFERRED_RECORDER_MIMES.includes("audio/webm;codecs=opus"));
assert.ok(PREFERRED_RECORDER_MIMES.includes("audio/mp4"));

const chromeFmt = negotiateRecorderFormat((m) => m === "audio/webm;codecs=opus" || m === "audio/webm");
assert.equal(chromeFmt.mimeType, "audio/webm;codecs=opus");
assert.equal(chromeFmt.extension, ".webm");
assert.equal(chromeFmt.filename, "recording.webm");

const safariFmt = negotiateRecorderFormat((m) => m === "audio/mp4");
assert.equal(safariFmt.mimeType, "audio/mp4");
assert.equal(safariFmt.extension, ".m4a");
assert.equal(safariFmt.filename, "recording.m4a");

const firefoxFmt = negotiateRecorderFormat((m) => m === "audio/ogg;codecs=opus");
assert.equal(firefoxFmt.mimeType, "audio/ogg;codecs=opus");
assert.equal(firefoxFmt.extension, ".ogg");
assert.equal(firefoxFmt.filename, "recording.ogg");

const fallbackFmt = negotiateRecorderFormat(() => false);
assert.equal(fallbackFmt.mimeType, "");
assert.equal(fallbackFmt.extension, ".webm");
assert.equal(fallbackFmt.filename, "recording.webm");

assert.equal(extensionForAudioMime("audio/mp4;codecs=mp4a.40.2"), ".m4a");
assert.equal(extensionForAudioMime("audio/webm;codecs=opus"), ".webm");
assert.equal(extensionForAudioMime("audio/ogg;codecs=opus"), ".ogg");

// 3. Stereo-to-mono Float32 mixing & clamping
const left = new Float32Array([0.5, -0.5, 1.0, 0.0]);
const right = new Float32Array([0.5, 0.5, 1.0, -1.0]);
const mono = mixToMonoFloat32([left, right]);
assert.equal(mono.length, 4);
assert.ok(Math.abs(mono[0] - 0.5) < 1e-6);
assert.ok(Math.abs(mono[1] - 0.0) < 1e-6);
assert.ok(Math.abs(mono[2] - 1.0) < 1e-6);
assert.ok(Math.abs(mono[3] - -0.5) < 1e-6);

// 4. 16kHz PCM resampling (48kHz -> 16kHz, 44.1kHz -> 16kHz, passthrough, error) (T1235)
const sr48k = new Float32Array(48_000);
for (let i = 0; i < sr48k.length; i += 1) {
  sr48k[i] = Math.sin((2 * Math.PI * 440 * i) / 48_000);
}
const ds16k = resamplePcmFloat32(sr48k, 48_000, 16_000);
assert.equal(ds16k.length, 16_000, "48kHz 1s audio must resample to 16000 samples");
assert.ok(Math.abs(ds16k[100] - sr48k[300]) < 1e-5, "3:1 exact decimation must preserve sample values");

const sr44k = new Float32Array(44_100);
for (let i = 0; i < sr44k.length; i += 1) {
  sr44k[i] = Math.sin((2 * Math.PI * 440 * i) / 44_100);
}
const dsFrom44k = resamplePcmFloat32(sr44k, 44_100, 16_000);
assert.equal(dsFrom44k.length, 16_000, "44.1kHz 1s audio must resample to 16000 samples");
assert.ok(dsFrom44k.every((v) => v >= -1 && v <= 1), "resampled PCM must stay clamped in [-1, 1]");

const sameRate = resamplePcmFloat32(new Float32Array([0.25, -0.25]), 16_000, 16_000);
assert.equal(sameRate.length, 2);
assert.equal(resamplePcmFloat32(new Float32Array(0), 48_000, 16_000).length, 0);
assert.throws(() => resamplePcmFloat32(new Float32Array([0.1]), 0, 16_000), /Invalid audio sample rate/);

// 5. decodeAudioBlobToPcm end-to-end with stubbed AudioContext (48kHz stereo Safari mp4 -> 16kHz mono)
let closedCount = 0;
const origAudioContext = globalThis.AudioContext;
class FakeAudioContext {
  async decodeAudioData(): Promise<{
    duration: number;
    sampleRate: number;
    numberOfChannels: number;
    getChannelData: (ch: number) => Float32Array;
  }> {
    const ch0 = new Float32Array(48_000).fill(0.4);
    const ch1 = new Float32Array(48_000).fill(0.2);
    return {
      duration: 1.0,
      sampleRate: 48_000,
      numberOfChannels: 2,
      getChannelData: (c: number) => (c === 0 ? ch0 : ch1),
    };
  }
  async close(): Promise<void> {
    closedCount += 1;
  }
}
Object.defineProperty(globalThis, "AudioContext", { value: FakeAudioContext, configurable: true });
try {
  const safariBlob = new Blob([new Uint8Array([1, 2, 3, 4])], { type: "audio/mp4" });
  const decoded = await decodeAudioBlobToPcm(safariBlob, "recording.m4a", MAX_AUDIO_SECONDS);
  assert.equal(decoded.sampleRate, 16_000, "decoded PCM must be normalized to 16kHz");
  assert.equal(decoded.pcm.length, 16_000, "decoded 1s audio must have 16000 mono samples");
  assert.ok(Math.abs(decoded.pcm[0] - 0.3) < 1e-5, "stereo 0.4/0.2 must mix to 0.3 mono");
  assert.equal(decoded.name, "recording.m4a");
  assert.equal(decoded.peaks.length, 36);
  assert.equal(closedCount, 1, "AudioContext.close() must always be called");
} finally {
  Object.defineProperty(globalThis, "AudioContext", { value: origAudioContext, configurable: true });
}

// 6. Microphone error classification & guaranteed MediaStreamTrack.stop() lifecycle (T1236)
assert.equal(classifyMicrophoneError({ name: "NotAllowedError" }).code, "permission_denied");
assert.equal(classifyMicrophoneError({ name: "NotFoundError" }).code, "device_not_found");
assert.equal(classifyMicrophoneError({ name: "NotReadableError" }).code, "device_busy");
assert.equal(classifyMicrophoneError({ name: "AbortError" }).code, "aborted");
assert.equal(classifyMicrophoneError(new Error("custom failure")).code, "unknown");

function makeFakeTrack(): TrackLike & { stopCalls: number } {
  const track: TrackLike & { stopCalls: number } = {
    stopCalls: 0,
    onended: null,
    stop() {
      track.stopCalls += 1;
    },
  };
  return track;
}

function makeFakeRecorder(mimeType: string): RecorderLike {
  const rec: RecorderLike = {
    state: "inactive",
    mimeType,
    ondataavailable: null,
    onstop: null,
    onerror: null,
    start() {
      rec.state = "recording";
    },
    stop() {
      rec.state = "inactive";
      rec.ondataavailable?.({ data: new Blob([new Uint8Array([9, 8, 7])], { type: mimeType }) });
      rec.onstop?.();
    },
  };
  return rec;
}

// 6a. Permission denied error -> no crash, clear error, not recording
{
  const errors: MicErrorInfo[] = [];
  const session = createRecordingSession(
    {
      getUserMedia: async () => {
        const err = new Error("Permission denied");
        err.name = "NotAllowedError";
        throw err;
      },
      createRecorder: () => makeFakeRecorder("audio/webm"),
      setTimeoutFn: () => 1,
      clearTimeoutFn: () => {},
    },
    { onError: (info) => errors.push(info) },
  );
  const started = await session.start();
  assert.equal(started, false);
  assert.equal(session.isRecording(), false);
  assert.equal(errors[0]?.code, "permission_denied");
}

// 6b. Recorder start() throws -> MediaStreamTrack.stop() STILL called (zero leak)
{
  const track = makeFakeTrack();
  const stream: StreamLike = { getTracks: () => [track] };
  const errors: MicErrorInfo[] = [];
  const session = createRecordingSession(
    {
      getUserMedia: async () => stream,
      createRecorder: () => {
        const rec = makeFakeRecorder("audio/mp4");
        rec.start = () => {
          const err = new Error("device busy");
          err.name = "NotReadableError";
          throw err;
        };
        return rec;
      },
      setTimeoutFn: () => 2,
      clearTimeoutFn: () => {},
    },
    { onError: (info) => errors.push(info) },
  );
  const started = await session.start();
  assert.equal(started, false);
  assert.equal(track.stopCalls, 1, "track.stop() must run when recorder.start() throws");
  assert.equal(errors[0]?.code, "device_busy");
}

// 6c. Background tab switch (visibilitychange hidden=true) auto-stops recording and releases tracks
{
  const track = makeFakeTrack();
  const stream: StreamLike = { getTracks: () => [track] };
  const states: boolean[] = [];
  const recorded: string[] = [];
  let clearedId = 0;
  const session = createRecordingSession(
    {
      getUserMedia: async () => stream,
      createRecorder: (_s, mime) => makeFakeRecorder(mime || "audio/mp4"),
      isTypeSupported: (m) => m === "audio/mp4",
      setTimeoutFn: () => 42,
      clearTimeoutFn: (id) => {
        clearedId = id;
      },
    },
    {
      onStateChange: (rec) => states.push(rec),
      onRecorded: (_blob, _mime, filename) => {
        recorded.push(filename);
      },
    },
  );
  assert.equal(await session.start(), true);
  assert.equal(session.isRecording(), true);
  assert.equal(session.handleVisibilityChange(false), 0, "visible tab must not stop recording");
  assert.equal(session.isRecording(), true);
  const stopped = session.handleVisibilityChange(true);
  assert.equal(stopped, 1, "hidden tab must stop active track");
  assert.equal(track.stopCalls, 1, "track.stop() must be called once on background");
  assert.equal(session.isRecording(), false);
  assert.equal(clearedId, 42, "auto-stop timer must be cleared");
  assert.deepEqual(recorded, ["recording.m4a"]);
  assert.equal(states[0], true);
  assert.equal(states[states.length - 1], false);
}

// 6d. pagehide auto-stops recording and releases tracks
{
  const t1 = makeFakeTrack();
  const t2 = makeFakeTrack();
  const stream: StreamLike = { getTracks: () => [t1, t2] };
  const session = createRecordingSession({
    getUserMedia: async () => stream,
    createRecorder: (_s, mime) => makeFakeRecorder(mime || "audio/webm"),
    setTimeoutFn: () => 7,
    clearTimeoutFn: () => {},
  });
  assert.equal(await session.start(), true);
  assert.equal(session.handlePageHide(), 2);
  assert.equal(t1.stopCalls, 1);
  assert.equal(t2.stopCalls, 1);
  assert.equal(session.isRecording(), false);
}

// 6e. Mid-recording microphone disconnect (track.onended) releases tracks & reports device_not_found
{
  const track = makeFakeTrack();
  const stream: StreamLike = { getTracks: () => [track] };
  const errors: MicErrorInfo[] = [];
  const session = createRecordingSession(
    {
      getUserMedia: async () => stream,
      createRecorder: (_s, mime) => makeFakeRecorder(mime || "audio/webm"),
      setTimeoutFn: () => 9,
      clearTimeoutFn: () => {},
    },
    { onError: (info) => errors.push(info) },
  );
  assert.equal(await session.start(), true);
  assert.ok(typeof track.onended === "function", "track.onended listener must be attached");
  track.onended?.();
  assert.equal(track.stopCalls, 1, "track.stop() must be called on disconnect");
  assert.equal(session.isRecording(), false);
  assert.equal(errors[0]?.code, "device_not_found");
  assert.equal(releaseMediaStream(null), 0);
}

// 7. Waveform peaks normalization
const pcm = new Float32Array(360);
for (let i = 0; i < pcm.length; i += 1) {
  pcm[i] = Math.sin((2 * Math.PI * i) / 36) * (i / pcm.length);
}
const peaks = computeWaveformPeaks(pcm, 36);
assert.equal(peaks.length, 36);
assert.ok(peaks.every((p) => p >= 0.1 && p <= 1.0), "waveform peaks must be normalized in [0.1, 1.0]");
assert.ok(peaks[35] > peaks[0], "later louder bars must exceed initial quiet bars");

// 8. UI / Composer / Worker contract wiring
const audioTs = read("src/page/audio.ts");
assert.match(audioTs, /visibilitychange/, "audio.ts must stop recording on visibilitychange");
assert.match(audioTs, /pagehide/, "audio.ts must stop recording on pagehide");
const mainTs = read("src/page/main.ts");
assert.match(mainTs, /mountAudioInputUI/, "main.ts must mount audio input UI");
const composerTs = read("src/page/composer.ts");
assert.match(composerTs, /getAttachedAudio/, "composer.ts must read attached audio before worker.postMessage");
const messagesTs = read("src/runtime/contracts/messages.ts");
assert.match(messagesTs, /export type AudioInput/, "messages.ts must define AudioInput");
const chatCss = readProductionChatCssBundle();
assert.match(chatCss, /\.audio-attach-bar\b/, "chat.css must style .audio-attach-bar");
assert.match(chatCss, /\.audio-wave-bar\b/, "chat.css must style .audio-wave-bar");

console.log("audio-input-check: ok (MIME negotiation, 16kHz PCM, mic lifecycle/track cleanup, format/duration guards, mono mix, waveform peaks, wiring verified)");
