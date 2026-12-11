// tests/contracts/audio-input-check.ts (T945.3.3, T1235):
// Verifies browser audio attachment validation, Safari/Chrome MediaRecorder MIME negotiation,
// 16kHz PCM resampling & decodeAudioBlobToPcm, stereo-to-mono mixing, waveform peaks,
// duration limit rejection, unsupported format errors, and composer/worker/CSS wiring.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  MAX_AUDIO_SECONDS,
  PREFERRED_RECORDER_MIMES,
  TARGET_AUDIO_SAMPLE_RATE,
  computeWaveformPeaks,
  decodeAudioBlobToPcm,
  extensionForAudioMime,
  mixToMonoFloat32,
  negotiateRecorderFormat,
  resamplePcmFloat32,
  validateAudioFile,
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

// 6. Waveform peaks normalization
const pcm = new Float32Array(360);
for (let i = 0; i < pcm.length; i += 1) {
  pcm[i] = Math.sin((2 * Math.PI * i) / 36) * (i / pcm.length);
}
const peaks = computeWaveformPeaks(pcm, 36);
assert.equal(peaks.length, 36);
assert.ok(peaks.every((p) => p >= 0.1 && p <= 1.0), "waveform peaks must be normalized in [0.1, 1.0]");
assert.ok(peaks[35] > peaks[0], "later louder bars must exceed initial quiet bars");

// 7. UI / Composer / Worker contract wiring
const mainTs = read("src/page/main.ts");
assert.match(mainTs, /mountAudioInputUI/, "main.ts must mount audio input UI");
const composerTs = read("src/page/composer.ts");
assert.match(composerTs, /getAttachedAudio/, "composer.ts must read attached audio before worker.postMessage");
const messagesTs = read("src/runtime/contracts/messages.ts");
assert.match(messagesTs, /export type AudioInput/, "messages.ts must define AudioInput");
const chatCss = read("src/styles/chat.css");
assert.match(chatCss, /\.audio-attach-bar\b/, "chat.css must style .audio-attach-bar");
assert.match(chatCss, /\.audio-wave-bar\b/, "chat.css must style .audio-wave-bar");

console.log("audio-input-check: ok (MIME negotiation, 16kHz PCM decode/resample, format/duration guards, mono mix, waveform peaks, wiring verified)");
