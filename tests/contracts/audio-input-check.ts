// tests/contracts/audio-input-check.ts (T945.3.3):
// Verifies browser audio attachment validation, stereo-to-mono mixing, waveform peaks,
// duration limit rejection, unsupported format errors, and composer/worker/CSS wiring.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  MAX_AUDIO_SECONDS,
  computeWaveformPeaks,
  mixToMonoFloat32,
  validateAudioFile,
} from "../../src/page/audio.ts";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. Format & duration validation (T945.3.3)
assert.equal(MAX_AUDIO_SECONDS, 30, "MAX_AUDIO_SECONDS must default to 30s");
assert.equal(validateAudioFile("sample.wav", "audio/wav", 4.5).ok, true, ".wav must be accepted");
assert.equal(validateAudioFile("song.mp3", "audio/mpeg", 29.5).ok, true, ".mp3 must be accepted");
assert.equal(validateAudioFile("recording.webm", "audio/webm;codecs=opus", 10.0).ok, true, ".webm must be accepted");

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

// 2. Stereo-to-mono Float32 mixing & clamping
const left = new Float32Array([0.5, -0.5, 1.0, 0.0]);
const right = new Float32Array([0.5, 0.5, 1.0, -1.0]);
const mono = mixToMonoFloat32([left, right]);
assert.equal(mono.length, 4);
assert.ok(Math.abs(mono[0] - 0.5) < 1e-6);
assert.ok(Math.abs(mono[1] - 0.0) < 1e-6);
assert.ok(Math.abs(mono[2] - 1.0) < 1e-6);
assert.ok(Math.abs(mono[3] - -0.5) < 1e-6);

// 3. Waveform peaks normalization
const pcm = new Float32Array(360);
for (let i = 0; i < pcm.length; i += 1) {
  pcm[i] = Math.sin((2 * Math.PI * i) / 36) * (i / pcm.length);
}
const peaks = computeWaveformPeaks(pcm, 36);
assert.equal(peaks.length, 36);
assert.ok(peaks.every((p) => p >= 0.1 && p <= 1.0), "waveform peaks must be normalized in [0.1, 1.0]");
assert.ok(peaks[35] > peaks[0], "later louder bars must exceed initial quiet bars");

// 4. UI / Composer / Worker contract wiring
const mainTs = read("src/page/main.ts");
assert.match(mainTs, /mountAudioInputUI/, "main.ts must mount audio input UI");
const composerTs = read("src/page/composer.ts");
assert.match(composerTs, /getAttachedAudio/, "composer.ts must read attached audio before worker.postMessage");
const messagesTs = read("src/runtime/contracts/messages.ts");
assert.match(messagesTs, /export type AudioInput/, "messages.ts must define AudioInput");
const chatCss = read("src/styles/chat.css");
assert.match(chatCss, /\.audio-attach-bar\b/, "chat.css must style .audio-attach-bar");
assert.match(chatCss, /\.audio-wave-bar\b/, "chat.css must style .audio-wave-bar");

console.log("audio-input-check: ok (format/duration guards, mono mix, 36-bar waveform peaks, composer/worker wiring verified)");
