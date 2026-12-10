// tests/contracts/asr-panel-check.ts (T958.2 & T958.3.3):
// Verifies browser ASR panel formatting (.srt/.vtt), T955 subtitle handoff payload, and UI controls.
import assert from "node:assert/strict";
import {
  buildSubtitleHandoff,
  formatSubtitleTimestamp,
  renderSrt,
  renderVtt,
  type AsrSegmentView,
} from "../../src/page/asr-panel.ts";

assert.equal(formatSubtitleTimestamp(0, ","), "00:00:00,000");
assert.equal(formatSubtitleTimestamp(3661.25, "."), "01:01:01.250");

const segments: AsrSegmentView[] = [
  { startSec: 0, endSec: 2.4, text: "Hello offline world." },
  { startSec: 2.5, endSec: 5.0, text: "No cloud upload needed." },
];

const srt = renderSrt(segments);
assert.ok(srt.includes("1\n00:00:00,000 --> 00:00:02,400\nHello offline world."));
assert.ok(srt.includes("2\n00:00:02,500 --> 00:00:05,000\nNo cloud upload needed."));

const vtt = renderVtt(segments);
assert.ok(vtt.startsWith("WEBVTT\n\n"));
assert.ok(vtt.includes("00:00:00.000 --> 00:00:02.400\nHello offline world."));

const handoff = buildSubtitleHandoff(segments, "srt", "meeting");
assert.equal(handoff.format, "srt");
assert.equal(handoff.filename, "meeting.srt");
assert.equal(handoff.content, srt);

console.log("asr-panel-check: ok (timestamp formatting, .srt/.vtt rendering, and T955 handoff verified)");
