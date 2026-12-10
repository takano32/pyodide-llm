// Contract test for T934.3.2 & T934.3.3: mock Web Speech API controllers + unsupported fallback + DOM hooks.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  SpeechQueueController,
  VoiceInputController,
  detectVoiceSupport,
  type SpeechRecognitionErrorEventLike,
  type SpeechRecognitionEventLike,
  type SpeechRecognitionLike,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
} from "../../src/page/voice.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

// 1. Mock SpeechRecognition start / transcript / permission error / stop
let latestRec: MockRecognition | null = null;
class MockRecognition implements SpeechRecognitionLike {
  lang = "";
  interimResults = false;
  continuous = false;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null = null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null = null;
  onend: (() => void) | null = null;
  started = false;
  stopped = false;
  constructor() {
    latestRec = this;
  }
  start(): void {
    this.started = true;
  }
  stop(): void {
    this.stopped = true;
    this.onend?.();
  }
  abort(): void {
    this.stopped = true;
  }
}

class MockUtterance implements SpeechUtteranceLike {
  text: string;
  lang = "";
  onend: (() => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(text: string) {
    this.text = text;
  }
}

{
  const spoken: MockUtterance[] = [];
  let cancelled = 0;
  const synth: SpeechSynthesisLike = {
    speak(u) {
      spoken.push(u as MockUtterance);
    },
    cancel() {
      cancelled += 1;
    },
  };

  const env = {
    SpeechRecognition: MockRecognition,
    speechSynthesis: synth,
    SpeechSynthesisUtterance: MockUtterance,
    lang: "ja-JP",
  };
  assert.deepEqual(detectVoiceSupport(env), { recognition: true, synthesis: true });

  // Voice input
  const input = new VoiceInputController(env);
  const transcripts: Array<[string, boolean]> = [];
  const errs: string[] = [];
  assert.equal(
    input.start({
      onTranscript: (t, f) => transcripts.push([t, f]),
      onError: (m) => errs.push(m),
    }),
    true,
  );
  assert.equal(input.isListening, true);
  latestRec?.onresult?.({ results: [{ isFinal: true, 0: { transcript: "こんにちは" } }] });
  assert.deepEqual(transcripts, [["こんにちは", true]]);
  latestRec?.onerror?.({ error: "not-allowed" });
  assert.ok(errs.some((e) => e.includes("permission denied")));

  // TTS queue & interrupt (default disabled)
  const tts = new SpeechQueueController(env);
  assert.equal(tts.enabled, false);
  assert.equal(tts.enqueue("ignored while off"), false);
  tts.enabled = true;
  assert.equal(tts.enqueue("First sentence."), true);
  assert.equal(tts.enqueue("Second sentence."), true);
  assert.equal(spoken.length, 1);
  assert.equal(spoken[0]?.text, "First sentence.");
  assert.equal(tts.pendingCount, 1);
  // Complete first utterance -> automatically pumps second
  spoken[0]?.onend?.();
  assert.equal(spoken.length, 2);
  assert.equal(spoken[1]?.text, "Second sentence.");
  // Interrupt clears queue and calls cancel
  tts.interrupt();
  assert.equal(cancelled, 1);
  assert.equal(tts.isSpeaking, false);
  assert.equal(tts.pendingCount, 0);
}

// 2. Unsupported environment gracefully reports unavailable without throwing
{
  const support = detectVoiceSupport({});
  assert.deepEqual(support, { recognition: false, synthesis: false });
  const input = new VoiceInputController({});
  const errs: string[] = [];
  assert.equal(input.available, false);
  assert.equal(
    input.start({ onTranscript: () => {}, onError: (m) => errs.push(m) }),
    false,
  );
  assert.equal(errs.length, 1);
  const tts = new SpeechQueueController({});
  tts.enabled = true;
  assert.equal(tts.available, false);
  assert.equal(tts.enqueue("hello"), false);
  tts.interrupt();
}

// 3. DOM hooks in index.html
const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
for (const id of ["voice-mic", "voice-tts-row", "voice-tts-toggle", "voice-status"]) {
  assert.ok(html.includes(`id="${id}"`), `index.html must include #${id}`);
}

console.log("voice-check: ok");
