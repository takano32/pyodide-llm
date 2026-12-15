// tests/unit/voice-behavior-t3020.test.ts (T3020): Behavioral unit tests for
// voice.ts (VoiceInputController, SpeechQueueController, and mountVoiceUI).

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  SpeechQueueController,
  TTS_SETTINGS_STORAGE_KEY,
  VoiceInputController,
  mountVoiceUI,
  type SpeechRecognitionErrorEventLike,
  type SpeechRecognitionEventLike,
  type SpeechRecognitionLike,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
  type SpeechVoiceLike,
} from "../../src/page/voice.ts";

class FakeEvent {
  type: string;
  bubbles: boolean;

  constructor(type: string, init?: { bubbles?: boolean }) {
    this.type = type;
    this.bubbles = Boolean(init?.bubbles);
  }
}

class FakeElement {
  tagName: string;
  id = "";
  hidden = false;
  textContent = "";
  private readonly attrs = new Map<string, string>();
  private readonly listeners = new Map<string, Array<(e: FakeEvent) => void>>();
  readonly children: FakeElement[] = [];

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, String(value));
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  appendChild(child: FakeElement): FakeElement {
    this.children.push(child);
    return child;
  }

  addEventListener(type: string, fn: (e: FakeEvent) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }

  dispatchEvent(event: FakeEvent): boolean {
    for (const fn of [...(this.listeners.get(event.type) ?? [])]) {
      fn(event);
    }
    return true;
  }
}

class FakeHTMLButtonElement extends FakeElement {
  disabled = false;

  constructor() {
    super("button");
  }

  click(): void {
    if (this.disabled) return;
    this.dispatchEvent(new FakeEvent("click", { bubbles: true }));
  }
}

class FakeHTMLTextAreaElement extends FakeElement {
  value = "";

  constructor() {
    super("textarea");
  }
}

class FakeHTMLInputElement extends FakeElement {
  checked = false;
  value = "";

  constructor() {
    super("input");
  }
}

class FakeHTMLSelectElement extends FakeElement {
  value = "";

  constructor() {
    super("select");
  }
}

class FakeHTMLOptionElement extends FakeElement {
  value = "";

  constructor() {
    super("option");
  }
}

class FakeDocument {
  private readonly byId = new Map<string, FakeElement>();

  register(id: string, el: FakeElement): void {
    el.id = id;
    this.byId.set(id, el);
  }

  getElementById(id: string): FakeElement | null {
    return this.byId.get(id) ?? null;
  }

  createElement(tag: string): FakeElement {
    const lower = tag.toLowerCase();
    if (lower === "option") return new FakeHTMLOptionElement();
    if (lower === "button") return new FakeHTMLButtonElement();
    if (lower === "textarea") return new FakeHTMLTextAreaElement();
    if (lower === "input") return new FakeHTMLInputElement();
    if (lower === "select") return new FakeHTMLSelectElement();
    return new FakeElement(lower);
  }
}

class FakeMemoryStorage {
  private readonly map = new Map<string, string>();

  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

class FakeSpeechRecognition implements SpeechRecognitionLike {
  static instances: FakeSpeechRecognition[] = [];
  static throwOnStart = false;
  static throwOnStop = false;

  lang = "";
  interimResults = false;
  continuous = false;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null = null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null = null;
  onend: (() => void) | null = null;
  started = false;
  stopped = false;
  aborted = false;

  constructor() {
    FakeSpeechRecognition.instances.push(this);
  }

  start(): void {
    if (FakeSpeechRecognition.throwOnStart) {
      throw new Error("Audio capture failed");
    }
    this.started = true;
  }

  stop(): void {
    if (FakeSpeechRecognition.throwOnStop) {
      throw new Error("Already stopped");
    }
    this.stopped = true;
  }

  abort(): void {
    this.aborted = true;
  }

  emitResult(items: Array<{ transcript: string; isFinal: boolean }>): void {
    this.onresult?.({
      results: items.map((item) => ({
        isFinal: item.isFinal,
        0: { transcript: item.transcript },
      })),
    });
  }

  emitError(error: string): void {
    this.onerror?.({ error });
  }

  emitEnd(): void {
    this.onend?.();
  }
}

class FakeUtterance implements SpeechUtteranceLike {
  text: string;
  lang = "";
  rate?: number;
  voice?: SpeechVoiceLike | null;
  onend: (() => void) | null = null;
  onerror: (() => void) | null = null;

  constructor(text: string) {
    this.text = text;
  }
}

describe("T3020: voice.ts behavioral flows", () => {
  beforeEach(() => {
    FakeSpeechRecognition.instances = [];
    FakeSpeechRecognition.throwOnStart = false;
    FakeSpeechRecognition.throwOnStop = false;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("handles unsupported recognition and start/stop/re-start transitions in VoiceInputController", () => {
    const unsupported = new VoiceInputController({});
    expect(unsupported.available).toBe(false);
    expect(unsupported.isListening).toBe(false);

    const unsupportedErrors: string[] = [];
    const startedUnsupported = unsupported.start({
      onTranscript: vi.fn(),
      onError: (msg) => unsupportedErrors.push(msg),
    });
    expect(startedUnsupported).toBe(false);
    expect(unsupportedErrors).toEqual(["Voice input is not supported in this browser."]);

    const controller = new VoiceInputController({
      webkitSpeechRecognition: FakeSpeechRecognition,
      lang: "en-US",
    });
    expect(controller.available).toBe(true);

    const transcripts: Array<{ text: string; isFinal: boolean }> = [];
    const errors: string[] = [];
    let endCount = 0;

    expect(
      controller.start({
        onTranscript: (text, isFinal) => transcripts.push({ text, isFinal }),
        onError: (msg) => errors.push(msg),
        onEnd: () => {
          endCount += 1;
        },
      }),
    ).toBe(true);

    expect(controller.isListening).toBe(true);
    const first = FakeSpeechRecognition.instances[0];
    expect(first).toBeDefined();
    expect(first?.started).toBe(true);
    expect(first?.lang).toBe("en-US");
    expect(first?.interimResults).toBe(true);
    expect(first?.continuous).toBe(false);

    // Whitespace-only results are ignored; interim and final results are trimmed and forwarded
    first?.emitResult([{ transcript: "   ", isFinal: false }]);
    first?.emitResult([{ transcript: " hello ", isFinal: false }]);
    first?.emitResult([
      { transcript: "hello ", isFinal: true },
      { transcript: "world ", isFinal: true },
    ]);
    expect(transcripts).toEqual([
      { text: "hello", isFinal: false },
      { text: "hello world", isFinal: true },
    ]);

    // Starting a second session stops the active one first
    expect(
      controller.start({
        onTranscript: vi.fn(),
        onError: (msg) => errors.push(msg),
        onEnd: () => {
          endCount += 1;
        },
      }),
    ).toBe(true);
    expect(first?.stopped).toBe(true);
    expect(FakeSpeechRecognition.instances.length).toBe(2);

    const second = FakeSpeechRecognition.instances[1];
    FakeSpeechRecognition.throwOnStop = true;
    controller.stop();
    expect(controller.isListening).toBe(false);

    second?.emitEnd();
    expect(endCount).toBe(1);
    expect(errors).toEqual([]);
  });

  it("handles permission-denied, aborted, generic errors, and start() throw recovery", () => {
    const controller = new VoiceInputController({
      SpeechRecognition: FakeSpeechRecognition,
      lang: "en-US",
    });

    const errors: string[] = [];
    controller.start({
      onTranscript: vi.fn(),
      onError: (msg) => errors.push(msg),
    });
    const rec1 = FakeSpeechRecognition.instances[0];
    rec1?.emitError("not-allowed");
    expect(controller.isListening).toBe(false);
    expect(errors).toEqual(["Microphone permission denied."]);

    controller.start({
      onTranscript: vi.fn(),
      onError: (msg) => errors.push(msg),
    });
    const rec2 = FakeSpeechRecognition.instances[1];
    rec2?.emitError("service-not-allowed");
    expect(controller.isListening).toBe(false);
    expect(errors).toEqual(["Microphone permission denied.", "Microphone permission denied."]);

    controller.start({
      onTranscript: vi.fn(),
      onError: (msg) => errors.push(msg),
    });
    const rec3 = FakeSpeechRecognition.instances[2];
    rec3?.emitError("aborted");
    expect(controller.isListening).toBe(false);
    expect(errors.length).toBe(2);

    controller.start({
      onTranscript: vi.fn(),
      onError: (msg) => errors.push(msg),
    });
    const rec4 = FakeSpeechRecognition.instances[3];
    rec4?.emitError("network");
    expect(errors[2]).toBe("Voice input error: network");

    // Synchronous rec.start() failure cleans up listening state and reports friendly error
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    FakeSpeechRecognition.throwOnStart = true;
    const ok = controller.start({
      onTranscript: vi.fn(),
      onError: (msg) => errors.push(msg),
    });
    expect(ok).toBe(false);
    expect(controller.isListening).toBe(false);
    expect(errors[3]).toBe("Could not start voice input.");
  });

  it("queues, pumps, recovers from utterance errors, and interrupts in SpeechQueueController", () => {
    const spoken: SpeechUtteranceLike[] = [];
    let cancelled = 0;
    const voices: SpeechVoiceLike[] = [{ name: "Kyoko", lang: "ja-JP", default: true }];
    const synth: SpeechSynthesisLike = {
      speak: (u) => {
        spoken.push(u);
      },
      cancel: () => {
        cancelled += 1;
      },
      getVoices: () => voices,
    };

    const tts = new SpeechQueueController(
      {
        speechSynthesis: synth,
        SpeechSynthesisUtterance: FakeUtterance,
        lang: "en-US",
      },
      { enabled: false, rate: 1.2, voiceName: "Kyoko" },
    );

    expect(tts.available).toBe(true);
    expect(tts.enqueue("Ignored while disabled")).toBe(false);

    tts.applySettings({ enabled: true });
    const highlights: Array<number | null> = [];
    tts.setHighlightListener((idx) => highlights.push(idx));

    const count = tts.enqueueParagraphs("First line.\n\nSecond line.\nThird line.");
    expect(count).toBe(3);
    expect(tts.isSpeaking).toBe(true);
    expect(tts.activeParagraphIndex).toBe(0);
    expect(spoken.length).toBe(1);
    expect(spoken[0]?.text).toBe("First line.");
    expect(spoken[0]?.voice?.name).toBe("Kyoko");
    expect(spoken[0]?.lang).toBe("ja-JP");
    expect(spoken[0]?.rate).toBe(1.2);

    // Error on first utterance advances to second utterance
    spoken[0]?.onerror?.();
    expect(spoken.length).toBe(2);
    expect(tts.activeParagraphIndex).toBe(1);
    expect(spoken[1]?.text).toBe("Second line.");

    // Interrupt clears remaining queue, resets highlight, and cancels synthesis
    tts.interrupt();
    expect(cancelled).toBe(1);
    expect(tts.isSpeaking).toBe(false);
    expect(tts.pendingCount).toBe(0);
    expect(tts.activeParagraphIndex).toBeNull();
    expect(highlights).toEqual([0, 1, null]);
  });

  it("wires mountVoiceUI controls, hides unsupported UI, and handles mic/TTS DOM interactions", () => {
    const doc = new FakeDocument();
    const micBtn = new FakeHTMLButtonElement();
    const ttsRow = new FakeElement("div");
    const ttsControls = new FakeElement("div");
    const ttsToggle = new FakeHTMLInputElement();
    const ttsRate = new FakeHTMLInputElement();
    const ttsRateValue = new FakeElement("span");
    const ttsVoice = new FakeHTMLSelectElement();
    const statusEl = new FakeElement("div");
    const promptEl = new FakeHTMLTextAreaElement();
    const runBtn = new FakeHTMLButtonElement();

    doc.register("voice-mic", micBtn);
    doc.register("voice-tts-row", ttsRow);
    doc.register("voice-tts-controls", ttsControls);
    doc.register("voice-tts-toggle", ttsToggle);
    doc.register("voice-tts-rate", ttsRate);
    doc.register("voice-tts-rate-value", ttsRateValue);
    doc.register("voice-tts-voice", ttsVoice);
    doc.register("voice-status", statusEl);
    doc.register("prompt", promptEl);
    doc.register("run", runBtn);

    const storage = new FakeMemoryStorage();
    vi.stubGlobal("document", doc);
    vi.stubGlobal("localStorage", storage);
    vi.stubGlobal("navigator", { language: "en-US" });
    vi.stubGlobal("Event", FakeEvent);
    vi.stubGlobal("HTMLButtonElement", FakeHTMLButtonElement);
    vi.stubGlobal("HTMLTextAreaElement", FakeHTMLTextAreaElement);
    vi.stubGlobal("HTMLInputElement", FakeHTMLInputElement);
    vi.stubGlobal("HTMLSelectElement", FakeHTMLSelectElement);

    // Unsupported environment hides both mic and TTS controls
    mountVoiceUI();
    expect(micBtn.hidden).toBe(true);
    expect(ttsRow.hidden).toBe(true);
    expect(ttsControls.hidden).toBe(true);

    // Supported environment wires mic and TTS controls
    let cancelCalls = 0;
    const promptInputs: string[] = [];
    promptEl.addEventListener("input", () => {
      promptInputs.push(promptEl.value);
    });
    let runClicks = 0;
    runBtn.addEventListener("click", () => {
      runClicks += 1;
    });

    vi.stubGlobal("SpeechRecognition", FakeSpeechRecognition);
    vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
    vi.stubGlobal("speechSynthesis", {
      speak: vi.fn(),
      cancel: () => {
        cancelCalls += 1;
      },
      getVoices: () => [{ name: "Samantha", lang: "en-US", default: true }],
    });

    const mounted = mountVoiceUI();
    expect(micBtn.hidden).toBe(false);
    expect(ttsRow.hidden).toBe(false);
    expect(ttsControls.hidden).toBe(false);
    expect(ttsVoice.children.length).toBe(1);

    // Click mic -> interrupts TTS, sets aria-pressed, shows Listening…
    micBtn.click();
    expect(cancelCalls).toBe(1);
    expect(micBtn.getAttribute("aria-pressed")).toBe("true");
    expect(statusEl.textContent).toBe("Listening…");
    expect(statusEl.hidden).toBe(false);
    expect(mounted.input.isListening).toBe(true);

    // Final transcript populates prompt, fires input, clears status, and clicks run
    const rec = FakeSpeechRecognition.instances[0];
    rec?.emitResult([{ transcript: "Explain WebGPU", isFinal: true }]);
    expect(promptEl.value).toBe("Explain WebGPU");
    expect(promptInputs).toEqual(["Explain WebGPU"]);
    expect(statusEl.hidden).toBe(true);
    expect(runClicks).toBe(1);

    // Permission denied resets aria-pressed and displays message
    rec?.emitError("not-allowed");
    expect(micBtn.getAttribute("aria-pressed")).toBe("false");
    expect(statusEl.textContent).toBe("Microphone permission denied.");
    expect(statusEl.hidden).toBe(false);

    // Clicking mic while listening stops it cleanly
    micBtn.click();
    expect(mounted.input.isListening).toBe(true);
    micBtn.click();
    expect(mounted.input.isListening).toBe(false);
    expect(micBtn.getAttribute("aria-pressed")).toBe("false");
    expect(statusEl.hidden).toBe(true);

    // TTS toggle & rate persist to localStorage
    ttsToggle.checked = true;
    ttsToggle.dispatchEvent(new FakeEvent("change"));
    ttsRate.value = "1.5";
    ttsRate.dispatchEvent(new FakeEvent("input"));
    expect(ttsRateValue.textContent).toBe("1.5x");
    const saved = storage.getItem(TTS_SETTINGS_STORAGE_KEY);
    expect(saved).toContain('"enabled":true');
    expect(saved).toContain('"rate":1.5');
  });
});
