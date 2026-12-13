import { describe, expect, it } from "vitest";
import {
  clearActiveTtsParagraph,
  createTtsParagraphHighlighter,
  SpeechQueueController,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
  splitTtsParagraphs,
  setActiveTtsParagraph,
  TTS_ACTIVE_ATTR,
  TTS_HIGHLIGHT_CLASS,
  TTS_PARAGRAPH_ATTR,
  type TtsHighlightElementLike,
  type VoiceEnv,
} from "../../src/page/voice.js";

function createFakeElement(): {
  element: TtsHighlightElementLike;
  classes: Set<string>;
  attrs: Map<string, string>;
  scrollCalls: number;
} {
  const classes = new Set<string>();
  const attrs = new Map<string, string>();
  const state = { scrollCalls: 0 };
  const element: TtsHighlightElementLike = {
    classList: {
      add(...tokens: string[]) {
        for (const token of tokens) classes.add(token);
      },
      remove(...tokens: string[]) {
        for (const token of tokens) classes.delete(token);
      },
    },
    setAttribute(name: string, value: string) {
      attrs.set(name, value);
    },
    removeAttribute(name: string) {
      attrs.delete(name);
    },
    scrollIntoView() {
      state.scrollCalls += 1;
    },
  };
  return {
    element,
    classes,
    attrs,
    get scrollCalls() {
      return state.scrollCalls;
    },
  };
}

function createFakeVoiceEnv(): {
  env: VoiceEnv;
  spoken: SpeechUtteranceLike[];
  cancelledCount: () => number;
} {
  const spoken: SpeechUtteranceLike[] = [];
  let cancelled = 0;

  class FakeUtterance implements SpeechUtteranceLike {
    text: string;
    lang = "";
    rate?: number;
    onend: (() => void) | null = null;
    onerror: (() => void) | null = null;

    constructor(text: string) {
      this.text = text;
    }
  }

  const speechSynthesis: SpeechSynthesisLike = {
    speak(utterance: SpeechUtteranceLike) {
      spoken.push(utterance);
    },
    cancel() {
      cancelled += 1;
    },
  };

  return {
    env: {
      speechSynthesis,
      SpeechSynthesisUtterance: FakeUtterance,
      lang: "ja-JP",
    },
    spoken,
    cancelledCount: () => cancelled,
  };
}

describe("T2885: TTS paragraph indexing and active highlight", () => {
  it("splits multi-paragraph text into trimmed, sequentially indexed segments", () => {
    expect(splitTtsParagraphs("")).toEqual([]);
    expect(splitTtsParagraphs("   \n\t\r\n  ")).toEqual([]);
    expect(splitTtsParagraphs("単一の段落です。")).toEqual([{ index: 0, text: "単一の段落です。" }]);
    expect(splitTtsParagraphs("  第一段落。\r\n\r\n  \n第二段落。\n\n第三段落。  ")).toEqual([
      { index: 0, text: "第一段落。" },
      { index: 1, text: "第二段落。" },
      { index: 2, text: "第三段落。" },
    ]);
  });

  it("tracks activeParagraphIndex across queued paragraphs and clears on completion or interrupt", () => {
    const { env, spoken, cancelledCount } = createFakeVoiceEnv();
    const tts = new SpeechQueueController(env, { enabled: true });
    const history: Array<number | null> = [];
    tts.setHighlightListener((idx) => {
      history.push(idx);
    });

    const count = tts.enqueueParagraphs("一段落目。\n\n二段落目。\n三段落目。");
    expect(count).toBe(3);
    expect(tts.isSpeaking).toBe(true);
    expect(tts.activeParagraphIndex).toBe(0);
    expect(history).toEqual([0]);
    expect(spoken.length).toBe(1);
    expect(spoken[0]?.text).toBe("一段落目。");

    spoken[0]?.onend?.();
    expect(tts.activeParagraphIndex).toBe(1);
    expect(spoken.length).toBe(2);
    expect(spoken[1]?.text).toBe("二段落目。");

    // Advance via onerror to ensure error recovery still progresses highlight
    spoken[1]?.onerror?.();
    expect(tts.activeParagraphIndex).toBe(2);
    expect(spoken.length).toBe(3);
    expect(spoken[2]?.text).toBe("三段落目。");

    spoken[2]?.onend?.();
    expect(tts.isSpeaking).toBe(false);
    expect(tts.activeParagraphIndex).toBeNull();
    expect(history).toEqual([0, 1, 2, null]);

    // Interrupt clears highlight immediately
    tts.enqueueParagraphs(["A", "B"]);
    expect(tts.activeParagraphIndex).toBe(0);
    tts.interrupt();
    expect(cancelledCount()).toBe(1);
    expect(tts.isSpeaking).toBe(false);
    expect(tts.pendingCount).toBe(0);
    expect(tts.activeParagraphIndex).toBeNull();
  });

  it("preserves array indices when non-string/blank slots exist and supports single enqueue", () => {
    const { env, spoken } = createFakeVoiceEnv();
    const tts = new SpeechQueueController(env, { enabled: true });

    const count = tts.enqueueParagraphs(["First", "   ", "Third"]);
    expect(count).toBe(2);
    expect(tts.activeParagraphIndex).toBe(0);
    spoken[0]?.onend?.();
    expect(tts.activeParagraphIndex).toBe(2);
    spoken[1]?.onend?.();
    expect(tts.activeParagraphIndex).toBeNull();

    expect(tts.enqueue("Plain sentence")).toBe(true);
    expect(tts.activeParagraphIndex).toBeNull();
    spoken[2]?.onend?.();

    expect(tts.enqueue("Indexed sentence", 4)).toBe(true);
    expect(tts.activeParagraphIndex).toBe(4);
  });

  it("highlights and clears DOM-like paragraph elements cleanly", () => {
    const el0 = createFakeElement();
    const el1 = createFakeElement();
    const el2 = createFakeElement();
    const elements = [el0.element, el1.element, el2.element];

    const highlighter = createTtsParagraphHighlighter(elements, { scroll: true });
    expect(el0.attrs.get(TTS_PARAGRAPH_ATTR)).toBe("0");
    expect(el1.attrs.get(TTS_PARAGRAPH_ATTR)).toBe("1");
    expect(el2.attrs.get(TTS_PARAGRAPH_ATTR)).toBe("2");

    expect(highlighter.setActive(1)).toBe(1);
    expect(highlighter.getActiveIndex()).toBe(1);
    expect(el0.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(false);
    expect(el1.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(true);
    expect(el1.attrs.get(TTS_ACTIVE_ATTR)).toBe("true");
    expect(el1.attrs.get("aria-current")).toBe("true");
    expect(el1.scrollCalls).toBe(1);

    // Out-of-bounds clears existing highlight without throwing
    expect(setActiveTtsParagraph(elements, 99)).toBeNull();
    expect(el1.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(false);
    expect(el1.attrs.has(TTS_ACTIVE_ATTR)).toBe(false);
    expect(el1.attrs.has("aria-current")).toBe(false);

    highlighter.setActive(2);
    expect(el2.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(true);
    highlighter.clear();
    expect(highlighter.getActiveIndex()).toBeNull();
    expect(el2.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(false);

    setActiveTtsParagraph(elements, 0);
    expect(el0.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(true);
    clearActiveTtsParagraph(elements);
    expect(el0.classes.has(TTS_HIGHLIGHT_CLASS)).toBe(false);
  });
});
