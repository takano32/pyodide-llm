// src/page/voice-tts.ts (T934.2, T3163.2.1): Web Speech API shared types, TTS settings persistence,
// paragraph highlight synchronization, and sequential SpeechQueueController.

export type SpeechRecognitionEventLike = {
  results: ArrayLike<{
    isFinal: boolean;
    0: { transcript: string };
  }>;
};

export type SpeechRecognitionErrorEventLike = {
  error: string;
  message?: string;
};

export type SpeechRecognitionLike = {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
};

export type SpeechRecognitionConstructorLike = new () => SpeechRecognitionLike;

export type SpeechVoiceLike = {
  name: string;
  lang: string;
  default?: boolean;
};

export type SpeechUtteranceLike = {
  text: string;
  lang: string;
  rate?: number;
  voice?: SpeechVoiceLike | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
};

export type SpeechSynthesisLike = {
  speak(utterance: SpeechUtteranceLike): void;
  cancel(): void;
  getVoices?: () => readonly SpeechVoiceLike[];
  speaking?: boolean;
};

export interface TtsSettings {
  enabled: boolean;
  rate: number;
  voiceName: string;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export type VoiceEnv = {
  SpeechRecognition?: SpeechRecognitionConstructorLike;
  webkitSpeechRecognition?: SpeechRecognitionConstructorLike;
  speechSynthesis?: SpeechSynthesisLike;
  SpeechSynthesisUtterance?: new (text: string) => SpeechUtteranceLike;
  lang?: string;
};

export type VoiceSupport = {
  recognition: boolean;
  synthesis: boolean;
};

export const TTS_SETTINGS_STORAGE_KEY = "pyodide-llm:tts-settings";
export const MIN_TTS_RATE = 0.5;
export const MAX_TTS_RATE = 2.0;
export const DEFAULT_TTS_RATE = 1.0;

export function clampTtsRate(rate: number): number {
  if (!Number.isFinite(rate)) return DEFAULT_TTS_RATE;
  return Math.round(Math.min(MAX_TTS_RATE, Math.max(MIN_TTS_RATE, rate)) * 10) / 10;
}

function voiceDefaultStorage(): StorageLike | undefined {
  return typeof localStorage !== "undefined" ? localStorage : undefined;
}

export function loadTtsSettings(storage: StorageLike | undefined = voiceDefaultStorage()): TtsSettings {
  const fallback: TtsSettings = { enabled: false, rate: DEFAULT_TTS_RATE, voiceName: "" };
  if (!storage) return fallback;
  try {
    const raw = storage.getItem(TTS_SETTINGS_STORAGE_KEY);
    if (!raw) return fallback;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null) return fallback;
    return {
      enabled: "enabled" in parsed && typeof parsed.enabled === "boolean" ? parsed.enabled : false,
      rate: "rate" in parsed && typeof parsed.rate === "number" ? clampTtsRate(parsed.rate) : DEFAULT_TTS_RATE,
      voiceName: "voiceName" in parsed && typeof parsed.voiceName === "string" ? parsed.voiceName.trim() : "",
    };
  } catch (err) {
    console.warn("voice: failed to load persisted TTS settings", err);
    return fallback;
  }
}

export function saveTtsSettings(
  settings: TtsSettings,
  storage: StorageLike | undefined = voiceDefaultStorage(),
): TtsSettings {
  const normalized: TtsSettings = {
    enabled: Boolean(settings.enabled),
    rate: clampTtsRate(settings.rate),
    voiceName: settings.voiceName.trim(),
  };
  if (storage) {
    try {
      storage.setItem(TTS_SETTINGS_STORAGE_KEY, JSON.stringify(normalized));
    } catch (err) {
      console.warn("voice: failed to persist TTS settings", err);
    }
  }
  return normalized;
}

export const TTS_HIGHLIGHT_CLASS = "tts-reading-active";
export const TTS_PARAGRAPH_ATTR = "data-tts-paragraph";
export const TTS_ACTIVE_ATTR = "data-tts-active";

export interface TtsParagraphSegment {
  index: number;
  text: string;
}

export interface TtsHighlightElementLike {
  classList: {
    add(...tokens: string[]): void;
    remove(...tokens: string[]): void;
  };
  setAttribute(name: string, value: string): void;
  removeAttribute(name: string): void;
  scrollIntoView?: (options?: {
    behavior?: "auto" | "smooth";
    block?: "start" | "center" | "end" | "nearest";
  }) => void;
}

export type TtsHighlightListener = (index: number | null) => void;

export function splitTtsParagraphs(text: string): TtsParagraphSegment[] {
  const normalized = text.replace(/\r\n?/g, "\n");
  const lines = normalized.split(/\n+/);
  const segments: TtsParagraphSegment[] = [];
  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    segments.push({ index: segments.length, text: trimmed });
  }
  return segments;
}

export function setActiveTtsParagraph(
  elements: readonly TtsHighlightElementLike[],
  activeIndex: number | null,
  options?: { scroll?: boolean },
): number | null {
  for (const el of elements) {
    el.classList.remove(TTS_HIGHLIGHT_CLASS);
    el.removeAttribute(TTS_ACTIVE_ATTR);
    el.removeAttribute("aria-current");
  }
  if (
    activeIndex === null ||
    !Number.isInteger(activeIndex) ||
    activeIndex < 0 ||
    activeIndex >= elements.length
  ) {
    return null;
  }
  const target = elements[activeIndex];
  if (!target) return null;
  target.classList.add(TTS_HIGHLIGHT_CLASS);
  target.setAttribute(TTS_ACTIVE_ATTR, "true");
  target.setAttribute("aria-current", "true");
  if (options?.scroll && typeof target.scrollIntoView === "function") {
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  return activeIndex;
}

export function clearActiveTtsParagraph(elements: readonly TtsHighlightElementLike[]): void {
  setActiveTtsParagraph(elements, null);
}

export function createTtsParagraphHighlighter(
  elements: readonly TtsHighlightElementLike[],
  options?: { scroll?: boolean },
): {
  setActive: (index: number | null) => number | null;
  clear: () => void;
  getActiveIndex: () => number | null;
} {
  let current: number | null = null;
  for (let i = 0; i < elements.length; i += 1) {
    const el = elements[i];
    if (el) el.setAttribute(TTS_PARAGRAPH_ATTR, String(i));
  }
  return {
    setActive(index: number | null): number | null {
      current = setActiveTtsParagraph(elements, index, options);
      return current;
    },
    clear(): void {
      current = setActiveTtsParagraph(elements, null, options);
    },
    getActiveIndex(): number | null {
      return current;
    },
  };
}

interface QueuedUtterance {
  text: string;
  paragraphIndex: number | null;
}

export class SpeechQueueController {
  private readonly synth: SpeechSynthesisLike | undefined;
  private readonly UtteranceCtor: (new (text: string) => SpeechUtteranceLike) | undefined;
  private readonly queue: QueuedUtterance[] = [];
  private speaking = false;
  private activeIndex: number | null = null;
  private highlightListener: TtsHighlightListener | null = null;
  enabled = false;
  lang: string;
  rate = DEFAULT_TTS_RATE;
  voiceName = "";

  constructor(env: VoiceEnv, initial?: Partial<TtsSettings>) {
    this.synth = env.speechSynthesis;
    this.UtteranceCtor = env.SpeechSynthesisUtterance;
    this.lang = env.lang || "ja-JP";
    if (initial) this.applySettings(initial);
  }

  applySettings(settings: Partial<TtsSettings>): void {
    if (typeof settings.enabled === "boolean") this.enabled = settings.enabled;
    if (typeof settings.rate === "number") this.rate = clampTtsRate(settings.rate);
    if (typeof settings.voiceName === "string") this.voiceName = settings.voiceName.trim();
  }

  getSettings(): TtsSettings {
    return {
      enabled: this.enabled,
      rate: clampTtsRate(this.rate),
      voiceName: this.voiceName,
    };
  }

  get available(): boolean {
    return Boolean(this.synth && this.UtteranceCtor);
  }

  get pendingCount(): number {
    return this.queue.length;
  }

  get isSpeaking(): boolean {
    return this.speaking;
  }

  get activeParagraphIndex(): number | null {
    return this.activeIndex;
  }

  setHighlightListener(listener: TtsHighlightListener | null): void {
    this.highlightListener = listener;
  }

  enqueue(sentence: string, paragraphIndex?: number | null): boolean {
    if (!this.enabled || !this.synth || !this.UtteranceCtor) return false;
    const text = sentence.trim();
    if (!text) return false;
    const normalizedIndex =
      typeof paragraphIndex === "number" && Number.isInteger(paragraphIndex) && paragraphIndex >= 0
        ? paragraphIndex
        : null;
    this.queue.push({ text, paragraphIndex: normalizedIndex });
    if (!this.speaking) this.pump();
    return true;
  }

  enqueueParagraphs(input: string | readonly string[]): number {
    if (!this.enabled || !this.synth || !this.UtteranceCtor) return 0;
    let enqueued = 0;
    if (typeof input === "string") {
      const segments = splitTtsParagraphs(input);
      for (const seg of segments) {
        this.queue.push({ text: seg.text, paragraphIndex: seg.index });
        enqueued += 1;
      }
    } else {
      for (let i = 0; i < input.length; i += 1) {
        const raw = input[i];
        if (typeof raw !== "string") continue;
        const text = raw.trim();
        if (!text) continue;
        this.queue.push({ text, paragraphIndex: i });
        enqueued += 1;
      }
    }
    if (enqueued > 0 && !this.speaking) this.pump();
    return enqueued;
  }

  interrupt(): void {
    this.queue.length = 0;
    this.speaking = false;
    this.setActiveParagraphIndex(null);
    this.synth?.cancel();
  }

  private setActiveParagraphIndex(index: number | null): void {
    if (this.activeIndex === index) return;
    this.activeIndex = index;
    this.highlightListener?.(index);
  }

  private pump(): void {
    if (!this.synth || !this.UtteranceCtor) {
      this.speaking = false;
      this.setActiveParagraphIndex(null);
      return;
    }
    const next = this.queue.shift();
    if (!next) {
      this.speaking = false;
      this.setActiveParagraphIndex(null);
      return;
    }
    this.speaking = true;
    this.setActiveParagraphIndex(next.paragraphIndex);
    const utt = new this.UtteranceCtor(next.text);
    utt.lang = this.lang;
    utt.rate = clampTtsRate(this.rate);
    if (this.voiceName && typeof this.synth.getVoices === "function") {
      const matched = this.synth.getVoices().find((v) => v.name === this.voiceName);
      if (matched) {
        utt.voice = matched;
        if (matched.lang) utt.lang = matched.lang;
      }
    }
    utt.onend = () => {
      this.speaking = false;
      this.pump();
    };
    utt.onerror = () => {
      this.speaking = false;
      this.pump();
    };
    this.synth.speak(utt);
  }
}
