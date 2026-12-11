// Zero-footprint browser Web Speech API voice input & sentence readout controller (T934.2).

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

export type SpeechUtteranceLike = {
  text: string;
  lang: string;
  onend: (() => void) | null;
  onerror: (() => void) | null;
};

export type SpeechSynthesisLike = {
  speak(utterance: SpeechUtteranceLike): void;
  cancel(): void;
  speaking?: boolean;
};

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

export function detectVoiceSupport(env: VoiceEnv): VoiceSupport {
  const recognition = Boolean(env.SpeechRecognition || env.webkitSpeechRecognition);
  const synthesis = Boolean(env.speechSynthesis && env.SpeechSynthesisUtterance);
  return { recognition, synthesis };
}

export class SpeechQueueController {
  private readonly synth: SpeechSynthesisLike | undefined;
  private readonly UtteranceCtor: (new (text: string) => SpeechUtteranceLike) | undefined;
  private readonly queue: string[] = [];
  private speaking = false;
  enabled = false;
  lang: string;

  constructor(env: VoiceEnv) {
    this.synth = env.speechSynthesis;
    this.UtteranceCtor = env.SpeechSynthesisUtterance;
    this.lang = env.lang || "ja-JP";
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

  enqueue(sentence: string): boolean {
    if (!this.enabled || !this.synth || !this.UtteranceCtor) return false;
    const text = sentence.trim();
    if (!text) return false;
    this.queue.push(text);
    if (!this.speaking) this.pump();
    return true;
  }

  interrupt(): void {
    this.queue.length = 0;
    this.speaking = false;
    this.synth?.cancel();
  }

  private pump(): void {
    if (!this.synth || !this.UtteranceCtor) {
      this.speaking = false;
      return;
    }
    const next = this.queue.shift();
    if (!next) {
      this.speaking = false;
      return;
    }
    this.speaking = true;
    const utt = new this.UtteranceCtor(next);
    utt.lang = this.lang;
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

export class VoiceInputController {
  private readonly Ctor: SpeechRecognitionConstructorLike | undefined;
  private active: SpeechRecognitionLike | null = null;
  private listening = false;
  lang: string;

  constructor(env: VoiceEnv) {
    this.Ctor = env.SpeechRecognition || env.webkitSpeechRecognition;
    this.lang = env.lang || "ja-JP";
  }

  get available(): boolean {
    return Boolean(this.Ctor);
  }

  get isListening(): boolean {
    return this.listening;
  }

  start(callbacks: {
    onTranscript: (text: string, isFinal: boolean) => void;
    onError: (message: string) => void;
    onEnd?: () => void;
  }): boolean {
    if (!this.Ctor) {
      callbacks.onError("Voice input is not supported in this browser.");
      return false;
    }
    if (this.listening) this.stop();
    const rec = new this.Ctor();
    rec.lang = this.lang;
    rec.interimResults = true;
    rec.continuous = false;
    rec.onresult = (event) => {
      let combined = "";
      let isFinal = false;
      for (let i = 0; i < event.results.length; i += 1) {
        const res = event.results[i];
        if (!res) continue;
        combined += res[0]?.transcript ?? "";
        if (res.isFinal) isFinal = true;
      }
      if (combined.trim()) callbacks.onTranscript(combined.trim(), isFinal);
    };
    rec.onerror = (event) => {
      this.listening = false;
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        callbacks.onError("Microphone permission denied.");
      } else if (event.error !== "aborted") {
        callbacks.onError(`Voice input error: ${event.error}`);
      }
    };
    rec.onend = () => {
      this.listening = false;
      this.active = null;
      callbacks.onEnd?.();
    };
    this.active = rec;
    this.listening = true;
    try {
      rec.start();
      return true;
    } catch (error) {
      console.warn(`voice: speech recognition start failed (${String(error)}): microphone input unavailable`);
      this.listening = false;
      this.active = null;
      callbacks.onError("Could not start voice input.");
      return false;
    }
  }

  stop(): void {
    this.listening = false;
    try {
      this.active?.stop();
    } catch {
      // ignore stop errors when already inactive
    }
    this.active = null;
  }
}

function invokeMethod(target: object, key: string, args: unknown[]): void {
  const fn: unknown = Reflect.get(target, key);
  if (typeof fn === "function") Reflect.apply(fn, target, args);
}

export function browserVoiceEnv(): VoiceEnv {
  const nav = typeof navigator !== "undefined" ? navigator.language : undefined;
  const g: Record<string, unknown> = Object(globalThis);
  const rec = typeof g.SpeechRecognition === "function" ? g.SpeechRecognition : undefined;
  const wrec = typeof g.webkitSpeechRecognition === "function" ? g.webkitSpeechRecognition : undefined;
  const synthObj = g.speechSynthesis;
  const uttCtor = typeof g.SpeechSynthesisUtterance === "function" ? g.SpeechSynthesisUtterance : undefined;
  const speechSynthesis: SpeechSynthesisLike | undefined =
    synthObj && typeof synthObj === "object" && "speak" in synthObj && "cancel" in synthObj
      ? {
          speak(u) {
            invokeMethod(synthObj, "speak", [u]);
          },
          cancel() {
            invokeMethod(synthObj, "cancel", []);
          },
        }
      : undefined;
  const wrapRec = (ctor: unknown): SpeechRecognitionConstructorLike | undefined => {
    if (typeof ctor !== "function") return undefined;
    const fn = ctor;
    return class {
      lang = "";
      interimResults = false;
      continuous = false;
      onresult: ((event: SpeechRecognitionEventLike) => void) | null = null;
      onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null = null;
      onend: (() => void) | null = null;
      private readonly raw: object = Object(Reflect.construct(fn, []));
      start(): void {
        Reflect.set(this.raw, "lang", this.lang);
        Reflect.set(this.raw, "interimResults", this.interimResults);
        Reflect.set(this.raw, "continuous", this.continuous);
        Reflect.set(this.raw, "onresult", this.onresult);
        Reflect.set(this.raw, "onerror", this.onerror);
        Reflect.set(this.raw, "onend", this.onend);
        invokeMethod(this.raw, "start", []);
      }
      stop(): void {
        invokeMethod(this.raw, "stop", []);
      }
      abort(): void {
        invokeMethod(this.raw, "abort", []);
      }
    };
  };
  let SpeechSynthesisUtterance: (new (text: string) => SpeechUtteranceLike) | undefined;
  if (typeof uttCtor === "function") {
    const fn = uttCtor;
    SpeechSynthesisUtterance = class {
      text: string;
      lang = "";
      onend: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(text: string) {
        this.text = text;
        const raw: object = Object(Reflect.construct(fn, [text]));
        return Object.assign(raw, { text, lang: this.lang, onend: null, onerror: null });
      }
    };
  }
  return {
    SpeechRecognition: wrapRec(rec),
    webkitSpeechRecognition: wrapRec(wrec),
    speechSynthesis,
    SpeechSynthesisUtterance,
    lang: nav || "ja-JP",
  };
}
let activeTts: SpeechQueueController | null = null;

export function getVoiceReadout(): SpeechQueueController | null {
  return activeTts;
}

export function mountVoiceUI(): { input: VoiceInputController; tts: SpeechQueueController } {
  const env = browserVoiceEnv();
  const support = detectVoiceSupport(env);
  const input = new VoiceInputController(env);
  const tts = new SpeechQueueController(env);
  activeTts = tts;

  const micBtn = document.getElementById("voice-mic");
  const ttsRow = document.getElementById("voice-tts-row");
  const ttsToggle = document.getElementById("voice-tts-toggle");
  const statusEl = document.getElementById("voice-status");
  const promptEl = document.getElementById("prompt");
  const runBtn = document.getElementById("run");

  if (micBtn) micBtn.hidden = !support.recognition;
  if (ttsRow) ttsRow.hidden = !support.synthesis;

  const showStatus = (msg: string) => {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.hidden = !msg;
  };

  if (micBtn instanceof HTMLButtonElement && support.recognition) {
    micBtn.addEventListener("click", () => {
      if (input.isListening) {
        input.stop();
        micBtn.setAttribute("aria-pressed", "false");
        showStatus("");
        return;
      }
      tts.interrupt();
      micBtn.setAttribute("aria-pressed", "true");
      showStatus("Listening…");
      input.start({
        onTranscript: (text, isFinal) => {
          if (promptEl instanceof HTMLTextAreaElement) {
            promptEl.value = text;
            promptEl.dispatchEvent(new Event("input", { bubbles: true }));
          }
          if (isFinal) {
            showStatus("");
            if (runBtn instanceof HTMLButtonElement && !runBtn.disabled) {
              runBtn.click();
            }
          }
        },
        onError: (message) => {
          micBtn.setAttribute("aria-pressed", "false");
          showStatus(message);
        },
        onEnd: () => {
          micBtn.setAttribute("aria-pressed", "false");
        },
      });
    });
  }

  if (ttsToggle instanceof HTMLInputElement && support.synthesis) {
    ttsToggle.checked = false;
    ttsToggle.addEventListener("change", () => {
      tts.enabled = ttsToggle.checked;
      if (!tts.enabled) tts.interrupt();
    });
  }

  return { input, tts };
}
