// src/page/voice-env.ts (T934.2, T3163.2.1): Browser Web Speech API feature detection and runtime adapter.
import type {
  SpeechRecognitionConstructorLike,
  SpeechRecognitionErrorEventLike,
  SpeechRecognitionEventLike,
  SpeechSynthesisLike,
  SpeechUtteranceLike,
  SpeechVoiceLike,
  VoiceEnv,
  VoiceSupport,
} from "./voice-tts.ts";

export function detectVoiceSupport(env: VoiceEnv): VoiceSupport {
  const recognition = Boolean(env.SpeechRecognition || env.webkitSpeechRecognition);
  const synthesis = Boolean(env.speechSynthesis && env.SpeechSynthesisUtterance);
  return { recognition, synthesis };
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
          getVoices() {
            const fn: unknown = Reflect.get(synthObj, "getVoices");
            if (typeof fn !== "function") return [];
            const raw: unknown = Reflect.apply(fn, synthObj, []);
            if (!Array.isArray(raw)) return [];
            const out: SpeechVoiceLike[] = [];
            for (const item of raw) {
              if (typeof item === "object" && item !== null && "name" in item && typeof item.name === "string") {
                const lang = "lang" in item && typeof item.lang === "string" ? item.lang : "";
                const isDef = "default" in item && typeof item.default === "boolean" ? item.default : false;
                out.push({ name: item.name, lang, default: isDef });
              }
            }
            return out;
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
