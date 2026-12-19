// Zero-footprint browser Web Speech API voice input & sentence readout controller (T934.2, T3163.2.1).
import { getDomElement } from "./dom-registry.ts";
import { browserVoiceEnv, detectVoiceSupport } from "./voice-env.ts";
import {
  clampTtsRate,
  clearActiveTtsParagraph,
  createTtsParagraphHighlighter,
  DEFAULT_TTS_RATE,
  loadTtsSettings,
  MAX_TTS_RATE,
  MIN_TTS_RATE,
  saveTtsSettings,
  setActiveTtsParagraph,
  SpeechQueueController,
  splitTtsParagraphs,
  TTS_ACTIVE_ATTR,
  TTS_HIGHLIGHT_CLASS,
  TTS_PARAGRAPH_ATTR,
  TTS_SETTINGS_STORAGE_KEY,
  type SpeechRecognitionConstructorLike,
  type SpeechRecognitionErrorEventLike,
  type SpeechRecognitionEventLike,
  type SpeechRecognitionLike,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
  type SpeechVoiceLike,
  type StorageLike,
  type TtsHighlightElementLike,
  type TtsHighlightListener,
  type TtsParagraphSegment,
  type TtsSettings,
  type VoiceEnv,
  type VoiceSupport,
} from "./voice-tts.ts";

export {
  browserVoiceEnv,
  clampTtsRate,
  clearActiveTtsParagraph,
  createTtsParagraphHighlighter,
  DEFAULT_TTS_RATE,
  detectVoiceSupport,
  loadTtsSettings,
  MAX_TTS_RATE,
  MIN_TTS_RATE,
  saveTtsSettings,
  setActiveTtsParagraph,
  SpeechQueueController,
  splitTtsParagraphs,
  TTS_ACTIVE_ATTR,
  TTS_HIGHLIGHT_CLASS,
  TTS_PARAGRAPH_ATTR,
  TTS_SETTINGS_STORAGE_KEY,
  type SpeechRecognitionConstructorLike,
  type SpeechRecognitionErrorEventLike,
  type SpeechRecognitionEventLike,
  type SpeechRecognitionLike,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
  type SpeechVoiceLike,
  type StorageLike,
  type TtsHighlightElementLike,
  type TtsHighlightListener,
  type TtsParagraphSegment,
  type TtsSettings,
  type VoiceEnv,
  type VoiceSupport,
};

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

let activeTts: SpeechQueueController | null = null;

export function getVoiceReadout(): SpeechQueueController | null {
  return activeTts;
}

export function mountVoiceUI(): { input: VoiceInputController; tts: SpeechQueueController } {
  const env = browserVoiceEnv();
  const support = detectVoiceSupport(env);
  const input = new VoiceInputController(env);
  const persisted = loadTtsSettings();
  const tts = new SpeechQueueController(env, persisted);
  activeTts = tts;

  const micBtn = getDomElement("voice-mic");
  const ttsRow = getDomElement("voice-tts-row");
  const ttsControls = getDomElement("voice-tts-controls");
  const ttsToggle = getDomElement("voice-tts-toggle");
  const ttsRate = getDomElement("voice-tts-rate");
  const ttsRateValue = getDomElement("voice-tts-rate-value");
  const ttsVoice = getDomElement("voice-tts-voice");
  const statusEl = getDomElement("voice-status");
  const promptEl = getDomElement("prompt");
  const runBtn = getDomElement("run");

  if (micBtn) micBtn.hidden = !support.recognition;
  if (ttsRow) ttsRow.hidden = !support.synthesis;
  if (ttsControls) ttsControls.hidden = !support.synthesis;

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

  const persistCurrentTts = () => {
    saveTtsSettings(tts.getSettings());
  };

  if (ttsToggle instanceof HTMLInputElement && support.synthesis) {
    ttsToggle.checked = tts.enabled;
    ttsToggle.addEventListener("change", () => {
      tts.enabled = ttsToggle.checked;
      if (!tts.enabled) tts.interrupt();
      persistCurrentTts();
    });
  }

  if (ttsRate instanceof HTMLInputElement && support.synthesis) {
    const syncRateLabel = () => {
      if (ttsRateValue) ttsRateValue.textContent = `${tts.rate.toFixed(1)}x`;
    };
    ttsRate.value = String(tts.rate);
    syncRateLabel();
    ttsRate.addEventListener("input", () => {
      tts.rate = clampTtsRate(Number.parseFloat(ttsRate.value));
      syncRateLabel();
      persistCurrentTts();
    });
  }

  if (ttsVoice instanceof HTMLSelectElement && support.synthesis) {
    const voices = env.speechSynthesis?.getVoices?.() ?? [];
    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = v.name;
      opt.textContent = v.lang ? `${v.name} (${v.lang})` : v.name;
      ttsVoice.appendChild(opt);
    }
    if (tts.voiceName && voices.some((v) => v.name === tts.voiceName)) {
      ttsVoice.value = tts.voiceName;
    }
    ttsVoice.addEventListener("change", () => {
      tts.voiceName = ttsVoice.value;
      persistCurrentTts();
    });
  }

  return { input, tts };
}
