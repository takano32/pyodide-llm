// T1259: Verify TTS rate & voice settings persistence and restoration across reloads/revisits.

import { describe, expect, it } from "vitest";
import {
  DEFAULT_TTS_RATE,
  MAX_TTS_RATE,
  MIN_TTS_RATE,
  SpeechQueueController,
  TTS_SETTINGS_STORAGE_KEY,
  clampTtsRate,
  loadTtsSettings,
  saveTtsSettings,
  type SpeechUtteranceLike,
  type SpeechVoiceLike,
  type StorageLike,
  type VoiceEnv,
} from "../../src/page/voice.ts";

function createMemoryStorage(): StorageLike & { raw: Map<string, string> } {
  const raw = new Map<string, string>();
  return {
    raw,
    getItem: (key) => raw.get(key) ?? null,
    setItem: (key, value) => {
      raw.set(key, value);
    },
  };
}

describe("TTS rate and voice persistence & revisit restoration (T1259)", () => {
  it("clamps rate within [0.5, 2.0] and handles corrupt storage gracefully", () => {
    expect(clampTtsRate(0.1)).toBe(MIN_TTS_RATE);
    expect(clampTtsRate(5.0)).toBe(MAX_TTS_RATE);
    expect(clampTtsRate(Number.NaN)).toBe(DEFAULT_TTS_RATE);
    expect(clampTtsRate(1.34)).toBe(1.3);

    const storage = createMemoryStorage();
    storage.setItem(TTS_SETTINGS_STORAGE_KEY, "{broken-json");
    expect(loadTtsSettings(storage)).toEqual({
      enabled: false,
      rate: DEFAULT_TTS_RATE,
      voiceName: "",
    });
  });

  it("persists enabled/rate/voiceName and restores them on a fresh SpeechQueueController revisit", () => {
    const storage = createMemoryStorage();
    const saved = saveTtsSettings(
      { enabled: true, rate: 1.4, voiceName: "Kyoko" },
      storage,
    );
    expect(saved).toEqual({ enabled: true, rate: 1.4, voiceName: "Kyoko" });

    // Simulate reload / revisit with fresh controller reading persisted storage
    const restored = loadTtsSettings(storage);
    expect(restored).toEqual({ enabled: true, rate: 1.4, voiceName: "Kyoko" });

    const spoken: SpeechUtteranceLike[] = [];
    const voices: SpeechVoiceLike[] = [
      { name: "Samantha", lang: "en-US" },
      { name: "Kyoko", lang: "ja-JP", default: true },
    ];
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
    const env: VoiceEnv = {
      lang: "en-US",
      SpeechSynthesisUtterance: FakeUtterance,
      speechSynthesis: {
        speak(u) {
          spoken.push(u);
          u.onend?.();
        },
        cancel() {},
        getVoices: () => voices,
      },
    };

    const tts = new SpeechQueueController(env, restored);
    expect(tts.enqueue("こんにちは世界。")).toBe(true);
    expect(spoken).toHaveLength(1);
    expect(spoken[0]?.rate).toBe(1.4);
    expect(spoken[0]?.voice?.name).toBe("Kyoko");
    expect(spoken[0]?.lang).toBe("ja-JP");
  });

  it("falls back cleanly to default voice when persisted voiceName is missing on another device", () => {
    const spoken: SpeechUtteranceLike[] = [];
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
    const env: VoiceEnv = {
      lang: "en-US",
      SpeechSynthesisUtterance: FakeUtterance,
      speechSynthesis: {
        speak(u) {
          spoken.push(u);
          u.onend?.();
        },
        cancel() {},
        getVoices: () => [{ name: "OtherVoice", lang: "en-US" }],
      },
    };

    const tts = new SpeechQueueController(env, {
      enabled: true,
      rate: 1.2,
      voiceName: "MissingVoice",
    });
    expect(tts.enqueue("Hello world.")).toBe(true);
    expect(spoken[0]?.rate).toBe(1.2);
    expect(spoken[0]?.voice).toBeUndefined();
    expect(spoken[0]?.lang).toBe("en-US");
  });
});
