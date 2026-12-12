// tests/unit/browser-compat-text-decoder-stream.test.ts (T2793):
// Cross-browser compatibility tests for TextDecoder('utf-8', { stream: true }) multibyte chunk decoding.

import { describe, expect, it } from "vitest";
import { decodePresetQuery, encodePresetQuery, PRESET_SCHEMA_VERSION } from "../../src/page/presets.ts";

describe("Cross-browser TextDecoder('utf-8', { stream: true }) multibyte decoding (T2793)", () => {
  it("decodes 1-4 byte UTF-8 (ASCII, Japanese, emoji) identically when split at every single byte", () => {
    const sample = "Hello こんにちは世界！🚀🧪日本語のマルチバイト文字と絵文字👨‍👩‍👧‍👦テスト";
    const encoded = new TextEncoder().encode(sample);

    // 1-byte-at-a-time streaming decode
    const dec1 = new TextDecoder("utf-8", { fatal: true });
    let out1 = "";
    for (let i = 0; i < encoded.length; i += 1) {
      out1 += dec1.decode(encoded.subarray(i, i + 1), { stream: true });
    }
    out1 += dec1.decode();
    expect(out1).toBe(sample);

    // 2-byte-at-a-time streaming decode (splits 3-byte Japanese & 4-byte emoji mid-sequence)
    const dec2 = new TextDecoder("utf-8", { fatal: true });
    let out2 = "";
    for (let i = 0; i < encoded.length; i += 2) {
      out2 += dec2.decode(encoded.subarray(i, i + 2), { stream: true });
    }
    out2 += dec2.decode();
    expect(out2).toBe(sample);
  });

  it("rejects truncated or malformed UTF-8 sequences when fatal: true is set", () => {
    const dec = new TextDecoder("utf-8", { fatal: true });
    // First 2 bytes of 3-byte Japanese 'あ' (0xE3 0x81 0x82) without final byte
    expect(dec.decode(new Uint8Array([0xe3, 0x81]), { stream: true })).toBe("");
    expect(() => dec.decode()).toThrow(TypeError);

    // Overlong / invalid UTF-8 byte 0xFF
    expect(() => new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array([0xff]))).toThrow(TypeError);
  });

  it("round-trips Japanese preset queries via fatal UTF-8 TextDecoder in presets.ts", () => {
    const preset = {
      schema_version: PRESET_SCHEMA_VERSION,
      name: "日本語プリセット🚀",
      model: "gemma-2b",
      system_prompt: "あなたは親切なアシスタントです。",
      temperature: 0.7,
      top_p: 0.9,
      top_k: 40,
      max_tokens: 256,
      repeat_penalty: 1.1,
    };
    const encoded = encodePresetQuery(preset);
    const decoded = decodePresetQuery(encoded);
    expect(decoded).toMatchObject({
      name: preset.name,
      system_prompt: preset.system_prompt,
    });
  });
});
