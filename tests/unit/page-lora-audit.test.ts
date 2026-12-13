// tests/unit/page-lora-audit.test.ts (T2039):
// Audit and behavioral contract tests for src/page/lora.ts (lazy-load boundary, XSS/a11y/mobile/i18n safety,
// LoRA URL/file/cache-key validation, and strict TypeScript compliance).
import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  activateLoraFromFile,
  activateLoraFromUrl,
  clearActiveLoraState,
  computeLoraCacheKey,
  getActiveLoraState,
  hashLoraSource,
  LoraParamError,
  parseLoraQueryParam,
} from "../../src/page/lora.ts";

const ROOT = process.cwd();
const LORA_TS = fs.readFileSync(path.resolve(ROOT, "src/page/lora.ts"), "utf8");
const MAIN_TS = fs.readFileSync(path.resolve(ROOT, "src/page/main.ts"), "utf8");

function stripComments(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

afterEach(() => {
  clearActiveLoraState();
});

describe("page/lora.ts static audit (T2039)", () => {
  it("preserves lazy-load boundary, XSS/mobile safety, and strict TS guardrails", () => {
    const code = stripComments(LORA_TS);

    // Lazy-loaded from main.ts on demand and carries zero static imports of its own
    expect(MAIN_TS).toContain('import("./lora.ts")');
    expect(code).not.toMatch(/^\s*import\s+/m);

    // XSS & mobile safety: textContent only, no innerHTML, no hardcoded px/viewport assumptions
    expect(code).toContain("statusEl.textContent");
    expect(code).not.toMatch(/\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval)\b/);
    expect(code).not.toMatch(/\b(innerWidth|matchMedia)\b/);

    // Strict TypeScript guardrails
    expect(code).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(LORA_TS).not.toMatch(/@ts-(?:ignore|expect-error)/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
  });
});

describe("page/lora.ts URL, file, and OPFS cache-key validation (T2039)", () => {
  it("parseLoraQueryParam accepts safe HTTPS/localhost/relative paths and rejects unsafe inputs", () => {
    expect(parseLoraQueryParam("")).toBeNull();
    expect(parseLoraQueryParam("?model=qwen")).toBeNull();

    expect(parseLoraQueryParam("?lora=https://huggingface.co/org/adapter/resolve/main/adapter.safetensors")).toBe(
      "https://huggingface.co/org/adapter/resolve/main/adapter.safetensors",
    );
    expect(parseLoraQueryParam("?lora=http://localhost:8080/adapter.safetensors")).toBe(
      "http://localhost:8080/adapter.safetensors",
    );
    expect(parseLoraQueryParam("?lora=http://127.0.0.1:8080/adapter.safetensors")).toBe(
      "http://127.0.0.1:8080/adapter.safetensors",
    );
    expect(parseLoraQueryParam("?lora=adapters/my-lora.safetensors")).toBe("adapters/my-lora.safetensors");

    const invalidCases = [
      "?lora=",
      "?lora=%20%20",
      `?lora=${"a".repeat(1025)}`,
      "?lora=abc%00def.safetensors",
      "?lora=//evil.example/adapter.safetensors",
      "?lora=adapters\\evil.safetensors",
      "?lora=../secret.safetensors",
      "?lora=javascript:alert(1)",
      "?lora=data:application/octet-stream;base64,AA==",
      "?lora=file:///etc/passwd",
      "?lora=http://example.com/adapter.safetensors",
      "?lora=https://user:pass@huggingface.co/adapter.safetensors",
      "?lora=https://169.254.169.254/latest/meta-data",
      "?lora=https://metadata.google.internal/computeMetadata/v1/",
      "?lora=http://0.0.0.0:8080/adapter.safetensors",
    ];
    for (const q of invalidCases) {
      expect(() => parseLoraQueryParam(q), q).toThrow(LoraParamError);
    }
  });

  it("hashLoraSource, computeLoraCacheKey, and active state lifecycle work with ASCII and Unicode inputs", async () => {
    const h1 = await hashLoraSource("https://huggingface.co/org/日本語-lora.safetensors");
    const h2 = await hashLoraSource("https://huggingface.co/org/日本語-lora.safetensors");
    expect(h1).toMatch(/^[0-9a-f]{64}$/);
    expect(h1).toBe(h2);

    const key = computeLoraCacheKey("qwen3-0.6b", h1);
    expect(key).toBe(`qwen3-0.6b__lora_${h1.slice(0, 16)}`);

    // Rejects invalid baseModelId or short/non-hex hashes
    expect(() => computeLoraCacheKey("   ", h1)).toThrow(LoraParamError);
    expect(() => computeLoraCacheKey("qwen3", "1234")).toThrow(LoraParamError);
    expect(() => computeLoraCacheKey("qwen3", "zzzzzzzzzzzzzzzz")).toThrow(LoraParamError);

    // URL activation & clear lifecycle
    expect(getActiveLoraState()).toBeNull();
    const urlState = await activateLoraFromUrl("https://huggingface.co/org/adapter.safetensors");
    expect(urlState.url).toBe("https://huggingface.co/org/adapter.safetensors");
    expect(urlState.cacheKeySuffix).toMatch(/^[0-9a-f]{16}$/);
    expect(getActiveLoraState()).toEqual(urlState);

    clearActiveLoraState();
    expect(getActiveLoraState()).toBeNull();
  });

  it("activateLoraFromFile enforces .safetensors extension and hashes adapter head bytes", async () => {
    const badFile = new File([new Uint8Array([1, 2, 3])], "adapter.bin");
    await expect(activateLoraFromFile(badFile)).rejects.toThrow(LoraParamError);

    const goodFile = new File([new Uint8Array([0x10, 0x20, 0x30, 0x40])], "日本語-adapter.SAFETENSORS");
    const state = await activateLoraFromFile(goodFile);
    expect(state.sourceLabel).toBe("日本語-adapter.SAFETENSORS");
    expect(state.file).toBe(goodFile);
    expect(state.cacheKeySuffix).toMatch(/^[0-9a-f]{16}$/);
    expect(getActiveLoraState()).toEqual(state);
  });
});
