import { describe, expect, it } from "vitest";
import { validateEmbedSrc } from "../../src/page/embed-bridge.ts";
import {
  DEFAULT_HF_ENDPOINT,
  resolveHfUrl,
  validateHfEndpoint,
} from "../../src/page/hf-mirror.ts";
import { LoraParamError, parseLoraQueryParam } from "../../src/page/lora.ts";

describe("T2804: External URL / HF / LoRA / Embed scheme & SSRF validation", () => {
  it("rejects file://, javascript:, data:, non-local http://, credentials, and metadata hosts in validateHfEndpoint", () => {
    const blocked = [
      "file:///etc/passwd",
      "file://localhost/etc/hosts",
      "javascript:alert(1)",
      "data:text/html,<script>alert(1)</script>",
      "vbscript:msgbox(1)",
      "ftp://files.example.com/model",
      "blob:https://example.com/1234",
      "http://evil.example.com",
      "http://huggingface.co",
      "https://user:pass@huggingface.co",
      "https://huggingface.co?token=secret",
      "https://huggingface.co#frag",
      "https://169.254.169.254",
      "https://metadata.google.internal",
      "https://0.0.0.0",
      "https://huggingface.co/\x00evil",
    ];
    for (const url of blocked) {
      expect(() => validateHfEndpoint(url), `expected rejection for ${url}`).toThrow();
    }

    expect(validateHfEndpoint("")).toBe(DEFAULT_HF_ENDPOINT);
    expect(validateHfEndpoint("https://hf-mirror.com/")).toBe("https://hf-mirror.com");
    expect(validateHfEndpoint("http://localhost:8080/hf/")).toBe("http://localhost:8080/hf");
    expect(validateHfEndpoint("http://127.0.0.1:9000")).toBe("http://127.0.0.1:9000");
  });

  it("blocks path traversal and backslashes in resolveHfUrl", () => {
    expect(() => resolveHfUrl("../evil/repo", "model.safetensors")).toThrow();
    expect(() => resolveHfUrl("org/repo", "../../etc/passwd")).toThrow();
    expect(() => resolveHfUrl("org/repo", "a\\b.safetensors")).toThrow();
    expect(() => resolveHfUrl("org/repo", "model.safetensors", "../main")).toThrow();
    expect(resolveHfUrl("org/repo", "model.safetensors", "main")).toBe(
      "https://huggingface.co/org/repo/resolve/main/model.safetensors",
    );
  });

  it("rejects unsafe schemes, SSRF hosts, credentials, and traversal in parseLoraQueryParam", () => {
    const blocked = [
      "?lora=file:///etc/passwd",
      "?lora=javascript:alert(1)",
      "?lora=data:application/octet-stream,AAAA",
      "?lora=vbscript:msgbox(1)",
      "?lora=ftp://example.com/lora.safetensors",
      "?lora=blob:https://example.com/abc",
      "?lora=http://evil.example/lora.safetensors",
      "?lora=//evil.example/lora.safetensors",
      "?lora=https://user:pass@huggingface.co/a/b.safetensors",
      "?lora=https://169.254.169.254/latest/meta-data/",
      "?lora=https://metadata.google.internal/computeMetadata/v1/",
      "?lora=https://0.0.0.0/lora.safetensors",
      "?lora=../../etc/passwd",
      "?lora=dir\\lora.safetensors",
      "?lora=https://huggingface.co/a%00b",
    ];
    for (const q of blocked) {
      expect(() => parseLoraQueryParam(q), `expected rejection for ${q}`).toThrow(LoraParamError);
    }

    expect(parseLoraQueryParam("")).toBeNull();
    expect(
      parseLoraQueryParam("?lora=https://huggingface.co/user/adapter/resolve/main/adapter.safetensors"),
    ).toBe("https://huggingface.co/user/adapter/resolve/main/adapter.safetensors");
    expect(parseLoraQueryParam("?lora=http://localhost:8000/adapter.safetensors")).toBe(
      "http://localhost:8000/adapter.safetensors",
    );
    expect(parseLoraQueryParam("?lora=adapters/my-lora.safetensors")).toBe(
      "adapters/my-lora.safetensors",
    );
  });

  it("rejects file://, javascript:, data:, credentials, and control chars in validateEmbedSrc", () => {
    const blocked = [
      "file:///etc/passwd",
      "javascript:alert(1)",
      "data:text/html,<svg onload=alert(1)>",
      "vbscript:msgbox(1)",
      "ftp://example.com/app",
      "https://user:pass@example.com/app",
      "https://example.com/\x07bad",
      "",
    ];
    for (const src of blocked) {
      const res = validateEmbedSrc(src);
      expect(res.ok, `expected rejection for ${src}`).toBe(false);
    }

    const ok = validateEmbedSrc("https://example.com/pyodide-llm/");
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.origin).toBe("https://example.com");
    }
  });
});
