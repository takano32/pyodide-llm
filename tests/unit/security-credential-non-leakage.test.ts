import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  DiagnosticRingBuffer,
  redactSensitiveText,
  sanitizeObject,
} from "../../src/page/support-report.ts";

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...collectTsFiles(full));
    else if (name.endsWith(".ts") || name.endsWith(".tsx")) out.push(full);
  }
  return out;
}

describe("T2806: HF token / OpenAI API key / MCP credential non-leakage audit", () => {
  it("redacts HF tokens, OpenAI sk-/sk-proj- keys, Bearer tokens, and sensitive query params", () => {
    const samples = [
      "HF failed with hf_AbCdEfGhIjKlMnOpQrSt1234",
      "OpenAI key sk-proj-abc123XYZ_4567890-secret leaked",
      "Classic OpenAI key sk-1234567890abcdef",
      "Header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
      "GitHub ghp_0123456789abcdefABCD",
      "URL https://example.com/?hf_token=secret123&api_key=mykey999&mcp_token=mcptok",
    ];
    for (const s of samples) {
      const redacted = redactSensitiveText(s);
      expect(redacted).not.toContain("hf_AbCdEfGhIjKlMnOpQrSt1234");
      expect(redacted).not.toContain("sk-proj-abc123XYZ_4567890-secret");
      expect(redacted).not.toContain("sk-1234567890abcdef");
      expect(redacted).not.toContain("eyJhbGciOiJIUzI1NiJ9");
      expect(redacted).not.toContain("ghp_0123456789abcdefABCD");
      expect(redacted).not.toContain("secret123");
      expect(redacted).not.toContain("mykey999");
      expect(redacted).not.toContain("mcptok");
    }
  });

  it("strips credential keys recursively in sanitizeObject and DiagnosticRingBuffer", () => {
    const cleaned = sanitizeObject({
      ok: "safe-value",
      hf_token: "hf_secretTokenValue12345",
      openai_api_key: "sk-proj-secret123456",
      mcp_token: "mcp-secret-999",
      nested: {
        authorization: "Bearer topsecret12345",
        credentials: "user:pass",
        keep: "visible",
      },
    }) as Record<string, unknown>;

    expect(cleaned.ok).toBe("safe-value");
    expect(cleaned.hf_token).toBeUndefined();
    expect(cleaned.openai_api_key).toBeUndefined();
    expect(cleaned.mcp_token).toBeUndefined();
    expect((cleaned.nested as Record<string, unknown>).authorization).toBeUndefined();
    expect((cleaned.nested as Record<string, unknown>).credentials).toBeUndefined();
    expect((cleaned.nested as Record<string, unknown>).keep).toBe("visible");

    const ring = new DiagnosticRingBuffer(10, 4096);
    const ev = ring.push("mcp", "Failed auth with sk-proj-secret_key_123456 and hf_TokenSecret123456");
    expect(ev.detail).not.toContain("sk-proj-secret_key_123456");
    expect(ev.detail).not.toContain("hf_TokenSecret123456");
  });

  it("never persists HF tokens, OpenAI API keys, or MCP credentials to localStorage/sessionStorage", () => {
    const files = collectTsFiles("src/page");
    const forbiddenStorageWrite = /(?:localStorage|sessionStorage)\.setItem\s*\([^)]*(?:token|api_?key|secret|password|credential|authorization)/i;
    for (const file of files) {
      const src = readFileSync(file, "utf-8");
      expect(forbiddenStorageWrite.test(src), `suspicious secret storage write in ${file}`).toBe(false);
    }
  });

  it("redacts HF tokens in URL fragments and basic-auth URLs and never leaks into history/URL params (T1151)", () => {
    const frag = redactSensitiveText("https://example.com/#hf_token=fragSecretToken999");
    expect(frag).not.toContain("fragSecretToken999");

    const basic = redactSensitiveText("https://user:hf_BasicAuthSecret12345@huggingface.co/org/gated");
    expect(basic).not.toContain("hf_BasicAuthSecret12345");

    const camel = sanitizeObject({ hfToken: "hf_CamelSecret12345", auth_token: "authSecret123", ok: true }) as Record<string, unknown>;
    expect(camel.hfToken).toBeUndefined();
    expect(camel.auth_token).toBeUndefined();
    expect(camel.ok).toBe(true);

    const files = [...collectTsFiles("src/page"), ...collectTsFiles("src/runtime")];
    const forbiddenUrlWrite = /(?:history\.(?:pushState|replaceState)|searchParams\.(?:set|append))\s*\([^)]*(?:hf_?token|authorization)/i;
    for (const file of files) {
      const src = readFileSync(file, "utf-8");
      expect(forbiddenUrlWrite.test(src), `suspicious token URL persistence in ${file}`).toBe(false);
    }
  });
});
