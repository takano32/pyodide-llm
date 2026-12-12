import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DiagnosticRingBuffer,
  buildSupportReport,
  redactSensitiveText,
  sanitizeObject,
} from "../../src/page/support-report.ts";

describe("T1460 support-report 100% offline zero-exfiltration privacy contract", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("generates sanitized support reports with zero fetch / sendBeacon / XHR / WebSocket calls", () => {
    const forbidden = () => {
      throw new Error("Outbound network call is forbidden in diagnostic report generation");
    };
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(forbidden);

    const ring = new DiagnosticRingBuffer();
    ring.push(
      "worker",
      "Failed reading /Users/dev/private.gguf with Bearer secret_token_123456789 and user@example.com",
      "error",
      "E_OFFLINE",
    );

    const report = buildSupportReport({
      environment: {
        user_agent: "Mozilla/5.0 Chrome/131.0",
        prompt: "TOP_SECRET_USER_PROMPT",
        hf_token: "hf_SecretToken9876543210",
      },
      webgpu: { available: true, adapter_info: { vendor: "mock" } },
      timeline: ring.entries(),
      recent_errors: ring.entries(),
    });

    const serialized = JSON.stringify(report);
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(report.privacy).toEqual({
      conversation_excluded: true,
      tokens_redacted: true,
      paths_redacted: true,
    });
    expect(serialized).not.toContain("TOP_SECRET_USER_PROMPT");
    expect(serialized).not.toContain("hf_SecretToken9876543210");
    expect(serialized).not.toContain("secret_token_123456789");
    expect(serialized).not.toContain("user@example.com");
    expect(serialized).not.toContain("/Users/dev/private.gguf");
    expect(redactSensitiveText("https://alice:pw123@example.com/model?api_key=abc")).not.toContain("pw123");
    expect(sanitizeObject({ password: "p", ok: 1 })).toEqual({ ok: 1 });
  });

  it("contains zero outbound network API references in support-report.ts and diagnostics.ts", () => {
    const netRe = /\b(?:fetch\s*\(|sendBeacon\s*\(|new\s+XMLHttpRequest\b|new\s+WebSocket\b|new\s+EventSource\b)/;
    for (const rel of ["src/page/support-report.ts", "src/page/diagnostics.ts"]) {
      const src = fs.readFileSync(path.resolve(rel), "utf8");
      expect(netRe.test(src)).toBe(false);
    }
  });
});
