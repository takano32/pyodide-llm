// T2894: Unit tests for error banner "Copy diagnostics & create Issue" link and sanitization.

import { describe, expect, it, vi } from "vitest";
import type { RingEvent } from "../../src/page/support-report.ts";
import {
  buildErrorIssuePayload,
  buildSupportReport,
  copyDiagnosticsAndBuildIssueUrl,
  DEFAULT_GITHUB_REPOSITORY,
  DiagnosticRingBuffer,
  formatDiagnosticMarkdown,
  MAX_ISSUE_CLIPBOARD_CHARS,
  MAX_ISSUE_TITLE_CHARS,
  MAX_ISSUE_URL_CHARS,
} from "../../src/page/support-report.ts";

describe("error banner diagnostic markdown & GitHub issue link (T2894)", () => {
  it("redacts tokens, emails, local paths, and forbidden keys from markdown and issue URL", () => {
    const ring = new DiagnosticRingBuffer();
    ring.push(
      "worker",
      "Failed loading /Users/alice/models/secret.gguf with hf_SuperSecretToken123456 and alice@example.com",
      "error",
      "E_LOAD",
    );

    const report = buildSupportReport({
      environment: {
        user_agent: "Mozilla/5.0",
        cross_origin_isolated: true,
        prompt: "CONFIDENTIAL_USER_PROMPT",
        hf_token: "hf_ShouldBeRemoved987654321",
      },
      model: {
        active_model_id: "hf-qwen3-4b",
        backend: "webgpu",
      },
      recent_errors: ring.entries(),
    });

    const payload = buildErrorIssuePayload({
      category: "memory",
      errorMessage:
        "OOM at /home/alice/cache/weights.bin with Bearer secret_bearer_token_abc123 and bob@example.com",
      source: "worker",
      code: "E_OOM",
      report,
    });

    expect(payload.title.length).toBeLessThanOrEqual(MAX_ISSUE_TITLE_CHARS);
    expect(payload.title.startsWith("[memory] ")).toBe(true);
    expect(payload.url.startsWith(`https://github.com/${DEFAULT_GITHUB_REPOSITORY}/issues/new?`)).toBe(true);
    expect(payload.url.length).toBeLessThanOrEqual(MAX_ISSUE_URL_CHARS);

    const parsed = new URL(payload.url);
    const decodedTitle = parsed.searchParams.get("title") ?? "";
    const decodedBody = parsed.searchParams.get("body") ?? "";

    for (const surface of [payload.markdownBody, decodedTitle, decodedBody, payload.url]) {
      expect(surface).not.toContain("hf_SuperSecretToken123456");
      expect(surface).not.toContain("hf_ShouldBeRemoved987654321");
      expect(surface).not.toContain("secret_bearer_token_abc123");
      expect(surface).not.toContain("alice@example.com");
      expect(surface).not.toContain("bob@example.com");
      expect(surface).not.toContain("/Users/alice/models/secret.gguf");
      expect(surface).not.toContain("/home/alice/cache/weights.bin");
      expect(surface).not.toContain("CONFIDENTIAL_USER_PROMPT");
    }

    expect(payload.markdownBody).toContain("## Error Summary");
    expect(payload.markdownBody).toContain("## Environment");
    expect(payload.markdownBody).toContain("hf-qwen3-4b");
    expect(payload.markdownBody).toContain("## Recent Errors");
    expect(payload.markdownBody).toContain("E_OOM");
  });

  it("bounds oversized diagnostic payloads safely for both clipboard and GitHub URL limits", () => {
    const hugeDetail = "X".repeat(12_000);
    const report = buildSupportReport({
      environment: {
        user_agent: "U".repeat(500),
        extra_blob: "Z".repeat(10_000),
      },
      recent_errors: Array.from({ length: 10 }, (_, idx): RingEvent => ({
        ts: "2026-12-13T00:00:00Z",
        source: `src_${idx}`,
        level: "error",
        detail: hugeDetail,
      })),
    });

    const md = formatDiagnosticMarkdown({
      category: "storage",
      errorMessage: "QuotaExceededError: " + "M".repeat(2000),
      report,
    });
    expect(md.length).toBeLessThanOrEqual(MAX_ISSUE_CLIPBOARD_CHARS);

    const payload = buildErrorIssuePayload({
      category: "storage",
      errorMessage: "QuotaExceededError: " + "M".repeat(2000),
      report,
    });
    expect(payload.url.length).toBeLessThanOrEqual(MAX_ISSUE_URL_CHARS);
    expect(payload.truncated).toBe(true);
    expect(payload.url).toContain("issues%2Fnew".replace("%2F", "/"));
  });

  it("validates custom repository slugs and falls back to default on unsafe slugs", () => {
    const valid = buildErrorIssuePayload({
      category: "gpu",
      errorMessage: "WebGPU device lost",
      repository: "octocat/hello-world",
    });
    expect(valid.url.startsWith("https://github.com/octocat/hello-world/issues/new?")).toBe(true);

    const invalid = buildErrorIssuePayload({
      category: "gpu",
      errorMessage: "WebGPU device lost",
      repository: "https://evil.example/phish?x=1",
    });
    expect(invalid.url.startsWith(`https://github.com/${DEFAULT_GITHUB_REPOSITORY}/issues/new?`)).toBe(true);
  });

  it("copies diagnostic markdown to clipboard and degrades gracefully when clipboard fails", async () => {
    const writeOk = vi.fn(async (_text: string) => {});
    const okRes = await copyDiagnosticsAndBuildIssueUrl(
      {
        category: "network",
        errorMessage: "Failed to fetch model manifest",
        modelId: "hf-tiny-lm",
      },
      writeOk,
    );
    expect(okRes.copied).toBe(true);
    expect(writeOk).toHaveBeenCalledTimes(1);
    expect(writeOk).toHaveBeenCalledWith(okRes.markdownBody);
    expect(okRes.url).toContain("github.com");

    const writeFail = vi.fn(async () => {
      throw new Error("Clipboard permission denied");
    });
    const failRes = await copyDiagnosticsAndBuildIssueUrl(
      {
        category: "network",
        errorMessage: "Failed to fetch model manifest",
      },
      writeFail,
    );
    expect(failRes.copied).toBe(false);
    expect(failRes.url).toContain("github.com");
  });
});
