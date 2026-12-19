// tests/unit/page-asr-panel-audit.test.ts (T2003):
// Audit & unit contract tests for src/page/asr-panel.ts (mobile 375px, lazy-load boundary,
// accessibility/ARIA/keyboard, i18n/UTF-8, strict TypeScript, and subtitle helpers).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  type AsrSegmentView,
  buildSubtitleHandoff,
  createSubtitleBlob,
  formatSubtitleTimestamp,
  renderSrt,
  renderVtt,
} from "../../src/page/asr-panel.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SRC_PATH = path.join(ROOT, "src/page/asr-panel.ts");
const SOURCE = fs.readFileSync(SRC_PATH, "utf8");

describe("src/page/asr-panel.ts audit (T2003)", () => {
  it("respects lazy-load boundary with minimal imports and zero heavy runtime dependencies", () => {
    const imports = SOURCE.match(/^import\s+.*$/gm) ?? [];
    expect(imports).toEqual(['import { validateAudioFile } from "./audio.ts";']);
    expect(SOURCE).not.toMatch(/from\s+["'][^"']*runtime\//);
    expect(SOURCE).not.toMatch(/from\s+["'][^"']*worker/);
    expect(SOURCE).not.toMatch(/from\s+["'][^"']*pyodide/);
  });

  it("maintains strict TypeScript cleanliness (zero any, directive suppressions, casts, or non-null assertions)", () => {
    const code = SOURCE.replace(/\/\/[^\n]*/g, "");
    expect(code).not.toMatch(/\bany\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/\w+!\./);
  });

  it("satisfies ARIA, keyboard, mobile-375px, XSS-safety, and Blob URL cleanup invariants", () => {
    // Accessible landmark, live status region, native label + file input, and native button controls (pure DOM, zero innerHTML)
    expect(SOURCE).not.toMatch(/\.innerHTML\s*=/);
    expect(SOURCE).toContain('document.createElement("section")');
    expect(SOURCE).toContain('section.className = "asr-panel"');
    expect(SOURCE).toContain('section.setAttribute("aria-label", "Offline speech transcription")');
    expect(SOURCE).toContain('statusEl.setAttribute("role", "status")');
    expect(SOURCE).toContain('dropzone.id = "asr-dropzone"');
    expect(SOURCE).toContain('fileInput.id = "asr-file-input"');
    expect(SOURCE).toContain('fileInput.accept = "audio/*"');
    expect(SOURCE).toContain('recordBtn.id = "asr-record-btn"');
    expect(SOURCE).toContain('srtBtn.id = "asr-download-srt"');
    expect(SOURCE).toContain('vttBtn.id = "asr-download-vtt"');
    expect(SOURCE).toContain('translateBtn.id = "asr-translate-subtitles"');

    // Mobile 375px: no hardcoded wide inline pixel widths or fixed horizontal dimensions in markup
    expect(SOURCE).not.toMatch(/style\s*=\s*["'][^"']*(?:width|min-width)\s*:\s*\d+px/i);

    // XSS-safe rendering of user/model transcript text (textContent, never innerHTML for segments)
    expect(SOURCE).toContain("li.textContent =");
    expect(SOURCE).toContain("statusEl.textContent = text;");

    // Resource cleanup: revokes object URL after download click
    expect(SOURCE).toContain("URL.createObjectURL(blob)");
    expect(SOURCE).toContain("URL.revokeObjectURL(url)");
  });

  it("formats subtitle timestamps accurately across zero, negative, sub-second, and multi-hour values", () => {
    expect(formatSubtitleTimestamp(0, ",")).toBe("00:00:00,000");
    expect(formatSubtitleTimestamp(-5.25, ".")).toBe("00:00:00.000");
    expect(formatSubtitleTimestamp(1.2345, ",")).toBe("00:00:01,235");
    expect(formatSubtitleTimestamp(65.007, ".")).toBe("00:01:05.007");
    expect(formatSubtitleTimestamp(3661.5, ",")).toBe("01:01:01,500");
  });

  it("renders SRT and VTT subtitles with UTF-8/i18n text and empty-segment boundaries", () => {
    expect(renderSrt([])).toBe("");
    expect(renderVtt([])).toBe("WEBVTT\n");

    const segments: readonly AsrSegmentView[] = [
      { startSec: 0, endSec: 2.5, text: "  こんにちは、世界！  " },
      { startSec: 2.5, endSec: 5.125, text: "Offline ASR — café 🎙️" },
    ];

    expect(renderSrt(segments)).toBe(
      [
        "1",
        "00:00:00,000 --> 00:00:02,500",
        "こんにちは、世界！",
        "",
        "2",
        "00:00:02,500 --> 00:00:05,125",
        "Offline ASR — café 🎙️",
        "",
      ].join("\n"),
    );

    expect(renderVtt(segments)).toBe(
      [
        "WEBVTT",
        "",
        "00:00:00.000 --> 00:00:02.500",
        "こんにちは、世界！",
        "",
        "00:00:02.500 --> 00:00:05.125",
        "Offline ASR — café 🎙️",
        "",
      ].join("\n"),
    );
  });

  it("builds subtitle handoff payloads and UTF-8 Blobs for both .srt and .vtt formats", async () => {
    const segments: readonly AsrSegmentView[] = [{ startSec: 1, endSec: 3.2, text: "日本語字幕テスト" }];

    const srtPayload = buildSubtitleHandoff(segments);
    expect(srtPayload.format).toBe("srt");
    expect(srtPayload.filename).toBe("transcript.srt");
    expect(srtPayload.content).toContain("00:00:01,000 --> 00:00:03,200");

    const srtBlob = createSubtitleBlob(srtPayload);
    expect(srtBlob.type).toBe("application/x-subrip;charset=utf-8");
    expect(await srtBlob.text()).toBe(srtPayload.content);

    const vttPayload = buildSubtitleHandoff(segments, "vtt", "meeting-notes");
    expect(vttPayload.format).toBe("vtt");
    expect(vttPayload.filename).toBe("meeting-notes.vtt");
    expect(vttPayload.content.startsWith("WEBVTT\n\n")).toBe(true);

    const vttBlob = createSubtitleBlob(vttPayload);
    expect(vttBlob.type).toBe("text/vtt;charset=utf-8");
    expect(await vttBlob.text()).toBe(vttPayload.content);
  });
});
