import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  buildSubtitleHandoff,
  formatSubtitleTimestamp,
  renderSrt,
  renderVtt,
} from "../../src/page/asr-panel.ts";
import {
  CodeInterpreterController,
  renderCodeResultCard,
} from "../../src/page/code-interpreter.ts";

describe("T2931: Python/TS boundary audit for rag-panel.ts / asr-panel.ts / code-interpreter.ts", () => {
  it("renders SRT/VTT subtitles deterministically in asr-panel.ts", () => {
    expect(formatSubtitleTimestamp(65.25, ",")).toBe("00:01:05,250");
    expect(formatSubtitleTimestamp(65.25, ".")).toBe("00:01:05.250");

    const segments = [
      { startSec: 0, endSec: 2.5, text: "Hello world" },
      { startSec: 2.5, endSec: 5.0, text: "Second line" },
    ];
    const srt = renderSrt(segments);
    expect(srt).toContain("00:00:00,000 --> 00:00:02,500");
    expect(srt).toContain("Hello world");

    const vtt = renderVtt(segments);
    expect(vtt.startsWith("WEBVTT")).toBe(true);
    expect(vtt).toContain("00:00:02.500 --> 00:00:05.000");

    const handoff = buildSubtitleHandoff(segments, "srt", "clip.wav");
    expect(handoff.filename).toContain(".srt");
    expect(handoff.content).toBe(srt);
  });

  it("escapes HTML in renderCodeResultCard and manages approval state in code-interpreter.ts", () => {
    const html = renderCodeResultCard({
      id: "run-1",
      code: "print('<script>alert(1)</script>')",
      stdout: "<img src=x onerror=alert(1)>",
      stderr: "",
      status: "ok",
      durationMs: 12,
    });
    expect(html).not.toContain("<script>");
    expect(html).not.toContain("<img ");
    expect(html).toContain("&lt;script&gt;");

    const ctrl = new CodeInterpreterController();
    expect(ctrl.isEnabled()).toBe(false);
    ctrl.setEnabled(true);
    expect(ctrl.isEnabled()).toBe(true);
  });

  it("verifies rag-panel.ts / asr-panel.ts / code-interpreter.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of [
      "src/page/rag-panel.ts",
      "src/page/asr-panel.ts",
      "src/page/code-interpreter.ts",
    ]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
