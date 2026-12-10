// tests/contracts/structured-doc-check.ts (T955.3.3): contract checks for structured document UI helpers,
// glossary CSV/TSV parsing, XSS-safe preview rendering, format-preserving download spec, and index.html wiring.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  buildDownloadSpec,
  detectStructuredFormat,
  formatBadgeLabel,
  parseGlossaryFile,
  renderComparisonPreview,
} from "../../src/page/structured-doc.ts";

// 1. Auto format detection (filename + content fallback)
assert.equal(detectStructuredFormat("hello", "guide.md"), "markdown");
assert.equal(detectStructuredFormat("hello", "movie.srt"), "srt");
assert.equal(detectStructuredFormat("hello", "captions.vtt"), "vtt");
assert.equal(detectStructuredFormat("hello", "ja.json"), "json");
assert.equal(detectStructuredFormat("hello", "messages.po"), "po");
assert.equal(detectStructuredFormat("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi\n"), "vtt");
assert.equal(detectStructuredFormat("1\n00:00:01,000 --> 00:00:02,000\nHi\n"), "srt");
assert.equal(detectStructuredFormat('{"greeting": "Hello {name}"}'), "json");
assert.equal(detectStructuredFormat('msgid "Hello"\nmsgstr ""\n'), "po");
assert.equal(detectStructuredFormat("# Title\n\nUse `code`.\n"), "markdown");
assert.equal(formatBadgeLabel("srt"), "SRT Subtitles (.srt)");

// 2. Glossary CSV/TSV file parsing -> normalized "term = translation"
const csvGlossary = 'source,target\n"Machine Learning",機械学習\nWebGPU,WebGPUバックエンド\n';
assert.equal(parseGlossaryFile(csvGlossary), "Machine Learning = 機械学習\nWebGPU = WebGPUバックエンド");

const tsvGlossary = "term\ttranslation\n# ignore\nPLaMo\tプラモ\n";
assert.equal(parseGlossaryFile(tsvGlossary), "PLaMo = プラモ");

// 3. Format-preserving download spec
const srtSpec = buildDownloadSpec("episode01.srt", "srt", "1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", "ja");
assert.equal(srtSpec.filename, "episode01.ja.srt");
assert.equal(srtSpec.mime, "application/x-subrip;charset=utf-8");

const jsonSpec = buildDownloadSpec(null, "json", '{"a":"b"}', "auto");
assert.equal(jsonSpec.filename, "document.translated.json");
assert.equal(jsonSpec.mime, "application/json;charset=utf-8");

const mdSpec = buildDownloadSpec("docs/README.md", "markdown", "# タイトル\n", "ja");
assert.equal(mdSpec.filename, "README.ja.md");
assert.equal(mdSpec.mime, "text/markdown;charset=utf-8");

// 4. XSS-safe comparison preview rendering
const preview = renderComparisonPreview("<script>alert(1)</script>", "<img src=x onerror=alert(2)>", "markdown");
assert.ok(!preview.includes("<script>"), "source script tag must be escaped");
assert.ok(!preview.includes("<img"), "translated img tag must be escaped");
assert.ok(preview.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
assert.ok(preview.includes("Markdown (.md)"));

// 5. index.html contains all T955.2 UI hooks inside #translate
const html = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
for (const id of [
  'id="structured-tools"',
  'id="structured-drop"',
  'id="structured-file"',
  'id="structured-format"',
  'id="structured-download"',
  'id="structured-preview"',
  'id="glossary-file"',
]) {
  assert.ok(html.includes(id), `index.html missing ${id}`);
}

console.log("structured-doc-check OK");
