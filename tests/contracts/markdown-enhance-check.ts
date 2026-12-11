// tests/contracts/markdown-enhance-check.ts (T799.2, T810.1): verifies lazy KaTeX & Shiki detection, themes, and languages.
import assert from "node:assert/strict";
import { hasFencedCode, hasMath, highlightCodeToHtml, renderMathToHtml } from "../../src/page/markdown-enhance.ts";

assert.equal(hasMath("plain text only"), false);
assert.equal(hasMath("Inline $x^2 + y^2 = z^2$ math"), true);
assert.equal(hasMath("Display:\n$$\\int_0^1 x\\,dx = \\frac{1}{2}$$"), true);

assert.equal(hasFencedCode("plain `inline` code"), false);
assert.equal(hasFencedCode("```ts\nconst x = 1;\n```"), true);

const mathHtml = await renderMathToHtml("E = mc^2", false);
assert.ok(mathHtml.includes("katex"), "KaTeX renders inline math HTML");

const blockMathHtml = await renderMathToHtml("\\frac{1}{2}", true);
assert.ok(blockMathHtml.includes("katex-display"), "KaTeX renders display math HTML");

const tsHtml = await highlightCodeToHtml("const x: number = 1;", "ts");
assert.ok(tsHtml.includes("shiki") && tsHtml.includes("color:"), "Shiki highlights TypeScript with theme colors");

const pyHtml = await highlightCodeToHtml("def f(x):\n    return x + 1", "python");
assert.ok(pyHtml.includes("shiki") && pyHtml.includes("color:"), "Shiki highlights Python with theme colors");

const unknownHtml = await highlightCodeToHtml("hello world", "unknownlang");
assert.ok(unknownHtml.includes("shiki") && unknownHtml.includes("hello world"), "Unknown language falls back cleanly to plain text");

console.log("markdown-enhance-check: ok (lazy KaTeX + Shiki themes & languages verified)");

// T924.3.3: KaTeX trust:false blocks \href{javascript:...} and \htmlClass injection
const katexXss = await renderMathToHtml("\\href{javascript:alert(1)}{click} + \\htmlClass{evil}{x}", false);
assert.ok(!katexXss.includes("<a "), `KaTeX trust:false must not emit anchor tags: ${katexXss}`);
assert.ok(!katexXss.includes('href="'), `KaTeX trust:false must not emit href attributes: ${katexXss}`);
assert.ok(!katexXss.includes('class="evil'), `KaTeX trust:false must block \\htmlClass: ${katexXss}`);

// T1464: Comprehensive XSS payload regression matrix for marked, DOMPurify config, KaTeX, and Shiki
import { Marked } from "marked";
import { MARKDOWN_PURIFY_CONFIG, markedFor } from "../../src/page/markdown.ts";

// 1. Marked renderer escapes raw HTML / SVG / javascript: links / images before DOMPurify
const reader = markedFor({ Marked });
const mdPayloads = [
  '<script>alert(1)</script>',
  '<img src=x onerror=alert(1)>',
  '<svg/onload=alert(1)>',
  '<iframe srcdoc="<script>alert(1)</script>"></iframe>',
  '<math><mtext><img src=x onerror=alert(1)></mtext></math>',
  '<details open ontoggle=alert(1)><summary>x</summary></details>',
  '[click](javascript:alert(1))',
  '[click](vbscript:msgbox(1))',
  '[click](data:text/html,<script>alert(1)</script>)',
  '![x](javascript:alert(1))',
  '<a href="javascript:alert(1)">evil</a>',
];
for (const payload of mdPayloads) {
  const rendered = reader.parse(payload);
  assert.ok(typeof rendered === "string");
  assert.ok(!/<script\b/i.test(rendered), `raw <script> leaked for ${payload}: ${rendered}`);
  assert.ok(!/<svg\b/i.test(rendered), `raw <svg> leaked for ${payload}: ${rendered}`);
  assert.ok(!/<iframe\b/i.test(rendered), `raw <iframe> leaked for ${payload}: ${rendered}`);
  assert.ok(!/<img\b/i.test(rendered), `raw <img> leaked for ${payload}: ${rendered}`);
  assert.ok(!/<a\s+href=/i.test(rendered), `raw <a href> leaked for ${payload}: ${rendered}`);
  assert.ok(!/<[^>]*\bon(?:error|load|click|toggle)=/i.test(rendered), `raw event handler leaked for ${payload}: ${rendered}`);
}

// 2. DOMPurify policy invariants
for (const tag of ["script", "svg", "math", "iframe", "object", "embed", "template", "base"]) {
  assert.ok((MARKDOWN_PURIFY_CONFIG.FORBID_TAGS as readonly string[]).includes(tag), `FORBID_TAGS missing ${tag}`);
}
for (const attr of ["onerror", "onload", "onclick", "ontoggle", "href", "src", "srcdoc", "xlink:href"]) {
  assert.ok((MARKDOWN_PURIFY_CONFIG.FORBID_ATTR as readonly string[]).includes(attr), `FORBID_ATTR missing ${attr}`);
}
assert.equal(MARKDOWN_PURIFY_CONFIG.ALLOW_DATA_ATTR, false);

// 3. KaTeX XSS & macro-bomb payloads
for (const expr of [
  "\\url{javascript:alert(1)}",
  "\\href{javascript:alert(1)}{click}",
  "\\htmlId{evil}{x} + \\htmlStyle{color:red}{y}",
  "\\includegraphics{https://evil.test/x.png}",
  "\\def\\a{\\a}\\a",
]) {
  const html = await renderMathToHtml(expr, false);
  assert.ok(!/<script\b/i.test(html), `KaTeX emitted <script> for ${expr}`);
  assert.ok(!/<a\b/i.test(html), `KaTeX emitted <a> for ${expr}`);
  assert.ok(!/<img\b/i.test(html), `KaTeX emitted <img> for ${expr}`);
  assert.ok(!/href\s*=\s*["\']?javascript:/i.test(html), `KaTeX emitted javascript: URI for ${expr}`);
  assert.ok(!/<[^>]*\bon(?:error|load|click)=/i.test(html), `KaTeX emitted event handler for ${expr}`);
}

// 4. Shiki HTML breakout / event-handler payloads
for (const code of [
  "</pre><script>alert(1)</script><pre>",
  '<svg onload="alert(1)"><img src=x onerror=alert(1)></svg>',
  '" onmouseover="alert(1)" x="',
]) {
  const html = await highlightCodeToHtml(code, "html");
  assert.ok(!/<script\b/i.test(html), `Shiki leaked raw <script> for ${code}`);
  assert.ok(!/<svg\b/i.test(html), `Shiki leaked raw <svg> for ${code}`);
  assert.ok(!/<img\b/i.test(html), `Shiki leaked raw <img> for ${code}`);
  assert.ok(!/<[^>]*\bon(?:error|load|mouseover)=/i.test(html), `Shiki leaked raw event handler for ${code}`);
}
console.log("markdown-enhance-check (T1464 XSS matrix): ok");
