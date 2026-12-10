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
