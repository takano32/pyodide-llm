// tests/contracts/markdown-enhance-check.ts (T799.2): verifies lazy KaTeX & Shiki detection and rendering.
import assert from "node:assert/strict";
import { hasFencedCode, hasMath, highlightCodeToHtml, renderMathToHtml } from "../../src/page/markdown-enhance.ts";

assert.equal(hasMath("plain text only"), false);
assert.equal(hasMath("Inline $x^2 + y^2 = z^2$ math"), true);
assert.equal(hasMath("Display:\n$$\\int_0^1 x\\,dx = \\frac{1}{2}$$"), true);

assert.equal(hasFencedCode("plain `inline` code"), false);
assert.equal(hasFencedCode("```ts\nconst x = 1;\n```"), true);

const mathHtml = await renderMathToHtml("E = mc^2", false);
assert.ok(mathHtml.includes("katex"), "KaTeX renders math HTML");

const codeHtml = await highlightCodeToHtml("const x = 1;", "text");
const pyCodeHtml = await highlightCodeToHtml("print(1)", "python");
assert.ok(pyCodeHtml.includes("shiki"), "highlightCodeToHtml should fall back cleanly for unloaded languages");
assert.ok(codeHtml.includes("const x = 1;"), "Shiki renders highlighted code HTML");

console.log("markdown-enhance-check: ok (lazy KaTeX + Shiki detection and rendering verified)");
