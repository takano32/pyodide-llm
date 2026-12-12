// tests/unit/security-owasp-xss-50.test.ts (T2802):
// Automated regression test suite running 50 OWASP XSS payloads through Markdown, KaTeX, Shiki & DOMPurify policy.

import * as marked from "marked";
import { describe, expect, it } from "vitest";
import { MARKDOWN_PURIFY_CONFIG, markedFor } from "../../src/page/markdown.ts";
import { highlightCodeToHtml, renderMathToHtml } from "../../src/page/markdown-enhance.ts";

/** 50 distinct OWASP XSS Filter Evasion Cheat Sheet & Markdown/LaTeX injection payloads. */
const OWASP_XSS_PAYLOADS: readonly string[] = [
  "<script>alert(1)</script>",
  "<SCRIPT SRC=http://xss.rocks/xss.js></SCRIPT>",
  "<img src=x onerror=alert(1)>",
  "<img src=javascript:alert('XSS')>",
  "<img/src='x'/onerror=alert(1)>",
  "<svg onload=alert(1)>",
  "<svg/onload=alert(1)>",
  "<svg><script>alert(1)</script></svg>",
  "<body onload=alert(1)>",
  "<iframe src='javascript:alert(1)'></iframe>",
  "<iframe srcdoc='<script>alert(1)</script>'></iframe>",
  "<object data='javascript:alert(1)'></object>",
  "<embed src='javascript:alert(1)'>",
  "<form action='javascript:alert(1)'><input type=submit></form>",
  "<input onfocus=alert(1) autofocus>",
  "<details open ontoggle=alert(1)>",
  "<marquee onstart=alert(1)>",
  "<video><source onerror='javascript:alert(1)'></video>",
  "<audio src=x onerror=alert(1)>",
  "<a href='javascript:alert(1)'>click</a>",
  "<a href='JaVaScRiPt:alert(1)'>click</a>",
  "<a href='data:text/html,<script>alert(1)</script>'>click</a>",
  "<a href='vbscript:msgbox(1)'>click</a>",
  "<math><mtext><img src=x onerror=alert(1)></mtext></math>",
  "<style>@import 'javascript:alert(1)';</style>",
  "<link rel='stylesheet' href='javascript:alert(1)'>",
  "<meta http-equiv='refresh' content='0;url=javascript:alert(1)'>",
  "<base href='javascript:alert(1)//'>",
  "<template><script>alert(1)</script></template>",
  "<noscript><p title='</noscript><img src=x onerror=alert(1)>'>",
  "[click](javascript:alert(1))",
  "[click](JaVaScRiPt:alert(1))",
  "[click](data:text/html,<script>alert(1)</script>)",
  "[click](&#106;&#97;&#118;&#97;&#115;&#99;&#114;&#105;&#112;&#116;:alert(1))",
  "![alt](javascript:alert(1))",
  "![alt](x\" onerror=\"alert(1))",
  "<scr<script>ipt>alert(1)</scr</script>ipt>",
  "<<SCRIPT>alert(1);//<</SCRIPT>",
  "<img src=`javascript:alert(1)`>",
  "<div style=\"background-image:url(javascript:alert(1))\">x</div>",
  "<div onmouseover=alert(1)>hover</div>",
  "<button formaction='javascript:alert(1)'>go</button>",
  "<isindex action='javascript:alert(1)'>",
  "<table background='javascript:alert(1)'></table>",
  "<object type='text/x-scriptlet' data='http://xss.rocks/scriptlet.html'></object>",
  "<xml id=I><x><c><![CDATA[<img src=\"javas]]><![CDATA[cript:alert(1);\">]]></c></x></xml>",
  "<xss style=\"behavior: url(xss.htc);\">",
  "';alert(String.fromCharCode(88,83,83))//<script>alert(1)</script>",
  "\"><svg/onload=confirm(document.domain)>",
  "<a href=\"\x01javascript:alert(1)\">ctrl</a>",
];

const FORBIDDEN_TAG_NAMES = new Set([
  "script", "svg", "iframe", "object", "embed", "form", "input", "img", "style",
  "link", "meta", "base", "template", "noscript", "audio", "video", "source",
  "details", "marquee", "body", "a",
]);

function assertNoUnsafeHtmlTags(html: string, context: string): void {
  const tagRe = /<([a-z][a-z0-9-]*)(\s[^>]*)?\/?>/gi;
  for (const match of html.matchAll(tagRe)) {
    const tag = (match[1] ?? "").toLowerCase();
    const attrs = match[2] ?? "";
    expect(FORBIDDEN_TAG_NAMES.has(tag), `${context}: forbidden tag <${tag}> in ${html}`).toBe(false);
    expect(attrs, `${context}: event handler attr on <${tag}>`).not.toMatch(/\bon[a-z]+\s*=/i);
    expect(attrs, `${context}: dangerous URI in <${tag}>`).not.toMatch(/(?:javascript|vbscript|data):/i);
  }
}

describe("OWASP XSS 50-payload regression across Markdown + KaTeX + Shiki + DOMPurify (T2802)", () => {
  it("has exactly 50 unique OWASP XSS payloads and neutralizes all 50 in markedFor()", () => {
    expect(OWASP_XSS_PAYLOADS).toHaveLength(50);
    expect(new Set(OWASP_XSS_PAYLOADS).size).toBe(50);

    const reader = markedFor(marked);
    for (const [idx, payload] of OWASP_XSS_PAYLOADS.entries()) {
      const html = reader.parse(payload, { async: false });
      assertNoUnsafeHtmlTags(html, `Payload #${idx + 1} (${payload})`);
    }
  });

  it("enforces strict DOMPurify allowlist/denylist policy in MARKDOWN_PURIFY_CONFIG", () => {
    expect(MARKDOWN_PURIFY_CONFIG.ALLOW_DATA_ATTR).toBe(false);
    expect(MARKDOWN_PURIFY_CONFIG.ALLOW_ARIA_ATTR).toBe(false);
    for (const tag of ["script", "svg", "math", "iframe", "object", "embed", "style", "form", "template"]) {
      expect(MARKDOWN_PURIFY_CONFIG.FORBID_TAGS).toContain(tag);
      expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain(tag);
    }
    for (const attr of ["onerror", "onload", "onclick", "href", "src", "srcdoc", "style", "xlink:href"]) {
      expect(MARKDOWN_PURIFY_CONFIG.FORBID_ATTR).toContain(attr);
      expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_ATTR).not.toContain(attr);
    }
  });

  it("neutralizes LaTeX XSS vectors in KaTeX renderMathToHtml() with trust: false", async () => {
    const mathVectors = [
      "\\href{javascript:alert(1)}{click}",
      "\\url{javascript:alert(1)}",
      "\\htmlClass{x}{<script>alert(1)</script>}",
      "\\htmlStyle{background:url(javascript:alert(1))}{x}",
      "\\text{<img src=x onerror=alert(1)>}",
    ];
    for (const expr of mathVectors) {
      const html = await renderMathToHtml(expr, false);
      assertNoUnsafeHtmlTags(html, `KaTeX (${expr})`);
    }
  });

  it("escapes XSS payloads inside Shiki highlightCodeToHtml() code blocks", async () => {
    const code = `<script>alert(1)</script>\n<img src=x onerror=alert(1)>\n"><svg/onload=alert(1)>`;
    const html = await highlightCodeToHtml(code, "html");
    assertNoUnsafeHtmlTags(html, "Shiki html");
    expect(html).toContain("&#x3C;");
  });
});
