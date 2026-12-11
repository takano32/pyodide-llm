// tests/contracts/markdown-check.ts (T556, T799.1, T924.3.3): verifies src/page/markdown.ts against the
// installed local latest `marked` package (no network required), strict DOMPurify options, KaTeX trust:false,
// ?hf= repository/revision validation, and HTML CSP headers.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import * as marked from "marked";
import { markedFor, markdownOf } from "../../src/page/markdown.ts";
import { REPOSITORY, REVISION } from "../../src/page/repository.ts";

const reader = markedFor(marked);
const html = (text: string) => {
  const tokens = reader.lexer(text);
  return tokens.map((token) => reader.parser(Object.assign([token], { links: tokens.links }))).join("");
};

const drawn = html(
  "# Title\n\n## Sub\n\nSome **bold**, *it* and `code`.\nA second line.\n\n- a\n- b\n\n3. three\n4. four\n\n" +
    "| x | y |\n|:-|-:|\n| 1 | 2 |\n\n```js\nlet a = '<b>';\n```\n",
);
for (const element of [
  "<h1>Title</h1>", "<h2>Sub</h2>", "<strong>bold</strong>", "<em>it</em>", "<code>code</code>",
  "<br>", "<ul>", "<li>a</li>", '<ol start="3">', "<table>", '<th align="left">x</th>',
  '<td align="right">2</td>', "<pre><code", "let a = &#39;&lt;b&gt;&#39;;",
]) {
  assert.ok(drawn.includes(element), `marked makes ${element}: ${drawn}`);
}

const hostile =
  '<img src=x onerror=alert(1)> [x](javascript:alert(1)) [v](vbscript:msgbox(1)) [d](data:text/html,<script>alert(1)</script>) ' +
  '![i](https://example.com/x.png) https://example.com <a href="https://example.com">a</a> ~~gone~~ <script>alert(1)</script>\n\n' +
  '<svg onload="alert(1)"><script>alert(2)</script><a xlink:href="javascript:alert(3)">x</a></svg>\n\n' +
  '<math><mtext><img src=x onerror=alert(4)></mtext></math>\n\n' +
  '<div onclick="alert(1)">block</div>\n\n> quoted\n> twice\n\n---\n\n- [ ] task\n- [x] done\n\n' +
  '```html\n</pre><script>alert(5)</script>\n```\n\n[ref]: https://example.com\n\n[ref]\n';
const said = html(hostile);
for (const element of [
  "<img", "<a ", "<a>", "<script", "<svg", "<math", "<div", "<blockquote", "<hr", "<del", "<input",
  'href="', 'src="', 'onload="', 'onerror="', 'onclick="', 'xlink:href="',
]) {
  assert.ok(!said.includes(element), `marked with markdown.ts renderer must not emit ${element}: ${said}`);
}
for (const text of [
  "&#60;img src=x onerror=alert(1)&#62;", "[x](javascript:alert(1))", "[v](vbscript:msgbox(1))",
  "![i](https://example.com/x.png)", "https://example.com", "~~gone~~", "&#60;script&#62;",
  "&#60;div onclick=&#34;alert(1)&#34;&#62;", "&#62; quoted<br>&#62; twice", "<p>---</p>",
  "[ ] task", "[x] done", "[ref]",
]) {
  assert.ok(said.includes(text), `said as text: ${text}, in ${said}`);
}

// T924.2.3 / T924.3.3: markdown-enhance.ts enforces KaTeX trust:false and maxExpand
const enhanceSrc = fs.readFileSync(fileURLToPath(new URL("../../src/page/markdown-enhance.ts", import.meta.url)), "utf8");
assert.match(enhanceSrc, /trust:\s*false/, "KaTeX renderToString must enforce trust: false");
assert.match(enhanceSrc, /maxExpand:\s*\d+/, "KaTeX renderToString must bound maxExpand");

// T924.2.3: DOMPurify strict allowlist + explicit FORBID_TAGS / FORBID_ATTR
{
  const told: {
    ALLOWED_TAGS?: string[];
    ALLOWED_ATTR?: string[];
    FORBID_TAGS?: string[];
    FORBID_ATTR?: string[];
    ALLOW_DATA_ATTR?: boolean;
    ALLOW_ARIA_ATTR?: boolean;
  }[] = [];
  markdownOf(marked, {
    sanitize: ((text: string, options: Record<string, unknown>) => {
      told.push(options);
      return text as unknown as DocumentFragment;
    }) as never,
  }).html(reader.lexer("a")[0], undefined);
  assert.deepEqual(
    told.map(({ ALLOWED_TAGS, ALLOWED_ATTR, FORBID_TAGS, FORBID_ATTR, ALLOW_DATA_ATTR, ALLOW_ARIA_ATTR }) => ({
      ALLOWED_TAGS, ALLOWED_ATTR, FORBID_TAGS, FORBID_ATTR, ALLOW_DATA_ATTR, ALLOW_ARIA_ATTR,
    })),
    [{
      ALLOWED_TAGS: [
        "p", "br", "strong", "em", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li", "code", "pre", "table", "thead", "tbody", "tr", "th", "td",
      ],
      ALLOWED_ATTR: ["align", "start", "class"],
      FORBID_TAGS: [
        "svg", "math", "script", "style", "iframe", "object", "embed", "form", "input",
        "template", "noscript", "base", "meta", "link", "audio", "video", "source",
      ],
      FORBID_ATTR: [
        "onerror", "onload", "onclick", "onfocus", "onmouseover", "onanimationstart",
        "ontoggle", "style", "href", "src", "srcdoc", "formaction", "xlink:href",
      ],
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
    }],
    "DOMPurify receives strict allowlists, explicit forbid lists, and disables data-* and aria-*",
  );
}

// T924.2.2: Strict ?hf= repository & revision validation rejects path traversal and protocol injection
for (const goodRepo of ["Qwen/Qwen2.5-0.5B-Instruct", "google/gemma-3-1b-it", "a.b/c_d-1"]) {
  assert.ok(REPOSITORY.test(goodRepo), `valid repo accepted: ${goodRepo}`);
}
for (const badRepo of [
  "../evil", "owner/..", "./repo", "owner/.", "https://evil.com/repo", "javascript:alert(1)/a",
  "owner/repo/extra", "owner\\repo", "a/b?c=1", `${"a".repeat(100)}/${"b".repeat(100)}`,
]) {
  assert.ok(!REPOSITORY.test(badRepo), `unsafe repo rejected: ${badRepo}`);
}
for (const goodRev of ["main", "v1.2.3", "0123456789abcdef"]) {
  assert.ok(REVISION.test(goodRev), `valid revision accepted: ${goodRev}`);
}
for (const badRev of [".", "..", "...", "../main", "a/b", "javascript:1", "a".repeat(129)]) {
  assert.ok(!REVISION.test(badRev), `unsafe revision rejected: ${badRev}`);
}

// T924.2.1: CSP meta tag present in all 3 HTML entrypoints without unsafe-inline script execution
for (const rel of ["index.html", "benchmark/index.html", "decide/index.html"]) {
  const doc = fs.readFileSync(fileURLToPath(new URL(`../../${rel}`, import.meta.url)), "utf8");
  const cspMatch = /http-equiv="Content-Security-Policy"\s+content="([^"]+)"/.exec(doc);
  assert.ok(cspMatch, `${rel} must define a Content-Security-Policy meta tag`);
  const csp = cspMatch[1];
  assert.match(csp, /object-src 'none'/, `${rel} CSP must forbid object-src`);
  assert.match(csp, /base-uri 'self'/, `${rel} CSP must lock base-uri`);
  assert.match(csp, /form-action 'self'/, `${rel} CSP must lock form-action`);
  const scriptSrc = /script-src ([^;]+)/.exec(csp)?.[1] ?? "";
  assert.ok(!scriptSrc.includes("unsafe-inline"), `${rel} script-src must not allow unsafe-inline`);
}

console.log("markdown-check: ok (marked + DOMPurify + KaTeX XSS + ?hf= validation + CSP verified)");
