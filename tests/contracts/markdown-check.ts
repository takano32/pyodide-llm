// tests/contracts/markdown-check.ts (T556, T799.1): verifies src/page/markdown.ts against the
// installed local latest `marked` package (no network required) and strict DOMPurify options.
import assert from "node:assert/strict";
import * as marked from "marked";
import { markedFor, markdownOf } from "../../src/page/markdown.ts";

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
  '<img src=x onerror=alert(1)> [x](javascript:alert(1)) ![i](https://example.com/x.png) https://example.com ' +
  '<a href="https://example.com">a</a> ~~gone~~ <script>alert(1)</script>\n\n<div onclick="alert(1)">block</div>\n\n> quoted\n> twice\n\n---\n\n- [ ] task\n- [x] done\n\n[ref]: https://example.com\n\n[ref]\n';
const said = html(hostile);
for (const element of ["<img", "<a ", "<a>", "<script", "<div", "<blockquote", "<hr", "<del", "<input", 'href="', 'src="']) {
  assert.ok(!said.includes(element), `marked with markdown.ts renderer must not emit ${element}: ${said}`);
}
for (const text of [
  "&#60;img src=x onerror=alert(1)&#62;", "[x](javascript:alert(1))", "![i](https://example.com/x.png)",
  "https://example.com", "~~gone~~", "&#60;script&#62;", "&#60;div onclick=&#34;alert(1)&#34;&#62;",
  "&#62; quoted<br>&#62; twice", "<p>---</p>", "[ ] task", "[x] done", "[ref]",
]) {
  assert.ok(said.includes(text), `said as text: ${text}, in ${said}`);
}

{
  const told: { ALLOWED_TAGS?: string[]; ALLOWED_ATTR?: string[]; ALLOW_DATA_ATTR?: boolean; ALLOW_ARIA_ATTR?: boolean }[] = [];
  markdownOf(marked, {
    sanitize: ((text: string, options: Record<string, unknown>) => {
      told.push(options);
      return text as unknown as DocumentFragment;
    }) as never,
  }).html(reader.lexer("a")[0], undefined);
  assert.deepEqual(
    told.map(({ ALLOWED_TAGS, ALLOWED_ATTR, ALLOW_DATA_ATTR, ALLOW_ARIA_ATTR }) => ({
      ALLOWED_TAGS, ALLOWED_ATTR, ALLOW_DATA_ATTR, ALLOW_ARIA_ATTR,
    })),
    [{
      ALLOWED_TAGS: [
        "p", "br", "strong", "em", "h1", "h2", "h3", "h4", "h5", "h6",
        "ul", "ol", "li", "code", "pre", "table", "thead", "tbody", "tr", "th", "td",
      ],
      ALLOWED_ATTR: ["align", "start", "class"],
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
    }],
    "DOMPurify receives strict allowlists and disables data-* and aria-*",
  );
}
console.log("markdown-check: ok (local bundled marked + strict DOMPurify allowlist verified)");
