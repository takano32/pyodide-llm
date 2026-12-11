// tests/contracts/embed-component-check.ts (T950.3, T1482):
// Verifies embed-bridge.ts origin whitelist, malformed/oversized/spoofed message rejection,
// streaming + abort flow, <pyodide-llm-chat> Shadow DOM / CSP compatibility / sandbox attributes,
// vite.embed.config.ts, docs, and E2E test.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  EMBED_MAX_ID_CHARS,
  EMBED_MAX_PROMPT_CHARS,
  EMBED_MAX_TEXT_CHARS,
  EMBED_MAX_TOKENS_CAP,
  EMBED_PROTOCOL,
  EMBED_PROTOCOL_VERSION,
  createFrameMessageDispatcher,
  createHostBridge,
  isOriginAllowed,
  normalizeOrigin,
  parseAllowedOrigins,
  validateEmbedMessage,
  validateEmbedSrc,
} from "../../src/page/embed-bridge.ts";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. Strict origin whitelist & URL validation
assert.equal(isOriginAllowed("https://takano32.github.io", ["https://takano32.github.io"]), true);
assert.equal(isOriginAllowed("https://evil.example", ["https://takano32.github.io"]), false);
assert.equal(isOriginAllowed("null", ["https://takano32.github.io", "*"]), false);
assert.equal(isOriginAllowed("http://localhost:8080", ["http://localhost:8081"]), false);
assert.equal(isOriginAllowed("javascript:alert(1)", ["https://takano32.github.io"]), false);
assert.equal(isOriginAllowed("data:text/html,<script>", ["https://takano32.github.io"]), false);
assert.equal(isOriginAllowed("file:///etc/passwd", ["https://takano32.github.io"]), false);
assert.equal(normalizeOrigin("https://user:pass@takano32.github.io"), "");
assert.equal(normalizeOrigin("https://takano32.github.io\r\nX-Inject: 1"), "");
assert.equal(normalizeOrigin("https://TAKANO32.github.io:443/path"), "https://takano32.github.io");

// validateEmbedSrc rejects dangerous schemes & credentials
assert.equal(validateEmbedSrc("https://takano32.github.io/pyodide-llm/").ok, true);
assert.deepEqual(validateEmbedSrc("javascript:alert(1)"), { ok: false, reason: "disallowed_scheme" });
assert.deepEqual(validateEmbedSrc("data:text/html,hi"), { ok: false, reason: "disallowed_scheme" });
assert.deepEqual(validateEmbedSrc("blob:https://takano32.github.io/abc"), { ok: false, reason: "disallowed_scheme" });
assert.deepEqual(validateEmbedSrc("https://user:secret@takano32.github.io/"), { ok: false, reason: "credentials_in_url" });
assert.deepEqual(validateEmbedSrc("not a url"), { ok: false, reason: "invalid_url" });

// parseAllowedOrigins strips wildcards and invalid origins, falls back safely
assert.deepEqual(
  parseAllowedOrigins("*, javascript:alert(1), https://takano32.github.io/foo, https://takano32.github.io", "https://fallback.example"),
  ["https://takano32.github.io"],
);
assert.deepEqual(parseAllowedOrigins("*", "https://takano32.github.io"), ["https://takano32.github.io"]);
assert.deepEqual(parseAllowedOrigins(null, "https://takano32.github.io"), ["https://takano32.github.io"]);

// 2. Host <-> Frame bridge streaming, abort, source verification, direction checks, and unauthorized origin rejection
const postedToFrame: Array<{ msg: unknown; targetOrigin: string }> = [];
const mockFrameTarget = {
  postMessage(msg: unknown, targetOrigin: string) {
    postedToFrame.push({ msg, targetOrigin });
  },
};

const tokens: string[] = [];
const abortedIds: string[] = [];
const hostRejected: Array<{ reason: string; origin: string }> = [];
let readySeen = false;

// Wildcard in allowedOrigins is stripped by createHostBridge
const host = createHostBridge(
  mockFrameTarget,
  "https://takano32.github.io",
  {
    onReady: () => {
      readySeen = true;
    },
    onToken: (_id, text) => {
      tokens.push(text);
    },
    onAborted: (id) => {
      abortedIds.push(id);
    },
    onRejected: (reason, origin) => {
      hostRejected.push({ reason, origin });
    },
  },
  ["*", "https://takano32.github.io"],
);

// Unauthorized origin dropped (even when "*" was passed to createHostBridge)
assert.equal(
  host.handleEvent({
    origin: "https://attacker.example",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "req-1", text: "pwned" },
  }),
  false,
);
assert.equal(tokens.length, 0);
assert.equal(hostRejected[0]?.reason, "origin_not_allowed");

// Spoofed source (null or other window) rejected
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "req-1", text: "spoofed" },
    source: null,
  }),
  false,
);
assert.equal(hostRejected[1]?.reason, "source_mismatch");

const otherWindow = { postMessage() {} } as unknown as MessageEventSource;
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "req-1", text: "spoofed" },
    source: otherWindow,
  }),
  false,
);
assert.equal(hostRejected[2]?.reason, "source_mismatch");

// Malformed message dropped
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: "wrong", version: 1, type: "token" },
  }),
  false,
);
assert.equal(hostRejected[3]?.reason, "wrong_protocol");

// Unexpected direction (HostToFrame message coming from frame) rejected
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "prompt", id: "x", prompt: "inject" },
  }),
  false,
);
assert.equal(hostRejected[4]?.reason, "unexpected_direction");

// Valid handshake + prompt + streaming tokens + abort
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "ready" },
    source: mockFrameTarget as unknown as MessageEventSource,
  }),
  true,
);
assert.equal(readySeen, true);

host.sendPrompt("req-1", "Hello", { model: "tiny-lm", max_tokens: 64 });
assert.equal(postedToFrame.at(-1)?.targetOrigin, "https://takano32.github.io");

assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "req-1", text: "Hi " },
  }),
  true,
);
host.sendAbort("req-1");
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "aborted", id: "req-1" },
  }),
  true,
);
assert.deepEqual(tokens, ["Hi "]);
assert.deepEqual(abortedIds, ["req-1"]);

// Oversized payload & cap enforcement
assert.equal(
  validateEmbedMessage({
    protocol: EMBED_PROTOCOL,
    version: EMBED_PROTOCOL_VERSION,
    type: "prompt",
    id: "1",
    prompt: "a".repeat(EMBED_MAX_PROMPT_CHARS + 1),
  }).ok,
  false,
);
assert.equal(
  validateEmbedMessage({
    protocol: EMBED_PROTOCOL,
    version: EMBED_PROTOCOL_VERSION,
    type: "prompt",
    id: "x".repeat(EMBED_MAX_ID_CHARS + 1),
    prompt: "hi",
  }).ok,
  false,
);
assert.equal(
  validateEmbedMessage({
    protocol: EMBED_PROTOCOL,
    version: EMBED_PROTOCOL_VERSION,
    type: "token",
    id: "1",
    text: "t".repeat(EMBED_MAX_TEXT_CHARS + 1),
  }).ok,
  false,
);
assert.equal(
  validateEmbedMessage({
    protocol: EMBED_PROTOCOL,
    version: EMBED_PROTOCOL_VERSION,
    type: "prompt",
    id: "1",
    prompt: "hi",
    max_tokens: EMBED_MAX_TOKENS_CAP + 1,
  }).ok,
  false,
);

// Frame-side dispatcher rejects unauthorized parent origins and unexpected directions
const frameRejected: string[] = [];
const framePrompts: string[] = [];
const dispatch = createFrameMessageDispatcher(["https://blog.example.com"], {
  onPrompt: (msg) => framePrompts.push(msg.prompt),
  onRejected: (reason) => frameRejected.push(reason),
});
assert.equal(
  dispatch({
    origin: "https://untrusted.example.com",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "prompt", id: "1", prompt: "drop me" },
  }),
  false,
);
assert.equal(framePrompts.length, 0);
assert.equal(frameRejected[0], "origin_not_allowed");
assert.equal(
  dispatch({
    origin: "https://blog.example.com",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "1", text: "wrong way" },
  }),
  false,
);
assert.equal(frameRejected[1], "unexpected_direction");
assert.equal(
  dispatch({
    origin: "https://blog.example.com",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "prompt", id: "2", prompt: "hello" },
  }),
  true,
);
assert.deepEqual(framePrompts, ["hello"]);
assert.equal(validateEmbedMessage(null).ok, false);

// 3. Static verification of Shadow DOM element, CSP compatibility, zero innerHTML/eval, ESM build config, docs, and E2E
const elemSrc = read("src/page/embed-element.ts");
for (const token of [
  "attachShadow",
  "observedAttributes",
  '"model"',
  '"system-prompt"',
  '"theme"',
  '"max-tokens"',
  'customElements.define("pyodide-llm-chat"',
  "adoptedStyleSheets",
  "CSSStyleSheet",
  'setAttribute("sandbox", "allow-scripts allow-same-origin")',
  'setAttribute("referrerpolicy", "no-referrer")',
  "validateEmbedSrc",
  "parseAllowedOrigins",
]) {
  assert.ok(elemSrc.includes(token), `embed-element.ts must include ${token}`);
}
for (const forbidden of ["innerHTML", "outerHTML", "insertAdjacentHTML", "eval(", "new Function("]) {
  assert.ok(!elemSrc.includes(forbidden), `embed-element.ts must not use ${forbidden}`);
}
assert.match(read("vite.embed.config.ts"), /pyodide-llm-chat\.js/, "vite.embed.config.ts must output pyodide-llm-chat.js");
assert.match(read("docs/embed.md"), /<pyodide-llm-chat/, "docs/embed.md must document <pyodide-llm-chat>");
assert.match(read("docs/embed.md"), /Content-Security-Policy|CSP/, "docs/embed.md must document CSP compatibility");
assert.match(read("docs/examples/embed-demo.html"), /<pyodide-llm-chat/, "embed-demo.html must mount <pyodide-llm-chat>");
assert.match(read("tests/browser/embed-e2e.ts"), /bridge-rejected/, "embed-e2e.ts must verify unauthorized origin rejection");

console.log(
  "embed-component-check: ok (origin whitelist, source/direction/size guards, CSP-safe Shadow DOM, ESM config & docs verified)",
);
