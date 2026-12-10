// tests/contracts/embed-component-check.ts (T950.3):
// Verifies embed-bridge.ts origin whitelist, malformed message rejection, streaming + abort flow,
// <pyodide-llm-chat> Shadow DOM / observedAttributes, vite.embed.config.ts, docs, and E2E test.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  EMBED_PROTOCOL,
  EMBED_PROTOCOL_VERSION,
  createFrameMessageDispatcher,
  createHostBridge,
  isOriginAllowed,
  validateEmbedMessage,
} from "../../src/page/embed-bridge.ts";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. Strict origin whitelist
assert.equal(isOriginAllowed("https://takano32.github.io", ["https://takano32.github.io"]), true);
assert.equal(isOriginAllowed("https://evil.example", ["https://takano32.github.io"]), false);
assert.equal(isOriginAllowed("null", ["https://takano32.github.io", "*"]), false);
assert.equal(isOriginAllowed("http://localhost:8080", ["http://localhost:8081"]), false);

// 2. Host <-> Frame bridge streaming, abort, and unauthorized origin rejection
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
  ["https://takano32.github.io"],
);

// Unauthorized origin dropped
assert.equal(
  host.handleEvent({
    origin: "https://attacker.example",
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "req-1", text: "pwned" },
  }),
  false,
);
assert.equal(tokens.length, 0);
assert.equal(hostRejected[0]?.reason, "origin_not_allowed");

// Malformed message dropped
assert.equal(
  host.handleEvent({
    origin: "https://takano32.github.io",
    data: { protocol: "wrong", version: 1, type: "token" },
  }),
  false,
);
assert.equal(hostRejected[1]?.reason, "wrong_protocol");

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

// Frame-side dispatcher rejects unauthorized parent origins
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
    data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "prompt", id: "2", prompt: "hello" },
  }),
  true,
);
assert.deepEqual(framePrompts, ["hello"]);
assert.equal(validateEmbedMessage(null).ok, false);

// 3. Static verification of Shadow DOM element, ESM build config, guide, sample page, and Playwright E2E
const elemSrc = read("src/page/embed-element.ts");
for (const token of [
  "attachShadow",
  "observedAttributes",
  '"model"',
  '"system-prompt"',
  '"theme"',
  '"max-tokens"',
  'customElements.define("pyodide-llm-chat"',
]) {
  assert.ok(elemSrc.includes(token), `embed-element.ts must include ${token}`);
}
assert.match(read("vite.embed.config.ts"), /pyodide-llm-chat\.js/, "vite.embed.config.ts must output pyodide-llm-chat.js");
assert.match(read("docs/embed.md"), /<pyodide-llm-chat/, "docs/embed.md must document <pyodide-llm-chat>");
assert.match(read("docs/examples/embed-demo.html"), /<pyodide-llm-chat/, "embed-demo.html must mount <pyodide-llm-chat>");
assert.match(read("tests/browser/embed-e2e.ts"), /bridge-rejected/, "embed-e2e.ts must verify unauthorized origin rejection");

console.log("embed-component-check: ok (origin whitelist, streaming/abort bridge, Shadow DOM element, ESM config & docs verified)");
