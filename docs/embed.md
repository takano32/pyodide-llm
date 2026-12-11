# Embedding `<pyodide-llm-chat>` on Static Sites (T950, T1482)

`<pyodide-llm-chat>` lets any static site (blog, docs, portfolio) embed a local browser LLM chat widget with a single custom HTML tag. Styling is isolated inside a Shadow DOM, and inference runs inside a cross-origin isolated (COI) `<iframe>` over an `event.origin`-validated `postMessage` bridge so the parent page does **not** need `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers.

## 1. Build the Single-File ESM Bundle

```bash
npm run build:embed
# Outputs: dist-embed/pyodide-llm-chat.js
```

## 2. Drop Into Any HTML Page

```html
<script type="module" src="./dist-embed/pyodide-llm-chat.js"></script>

<pyodide-llm-chat
  model="tiny-lm"
  system-prompt="You are a concise technical assistant."
  theme="auto"
  max-tokens="256"
  src="https://takano32.github.io/pyodide-llm/"
  allowed-origins="https://takano32.github.io"
></pyodide-llm-chat>
```

See [docs/examples/embed-demo.html](examples/embed-demo.html) for a runnable demo page.

## Attributes

| Attribute | Default | Description |
|---|---|---|
| `model` | `tiny-lm` | Model ID to select in the runtime (capped at 128 chars) |
| `system-prompt` | *(none)* | System prompt forwarded with generation requests (capped at 8,192 chars) |
| `theme` | `auto` | `light`, `dark`, or `auto` (`prefers-color-scheme`) |
| `max-tokens` | *(runtime default)* | Positive integer cap on generated tokens (`1..32768`) |
| `src` | *(none)* | HTTP(S) origin URL of the COI-enabled `pyodide-llm` iframe runtime (no embedded credentials) |
| `allowed-origins` | origin of `src` | Comma-separated explicit HTTP(S) origin whitelist (wildcards `*` are stripped on the host bridge) |
| `nonce` | *(none)* | Optional CSP nonce applied when Constructable Stylesheets are unavailable |

## Security & `postMessage` Protocol

The structured protocol is defined canonically in `src/python/engine/embed_protocol.py` (`protocol: "pyodide-llm-embed"`, `version: 1`) and mirrored in `src/page/embed-bridge.ts`:

- Every incoming `MessageEvent` is checked against the explicit `allowed-origins` whitelist via `isOriginAllowed(event.origin, allowedOrigins)` (`"null"`, non-HTTP(S) schemes, control characters, and URLs with embedded `user:pass@` credentials are always rejected).
- `createHostBridge` strips wildcard `"*"` entries from `allowedOrigins`, verifies `event.source === iframe.contentWindow`, enforces message direction (`FrameToHostMessage` only on the host, `HostToFrameMessage` only in the frame), and caps payload lengths (`prompt <= 32,768`, `text <= 65,536`, `id <= 128`, `max_tokens <= 32,768`).
- The hidden runtime `<iframe>` uses least-privilege `sandbox="allow-scripts allow-same-origin"` and `referrerpolicy="no-referrer"`, and all chat output is rendered exclusively via `textContent` (zero `innerHTML` or `eval`).
- Malformed, oversized, wrong-direction, or unauthorized messages are silently dropped and emit a `bridge-rejected` CustomEvent for telemetry/testing.
- Supported messages: `ready`, `ready-ack`, `config`, `prompt`, `token`, `done`, `abort`, `aborted`, `error`.

## Content-Security-Policy (CSP) Compatibility

`<pyodide-llm-chat>` injects its Shadow DOM stylesheet via Constructable Stylesheets (`new CSSStyleSheet()` + `shadowRoot.adoptedStyleSheets`) so host pages can run with strict `style-src 'self'` (no `'unsafe-inline'`). In environments without Constructable Stylesheets, pass `nonce="..."` on `<pyodide-llm-chat>` to propagate your CSP style nonce.

Recommended minimal host CSP directives:

```http
Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; frame-src https://takano32.github.io;
```
