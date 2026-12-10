# Embedding `<pyodide-llm-chat>` on Static Sites (T950)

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
| `model` | `tiny-lm` | Model ID to select in the runtime |
| `system-prompt` | *(none)* | System prompt forwarded with generation requests |
| `theme` | `auto` | `light`, `dark`, or `auto` (`prefers-color-scheme`) |
| `max-tokens` | *(runtime default)* | Positive integer cap on generated tokens |
| `src` | *(none)* | HTTPS origin URL of the COI-enabled `pyodide-llm` iframe runtime |
| `allowed-origins` | origin of `src` | Comma-separated origin whitelist accepted by the `postMessage` bridge |

## Security & `postMessage` Protocol

The structured protocol is defined canonically in `src/python/engine/embed_protocol.py` (`protocol: "pyodide-llm-embed"`, `version: 1`) and mirrored in `src/page/embed-bridge.ts`:

- Every incoming `MessageEvent` is checked against the explicit `allowed-origins` whitelist via `isOriginAllowed(event.origin, allowedOrigins)` (`"null"` and non-HTTP(S) origins are always rejected).
- Malformed or unauthorized messages are silently dropped and emit a `bridge-rejected` CustomEvent for telemetry/testing.
- Supported messages: `ready`, `ready-ack`, `config`, `prompt`, `token`, `done`, `abort`, `aborted`, `error`.
