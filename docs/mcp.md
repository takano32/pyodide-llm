# Model Context Protocol (MCP) Integration

`pyodide-llm` provides lightweight, zero-dependency JSON-RPC 2.0 over stdio support for the **Model Context Protocol (MCP)** in both directions:

1. **Local MCP Server (`python -m pyodide_llm.mcp`)** — exposes local `generate`, `translate`, `embed`, and `decide` capabilities to external MCP hosts (Claude Desktop, Cursor, custom agents, etc.).
2. **CLI & Python MCP Client (`engine.mcp_client` / `python -m pyodide_llm mcp`)** — connects to external stdio MCP servers, adapts their tools into the `T944` `ToolRegistry` (`engine.tool_calling`), and enforces an explicit allowed-tool whitelist and optional pre-execution confirmation.

---

## 1. Running `pyodide-llm` as an MCP Server

```bash
# Minimal server (local hash embeddings work immediately without a checkpoint)
python -m pyodide_llm.mcp

# With a local LLM checkpoint for generate / decide / model embeddings
python -m pyodide_llm.mcp --model ./model.bin --tokenizer ./tokenizer.bin

# With a Marian translation model for translate
python -m pyodide_llm.mcp \
  --translator-model ./marian.bin \
  --src-vocab ./src.spm \
  --tgt-vocab ./tgt.spm
```

### Example MCP Host Configuration (`mcp.json`)

```json
{
  "mcpServers": {
    "pyodide-llm": {
      "command": "python3",
      "args": [
        "-m",
        "pyodide_llm.mcp",
        "--model",
        "/path/to/model.bin",
        "--tokenizer",
        "/path/to/tokenizer.bin"
      ]
    }
  }
}
```

### Registered Tools

| Tool | Required Arguments | Description |
| --- | --- | --- |
| `generate` | `prompt` | Local text generation with optional `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `json_schema`. |
| `translate` | `text` | Local Marian neural translation with optional `beam_size`, `max_length`. |
| `embed` | `text` or `texts` | L2-normalized embeddings (model hidden-state pooling when loaded, or deterministic pure-NumPy hash embeddings). |
| `decide` | `record` | Structured JSON Schema / decision head evaluation (`grammar`, `joint`, `pointer`). |

### Cancellation & Structured Error Codes

The server handles `notifications/cancelled` (`params: {"requestId": ..., "reason": ...}`) and returns structured JSON-RPC 2.0 errors with machine-readable `error.data.type` metadata:

- `-32700` (`PARSE_ERROR`) / `-32600` (`INVALID_REQUEST`) / `-32601` (`METHOD_NOT_FOUND`) / `-32602` (`INVALID_PARAMS`)
- `-32800` (`REQUEST_CANCELLED`): request cancelled before or during execution
- `-32001` (`TOOL_NOT_FOUND`): unknown tool name
- `-32002` (`TOOL_VALIDATION_ERROR`): input failed JSON Schema validation
- `-32003` (`TOOL_EXECUTION_ERROR`): runtime exception inside a tool handler
- `-32004` (`MODEL_NOT_LOADED`): `generate`, `translate`, or `decide` called without a configured model

---

## 2. Connecting to External MCP Servers from CLI & Python

### Security Boundary (Default-Deny Whitelist)

External MCP servers execute arbitrary code outside `pyodide-llm`. To enforce a strict security boundary:

- **Default-Deny**: `McpSecurityPolicy()` denies every external tool call unless the tool name is explicitly listed in `allowed_tools` (`--allow-tool <name>`).
- **Explicit Opt-In Override**: Passing `allow_all=True` (`--allow-all-tools`) disables the whitelist only when explicitly requested.
- **Pre-Execution Confirmation**: Enabling `confirm_before_call=True` (`--confirm`) requires interactive user approval (or a custom `confirm_callback(tool_name, arguments) -> bool`) before each external `tools/call`.
- **Per-Call Timeout & Cancellation**: Exceeding `timeout_sec` (`--timeout`) sends `notifications/cancelled` to the subprocess and raises `McpTimeoutError`.

### CLI Usage

```bash
# Discover tools from an external stdio MCP server
python -m pyodide_llm mcp list-tools \
  --server "python3 -m pyodide_llm.mcp" \
  --json

# Invoke an explicitly whitelisted tool
python -m pyodide_llm mcp call \
  --server "python3 -m pyodide_llm.mcp" \
  --allow-tool embed \
  --tool embed \
  --args '{"text": "hello world", "dim": 64}' \
  --json

# Require interactive confirmation before invoking the tool
python -m pyodide_llm mcp call \
  --server "python3 -m pyodide_llm.mcp" \
  --allow-tool embed \
  --confirm \
  --tool embed \
  --args '{"text": "confirm before running"}'
```

### Python `T944` `ToolRegistry` Integration

```python
from engine.mcp_client import McpSecurityPolicy, McpStdioClient, McpToolAdapter
from engine.tool_calling import ToolRegistry, run_tool_loop

policy = McpSecurityPolicy.from_names(
    ["embed"],
    confirm_before_call=False,
)

with McpStdioClient(["python3", "-m", "pyodide_llm.mcp"], policy=policy, timeout_sec=10.0) as client:
    registry = ToolRegistry()
    adapter = McpToolAdapter(client, name_prefix="mcp_")
    adapter.register_into(registry)
    # Only whitelisted tools (e.g. `mcp_embed`) are exposed to `run_tool_loop(...)`.
```
---

## 3. Browser Pyodide LLM ↔ Local MCP Server Bridge (Setup & Security)

Web browsers cannot spawn local `stdio` subprocesses directly from Pyodide Web Workers. To connect the in-browser Pyodide LLM to a local MCP server on your workstation, place a **loopback-only local HTTP/SSE bridge** in front of the stdio MCP server.

### Architecture

```text
Browser (Pyodide Web Worker, COOP/COEP isolated)
   │  HTTPS / http://127.0.0.1:<port>/mcp  (explicit Origin + Bearer token)
   ▼
Local MCP HTTP Bridge (bound strictly to 127.0.0.1 / ::1)
   │  JSON-RPC 2.0 over stdio
   ▼
Local MCP Server (e.g. `python3 -m pyodide_llm.mcp`)
```

### Step-by-Step Setup

1. **Bind strictly to loopback (`127.0.0.1` or `::1`)**:
   Never bind the bridge to `0.0.0.0` or a LAN interface. `engine.mcp_client` rejects `0.0.0.0` and cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`) via `McpOriginError`.
2. **Configure strict CORS + COEP compatibility headers**:
   Because `pyodide-llm` runs with Cross-Origin Isolation (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp` / `credentialless`), the local bridge must respond with:
   - `Access-Control-Allow-Origin: https://<your-exact-pyodide-llm-origin>` (never `*` when credentials or tokens are used)
   - `Access-Control-Allow-Headers: Content-Type, Authorization`
   - `Access-Control-Allow-Methods: POST, OPTIONS`
   - `Access-Control-Allow-Private-Network: true` (for Chrome Private Network Access preflight from HTTPS to `127.0.0.1`)
   - `Cross-Origin-Resource-Policy: cross-origin`
3. **Require a per-session secret token**:
   Generate a random 256-bit bearer token on bridge startup and validate `Authorization: Bearer <token>` on every request so unrelated browser tabs cannot invoke local tools via CSRF or DNS rebinding.
4. **Enforce tool allowlist & pre-execution confirmation**:
   - Configure `McpSecurityPolicy.from_names([...], confirm_before_call=True)` so every `tools/call` must pass an explicit allowlist and user confirmation prompt.
   - Use `ToolRegistry.set_enabled(name, False)` / `apply_toggles(...)` to disable unused tools so they are excluded from both the system prompt and execution.

### Security Limits & Safeguards (`engine.mcp_client`)

| Safeguard | Default / Rule | Purpose |
| --- | --- | --- |
| Loopback-only local host check | `localhost`, `127.0.0.1`, `::1` | Blocks SSRF to `0.0.0.0`, `169.254.169.254`, `metadata.google.internal` |
| Response size cap (`DEFAULT_MAX_RESPONSE_BYTES`) | `2 MiB` (`2097152` bytes) | Prevents memory exhaustion inside the browser worker (`McpResponseTooLargeError`) |
| Call timeout cap (`MAX_TIMEOUT_SEC`) | `<= 120.0` seconds | Emits `notifications/cancelled` and raises `McpTimeoutError` on hung tools |
| Credential redaction (`redact_sensitive_fields`) | Masks `token`, `secret`, `password`, `api_key`, `authorization`, `cookie`, `credential` | Prevents secrets from leaking into chat UI logs or diagnostics |
| Default-deny policy (`McpSecurityPolicy`) | Empty allowlist by default | Blocks unapproved tool calls with `McpPermissionError` |

### Production Checklist

- Do **not** expose a local MCP bridge over public tunnels (`ngrok`, Cloudflare Tunnel, port forwarding) without mutual TLS and strict authentication.
- Keep `confirm_before_call=True` enabled for any tool that reads local files, writes disk state, or executes shell commands.
- Rotate or restart the bridge session token whenever you finish a session, and review redacted tool call logs before sharing diagnostic bundles.

## Extended MCP Tools (T3144.1)

- `python -m pyodide_llm.mcp` registers `rerank` and `seq2seq` alongside `generate`, `translate`, `embed`, and `decide`.
