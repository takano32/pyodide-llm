# RAG・構造化出力・ツール呼び出し・MCP 活用レシピ集

`pyodide-llm` のローカル RAG・構造化出力（Grammar / JSON Schema）・ツール呼び出し（Code Interpreter / 高精度計算）・MCP（Model Context Protocol）を実コードベースに沿って組み合わせるための実践レシピ集です（T2972）。

---

## 1. ローカル RAG レシピ

主要モジュール: `src/python/engine/rag.py`, `src/python/engine/rag_hybrid.py`, `src/page/rag-panel.ts`

### 1.1 基本: インデックス作成 → 閾値付き検索 → トークン予算内プロンプト組み立て

`VectorIndex.search()` に `min_score` を指定すると、無関係なクエリで低スコアチャンクが混入するのを防ぎ、0 件ヒット時は空の `References:` ブロックで安全にフォールバックします。

```python
from engine.rag import VectorIndex, build_rag_prompt

index = VectorIndex(dim=256)
index.add_document(
    "WebGPU compute shaders accelerate quantized int8 GEMV kernels in the browser.",
    doc_id="gpu-guide",
    filename="gpu.md",
    chunk_size=400,
    overlap=80,
)
# クリップボード貼り付けテキストや URL+本文の直接登録にも対応
index.add_pasted_source(
    "https://example.local/opfs\nOPFS caches converted model weights locally across reloads.",
    title="opfs-note",
)

hits = index.search("How does WebGPU accelerate GEMV?", top_k=4, min_score=0.2)
assembled = build_rag_prompt(
    "How does WebGPU accelerate GEMV?",
    hits,
    max_context_tokens=1024,
)
print(assembled.prompt)
print(assembled.citations)  # [{"index": 1, "filename": "gpu.md", "score": ..., ...}]
```

- **オフライン永続化**: `snapshot = index.export_snapshot()` で JSON 化し、`VectorIndex.from_snapshot(snapshot)` で再読み込み後に即座に検索再開できます。
- **メモリ・チャンク上限保護**: `VectorIndex(max_chunks=20_000, max_index_bytes=32 * 1024 * 1024)` が既定で有効であり、超過時は `IndexBudgetError`、中断時は `IndexCancelledError` を送出します。

### 1.2 ハイブリッド検索（BM25 + Vector RRF + Reranker + MMR 多様化）

固有名詞・コード識別子を含む文書や複数ターン会話の追質問には `src/python/engine/rag_hybrid.py` を使います。

```python
from engine.rag_hybrid import (
    HybridRagRetriever,
    expand_followup_query,
    select_mmr_hits,
)

retriever = HybridRagRetriever(dim=256)
retriever.add_document("def matmul_q8(): ...", doc_id="k1", filename="kernels.py")
retriever.add_document("OPFS storage quota eviction policy ...", doc_id="s1", filename="storage.md")

# 会話履歴から省略語を補完してハイブリッド検索（BM25 + Vector + RRF + CrossEncoderReranker）
expanded = expand_followup_query("そのメモリ上限は？", history=["OPFS storage quota eviction"])
candidates = retriever.search(expanded, top_k=10)

# 重複チャンク除去 + MMR（λ=0.7）で多様な上位 4 件を選抜
diverse_hits = select_mmr_hits(candidates, top_k=4, lambda_mult=0.7, dedup_threshold=0.92)
```

### 1.3 ブラウザ UI（`src/page/rag-panel.ts`）

- `LocalRagStore` は `vector` / `hybrid` / `hybrid_rerank` の 3 モードを切り替え可能で、メインスレッドをブロックしない `searchOffMainThread(transport, query, { topK, mode, signal })` を提供します。
- PDF 添付時は `decidePdfIngestMode(extractedText, pageCount, { preferredMode, hasVisionModel })` がテキスト密度（既定 `PDF_SCAN_MIN_CHARS_PER_PAGE = 24`）から **テキスト RAG** と **Vision ページ画像入力** を自動判定します。

---

## 2. 構造化出力レシピ（JSON Schema / CSV・TSV / YAML / JSONL）

主要モジュール: `src/python/engine/grammar.py`, `src/python/engine/grammar_schema.py`, `src/page/json-schema-ui.ts`

### 2.1 JSON Schema 制約付き生成と検証

```python
from engine.grammar import JsonSchemaGrammar
from engine.grammar_schema import validate_json_value, validate_schema

schema = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "score": {"type": "number", "minimum": 0, "maximum": 1},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
    },
    "required": ["sentiment", "score"],
    "additionalProperties": False,
}

validate_schema(schema)  # 不正なスキーマや循環 $ref は SchemaError
grammar = JsonSchemaGrammar(schema)

# 生成結果の厳密検証（format / $ref / 範囲制約を含む）
validate_json_value({"sentiment": "positive", "score": 0.92, "tags": ["fast"]}, schema)
```

### 2.2 テーブル（CSV / TSV）・YAML・JSONL プリセット

`create_structured_grammar()` で JSON 以外の形式も制約できます。

```python
from engine.grammar import create_structured_grammar

csv_grammar = create_structured_grammar("csv", columns=["name", "score", "note"], require_header=True)
yaml_grammar = create_structured_grammar("yaml", allowed_keys=["status", "reason"], required_keys=["status"])
jsonl_grammar = create_structured_grammar(
    "jsonl",
    item_schema={"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
    min_lines=1,
    max_lines=10,
)
```

### 2.3 ブラウザ UI でのスキーマ推測・ライブ検証・エクスポート（`src/page/json-schema-ui.ts`）

- **サンプル JSON からの自動スキーマ推測**: `inferJsonSchemaFromSample(sampleJsonText)` で貼り付けた例から JSON Schema を生成し、`validateJsonSchemaText(text)` で構文エラーを事前検出できます。
- **ストリーミング中のライブ検証**: `validateStreamingJson(partialText, schema)` と `formatLiveValidationBadge(result)` により生成途中でも進捗バッジを表示できます。
- **表プレビュー・エクスポート**: `structuredResultToTableRows(data)` → `structuredResultToCsv(data)` / `formatStructuredJsonExport(data)` で結果を表確認・CSV/JSON 出力できます。

---

## 3. ツール呼び出し & ローカル Code Interpreter レシピ

主要モジュール: `src/python/engine/tool_calling.py`, `src/python/engine/tools.py`, `src/python/engine/tools_sandbox.py`

### 3.1 組み込みツール群の登録と安全ループ実行

```python
from engine.tool_calling import default_tool_registry, run_tool_loop
from engine.tools import (
    register_code_interpreter,
    register_datetime_tool,
    register_decimal_calculator,
)

registry = default_tool_registry(
    documents=[{"title": "release", "content": "pyodide-llm supports WebGPU and Wasm SIMD."}]
)
register_decimal_calculator(registry)  # calculate_decimal（高精度 Decimal + ゼロ除算/巨大指数防御）
register_datetime_tool(registry, default_tz="Asia/Tokyo")  # current_datetime
register_code_interpreter(registry, timeout_sec=2.0, max_output_bytes=8192)  # execute_python

result = run_tool_loop(
    generate_fn=my_generate,
    messages=[{"role": "user", "content": "0.1 + 0.2 を正確に計算して"}],
    registry=registry,
    family="qwen",
    max_iterations=5,
    max_total_calls=16,
    max_identical_calls=3,
    max_consecutive_errors=3,
)
```

- **DoS・ゼロ除算防御**: `safe_decimal_calculate("10**10**10")` や `safe_decimal_calculate("1 / 0")` は例外を漏らさず `{"ok": False, "result": "", "error": "..."}` を即座に返します（指数上限 `MAX_DECIMAL_EXPONENT = 1000`、ネスト深度上限 `MAX_DECIMAL_DEPTH = 24`）。
- **ツール呼び出しのストリーミング解析**: `StreamingToolCallParser(family="qwen")` を使うと生成途中のツール呼び出しタグを逐次検出できます。

### 3.2 サンドボックス Python 実行と承認フック

```python
from engine.tools import run_code_interpreter_loop
from engine.tools_sandbox import SandboxSession, execute_python_sandbox, reset_sandbox_state

# 単発実行（許可モジュール限定 + AST 検査 + 読み取り専用仮想ファイルマウント）
session = SandboxSession()
res = execute_python_sandbox(
    "import math; print(round(math.sqrt(2), 4))",
    timeout_sec=2.0,
    max_output_bytes=8192,
    ro_mounts={"/data/sample.txt": "hello"},
    session=session,
)
reset_sandbox_state(session)

# ユーザー承認付きマルチループ（approval_fn が False を返すと実行を拒否して安全終了）
loop_out = run_code_interpreter_loop(
    generate_fn=my_generate,
    messages=[{"role": "user", "content": "フィボナッチ数列の最初の 10 項を計算して"}],
    approval_fn=lambda code: "import " not in code or "math" in code,
    max_iterations=4,
)
```

---

## 4. MCP（Model Context Protocol）連携レシピ

主要モジュール: `src/python/engine/mcp_server.py`, `src/python/engine/mcp_client.py`, `src/python/engine/mcp_protocol.py`, `src/pyodide_llm/mcp.py`, `src/page/settings.ts`

### 4.1 ローカル MCP サーバとして起動する（stdio）

```bash
python3 -m pyodide_llm.mcp --help
```

Python コードから直接サーバを組み立てる場合は `McpServer`（`src/python/engine/mcp_server.py`）に `McpTool` を登録して JSON-RPC リクエストを処理します。

### 4.2 外部 MCP サーバを `ToolRegistry` に接続する（セキュリティポリシー付き）

`McpToolAdapter` を使うと、MCP サーバが公開するツールをそのまま `ToolRegistry`（`run_tool_loop()`）から呼び出せます。`McpSecurityPolicy` により許可ツール・タイムアウト・応答サイズ上限・機密フィールドの自動マスク（`redact_sensitive_fields()`）を一元管理できます。

```python
from engine.mcp_client import (
    McpSecurityPolicy,
    McpStdioClient,
    McpToolAdapter,
    validate_mcp_endpoint_url,
)
from engine.tool_calling import ToolRegistry

# HTTP/SSE エンドポイントを使う場合は事前に Origin / スキームを検証
validate_mcp_endpoint_url(
    "http://127.0.0.1:8765/mcp",
    allowed_origins=["http://127.0.0.1:8765"],
    allow_insecure_localhost=True,
)

policy = McpSecurityPolicy(
    allowed_tools={"search_docs", "get_weather"},
    timeout_sec=5.0,
    max_response_bytes=64 * 1024,
)

client = McpStdioClient(command=["python3", "-m", "pyodide_llm.mcp"])
adapter = McpToolAdapter(client, policy=policy, name_prefix="mcp_")
registry = ToolRegistry()
adapter.register_into(registry)
```

- **CORS 検証**: ブラウザ・プロキシ経由で MCP エンドポイントへ接続する際は `validate_cors_headers(response_headers, request_origin)` でワイルドカード＋認証情報などの危険な組み合わせを拒否できます。
- **設定パネルの接続状態 UI（`src/page/settings.ts`）**: `setMcpStatus({ state: "connected", serverName: "local-mcp", toolCount: 3 })` で接続状態（`MCP_CONNECTION_STATES`: `disconnected` / `connecting` / `connected` / `error`）を更新し、`formatMcpStatus()` / `updateMcpStatusIndicator()` で画面に反映できます。
