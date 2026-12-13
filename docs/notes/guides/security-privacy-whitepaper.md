# セキュリティ・プライバシー設計ホワイトペーパー（完全ローカル実行の根拠と制限）

本ドキュメントは、Pyodide LLM におけるローカル推論・ゼロテレメトリ・ブラウザ隔離・サンドボックス実行の実装根拠と、外部通信が発生する明示的オプトイン経路、および脅威モデルの制限をまとめる。

## 1. 設計原則

- **完全ローカル推論**: トークナイズ・モデル推論・サンプリング・RAG 検索・音声処理・Python ツール実行はすべてブラウザ内の WebAssembly（Pyodide + WASM SIMD カーネル）および WebGPU で完結させる。
- **ゼロテレメトリ**: 解析タグ・クラッシュ自動送信・プロンプト収集を行わない。診断レポート生成もオフライン完結とし、会話本文や認証情報を自動除去する。
- **最小権限と明示オプトイン**: ネットワーク取得はアプリ配信元・Pyodide ランタイム・モデル重み取得に限定し、外部 MCP サーバー連携や API キー永続化は利用者の明示操作なしには有効化しない。

## 2. 完全ローカル推論の実装根拠

| 対象 | 実装・契約 | 保証内容 |
|---|---|---|
| CPU / GPU 推論ランタイム | `src/runtime/forward/`・`src/runtime/gpu/` | `fetch`・`XMLHttpRequest`・`sendBeacon`・`WebSocket`・`EventSource` を一切含まない。 |
| ブラウザ内 OpenAI 互換ラッパー | `src/page/openai-client.ts`（`createLocalClient()`） | 推論 Worker への `postMessage` のみで完結し、非ストリーミング／ストリーミングともに外部送信を行わない。 |
| 端末ローカルモデル読込 | `index.html`（ファイル／フォルダ選択）・`src/page/local-loader.ts` | 端末ディスク上の GGUF / Hugging Face ファイルをブラウザ内で直接読み込み・変換し、外部サーバーへアップロードしない。 |
| 自動回帰検証 | `tests/unit/security-local-only-inference.test.ts` | 推論モジュール群の静的解析と、`fetch` を例外化させた実行時テストにより外部通信ゼロを継続検証する。 |

## 3. ブラウザ隔離・コンテンツ保護（CSP / COOP / COEP / XSS）

### Content Security Policy（CSP）

`index.html`・`benchmark/index.html`・`decide/index.html` に厳格な `<meta http-equiv="Content-Security-Policy">` を設定し、`tests/contracts/csp-check.ts` がソースと `dist/` ビルド成果物の双方を検証する。

- `default-src 'self'`、`object-src 'none'`、`base-uri 'self'`、`form-action 'self'` を強制。
- `script-src 'self' 'wasm-unsafe-eval' https://cdn.jsdelivr.net` とし、`'unsafe-inline'`・`'unsafe-eval'`・`*`・`http:`・`data:` を禁止（`'wasm-unsafe-eval'` は Pyodide / WASM コンパイルに必要）。
- `worker-src 'self' blob:`、`connect-src 'self' https://huggingface.co https://*.hf.co https://cdn.jsdelivr.net https://*.jsdelivr.net blob: data:` に限定し、`http:` や裸の `*` を禁止。
- HTML 内のインライン `<script>` とインラインイベントハンドラ（`onclick=` 等）、および `src/page/` 配下の `eval()`・`new Function()` を禁止。

### Cross-Origin Isolation（COOP / COEP）

- `src/page/isolation.ts` が `public/coi.js` Service Worker を登録し、GitHub Pages などカスタムレスポンスヘッダを付与できない静的配信環境でも `Cross-Origin-Opener-Policy: same-origin` と `Cross-Origin-Embedder-Policy: require-corp` を付与して `SharedArrayBuffer` とマルチスレッド実行を有効化する。
- `?coi=off` で Service Worker を解除でき、非対応ブラウザや登録失敗時は安全に 1 スレッド実行へフォールバックする。契約は `tests/contracts/coi-check.ts`・`tests/contracts/coi-js-check.ts` で検証する。

### 入力検証・XSS・埋め込み（Embed）境界

- **URL パラメータ検証**: `src/page/parameters.ts` が許可キー（`NAMES`）・数値上下限（`SHARE_PARAM_BOUNDS`）・危険スキーム（`javascript:`・`data:`・`vbscript:`）・制御文字・HTML 特殊文字を検証する（`tests/unit/security-url-scheme-validation.test.ts`）。
- **Markdown 描画の XSS 防御**: 生成テキスト由来の HTML 注入を `tests/unit/security-owasp-xss-50.test.ts` で検証する。
- **埋め込みブリッジ**: `<pyodide-llm>`（`src/page/embed-bridge.ts`）の `postMessage` はプロトコル名・バージョン・許可メッセージ型・ID/プロンプト文字数上限を厳格検証し、不正ペイロードを破棄する（`tests/unit/security-embed-postmessage.test.ts`）。

## 4. ゼロテレメトリと認証情報（トークン・API キー）の保護

- **オフライン診断レポート**: `src/page/support-report.ts`・`src/page/diagnostics.ts`・`src/python/engine/support_report.py` には外部送信 API が存在しない。`buildSupportReport()` は `conversation_excluded: true`・`tokens_redacted: true`・`paths_redacted: true` を付与し、会話本文・ローカルファイルパス・メールアドレス・認証情報を自動除去する（`tests/unit/support-report-offline-privacy.test.ts`・`tests/unit/test_support_report_offline_privacy.py`）。
- **Hugging Face トークンのメモリ限定保持**: ゲート／プライベートモデル取得用トークンはメモリ内のみで扱い、`localStorage`・`sessionStorage`・URL クエリ／フラグメント・ブラウザ履歴へ書き込まない（`tests/unit/test_hf_token_security_boundary_t1151.py`）。
- **OpenAI API キーストアの既定非永続**: `src/page/openai-client.ts` の `createOpenAiApiKeyStore()` は既定 `persistKey: false` でセッション内メモリのみに保持し、`localStorage` 永続化は明示オプトイン時のみ行う。`clear()` でメモリと Web Storage の双方から消去する。
- **自動マスク処理**: `redactSensitiveText()`・`sanitizeObject()`・`DiagnosticRingBuffer` が `hf_*`・`sk-*`・`sk-proj-*`・`Bearer`・`ghp_*`・Basic 認証付き URL・クエリ／フラグメント内の認証キーを再帰的に除去する（`tests/unit/security-credential-non-leakage.test.ts`）。

## 5. ローカル Python サンドボックスの境界と制限

コード実行ツールは `src/python/engine/tools_sandbox.py` により AST 静的検査と実行時制約の二段構えで動作する（`tests/unit/test_security_tools_sandbox.py`・`tests/unit/test_security_boundaries.py`）。

- **許可モジュール限定**: `DEFAULT_ALLOWED_MODULES`（`math`・`cmath`・`statistics`・`decimal`・`fractions`・`random`・`itertools`・`functools`・`collections`・`csv`・`json`・`re`・`datetime`・`time`・`numpy` の 15 モジュール）以外の import を禁止。`os`・`sys`・`subprocess`・`socket`・`urllib` 等は利用できない。
- **危険構文・組み込みの遮断**: `FORBIDDEN_NAMES`（`__import__`・`eval`・`exec`・`compile`・`open`・`input`・`getattr`・`setattr`・`delattr`・`globals`・`locals`・`vars`・`dir`・`memoryview` 等）および 3 引数 `type()` による動的クラス生成を AST で拒否する。
- **計算資源・出力上限**: 既定タイムアウト `DEFAULT_TIMEOUT_SEC = 2.0` 秒、出力上限 `DEFAULT_MAX_OUTPUT_BYTES = 8192` バイト、再帰上限 `DEFAULT_MAX_RECURSION_DEPTH = 200`、リテラルべき乗上限 `MAX_LITERAL_EXPONENT = 10_000`。
- **添付ファイルの読み取り専用仮想マウント**: CSV / JSON 添付は `_READ_ONLY_MODES`（`r` / `rt` / `rb` 等）のみ許可し、`_normalize_mount_path()` で `..` によるパストラバーサル・バックスラッシュ・NUL バイトを拒否する。`SandboxSession.reset()` でセッション変数を初期化できる。

## 6. 外部通信が発生するケース（オプトイン・明示操作）

完全ローカル推論時でも、以下の機能は明示的な取得・設定操作に応じて外部通信が発生する。

1. **ランタイム・モデル重みの取得**:
   - 初回アクセス時の Pyodide ランタイム取得（`https://cdn.jsdelivr.net`）。
   - カタログ選択や `?hf=`・`?checkpoint=` によるモデル重み取得（`https://huggingface.co`・`https://*.hf.co`、または利用者指定ミラー）。
   - `public/coi.js` のオフラインキャッシュ（既定有効、`?offline=off` で無効化可）およびブラウザ内保存（OPFS / Cache API）により、取得済みモデルはオフラインで再実行できる。
2. **外部 OpenAI 互換エンドポイント（任意構成）**:
   - `src/page/openai-client.ts` の `createLocalClient()` 自体はローカル Worker のみと通信する。利用者が外部 OpenAI 互換 API へ切り替える・プロキシ連携する場合は、選択先エンドポイントへリクエストが送信される。
3. **外部 MCP（Model Context Protocol）サーバー連携（任意オプトイン）**:
   - `src/python/engine/mcp_client.py` を用いた外部 MCP 接続は明示設定時のみ有効化される。
   - 許可ツールホワイトリスト・実行前確認コールバック・応答サイズ上限（`DEFAULT_MAX_RESPONSE_BYTES = 2 MiB`）・タイムアウト上限（`MAX_TIMEOUT_SEC = 120.0` 秒）・UI 表示時の機密キー自動マスク（`redact_sensitive_fields()`）を適用する。
   - HTTP/SSE エンドポイントは `validate_mcp_endpoint_url()` でスキーム・オリジン・SSRF 検査を行い、`169.254.169.254`・`metadata.google.internal`・`0.0.0.0` 等のメタデータ／非許可アドレスを遮断する。

## 7. 既知の制限と脅威モデルの境界

- **端末・ブラウザ・拡張機能の信頼境界**: 同一ブラウザに導入された高権限の拡張機能、端末上のマルウェア、OS 管理者によるメモリ・OPFS・IndexedDB の直接読み取りはアプリケーション層では防げない。
- **共有端末でのデータ残留**: 変換済みモデル・会話履歴・設定はブラウザのローカルストレージ（OPFS / Cache API / `localStorage`）に保存される。共有端末では利用後の保持データ削除またはプライベートウィンドウ利用を前提とする。
- **Python サンドボックスの強制割り込み限界**: タイムアウト監視は Python のトレース／シグナル機構に依存するため、NumPy などの C/WASM 拡張内部で単一呼び出しが長時間ブロックする処理は即座に中断できない場合がある。
- **CSP の現実的許容**: WebAssembly 実行に `'wasm-unsafe-eval'`、UI スタイル制御に `style-src 'unsafe-inline'` を許容している（`script-src` の `'unsafe-inline'` / `'unsafe-eval'` は厳格禁止）。
- **モデル出力の非信頼性**: ローカル推論であっても添付文書や会話履歴を通じたプロンプトインジェクションにより意図しないツール呼び出しが提案されうるため、外部 MCP ツールはホワイトリストと事前確認を有効にして運用する。

## 8. 関連する自動セキュリティ・プライバシー検査

- `tests/contracts/csp-check.ts`（CSP・インラインスクリプト／イベントハンドラ・`eval` 禁止）
- `tests/contracts/coi-check.ts`・`tests/contracts/coi-js-check.ts`（COOP/COEP・オフラインキャッシュ境界）
- `tests/contracts/openai-client-check.ts`（OpenAI 互換クライアント契約）
- `tests/unit/security-local-only-inference.test.ts`（推論経路の外部通信ゼロ検証）
- `tests/unit/security-credential-non-leakage.test.ts`・`tests/unit/test_hf_token_security_boundary_t1151.py`（HF トークン・API キー・MCP 認証情報の非漏洩）
- `tests/unit/support-report-offline-privacy.test.ts`・`tests/unit/test_support_report_offline_privacy.py`（診断レポートのオフライン完結と自動マスク）
- `tests/unit/security-owasp-xss-50.test.ts`・`tests/unit/security-url-scheme-validation.test.ts`・`tests/unit/security-embed-postmessage.test.ts`（XSS・URL スキーム・Embed `postMessage` 防御）
- `tests/unit/test_security_tools_sandbox.py`・`tests/unit/test_security_boundaries.py`（Python サンドボックス境界）
