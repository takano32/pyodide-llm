# 現行ディレクトリ構成

## 製品コード

| パス | 役割 |
|---|---|
| `vite.config.ts`・`index.html`・`benchmark/index.html`・`decide/index.html`・`src/styles/` | Vite 8 MPA ページエントリ（チャット・計測・判定確率）と外部 CSS |
| `packages/`・`apps/` | npm workspaces（`packages/{contracts,kernels,models,python,runtime}`・`apps/web`） |
| `src/page/` | Preact + `@preact/signals` のページ UI・状態管理・Worker 橋渡し（`components/`, `store.ts`, `decide.tsx`, `isolation.ts`, `repository.ts`） |
| `src/benchmark/` | `/benchmark/` の計測ロジック・表描画（`tables/`） |
| `catalog/` | 宣言的モデルカタログ（`catalog/models.json`・`catalog/schema.json`）とビルド時分割生成物（`catalog/generated/{index,recipes}.json`） |
| `schema/` | 3 言語 SSOT 定義（`packings.json`・`families.json`）と自動生成コード（`schema/generated/{packings.py,packings.ts,packings_as.ts}`） |
| `src/models/` | 分割カタログ読込（`catalog.ts`）・一覧（`listed.ts` に `DEFAULT_MODEL`）・メモリ見積もり（`memory.ts`）・ライセンス（`licenses.ts`）。窓口は `src/models.ts` |
| `src/python/engine/` | Python 推論エンジン（`model.py`, `modelforward.py`, `modelsetup.py`, `layout.py`, `layouts.py`, `generation.py`, `document.py`, `proxy.py`, トークナイザ等）。窓口は `llama2_numpy.py` |
| `src/python/convert/` | HF / GGUF 変換器（`conduct.py`, `plan.py`, `dtypes.py`, `readers.py`, `gguf.py`, `gguf_tokenizer.py`, `grids*.py`, `quantize.py`, `template.py`, `tokenizer*.py`, `version.py`） |
| `src/runtime/worker/` | メイン推論 Worker・Pyodide 起動・OPFS/Cache 管理 |
| `src/runtime/forward/` | CPU 推論ランタイム・WASM カーネル呼び出し・KV キャッシュ・スレッドプール・メモリ見積もり（`engine.ts`, `engineloop.ts`, `prompt*.ts`, `kinds.ts`, `jobs.ts`, `reasons.ts`） |
| `src/runtime/gpu/` | WebGPU 推論 Worker・パイプライン・タイミング計測・モデル読み込み |
| `src/runtime/shaders/` | WGSL モジュール（`wgsl/*.wgsl` -> `wgsl-bundle.ts`）とシェーダ目録（`engine.ts`, `superblocks.ts`, `bench.ts` 等） |
| `src/runtime/contracts/` | Worker 間メッセージ・`Plan`・`Failure` 等の型契約 |
| `src/runtime/kept/` | OPFS 保存名・バージョン管理 |
| `src/runtime/benchmark/` | `/benchmark/` 用 Worker |
| `src/runtime/built/` | `make kernels` で生成される `.wasm` / `.so` の出力先（コミット禁止） |
| `kernels/` | AssemblyScript / C の SIMD・relaxed SIMD・3 値・1 ビット・GGUF 塊カーネル実装（`build.py` でビルド） |
| `public/coi.js`・`public/coi-test/` | COOP/COEP 付与・オフラインキャッシュ用 Service Worker と試験用 SW/Worker |

## 試験・道具・設定

| パス | 役割 |
|---|---|
| `tests/unit/` | Python 単体テスト（pytest 対象） |
| `tests/checks/` | CI 監視・静的検査・ワークフロー/ドキュメント/配布/黙った catch 検査（`workflows-check.ts`, `docs-check.ts`, `dist-check.ts`, `silent-check.ts`, `ci.ts`） |
| `tests/contracts/` | 型・スキーマ・カタログ・Worker/ページ/シェーダ/SW 契約検査（Vitest 対象含む） |
| `tests/runtime/`・`tests/worker/`・`tests/kernels/` | 推論ランタイム・Worker・カーネルの整合・スレッド・メモリ・署名検証 |
| `tests/bench/`・`tests/eval/` | CPU/GPU ベンチマーク・エンジン比較・perplexity/GGUF/書式検証 |
| `tests/browser/`・`tests/gpu/`・`tests/page/`・`tests/reference/`・`tests/unchanged/` | ブラウザ E2E・WebGPU・大型モデルページ・参照一致・`origin/main` 不変検証 |
| `tests/lib/`・`tests/make/`・`tests/fakes/`・`tests/fixtures/`・`tests/scripts/` | 試験共通ヘルパ・合成モデル生成・偽物実装・固定データ・補助スクリプト |
| `tests/suite.sh`・`tests/smoke.ts`・`tests/types.ts`・`tests/ledger.py` | スイート実行・スモーク試験・型ラチェット検査・タスク台帳管理 |
| `scripts/` | コード生成・検証補助（`build_catalog_split.py`, `build_wgsl.py`, `validate_wgsl.py`, `gen_schema.py`, `python_facts.py`, `python_archive.py`, `verify_catalog.py`, `check_hf_links.py`） |
| `biome.json`・`vitest.config.ts`・`pyproject.toml`・`tsconfig.*.json` | Biome・Vitest・`ruff`/`pyright`/`pytest`・TypeScript（`page`/`worker`/`sw`/`tests`）設定 |
| `.github/workflows/` | `deploy.yml`・`tests.yml`・`gpu-prompt.yml`・`models.yml`・`browsers.yml`・`bench.yml` 等 |
