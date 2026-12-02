# 現行ディレクトリ構成

各ファイルの詳細解説は [docs/notes/archive/structure-2026-12-01.md](../notes/archive/structure-2026-12-01.md) および [docs/notes/layout.md](../notes/layout.md) を参照。

## 製品コード

| パス | 役割 |
|---|---|
| `vite.config.ts`・`index.html`・`benchmark/index.html`・`decide/index.html`・`src/styles/` | Vite 8 MPA ページエントリ（チャット・計測・判定確率）と外部 CSS（`chat.css`, `benchmark.css`, `decide.css`） |
| `src/page/` | Preact + `@preact/signals` のチャットページ・判定ページ UI・状態管理・Worker 橋渡し（`components/`, `store.ts`, `decide.tsx`, `isolation.ts`, `repository.ts` 等） |
| `src/benchmark/` | `/benchmark/` ページの計測ロジック・表描画（`tables/`） |
| `catalog/` | 宣言的モデルカタログ（`catalog/models.json`・`catalog/schema.json`）とビルド時分割生成物（`catalog/generated/index.json`, `catalog/generated/recipes.json`） |
| `src/models/` | 分割カタログ読込（`catalog.ts`）・モデル一覧（`listed.ts` に `DEFAULT_MODEL`）・メモリ見積もり（`memory.ts`）・ライセンス定義（`licenses.ts`）。窓口は `src/models.ts` |
| `src/python/engine/` | Python 推論エンジン（`model.py`, `modelforward.py`, `modelsetup.py`, `layout.py`, `layouts.py`, `generation.py`, `document.py`, `proxy.py`, トークナイザ等）。窓口は `llama2_numpy.py` |
| `src/python/convert/` | HF / GGUF 変換器（`conduct.py`, `plan.py`, `dtypes.py`, `readers.py`, `gguf.py`, `gguf_tokenizer.py`, `grids.py`, `grids_iq1s.py`, `quantize.py`, `template.py`, `tokenizer.py`, `tokenizer_sp.py`, `version.py` 等） |
| `src/runtime/worker/` | メイン推論 Worker・Pyodide 起動・OPFS/Cache 管理 |
| `src/runtime/forward/` | CPU 推論ランタイム・WASM カーネル呼び出し・KV キャッシュ・スレッドプール・メモリ見積もり（`engine.ts`, `engineloop.ts`, `prompt.ts`, `prompttiles.ts`, `kinds.ts`, `jobs.ts`, `reasons.ts` 等） |
| `src/runtime/gpu/` | WebGPU 推論 Worker・パイプライン・タイミング計測・モデル読み込み |
| `src/runtime/shaders/` | WGSL シェーダ目録（`engine.ts`, `superblocks.ts`, `bench.ts` 等） |
| `src/runtime/contracts/` | Worker 間メッセージ・`Plan`・`Failure` 等の型契約 |
| `src/runtime/kept/` | OPFS 保存名・バージョン管理 |
| `src/runtime/benchmark/` | `/benchmark/` 用 Worker |
| `src/runtime/built/` | ビルド時に `make kernels` で生成される `.wasm` / `.so` の出力先（コミット禁止） |
| `kernels/` | AssemblyScript / C の SIMD・relaxed SIMD・3 値・1 ビット・GGUF 塊カーネル実装（`build.py` でビルド） |
| `public/coi.js`・`public/coi-test/` | COOP/COEP 付与・オフラインキャッシュ用 Service Worker と試験用 SW/Worker（`tsconfig.sw.json` で型検査） |

## 試験・道具・設定

| パス | 役割 |
|---|---|
| `tests/unit/` | Python 単体テスト（pytest 対象、100+ ファイル） |
| `tests/checks/` | CI 監視・静的検査・ワークフロー/ドキュメント/配布/命名規約/黙った catch 検査（`workflows-check.ts`, `docs-check.ts`, `dist-check.ts`, `silent-check.ts`, `ci.ts` 等） |
| `tests/contracts/` | 型・スキーマ・モデルカタログ・Worker/ページ/シェーダ/SW の契約検査（`models-check.ts`, `catalog-check.ts`, `receivers-check.ts`, `python-archive-check.ts`, `coi-js-check.ts`, `contracts.test.ts` 等） |
| `tests/runtime/` | 推論ランタイム・forward 一致・スレッド・メモリ・トークナイザ・翻訳の検証（`forward-check.ts`, `threads-check.ts`, `memory-check.ts`, `rounding-check.ts` 等） |
| `tests/worker/` | Worker 起動・conduct・メモリ・sink・モジュール構成の検証（`worker-check.ts`, `worker-sink-check.ts` 等） |
| `tests/bench/` | CPU/GPU/3 値/量子化ベンチマークとエンジン比較（`bench.ts`, `compare-engines.ts`, `profile.ts` 等） |
| `tests/kernels/` | SIMD・量子化・ブロック・3 値・署名・レジストリ等のカーネル検証群（`blocks-check.ts`, `kernel_signatures.py` 等） |
| `tests/lib/` | 試験共通ヘルパ・取得・Plan 生成・サービング・レポート部品（`plans.ts`, `fetching.ts`, `serving.ts` 等） |
| `tests/scripts/` | 変換・量子化・RoPE・小モデル確認用シェルスクリプト群 |
| `tests/eval/` | 評価・計測・GGUF/フォーマット検証ツール（`perplexity.*`, `gguf_check*.py`, `wllama_compare.py`, `document_measure.*`, `format_check.py` 等） |
| `tests/browser/`・`tests/gpu/`・`tests/page/`・`tests/reference/`・`tests/unchanged/` | ブラウザ E2E・WebGPU 検証・大型モデルページ検証・参照一致・`origin/main` 不変検証スクリプト群 |
| `tests/make/`・`tests/fakes/`・`tests/fixtures/` | 合成モデル生成（`made_up.py` 等）・試験用偽物実装・固定データ |
| `tests/suite.sh`・`tests/suite/`・`tests/smoke.ts`・`tests/types.ts`・`tests/ledger.py` | スイート実行ランナー（`light`/`full`/`modules`）・スモーク試験・型検査・タスク台帳管理 |
| `scripts/` | ビルド・カタログ補助（`build_catalog_split.ts`, `verify_catalog.ts`, `gen_schema.py`, `python_facts.py`, `python_archive.py` 等） |
| `pyproject.toml` | `ruff`・`pyright`・`pytest` 設定 |
| `tsconfig.{page,worker,sw,tests}.json` | TypeScript（ページ・Worker・SW・テスト群）型検査設定（`npm run types` / `npm run check` で一括実行） |
| `.github/workflows/` | `deploy.yml`・`tests.yml`・`gpu-prompt.yml`・`models.yml`・`browsers.yml`・`bench.yml` 等（全 13 本） |
