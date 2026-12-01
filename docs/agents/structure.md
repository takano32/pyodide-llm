# 現行ディレクトリ構成

各ファイルの詳細解説は [docs/notes/archive/structure-2026-12-01.md](../notes/archive/structure-2026-12-01.md) および [docs/notes/layout.md](../notes/layout.md) を参照。

## 製品コード

| パス | 役割 |
|---|---|
| `src/pages/`・`src/styles/` | Astro ページ（`index.astro` チャット、`benchmark.astro` 計測、`decide.astro` 判定確率）と外部 CSS（`chat.css`, `benchmark.css`, `decide.css`） |
| `src/page/` | チャットページの UI・状態管理・Worker 橋渡し・隔離（`isolation.ts`）・HF 任意リポ入口（`repository.ts`） |
| `src/benchmark/` | `/benchmark/` ページの計測ロジック・表描画（`tables/`） |
| `src/models/` | モデル一覧（`listed.ts` に `DEFAULT_MODEL`）・メモリ見積もり（`memory.ts`）・ライセンス定義（`licenses.ts`）。窓口は `src/models.ts` |
| `src/python/engine/` | Python 推論エンジン（`model.py`, `layout.py`, `layouts.py`, `generation.py`, `document.py`, `proxy.py`, トークナイザ等）。窓口は `llama2_numpy.py` |
| `src/python/convert/` | HF / GGUF 変換器（`conduct.py`, `plan.py`, `dtypes.py`, `readers.py`, `gguf.py`, `quantize.py`, `template.py`, `version.py` 等） |
| `src/runtime/worker/` | メイン推論 Worker・Pyodide 起動・OPFS/Cache 管理 |
| `src/runtime/forward/` | CPU 推論ランタイム・WASM カーネル呼び出し・KV キャッシュ・スレッドプール・メモリ見積もり（`engine.ts`, `engineloop.ts`, `prompt.ts`, `prompttiles.ts`, `kinds.ts`, `jobs.ts`, `reasons.ts` 等） |
| `src/runtime/gpu/` | WebGPU 推論 Worker・パイプライン・タイミング計測・モデル読み込み |
| `src/runtime/shaders/` | WGSL シェーダ目録（`engine.ts`, `superblocks.ts`, `bench.ts` 等） |
| `src/runtime/contracts/` | Worker 間メッセージ・`Plan`・`Failure` 等の型契約 |
| `src/runtime/kept/` | OPFS 保存名・バージョン管理 |
| `src/runtime/benchmark/` | `/benchmark/` 用 Worker |
| `src/runtime/built/` | ビルド時に `make kernels` で生成される `.wasm` / `.so` の出力先（コミット禁止） |
| `kernels/` | AssemblyScript / C の SIMD・relaxed SIMD・3 値・1 ビット・GGUF 塊カーネル実装 |
| `public/coi.js` | COOP/COEP 付与・オフラインキャッシュ用 Service Worker（`tsconfig.sw.json` で型検査） |

## 試験・道具・設定

| パス | 役割 |
|---|---|
| `tests/unit/` | Python 単体テスト（pytest 対象、100+ ファイル） |
| `tests/page/` | 大型モデル（27B・Saluki 等）のページ検証スクリプト（`page_27b.sh`, `page_saluki.sh` 等） |
| `tests/reference/` | transformers / llama.cpp との参照一致スクリプト（`reference_qwen35.sh` 等） |
| `tests/make/` | 合成モデル・試験用フィクスチャ生成ツール |
| `tests/bench/`・`tests/browser/`・`tests/gpu/`・`tests/worker/`・`tests/unchanged/` | ベンチマーク・ブラウザ E2E・WebGPU/Worker 契約・不変検証スクリプト群 |
| `tests/fakes/`・`tests/fixtures/` | 試験用偽物実装・固定データ |
| `tests/suite.sh`・`tests/suite/`・`tests/smoke/`・`tests/*.ts` | スイート実行ランナー（`light`/`full`/`modules`）・スモーク試験・契約/構造チェック（`types.ts`, `workflows-check.ts`, `docs-check.ts`, `ledger.py`, `ci.ts` 等） |
| `scripts/` | ビルド補助（`python_facts.py` 等） |
| `pyproject.toml` | `ruff`・`pyright`・`pytest` 設定 |
| `tsconfig.{page,worker,sw,tests}.json` | TypeScript（ページ・Worker・SW・テスト群）型検査設定（`npm run types` / `npm run check` で一括実行） |
| `.github/workflows/` | `deploy.yml`・`tests.yml`・`gpu-prompt.yml`・`models.yml`・`browsers.yml`・`bench.yml` |
