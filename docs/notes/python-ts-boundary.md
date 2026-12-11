# Python / TypeScript・WASM・WGSL 3層境界仕様（T966.1）

本プロジェクト（`pyodide-llm`）の「なるべく Python、速度を犠牲にできない計算ホットパスと極薄ブラウザ接着のみ TS／AssemblyScript／WGSL」方針に基づく全 TS／TSX ファイルの分類台帳。

## 3層実行モデル

1. **Layer 1（ビルド時 Python コード生成・ランタイム Pyodide コスト0）**: 契約型・モデルカタログ・WGSL 文字列生成・同期 UI 静的辞書・ベンチマーク静的定義。
2. **Layer 2（Worker 常駐／オンデマンド Pyodide）**: 変換・トークナイザ・翻訳・チェックポイント解析・ロード時計画・RPC 制御・非同期 UI パネル処理・`pytest`／Playwright Python テスト。
3. **Layer 3（極薄 TS／AssemblyScript／WGSL 残留）**: WASM SIMD128 カーネル（`kernels/`）・静的 `.wgsl`・1トークン実行ループ（`engineloop`・`cache`・`staging`・`control`・`threads`）・SAB スレッド表（`jobs.ts`）・Pyodide/WASM メモリ基盤（`worker/{pyodide,pool}.ts`）・WebGPU API 接着（`gpu/{device,requests,pipeline-cache}.ts`）・Preact/DOM 接着。

## ゼロ Pyodide 起動経路（`pyodide-optional.ts` 等）の撤去条件

- `T967`（機能別5分割 ZIP `core`/`converter`/`gpu`/`benchmark`/`ui`・ゼロコピー FFI／`PyProxy` リーク検知・遅延 import 予算）が完了しモバイル初回起動時間と RAM 予算を満たした後に `T969`・`T970.1` で一括撤去する。

## 分類サマリ

| 層 | ファイル数 | 行数 |
|---|---:|---:|
| Layer 1+2: 静的JSON+オンデマンドPyodide | 22 | 2,155 |
| Layer 1: ビルド時 Python 生成 | 51 | 12,100 |
| Layer 2: Python テスト統一 | 377 | 64,750 |
| Layer 2: Worker Pyodide | 101 | 27,518 |
| Layer 3: TS/AS/WGSL 残留 | 164 | 22,296 |
| 整理対象 (T977.2) | 7 | 102 |
| **合計** | **722** | **128,921** |

## 全ファイル分類表

| パス | 行数 | 分類 | 根拠・担当タスク |
|---|---:|---|---|
| `vite.config.ts` | 170 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `vite.embed.config.ts` | 26 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `vitest.config.ts` | 10 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `apps/web/src/index.ts` | 3 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `kernels/binary.ts` | 22 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks.ts` | 14 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks_relaxed.ts` | 7 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ceilings.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ceilings_relaxed.ts` | 52 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel.ts` | 47 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel_relaxed.ts` | 20 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/signs.ts` | 40 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/six.ts` | 31 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ternary.ts` | 43 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/wasm64.ts` | 29 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/mxfp4.ts` | 77 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/row.ts` | 77 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/tile.ts` | 260 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/token.ts` | 177 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/token_relaxed.ts` | 8 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/types.ts` | 378 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/activations.ts` | 221 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/attention.ts` | 359 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/halves.ts` | 124 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/math.ts` | 91 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/matmul.ts` | 354 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/nextgen.ts` | 130 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/quantize.ts` | 260 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/sample.ts` | 337 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/stateful.ts` | 229 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/dots.ts` | 11 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/int8.ts` | 166 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/signs.ts` | 172 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/six.ts` | 39 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `packages/contracts/src/index.ts` | 4 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `packages/kernels/src/index.ts` | 2 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `packages/models/src/index.ts` | 2 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `packages/runtime/src/index.ts` | 3 | 整理対象 (T977.2) | モノレポ参照・旧 TS テスト設定整理 |
| `schema/generated/packings.ts` | 251 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `schema/generated/packings_as.ts` | 123 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `scripts/build_catalog_split.py` (TS削除済) | — | Layer 1: ビルド時 Python 生成 | T1414 で Python 一本化・TS 削除完了 |
| `scripts/build_wgsl.py` (TS削除済) | — | Layer 1: ビルド時 Python 生成 | T1414 で Python 一本化・TS 削除完了 |
| `scripts/check_hf_links.py` (TS削除済) | — | Layer 1: ビルド時 Python 生成 | T1414 で Python 一本化・TS 削除完了 |
| `scripts/export_catalog.ts` | 73 | Layer 1: ビルド時 Python 生成 | T968.1 ビルドスクリプト Python 統一 |
| `scripts/update_catalog_entry.ts` | 180 | Layer 1: ビルド時 Python 生成 | T968.1 ビルドスクリプト Python 統一 |
| `scripts/validate_wgsl.ts` | 501 | Layer 1: ビルド時 Python 生成 | T968.1 ビルドスクリプト Python 統一 |
| `scripts/verify_catalog.py` (TS削除済) | — | Layer 1: ビルド時 Python 生成 | T1414 で Python 一本化・TS 削除完了 |
| `src/bench.ts` | 36 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/globals.d.ts` | 17 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/models.ts` | 9 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/service-worker.d.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/benchmark/cpu.ts` | 27 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/dom.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/gpu.ts` | 67 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/isolation.ts` | 21 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/main.ts` | 17 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/memory.ts` | 45 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/model.ts` | 100 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/nextgen.ts` | 13 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/page-memory.ts` | 106 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/report.ts` | 31 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/run.ts` | 169 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/running.ts` | 43 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/section.ts` | 185 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/storage.ts` | 36 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/store.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/wake.ts` | 80 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/components/BenchProgress.tsx` | 20 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/benchmark/tables/cells.ts` | 52 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/cpu.ts` | 211 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/device.ts` | 24 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/export.ts` | 84 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/generate.ts` | 62 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/gpu.ts` | 203 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/gpusection.ts` | 202 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/layersteps.ts` | 188 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/memory.ts` | 40 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/model.ts` | 19 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/nan.ts` | 154 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/nextgen.ts` | 57 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/path.ts` | 116 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/prompt.ts` | 90 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/report.ts` | 107 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/rounds.ts` | 103 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/sections.ts` | 29 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/storage.ts` | 57 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/summary.ts` | 138 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/ternary.ts` | 82 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/warnings.ts` | 75 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/whole.ts` | 62 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/models/builders.ts` | 369 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/catalog.ts` | 65 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/filled.ts` | 35 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/formats.ts` | 347 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/licenses.ts` | 6 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/listed.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/memory.ts` | 152 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/picker-meta.ts` | 565 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/sampling.ts` | 51 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/page/address.ts` | 63 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/answer.ts` | 60 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/asr-panel.ts` | 198 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/audio.ts` | 334 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/branches.ts` | 308 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/checkpoint-transfer.ts` | 581 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/checkpoint-transfer-format.ts` | 90 | Layer 2: Worker Pyodide | T1182 チェックポイント形式整形サブモジュール |
| `src/page/checkpoint-transfer-io.ts` | 180 | Layer 3: TS/AS/WGSL 残留 | T1182 OPFS/ダウンロード I/O 接着 |
| `src/page/checkpoint-transfer-ui.ts` | 220 | Layer 3: TS/AS/WGSL 残留 | T1182 メインスレッド DOM 描画サブモジュール |
| `src/page/choose.ts` | 225 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/choosing.ts` | 47 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/code-interpreter.ts` | 157 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/compare.ts` | 198 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/composer.ts` | 100 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/context-meter.ts` | 80 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/decide-runtime.ts` | 315 | Layer 2: Worker Pyodide | T966.2 engine/decide.py 正本化・極薄 RPC 接着 |
| `src/page/decide.tsx` | 565 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/diagnostics.ts` | 154 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/dom.ts` | 30 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/draw.ts` | 271 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/embed-bridge.ts` | 314 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/embed-element.ts` | 371 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/fields.ts` | 115 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/first.ts` | 27 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/folder.ts` | 75 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/heard.ts` | 14 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/hf-mirror.ts` | 172 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/history.ts` | 496 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/locales/en.ts` | TS (UI) | English i18n dictionary (T1013) |
| `src/page/locales/ja.ts` | TS (UI) | Lazy-loaded Japanese i18n dictionary (T1013) |
| `src/page/sources-list.ts` | TS (UI) | Lazy model-license list hydration inside #settings (T1019) |
| `src/page/i18n.ts` | 219 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/image.ts` | 666 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/image-decode.ts` | 150 | Layer 3: TS/AS/WGSL 残留 | T1183 Canvas/ImageBitmap デコード補助 |
| `src/page/image-video.ts` | 180 | Layer 3: TS/AS/WGSL 残留 | T1183 Video/カメラ入力フレーム抽出補助 |
| `src/page/isolation.ts` | 102 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/lines.ts` | 91 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/list.ts` | 217 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/local-loader.ts` | 178 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/lora.ts` | 147 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/main.ts` | 64 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/mobile-ui.ts` | 219 | Layer 3: TS/AS/WGSL 残留 | T978 モバイル統合 `+` 添付シート・`visualViewport` キーボード退避 DOM 接着 |
| `src/page/markdown-enhance.ts` | 178 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/markdown.ts` | 76 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/model.ts` | 113 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/multitab-locks.ts` | 164 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/multitab-sync.ts` | 280 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/offline.ts` | 63 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/openai-client.ts` | 423 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/opening.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/opfs-repair.ts` | 283 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/parameters.ts` | 80 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/persistence.ts` | 111 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/picker-state.ts` | 86 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/presets.ts` | 426 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/rag-panel.ts` | 379 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/receiver.ts` | 302 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/recovery.ts` | 47 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/remaining.ts` | 42 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/remembered.ts` | 110 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/repository.ts` | 240 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/settings.ts` | 160 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/shiki-langs.ts` | 27 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/shortcuts.ts` | 196 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/store.ts` | 9 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/structured-doc.ts` | 341 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/support-report.ts` | 342 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/target.ts` | 55 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/thermal-badge.ts` | 34 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/thought.ts` | 54 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/tool-card.ts` | 75 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/translating.ts` | 94 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/voice.ts` | 355 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/wake-guard.ts` | 134 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/components/HistoryDrawer.tsx` | 266 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelCard.tsx` | 176 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelDetails.tsx` | 144 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelPicker.tsx` | 508 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelPickerFilters.tsx` | 264 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/OfflineBanner.tsx` | 54 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/StatusIndicator.tsx` | 20 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/runtime/built.ts` | 54 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/checkpoint-dtype.ts` | 213 | Layer 2: Worker Pyodide | T970.1 チェックポイント解析・ゼロ Pyodide 推論器撤去 |
| `src/runtime/checkpoint-layout.ts` | 598 | Layer 2: Worker Pyodide | T970.1 チェックポイント解析・ゼロ Pyodide 推論器撤去 |
| `src/runtime/failure.ts` | 121 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/forward.ts` | 138 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/globals.d.ts` | 8 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/gpu.ts` | 84 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/helper.ts` | 53 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/jinja.ts` | 43 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/jobs.ts` | 525 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/jspi.ts` | 45 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/kept.ts` | 200 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/native-core.ts` | 143 | Layer 2: Worker Pyodide | T970.1 チェックポイント解析・ゼロ Pyodide 推論器撤去 |
| `src/runtime/native-llama.ts` | 720 | Layer 2: Worker Pyodide | T970.1 チェックポイント解析・ゼロ Pyodide 推論器撤去 |
| `src/runtime/pyodide-optional.ts` | 39 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/schemas.ts` | 227 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/shaders.ts` | 74 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/tokenizer-bin.ts` | 293 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/tokenizer-bytebpe.ts` | 345 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/tokenizer-unigram.ts` | 611 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/translate-native.ts` | 785 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/updated.ts` | 89 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/webnn.ts` | 78 | 整理対象 (T977.2) | 実験プロトタイプ整理 |
| `src/runtime/worker.ts` | 292 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/benchmark/gpu.ts` | 133 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/madeup.ts` | 33 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/memory.ts` | 61 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/nextgen.ts` | 595 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/reader.ts` | 26 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/sections.ts` | 607 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/storage.ts` | 179 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/waiter.ts` | 15 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/ceilings.ts` | 108 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/check.ts` | 236 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/device.ts` | 492 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/generate.ts` | 422 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/generatecheck.ts` | 425 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/halves.ts` | 87 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/layer.ts` | 418 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/layercheck.ts` | 375 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/layerparts-types.ts` | 88 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/layerparts.ts` | 430 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/matvec.ts` | 196 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/models.ts` | 20 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/nan.ts` | 52 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/prompt.ts` | 87 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/ternary.ts` | 325 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/contracts/benchmark.ts` | 193 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/conduct.ts` | 45 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/form.ts` | 81 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/messages.ts` | 281 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/plan.ts` | 153 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/python.ts` | 138 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/gpu/protocol.ts` | 246 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/convert/gguf-reader.ts` | 426 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/convert/native-converter.ts` | 163 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/convert/stream-writer.ts` | 635 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/forward/alone.ts` | 388 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/aloneplan.ts` | 152 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/architectures.ts` | 32 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/attention.ts` | 251 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/backend.ts` | 143 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/blocks.ts` | 42 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/cache.ts` | 169 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/choice.ts` | 142 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/control.ts` | 42 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/convolution.ts` | 64 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/engine-types.ts` | 102 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/engine-descriptor.ts` | 125 | Layer 3: TS/AS/WGSL 残留 | T1321 GPU モデル記述子（Shape/Placed）純粋構築 |
| `src/runtime/forward/engine-facade.ts` | 150 | Layer 3: TS/AS/WGSL 残留 | T1321 Engine ライフサイクル・外部推論 API ファサード |
| `src/runtime/forward/engine.ts` | 583 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/engineloop.ts` | 307 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/ergo.ts` | 179 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/expert-cache.ts` | 233 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/ffn.ts` | 241 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/gated-residual.ts` | 111 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpu-recovery.ts` | 74 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpufit.ts` | 312 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpuside.ts` | 596 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpusidehelpers.ts` | 115 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/kinds.ts` | 127 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/linear.ts` | 185 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/llama4.ts` | 354 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/memory.ts` | 522 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/mla.ts` | 247 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/ngram-ple.ts` | 126 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/pairs.ts` | 71 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/paths.ts` | 85 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/perlayer.ts` | 97 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/reasons.ts` | 87 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/rwkv7.ts` | 391 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/sizes.ts` | 61 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/sparse-attn.ts` | 216 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/staging.ts` | 61 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/tensors.ts` | 220 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/threads.ts` | 375 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/gpu/activations.ts` | 12 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/attention.ts` | 255 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/block-cache.ts` | 127 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/block-layers.ts` | 145 | Layer 2: Worker Pyodide | T1056 ブロック層バインド・入力ステージング分離 |
| `src/runtime/gpu/block-logits.ts` | 130 | Layer 2: Worker Pyodide | T1056 バッチ分類ロジット GPU/CPU 実行分離 |
| `src/runtime/gpu/block.ts` | 713 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/convolution.ts` | 86 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/device.ts` | 363 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/extensions-chunk.ts` | 40 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/extensions.ts` | 351 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/forms.ts` | 338 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/kinds.ts` | 147 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/lazy-extensions.ts` | 37 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/linear.ts` | 200 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/moe.ts` | 111 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/mxfp4.ts` | 66 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/packings.ts` | 83 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/pipeline-cache.ts` | 247 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/reference.ts` | 245 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/requests.ts` | 119 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/start.ts` | 147 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/timing.ts` | 64 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/tokenattention.ts` | 231 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokenforms.ts` | 340 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokenrun.ts` | 324 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokens.ts` | 340 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/vision.ts` | 210 | Layer 2: Worker Pyodide | T1057 ViT WebGPU ランナー本体・VRAM解放管理 |
| `src/runtime/gpu/vision/cpu-ref.ts` | 115 | Layer 2: Worker Pyodide | T1057 ViT CPU リファレンス分離 |
| `src/runtime/gpu/vision/passes.ts` | 160 | Layer 2: Worker Pyodide | T1057 ViT パッチ埋込・アテンション・プロジェクタパス分離 |
| `src/runtime/gpu/vision/shaders.ts` | 250 | Layer 2: Worker Pyodide | T1057 ViT WGSL 定義・2D RoPE・型定義分離 |
| `src/runtime/gpu/weights-route.ts` | 116 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/weights.ts` | 496 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/kept/cache.ts` | 85 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/kept/opfs.ts` | 530 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/kept/place.ts` | 51 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/shaders/attention.ts` | 432 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/attentionvec.ts` | 438 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/bench.ts` | 342 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/common.ts` | 27 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/engine.ts` | 78 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/fused.ts` | 383 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/fuseddp4a.ts` | 314 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/gated-residual.ts` | 19 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/halves.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/key.ts` | 75 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/kv-q8-0.ts` | 165 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/likecpu.ts` | 184 | Layer 2: Worker Pyodide | T969 重複 TS・ゼロ Pyodide 経路撤去（T967 後） |
| `src/runtime/shaders/matvec.ts` | 512 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/mlx4.ts` | 88 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/moe.ts` | 163 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/mxfp4.ts` | 91 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/prompt.ts` | 384 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/prompttiles.ts` | 383 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/rotate.ts` | 123 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/run.ts` | 329 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/sample.ts` | 551 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/sparse-attn.ts` | 71 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/stages.ts` | 423 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/stateful.ts` | 302 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/steps.ts` | 557 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/superblocks.ts` | 578 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/vit.ts` | 81 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/wgsl-bundle.ts` | 25 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/worker/alone.ts` | 302 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/clock.ts` | 35 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/conduct.ts` | 200 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/convert.ts` | 465 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/extensions.ts` | 159 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/head.ts` | 46 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/kv-snapshot.ts` | 359 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/load.ts` | 240 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/loaded.ts` | 51 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/native.ts` | 67 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/outdated.ts` | 42 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/pool.ts` | 127 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/pyodide.ts` | 284 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/ranges.ts` | 198 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/request.ts` | 74 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/runtime.ts` | 252 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/sources.ts` | 342 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/template.ts` | 60 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/timing.ts` | 150 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/translate.ts` | 101 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/vision.ts` | 498 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/weights.ts` | 391 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `tests/smoke.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/tests.d.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/tree.ts` | 168 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/types.ts` | 153 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-browser.ts` | 67 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-check.ts` | 347 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-dawn.ts` | 47 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-features-check.ts` | 101 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-info-check.ts` | 63 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-modules-check.ts` | 165 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench-nan-check.ts` | 230 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/bench.ts` | 21 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/compare-engines.ts` | 192 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/cpu.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/encode-bench.ts` | 244 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/generate.ts` | 57 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/gpu.ts` | 122 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/gpuplan.ts` | 78 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/layersteps.ts` | 164 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/nextgen-check.ts` | 138 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/path.ts` | 93 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/profile-convert.ts` | 67 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/profile.ts` | 76 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/q8r-bench-threads.ts` | 101 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/q8r-bench.ts` | 132 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/rounds.ts` | 159 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/saluki-kernel-bench.ts` | 483 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sample-bench.ts` | 285 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sample-gpu-bench.ts` | 155 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sections.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/six-bench.ts` | 113 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/speed.ts` | 36 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/summary.ts` | 125 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-bench.ts` | 483 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-browser-bench.ts` | 216 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-read-bench.ts` | 37 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/tile-bench.ts` | 222 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/warnings.ts` | 184 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/browser/blocks-in-browser.ts` | 202 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/branches-templates-e2e.ts` | 40 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/coi-off-in-browser.ts` | 66 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/decide-e2e.ts` | 54 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/e2e.ts` | 649 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/embed-e2e.ts` | 159 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/gemma4-in-browser.ts` | 139 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/history-in-browser.ts` | 129 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/i18n-shortcuts-e2e.ts` | 40 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/kernels-in-browser.ts` | 126 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/local-mirror-e2e.ts` | 40 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/markdown-in-browser.ts` | 182 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/mobile-overflow.ts` | 204 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/multimodal-ux-e2e.ts` | 60 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/multitab-e2e.ts` | 64 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/native-zero-pyodide-in-browser.ts` | 145 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/offline-in-browser.ts` | 82 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/switch-in-browser.ts` | 97 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/ui-smoke.ts` | 135 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/updated-in-browser.ts` | 429 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/vision-cancel-in-browser.ts` | 162 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/wide-in-browser.ts` | 141 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/wllama-in-browser.ts` | 222 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/checks/bundle-budget-check.ts` | 95 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-check.ts` | 106 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-runs.ts` | 60 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-wait-check.ts` | 57 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci.ts` | 377 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-check.ts` | 316 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-rules-check.ts` | 150 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-same-check.ts` | 160 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-same.ts` | 123 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/docs-check.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/imports-check.ts` | 101 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/imports.ts` | 113 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/names-follow-check.ts` | 87 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/names.ts` | 147 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/same-syntax-check.ts` | 55 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/same-syntax.ts` | 93 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/silent-check.ts` | 300 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/silent.ts` | 114 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/tree-check.ts` | 258 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/workflows-check.ts` | 201 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/asr-panel-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/audio-input-check.ts` | 74 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/backend-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/bench-quick-check.ts` | 56 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/bos-check.ts` | 169 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/branches-check.ts` | 75 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/bytebpe-tokenizer-check.ts` | 128 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/cancel-load-check.ts` | 85 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/catalog-check.ts` | 55 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/catalog-update-check.ts` | 59 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/checkpoint-dtype-check.ts` | 84 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/checkpoint-transfer-check.ts` | 166 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/code-interpreter-check.ts` | 78 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/coi-check.ts` | 39 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/coi-js-check.ts` | 296 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/compare-check.ts` | 99 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/conducting-check.ts` | 145 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/context-meter-check.ts` | 43 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contracts-check.ts` | 203 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contracts.test.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contracts.ts` | 375 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/decide-live-check.ts` | 87 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/device-key-check.ts` | 447 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/diagnostics-check.ts` | 93 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/embed-component-check.ts` | 155 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/error-recovery-check.ts` | 54 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/failure-check.ts` | 205 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/fakes-check.ts` | 410 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/fetching-check.ts` | 406 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/forward-modules-check.ts` | 234 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/gguf-reader-check.ts` | 245 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/hf-links-check.ts` | 72 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/history-check.ts` | 91 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/i18n-check.ts` | 74 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/jinja-check.ts` | 48 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/jspi-check.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/llama4-check.ts` | 191 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/local-mirror-check.ts` | 129 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/lora-check.ts` | 60 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/markdown-check.ts` | 122 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/markdown-enhance-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/mla-check.ts` | 146 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/mobile-resilience-check.ts` | 244 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/models-check-more.ts` | 140 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/models-check.ts` | 10 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/models-shared.ts` | 438 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/multimodal-ux-check.ts` | 178 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/multitab-check.ts` | 177 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/native-converter-check.ts` | 256 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/native-core-check.ts` | 143 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/native-llama-check.ts` | 77 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/native-plan-parity-check.ts` | 224 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/native-worker-boot-check.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/offline-ux-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/openai-client-check.ts` | 144 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/opfs-thermal-check.ts` | 154 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-modules-check.ts` | 239 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-parts-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-parts-contracts.ts` | 70 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/paths-check.ts` | 127 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/picker-meta-check.ts` | 128 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/picker-ui-check.ts` | 153 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-facts-check.ts` | 188 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-check.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-more.ts` | 416 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-shared.ts` | 102 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/pyodide-optional-check.ts` | 63 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/pyodide-wheel-check.ts` | 114 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/python-archive-check.ts` | 323 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/rag-panel-check.ts` | 84 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/reasons-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/receivers-check.ts` | 53 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/repository-check.ts` | 319 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/rwkv7-check.ts` | 324 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/said-texts.ts` | 89 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/schemas-check.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/serving-check.ts` | 317 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-catalogue-check.ts` | 238 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-modules-check.ts` | 105 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-source.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/sizes-check.ts` | 340 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/slow-check.ts` | 226 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/ssot-check.ts` | 17 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/stream-writer-check.ts` | 325 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/structured-doc-check.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/styles-responsive-check.ts` | 139 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/summary-check.ts` | 63 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/support-report-check.ts` | 73 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/task-ledger-check.ts` | 68 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/tool-calling-check.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/translate-native-check.ts` | 294 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/ui-a11y-check.ts` | 70 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/unigram-tokenizer-check.ts` | 242 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/updated-check.ts` | 447 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/validate-wgsl-check.ts` | 180 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/voice-check.ts` | 138 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/webnn-check.ts` | 54 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/worker-extensions-check.ts` | 104 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/workspaces-check.ts` | 32 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/eval/document_measure.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/eval/perplexity.ts` | 73 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/cache.ts` | 68 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/fetch.ts` | 61 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-answers.ts` | 336 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-model.ts` | 209 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-plans.ts` | 144 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/pyodide.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/token-clock.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/webgpu.ts` | 95 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/worker.ts` | 84 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/ergo-moe-shader-check.ts` | 20 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/ergo-residual-shader-check.ts` | 15 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/forward-many-logits-check.ts` | 176 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gated-residual-shader-check.ts` | 9 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-alone-check.ts` | 313 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-dry-check.ts` | 102 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-check.ts` | 30 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-more.ts` | 277 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-shared.ts` | 489 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-choice-check.ts` | 413 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-choice-more.ts` | 404 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-default-check.ts` | 165 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-forms-check.ts` | 192 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-hybrid-check.ts` | 151 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-modules-check.ts` | 334 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-part-check.ts` | 8 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-reference-check.ts` | 171 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-start-check.ts` | 138 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-tokens-check.ts` | 448 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-vision-runner-check.ts` | 277 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-worker-parts-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/moe-shader-check.ts` | 76 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/pipeline-cache.test.ts` | 175 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/sparse-attn-shader-check.ts` | 42 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/token-extensions-dispatch-check.ts` | 293 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/video-vision-check.ts` | 248 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/vit-shader-check.ts` | 39 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/worker-vision-webgpu-check.ts` | 345 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-check/engines.ts` | 182 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/harness-probes.ts` | 159 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/harness.ts` | 632 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/lines.ts` | 127 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/measures.ts` | 72 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/models-more.ts` | 157 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/models.ts` | 268 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/reference.ts` | 332 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/steps.ts` | 225 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/tables.ts` | 81 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/verdicts.ts` | 282 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-default/fake-gpu.ts` | 112 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-default/prompts.ts` | 290 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-default/tokens.ts` | 423 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-part/alone.ts` | 353 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-part/fit.ts` | 227 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-part/prompts.ts` | 217 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-part/shared.ts` | 188 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-worker-parts/block.ts` | 344 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-worker-parts/shared.ts` | 48 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-worker-parts/tokens.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-worker-parts/weights.ts` | 438 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/activations-check.ts` | 103 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/attention-check.ts` | 132 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/attention-compare.ts` | 113 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/binary-same-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-check.ts` | 260 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-forward-check.ts` | 341 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-model.ts` | 233 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/conv-check.ts` | 112 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/delta-check.ts` | 178 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/finite-check.ts` | 161 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/int8-check.ts` | 293 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-check.ts` | 327 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-more.ts` | 248 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-shared.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernels-same.ts` | 117 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kv-q8-0-check.ts` | 217 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/mxfp4-wasm-check.ts` | 142 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/nextgen-gpu-check.ts` | 586 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/nextgen-simd-check.ts` | 155 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/rotate-check.ts` | 106 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-check.ts` | 372 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-compare.ts` | 53 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-forms.ts` | 403 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-plain-forms.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-relaxed-forms.ts` | 230 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/unfinite-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/wasm64-regression-check.ts` | 351 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels-browser/blocks.ts` | 165 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/kernels-browser/core.ts` | 720 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/kernels-browser/high.ts` | 118 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/bun-preload.ts` | 12 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/bundle.ts` | 37 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/conducting.ts` | 129 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/degenerate.ts` | 123 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/engine.ts` | 76 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/fetch-node.ts` | 57 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/fetch-table.ts` | 34 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/fetching.ts` | 122 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/fresh.ts` | 15 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/helper-node.ts` | 33 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/leave.ts` | 48 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/limited.ts` | 44 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/logits.ts` | 49 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/other-tree.ts` | 65 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/overhead.ts` | 244 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/pairs-choice.ts` | 56 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/plans.ts` | 112 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/reports.ts` | 10 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/screenshots.ts` | 242 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/serving.ts` | 91 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/shader-makers.ts` | 25 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/stock-firefox.ts` | 64 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/summary.ts` | 56 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/unisolated.ts` | 26 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/untyped.ts` | 32 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/wake.ts` | 133 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/wikipedia.ts` | 36 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/page-27b-helpers.ts` | 215 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/page-27b-modes.ts` | 410 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/page-27b.ts` | 461 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/folder.ts` | 369 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/model.ts` | 275 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/opening.ts` | 214 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/shared.ts` | 31 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/runtime/answer_check.ts` | 148 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/answers.ts` | 123 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/chat_fluency.ts` | 94 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/draft_check.ts` | 85 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ergo-moe-check.ts` | 89 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ergo-residual-check.ts` | 59 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/expert-cache-check.ts` | 81 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/expert-cache-tuning-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/extensions-dispatch-check.ts` | 586 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/forward-check-more.ts` | 323 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/forward-check.ts` | 312 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/frame-check.ts` | 61 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/gated-residual-check.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/kept-check.ts` | 558 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/kv-snapshot-opfs-check.ts` | 287 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ladder-check.ts` | 38 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ladder.ts` | 75 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-check.ts` | 378 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-more.ts` | 197 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-shared.ts` | 72 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/lazy-chunks-check.ts` | 46 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/memory-check.ts` | 448 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/mlx4-shader-check.ts` | 37 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/moe-forward-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ngram-ple-check.ts` | 67 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/opfs-moe-offload-check.ts` | 287 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/opfs-quota-eviction-check.ts` | 105 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/page-memory-check.ts` | 187 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/page-memory.ts` | 187 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/pyodide-unicode.ts` | 30 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/rounding-check.ts` | 89 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/rounding-self.ts` | 97 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/rounding.ts` | 104 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/sparse-attn-check.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/start_check.ts` | 123 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/tensors-check.ts` | 313 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/thread-search-check.ts` | 351 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/threads-check.ts` | 355 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/threads-compare.ts` | 183 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/threads-late-helper.ts` | 47 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/threads-part-check.ts` | 450 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/translation-kernels.ts` | 47 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/write.ts` | 59 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/core.ts` | 500 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/kernels.ts` | 440 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/options.ts` | 493 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-bench.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-calls.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-choices.ts` | 64 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-gpusteps.ts` | 152 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged.ts` | 449 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-check.ts` | 657 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-check.ts` | 466 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-more.ts` | 350 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-shared.ts` | 126 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-fetches-check.ts` | 344 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-harness.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-init-check.ts` | 157 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-memory-check.ts` | 517 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-modules-check.ts` | 175 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-outdated-check.ts` | 295 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-check.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-more.ts` | 411 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-shared.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-sink-check.ts` | 6 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-source.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/alone.ts` | 511 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/form.ts` | 326 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/shared.ts` | 88 | Layer 2: Python テスト統一 | T975 pytest 統一 |
