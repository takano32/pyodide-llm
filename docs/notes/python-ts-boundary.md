# Python / TypeScript・WASM・WGSL 3層境界仕様（T966.1 / T1415 / T2927 更新）

本プロジェクト（`pyodide-llm`）の「なるべく Python、速度を犠牲にできない計算ホットパスと極薄ブラウザ接着のみ TS／AssemblyScript／WGSL」方針に基づく全 TS／TSX ファイルの分類台帳。

## 3層実行モデル

1. **Layer 1（ビルド時 Python コード生成・ランタイム Pyodide コスト0）**: 契約型・モデルカタログ・WGSL 文字列生成・同期 UI 静的辞書・ベンチマーク静的定義。
2. **Layer 2（Worker 常駐／オンデマンド Pyodide）**: 変換・トークナイザ・翻訳・チェックポイント解析・ロード時計画・RPC 制御・非同期 UI パネル処理・`pytest`／Playwright Python テスト。
3. **Layer 3（極薄 TS／AssemblyScript／WGSL 残留）**: WASM SIMD128 カーネル（`kernels/`）・静的 `.wgsl`・1トークン実行ループ（`engineloop`・`cache`・`staging`・`control`・`threads`）・SAB スレッド表（`jobs.ts`）・Pyodide/WASM メモリ基盤（`worker/{pyodide,pool}.ts`）・WebGPU API 接着（`gpu/{device,requests,pipeline-cache}.ts`）・Preact/DOM 接着。

## ゼロ Pyodide 起動経路（`pyodide-optional.ts` 等）の撤去状況

- `T967`（機能別分割 ZIP・ゼロコピー FFI／`PyProxy` リーク検知・遅延 import 予算）の完了を経て、`pyodide-optional.ts` および旧ネイティブ TS 推論・トークナイザ・変換系 17 ファイルと対応 TS テスト 13 ファイルは撤去済み（`T969`・`T970.1`）。
- `T1414` でビルド/検証スクリプト 4 本（`build_wgsl`/`build_catalog_split`/`verify_catalog`/`check_hf_links`）の TS 重複を撤去し Python 正本へ統一済み。

## Layer 2 非ホットパス制御ロジック Python 移行優先順（T1415 再棚卸し）

Layer 2 残留ファイルのうち、1トークン実行ホットパスやブラウザ API 直接接着を含まない制御・計画・整形ロジックを ROI（削減可能 LOC × 実行頻度非クリティカル度 × Pyodide 境界コストの低さ）順に 4 段階へ整理した。

| 優先度 | 対象群 | ファイル数 | 行数 | 主な代表ファイル | 移行先 Python モジュール・方針 |
|---|---|---:|---:|---|---|
| **P1（最優先）** | 非同期 UI パネル制御・整形 (`src/page/*` Layer 2) | 11 | 3,591 | `history.ts`, `rag-panel.ts`, `presets.ts`, `openai-client.ts`, `support-report.ts`, `structured-doc.ts`, `branches.ts`, `decide-runtime.ts`, `asr-panel.ts` | `src/python/engine/` / `ui.zip`: DOM 操作のみ TS に残し、状態遷移・エクスポート整形・JSON/SSE 検証・診断サマリ集計を Python へ集約 |
| **P1（最優先）** | ベンチマーク表定義・集計 (`src/benchmark/tables/*` Layer 1+2) | 22 | 2,154 | `cpu.ts`, `gpu.ts`, `gpusection.ts`, `layersteps.ts`, `nan.ts`, `summary.ts` | ビルド時 Python 静的 JSON 生成 + `benchmark.zip` オンデマンド集計整形へ統一 |
| **P2（高）** | Worker RPC 調整・OPFS ストレージ計画 (`src/runtime/worker/*`, `kept/*`) | 21 | 5,190 | `kept/opfs.ts`, `worker/vision.ts`, `worker/convert.ts`, `worker/weights.ts`, `worker/kv-snapshot.ts`, `worker/sources.ts`, `worker.ts` | `engine.zip` / `converter.zip`: OPFS/fetch/FileSystemHandle I/O 接着のみ TS 残留、キャッシュ容量計画・分割ロード順序・リトライ判定を Python 化 |
| **P2（高）** | ベンチマーク実行計画・数値検算 (`src/runtime/benchmark/*`) | 13 | 3,171 | `sections.ts`, `nextgen.ts`, `gpu/generatecheck.ts`, `gpu/layercheck.ts`, `gpu/ternary.ts`, `gpu/check.ts` | `benchmark.zip`: セクション定義・float64 リファレンス比較・異常値判定を Python 化（GPU/WASM 計測呼び出しのみ TS） |
| **P3（中）** | ロード時メモリ/GPU配置・モデル別初期化計画 (`src/runtime/forward/*`) | 22 | 5,008 | `memory.ts`, `gpuside.ts`, `alone.ts`, `rwkv7.ts`, `engine.ts`, `llama4.ts`, `gpufit.ts`, `mla.ts` | `engine.zip`: ロード時 1 回限りのメモリ試算・レイヤー配置計画・フォールバック理由生成を Python 化し、計画 JSON のみ TS 実行器へ渡す |
| **P4（低・薄接着維持）** | WebGPU パイプライン構築・重みアップロード (`src/runtime/gpu/*`) | 24 | 5,466 | `weights.ts`, `block.ts`, `tokenforms.ts`, `extensions.ts`, `tokens.ts`, `forms.ts`, `vision/*` | WebGPU API (`GPUDevice`/`GPUBuffer`/`GPUBindGroup`) 直接呼び出しは Layer 3 薄接着として残留し、純粋なレイアウト計算・ディスパッチテープ生成のみ Python 化 |

## 分類サマリ

| 層 | ファイル数 | 行数 |
|---|---:|---:|
| Layer 1+2: 静的JSON+オンデマンドPyodide | 22 | 1,446 |
| Layer 1: ビルド時 Python 生成 | 52 | 14,098 |
| Layer 2: Python テスト統一 | 387 | 70,049 |
| Layer 2: Worker Pyodide | 111 | 33,352 |
| Layer 3: TS/AS/WGSL 残留 | 203 | 41,335 |
| **合計** | **775** | **160,280** |

## 全ファイル分類表

| パス | 行数 | 分類 | 根拠・担当タスク |
|---|---:|---|---|
| `kernels/binary.ts` | 22 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks.ts` | 14 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/mxfp4.ts` | 167 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/row.ts` | 77 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/tile.ts` | 260 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/token.ts` | 177 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/token_relaxed.ts` | 6 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks/types.ts` | 378 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/blocks_relaxed.ts` | 8 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ceilings.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ceilings_relaxed.ts` | 52 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/activations.ts` | 274 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/attention.ts` | 407 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/halves.ts` | 124 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/math.ts` | 119 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/matmul.ts` | 354 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/nextgen.ts` | 130 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/quantize.ts` | 262 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/sample.ts` | 337 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel/stateful.ts` | 301 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/kernel_relaxed.ts` | 20 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/dots.ts` | 11 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/int8.ts` | 166 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/signs.ts` | 172 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/relaxed/six.ts` | 39 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/signs.ts` | 40 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/six.ts` | 31 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/ternary.ts` | 43 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `kernels/wasm64.ts` | 29 | Layer 3: TS/AS/WGSL 残留 | WASM SIMD128 計算ホットパス |
| `schema/generated/packings.ts` | 377 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `schema/generated/packings_as.ts` | 129 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/bench.ts` | 39 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/benchmark/components/BenchProgress.tsx` | 20 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/benchmark/cpu.ts` | 27 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/dom.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/gpu.ts` | 67 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/isolation.ts` | 21 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/main.ts` | 17 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/memory.ts` | 45 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/model.ts` | 103 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/nextgen.ts` | 17 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/page-memory.ts` | 106 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/report.ts` | 35 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/run.ts` | 197 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/running.ts` | 43 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/section.ts` | 285 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/storage.ts` | 37 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/store.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/benchmark/tables/cells.ts` | 32 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/cpu.ts` | 134 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/device.ts` | 19 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/export.ts` | 52 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/generate.ts` | 41 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/gpu.ts` | 135 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/gpusection.ts` | 133 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/layersteps.ts` | 127 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/memory.ts` | 33 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/model.ts` | 16 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/nan.ts` | 68 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/nextgen.ts` | 39 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/path.ts` | 80 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/prompt.ts` | 73 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/report.ts` | 53 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/rounds.ts` | 91 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/sections.ts` | 25 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/storage.ts` | 48 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/summary.ts` | 108 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/ternary.ts` | 50 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/warnings.ts` | 44 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/tables/whole.ts` | 45 | Layer 1+2: 静的JSON+オンデマンドPyodide | T973.2 静的定義生成＋benchmark.zip 集計整形 |
| `src/benchmark/wake.ts` | 80 | Layer 3: TS/AS/WGSL 残留 | DOM・Worker 呼び出し接着 |
| `src/globals.d.ts` | 17 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/models.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `src/models/builders.ts` | 383 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/catalog-cache.ts` | 166 | Layer 1: ビルド時 Python 生成 | カタログキャッシュ読込・ETag 検証接着 |
| `src/models/catalog.ts` | 77 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/catalog-index.ts` | 207 | Layer 1: ビルド時 Python 生成 | カタログインデックス軽量読込＋`recipes.json` 遅延ロード境界（T3155.2.1） |
| `src/models/filled.ts` | 35 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/formats.ts` | 347 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/licenses.ts` | 6 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/listed.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | 生成済み JSON の極薄読込層 |
| `src/models/memory.ts` | 151 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/picker-meta.ts` | 590 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/models/sampling.ts` | 51 | Layer 1: ビルド時 Python 生成 | T968.3 モデルカタログ生成正本化 |
| `src/page/address.ts` | 63 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/answer.ts` | 60 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/asr-panel.ts` | 231 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/audio.ts` | 367 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/audio-constraints.ts` | 166 | Layer 3: TS/AS/WGSL 残留 | マイク入力前処理制約・プリセット・ASR 品質判定（audio.ts 分割） |
| `src/page/audio-level-meter.ts` | 150 | Layer 3: TS/AS/WGSL 残留 | リアルタイム RMS/ピーク/dBFS 音量計測（audio.ts 分割） |
| `src/page/audio-pcm.ts` | 200 | Layer 3: TS/AS/WGSL 残留 | 音声ファイル検証・PCM リサンプリング・波形抽出（audio.ts 分割） |
| `src/page/audio-recorder.ts` | 292 | Layer 3: TS/AS/WGSL 残留 | MediaRecorder 交渉・録音セッション管理（audio.ts 分割） |
| `src/page/audio-ui-dom.ts` | 249 | Layer 3: TS/AS/WGSL 残留 | 音声添付バー DOM 構築・Analyser 連携（audio.ts 分割） |
| `src/page/branches.ts` | 360 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/chat-windowing.ts` | 155 | Layer 2: Worker Pyodide | 長尺チャットウィンドウ化・過去ターン折りたたみ制御（T2898） |
| `src/page/checkpoint-transfer-format.ts` | 167 | Layer 2: Worker Pyodide | T1182 チェックポイント形式整形サブモジュール |
| `src/page/checkpoint-transfer-io.ts` | 319 | Layer 3: TS/AS/WGSL 残留 | T1182 OPFS/ダウンロード I/O 接着 |
| `src/page/checkpoint-transfer-ui.ts` | 165 | Layer 3: TS/AS/WGSL 残留 | T1182 メインスレッド DOM 描画サブモジュール |
| `src/page/checkpoint-transfer.ts` | 64 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/choose.ts` | 347 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/choosing.ts` | 99 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/code-interpreter.ts` | 354 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/compare.ts` | 313 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/components/HistoryDrawer.tsx` | 305 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelCard.tsx` | 179 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelDetails.tsx` | 147 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/ModelPicker.tsx` | 247 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/model-picker-catalog.ts` | 123 | Layer 3: TS/AS/WGSL 残留 | ModelPicker カタログ補助・ファセット集計 |
| `src/page/components/model-picker-keyboard.ts` | 84 | Layer 3: TS/AS/WGSL 残留 | ModelPicker キーボード・フォーカス制御 |
| `src/page/components/model-picker-state.ts` | 226 | Layer 3: TS/AS/WGSL 残留 | ModelPicker Preact 状態フック |
| `src/page/components/ModelPickerFilters.tsx` | 264 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/OfflineBanner.tsx` | 55 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/components/StatusIndicator.tsx` | 21 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/composer.ts` | 181 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/context-meter.ts` | 419 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/decide-runtime.ts` | 315 | Layer 2: Worker Pyodide | T966.2 engine/decide.py 正本化・極薄 RPC 接着 |
| `src/page/decide.tsx` | 274 | Layer 3: TS/AS/WGSL 残留 | Preact 描画コンポーネント |
| `src/page/decide-state.ts` | 290 | Layer 3: TS/AS/WGSL 残留 | decide ページ Preact 状態・バッチ評価接着 |
| `src/page/diagnostics.ts` | 642 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/dom.ts` | 35 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/dom-registry.ts` | 429 | Layer 3: TS/AS/WGSL 残留 | 型付き DOM 要素レジストリ（`instanceof` ガード） |
| `src/page/draw.ts` | 329 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/embed-bridge.ts` | 459 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/embed-element.ts` | 483 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/fields.ts` | 115 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/first.ts` | 73 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/folder.ts` | 106 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/heard.ts` | 76 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/hf-mirror.ts` | 339 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/history.ts` | 524 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/i18n.ts` | 184 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/image-decode.ts` | 330 | Layer 3: TS/AS/WGSL 残留 | T1183 Canvas/ImageBitmap デコード補助 |
| `src/page/image-video.ts` | 323 | Layer 3: TS/AS/WGSL 残留 | T1183 Video/カメラ入力フレーム抽出補助 |
| `src/page/image.ts` | 441 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/isolation.ts` | 102 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/json-schema-ui.ts` | 840 | Layer 2: Worker Pyodide | JSON Schema 構造化出力 UI 制御接着 |
| `src/page/lines.ts` | 121 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/list.ts` | 293 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/local-loader.ts` | 435 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/local-openai-backend.ts` | 303 | Layer 3: TS/AS/WGSL 残留 | T3181 ローカル OpenAI 互換 API バックエンド HTTP/SSE 接着 |
| `src/page/locales/en.ts` | 107 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `src/page/locales/ja.ts` | 107 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `src/page/lora.ts` | 171 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/main.ts` | 270 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/markdown-enhance.ts` | 441 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/markdown/enhance-types.ts` | 24 | Layer 3: TS/AS/WGSL 残留 | KaTeX/Shiki/Mermaid 遅延拡張の共有型定義（markdown-enhance.ts 分割） |
| `src/page/markdown.ts` | 110 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/mobile-ui.ts` | 448 | Layer 3: TS/AS/WGSL 残留 | T978 モバイル統合 `+` 添付シート・`visualViewport` キーボード退避 DOM 接着 |
| `src/page/mobile-ui-geometry.ts` | 310 | Layer 3: TS/AS/WGSL 残留 | モバイル添付シート位置計算・ビューポート/IME ガード（mobile-ui.ts 分割） |
| `src/page/mobile-ui-lifecycle.ts` | 189 | Layer 3: TS/AS/WGSL 残留 | theme-color 同期・復帰時 WebGPU 健全性回復（mobile-ui.ts 分割） |
| `src/page/mobile-ui-scroll.ts` | 145 | Layer 3: TS/AS/WGSL 残留 | 自動スクロール固定・フローティングボタン UI（mobile-ui.ts 分割） |
| `src/page/model.ts` | 113 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/multitab-locks.ts` | 203 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/multitab-sync.ts` | 488 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/offline.ts` | 220 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/openai-client.ts` | 617 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/opening.ts` | 134 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/opfs-repair.ts` | 576 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/parameters.ts` | 460 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/persistence.ts` | 598 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/picker-state.ts` | 292 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/presets.ts` | 428 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/prewarm.ts` | 142 | Layer 2: Worker Pyodide | 初期プリウォーム・キャッシュ事前準備接着 |
| `src/page/public-api.ts` | 92 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・公開 API 接着 |
| `src/page/rag-panel.ts` | 800 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/receiver.ts` | 436 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/recovery.ts` | 116 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/remaining.ts` | 142 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/remembered.ts` | 160 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/repository.ts` | 243 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/settings.ts` | 423 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/shiki-langs.ts` | 30 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/shortcuts.ts` | 270 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/sources-list.ts` | 47 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `src/page/startup-timing.ts` | 100 | Layer 2: Worker Pyodide | 起動タイミング計測・テレメトリ記録接着 |
| `src/page/store.ts` | 9 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/structured-doc.ts` | 376 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/support-report.ts` | 517 | Layer 2: Worker Pyodide | T974.2 非同期パネルビジネスロジック委譲 |
| `src/page/target.ts` | 55 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/thermal-badge.ts` | 84 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/thought.ts` | 67 | Layer 1: ビルド時 Python 生成 | T974.1 同期 UI 静的テーブル・規則 JSON 化 |
| `src/page/tool-card.ts` | 75 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/translating.ts` | 242 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/voice.ts` | 266 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/page/voice-env.ts` | 107 | Layer 3: TS/AS/WGSL 残留 | Web Speech API 機能検出・ブラウザ環境ラッパ（voice.ts 分割） |
| `src/page/voice-tts.ts` | 365 | Layer 3: TS/AS/WGSL 残留 | TTS 設定永続化・段落ハイライト・SpeechQueueController（voice.ts 分割） |
| `src/page/wake-guard.ts` | 134 | Layer 3: TS/AS/WGSL 残留 | メインスレッド DOM・Web API・Worker 接着 |
| `src/runtime/benchmark/gpu.ts` | 133 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/ceilings.ts` | 110 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/check.ts` | 236 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/device.ts` | 193 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/device-pipelines.ts` | 217 | Layer 3: TS/AS/WGSL 残留 | WebGPU ベンチマークパイプライン・行列バインド（device.ts 分割） |
| `src/runtime/benchmark/gpu/device-timing.ts` | 107 | Layer 3: TS/AS/WGSL 残留 | WebGPU ベンチマーク計測ハーネス（device.ts 分割） |
| `src/runtime/benchmark/gpu/generate.ts` | 429 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/generatecheck.ts` | 433 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/halves.ts` | 87 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/layer.ts` | 449 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/layercheck.ts` | 385 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/gpu/layerparts-types.ts` | 93 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/layerparts.ts` | 480 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/matvec.ts` | 204 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/models.ts` | 20 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/nan.ts` | 54 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/prompt.ts` | 115 | Layer 3: TS/AS/WGSL 残留 | WebGPU 実測ランナー・デバイス接着 |
| `src/runtime/benchmark/gpu/ternary.ts` | 327 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/madeup.ts` | 79 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/memory.ts` | 61 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/nextgen-cases.ts` | 411 | Layer 2: Worker Pyodide | T1436 nextgen.ts 分割: 次世代カーネル計測ケース定義 |
| `src/runtime/benchmark/nextgen-format.ts` | 179 | Layer 2: Worker Pyodide | T1436 nextgen.ts 分割: 結果整形・GPUディスパッチ共通ヘルパ |
| `src/runtime/benchmark/nextgen.ts` | 86 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/reader.ts` | 66 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/sections-ceilings.ts` | 217 | Layer 2: Worker Pyodide | T1436 sections.ts 分割: CPU 上限計測ランナー |
| `src/runtime/benchmark/sections-kernels.ts` | 103 | Layer 2: Worker Pyodide | T1436 sections.ts 分割: カーネル行計測ランナー |
| `src/runtime/benchmark/sections-line.ts` | 105 | Layer 2: Worker Pyodide | T1436 sections.ts 分割: 回線・ペース読込計測ランナー |
| `src/runtime/benchmark/sections.ts` | 260 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/storage.ts` | 196 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/benchmark/waiter.ts` | 55 | Layer 2: Worker Pyodide | T973.1 benchmark.zip オンデマンド検算・計画 |
| `src/runtime/built.ts` | 72 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/contracts/benchmark.ts` | 298 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/conduct.ts` | 53 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/form.ts` | 98 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/gpu/protocol.ts` | 241 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/messages.ts` | 300 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/plan.ts` | 154 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/contracts/python.ts` | 139 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/failure.ts` | 165 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/forward.ts` | 173 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/forward/alone.ts` | 479 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/aloneplan.ts` | 500 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/architectures.ts` | 77 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/attention.ts` | 316 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/backend.ts` | 224 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/blocks.ts` | 124 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/cache.ts` | 414 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/choice.ts` | 182 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/classic-ops.ts` | 438 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・拡張モデル演算接着 |
| `src/runtime/forward/control.ts` | 82 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/convolution.ts` | 150 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/cross-attention.ts` | 390 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・拡張モデル演算接着 |
| `src/runtime/forward/engine-descriptor.ts` | 160 | Layer 3: TS/AS/WGSL 残留 | T1321 GPU モデル記述子（Shape/Placed）純粋構築 |
| `src/runtime/forward/engine-facade.ts` | 155 | Layer 3: TS/AS/WGSL 残留 | T1321 Engine ライフサイクル・外部推論 API ファサード |
| `src/runtime/forward/engine-types.ts` | 511 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/engine.ts` | 452 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/engineloop.ts` | 622 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/ergo.ts` | 266 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/expert-cache.ts` | 236 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/ffn.ts` | 354 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/gated-residual.ts` | 301 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpu-recovery.ts` | 118 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpufit.ts` | 369 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpuside.ts` | 587 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/gpusidehelpers.ts` | 336 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/kinds.ts` | 61 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/lightning-attn.ts` | 333 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・拡張モデル演算接着 |
| `src/runtime/forward/linear.ts` | 405 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/llama4.ts` | 354 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/mamba2.ts` | 482 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・拡張モデル演算接着 |
| `src/runtime/forward/memory.ts` | 477 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/memory-policy.ts` | 488 | Layer 2: Worker Pyodide | T3160.2.1 メモリ予算・KV/WASM 適合・リーク追跡純粋ヘルパー（Python `memory_opfs_plan.py` 鏡像） |
| `src/runtime/forward/mla.ts` | 247 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/moe-router.ts` | 320 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・拡張モデル演算接着 |
| `src/runtime/forward/ngram-ple.ts` | 430 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/pairs.ts` | 148 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/paths.ts` | 168 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/perlayer.ts` | 267 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/reasons.ts` | 87 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/rwkv7.ts` | 391 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/sizes.ts` | 134 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/sparse-attn.ts` | 327 | Layer 2: Worker Pyodide | T970.2/3 ロード時計画・非ホットパス Python 化 |
| `src/runtime/forward/staging.ts` | 158 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/tensors.ts` | 222 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/forward/threads.ts` | 422 | Layer 3: TS/AS/WGSL 残留 | 1 トークン実行ホットループ・SAB 同期・WASM 接着 |
| `src/runtime/globals.d.ts` | 8 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/gpu.ts` | 79 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/gpu/activations.ts` | 21 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/attention.ts` | 258 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/block-cache.ts` | 435 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/block-layers.ts` | 161 | Layer 2: Worker Pyodide | T1056 ブロック層バインド・入力ステージング分離 |
| `src/runtime/gpu/block-logits.ts` | 146 | Layer 2: Worker Pyodide | T1056 バッチ分類ロジット GPU/CPU 実行分離 |
| `src/runtime/gpu/block.ts` | 590 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/convolution.ts` | 159 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/device.ts` | 955 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/dispatcher.ts` | 246 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/extended-shaders.ts` | 474 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・拡張シェーダ接着 |
| `src/runtime/gpu/extension-capabilities.ts` | 50 | Layer 3: TS/AS/WGSL 残留 | WebGPU 拡張シェーダ機能判定（純粋ヘルパー分離） |
| `src/runtime/gpu/extensions-chunk.ts` | 194 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/extensions.ts` | 992 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/forms.ts` | 326 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/hybrid-ffn.ts` | 148 | Layer 3: TS/AS/WGSL 残留 | T3175.2 WebGPU Attention ↔ Wasm64 CPU FFN ハイブリッド転送接着 |
| `src/runtime/gpu/kinds.ts` | 58 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/lazy-extensions.ts` | 161 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/linear.ts` | 201 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/moe.ts` | 699 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/mxfp4.ts` | 318 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/packings.ts` | 83 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/pipeline-cache.ts` | 730 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/reference.ts` | 245 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/requests.ts` | 119 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/start.ts` | 251 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/timing.ts` | 487 | Layer 3: TS/AS/WGSL 残留 | WebGPU API・パイプラインキャッシュ・SAB 要求接着 |
| `src/runtime/gpu/tokenattention.ts` | 222 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokenforms.ts` | 367 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokenrun.ts` | 621 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/tokens.ts` | 288 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/vision.ts` | 246 | Layer 2: Worker Pyodide | T1057 ViT WebGPU ランナー本体・VRAM解放管理 |
| `src/runtime/gpu/vision/cpu-ref.ts` | 121 | Layer 2: Worker Pyodide | T1057 ViT CPU リファレンス分離 |
| `src/runtime/gpu/vision/passes.ts` | 181 | Layer 2: Worker Pyodide | T1057 ViT パッチ埋込・アテンション・プロジェクタパス分離 |
| `src/runtime/gpu/vision/shaders.ts` | 287 | Layer 2: Worker Pyodide | T1057 ViT WGSL 定義・2D RoPE・型定義分離 |
| `src/runtime/gpu/weights-route.ts` | 243 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/gpu/weights.ts` | 599 | Layer 2: Worker Pyodide | T972.2/3 ロード時配置・float64 検算・ディスパッチテープ生成 |
| `src/runtime/helper.ts` | 94 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/jobs.ts` | 262 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/jobs-packed.ts` | 131 | Layer 3: TS/AS/WGSL 残留 | 量子化重みパック登録・サイズ計算（jobs.ts 分割） |
| `src/runtime/jobs-work.ts` | 289 | Layer 3: TS/AS/WGSL 残留 | ブロック幾何定数・WORK ディスパッチ表構築（jobs.ts 分割） |
| `src/runtime/jspi.ts` | 175 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/kept.ts` | 216 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/kept/cache.ts` | 127 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/kept/opfs.ts` | 679 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/kept/opfs-plan.ts` | 276 | Layer 2: Worker Pyodide | T3160.2.1 OPFS 容量見積・LRU 退避・レジューム検証純粋ヘルパー（Python `memory_opfs_plan.py` 鏡像） |
| `src/runtime/kept/place.ts` | 184 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/schemas.ts` | 375 | Layer 1: ビルド時 Python 生成 | T968.2 gen_schema.py 拡張・契約自動生成 |
| `src/runtime/shaders.ts` | 79 | Layer 3: TS/AS/WGSL 残留 | SAB スレッド表・Worker エントリ・WASM 接着 |
| `src/runtime/shaders/attention.ts` | 439 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/attentionvec.ts` | 428 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/bench.ts` | 342 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/common.ts` | 149 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/engine.ts` | 104 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/extended-kernels-1.ts` | 374 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/extended-kernels-2.ts` | 519 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/fused.ts` | 420 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/fuseddp4a.ts` | 284 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/gated-residual.ts` | 326 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/halves.ts` | 105 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/key.ts` | 147 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/kv-q4-0.ts` | 236 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/kv-q8-0.ts` | 201 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/llama4.ts` | 153 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/matvec.ts` | 242 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/mla.ts` | 115 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/mlx4.ts` | 156 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/moe.ts` | 409 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/mxfp4.ts` | 235 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/prompt.ts` | 384 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/prompttiles.ts` | 383 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/rotate.ts` | 163 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/run.ts` | 362 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/sample.ts` | 489 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/sparse-attn.ts` | 223 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/stages.ts` | 404 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/stateful.ts` | 608 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/steps.ts` | 483 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/subgroup-matrix.ts` | 221 | Layer 1: ビルド時 Python 生成 | WGSL 拡張カーネル定義（Python ビルド時検証対象） |
| `src/runtime/shaders/superblocks.ts` | 527 | Layer 1: ビルド時 Python 生成 | T972.1 決定論的 WGSL 生成器（device-key バイト一致） |
| `src/runtime/shaders/vit.ts` | 143 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/shaders/wgsl-bundle.ts` | 44 | Layer 3: TS/AS/WGSL 残留 | 静的 WGSL バンドル・デバイス鍵・極薄ラッパ |
| `src/runtime/updated.ts` | 106 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/worker.ts` | 306 | Layer 2: Worker Pyodide | T971 ストレージ計画・RPC コントローラ集約（I/O 接着のみ残留） |
| `src/runtime/worker/alone.ts` | 317 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/asr.ts` | 426 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/audio-projectors.ts` | 310 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/capability-rpc.ts` | 186 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/clock.ts` | 199 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/conduct.ts` | 222 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/convert.ts` | 620 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/encoder-reranker.ts` | 271 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/extensions.ts` | 412 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/head.ts` | 142 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/kv-snapshot.ts` | 364 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/load.ts` | 202 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/loaded.ts` | 51 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/lora.ts` | 428 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/outdated.ts` | 78 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/pool.ts` | 316 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/pyodide.ts` | 369 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/ranges.ts` | 343 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/request.ts` | 150 | Layer 3: TS/AS/WGSL 残留 | Pyodide 起動・WASM メモリ再利用・極薄状態接着 |
| `src/runtime/worker/reuse.ts` | 125 | Layer 2: Worker Pyodide | Worker 内トークナイザキャッシュ再利用制御 |
| `src/runtime/worker/rpc-helpers.ts` | 168 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/runtime.ts` | 267 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/seq2seq.ts` | 279 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/sources.ts` | 345 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/speculative.ts` | 463 | Layer 2: Worker Pyodide | Worker RPC ブリッジ・Pyodide 呼び出し接着 |
| `src/runtime/worker/timing.ts` | 244 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/translate.ts` | 209 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/vision.ts` | 498 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/runtime/worker/weights.ts` | 443 | Layer 2: Worker Pyodide | T971.1/2 Worker 計画・調整状態機械 |
| `src/service-worker.d.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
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
| `tests/bench/nextgen-check.ts` | 223 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/path.ts` | 93 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/profile-convert.ts` | 80 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/profile.ts` | 76 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/q8r-bench-threads.ts` | 101 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/q8r-bench.ts` | 132 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/quick-mobile-check.ts` | 126 | Layer 2: Python テスト統一 | T1437 低RAMモバイル quick ベンチ完走・メモリ・JSON出力契約テスト |
| `tests/bench/rounds.ts` | 159 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/saluki-kernel-bench.ts` | 483 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sample-bench.ts` | 285 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sample-gpu-bench.ts` | 155 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/sections.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/six-bench.ts` | 116 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/speed.ts` | 36 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/summary.ts` | 125 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-bench.ts` | 487 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-browser-bench.ts` | 216 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary-read-bench.ts` | 37 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/ternary.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/tile-bench.ts` | 226 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/bench/warnings.ts` | 184 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/browser/blocks-in-browser.ts` | 202 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/branches-templates-e2e.ts` | 62 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/coi-off-in-browser.ts` | 109 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/decide-e2e.ts` | 63 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/e2e.ts` | 652 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/embed-e2e.ts` | 149 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/gemma4-in-browser.ts` | 139 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/history-in-browser.ts` | 176 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/i18n-shortcuts-e2e.ts` | 55 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/kernels-in-browser.ts` | 130 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/local-mirror-e2e.ts` | 46 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/markdown-in-browser.ts` | 182 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/mobile-overflow.ts` | 323 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/multimodal-ux-e2e.ts` | 75 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/multitab-e2e.ts` | 70 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/native-zero-pyodide-in-browser.ts` | 145 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/offline-in-browser.ts` | 127 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/switch-in-browser.ts` | 97 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/ui-smoke.ts` | 135 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/updated-in-browser.ts` | 429 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/vision-cancel-in-browser.ts` | 162 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/wide-in-browser.ts` | 141 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/browser/wllama-in-browser.ts` | 222 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/checks/bundle-budget-check.ts` | 136 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-check.ts` | 106 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-runs.ts` | 114 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci-wait-check.ts` | 57 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/ci.ts` | 392 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-check.ts` | 376 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-rules-check.ts` | 150 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-same-check.ts` | 160 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/dist-same.ts` | 123 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/docs-check.ts` | 119 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/imports-check.ts` | 101 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/imports.ts` | 113 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/names-follow-check.ts` | 99 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/names.ts` | 148 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/same-syntax-check.ts` | 55 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/same-syntax.ts` | 93 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/silent-check.ts` | 409 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/silent.ts` | 114 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/tree-check.ts` | 258 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/checks/workflows-check.ts` | 382 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/asr-panel-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/audio-input-check.ts` | 348 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/backend-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/bench-quick-check.ts` | 56 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/bos-check.ts` | 172 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/branches-check.ts` | 75 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/cancel-load-check.ts` | 158 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/catalog-check.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/catalog-update-check.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/checkpoint-transfer-check.ts` | 222 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/code-interpreter-check.ts` | 78 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/coi-check.ts` | 60 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/coi-js-check.ts` | 296 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/compare-check.ts` | 100 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/conducting-check.ts` | 145 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/context-meter-check.ts` | 44 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contract-runner.ts` | 111 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/contracts-check.ts` | 203 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contracts-core.test.ts` | 3 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/contracts-gpu-kernels.test.ts` | 3 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/contracts-ui-features.test.ts` | 3 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/contracts.test.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/contracts.ts` | 375 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/csp-check.ts` | 114 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/decide-live-check.ts` | 87 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/device-key-check.ts` | 449 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/diagnostics-check.ts` | 151 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/embed-component-check.ts` | 281 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/error-recovery-check.ts` | 103 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/f16-clamp-audit-check.ts` | 78 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/failure-check.ts` | 205 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/fakes-check.ts` | 410 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/fetching-check.ts` | 406 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/forward-modules-check.ts` | 369 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/hf-links-check.ts` | 15 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/history-check.ts` | 91 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/i18n-check.ts` | 129 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/jspi-check.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/kernel-exports-parity-check.ts` | 254 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/llama4-check.ts` | 405 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/local-mirror-check.ts` | 130 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/lora-check.ts` | 60 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/markdown-check.ts` | 128 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/markdown-enhance-check.ts` | 102 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/mla-check.ts` | 312 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/mobile-resilience-check.ts` | 282 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/mobile-ui-check.ts` | 165 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/models-check-more.ts` | 79 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/models-check.ts` | 10 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/models-shared.ts` | 437 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/multimodal-ux-check.ts` | 304 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/multitab-check.ts` | 252 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/offline-ux-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/openai-client-check.ts` | 144 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/opfs-thermal-check.ts` | 227 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-modules-check.ts` | 247 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-parts-check.ts` | 63 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/page-parts-contracts.ts` | 70 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/paths-check.ts` | 127 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/picker-meta-check.ts` | 150 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/picker-ui-check.ts` | 177 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-facts-check.ts` | 188 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-check.ts` | 31 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-more.ts` | 450 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/plan-keys-shared.ts` | 102 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/pyodide-buffer-safety-check.ts` | 143 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/contracts/pyodide-optional-check.ts` | 26 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/pyodide-wheel-check.ts` | 115 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/python-archive-check.ts` | 333 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/rag-panel-check.ts` | 120 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/reasons-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/receivers-check.ts` | 53 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/repository-check.ts` | 319 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/rwkv7-check.ts` | 380 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/said-texts.ts` | 89 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/schemas-check.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/serving-check.ts` | 318 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-catalogue-check.ts` | 245 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-modules-check.ts` | 144 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/shaders-source.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/sizes-check.ts` | 340 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/slow-check.ts` | 226 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/ssot-check.ts` | 17 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/structured-doc-check.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/styles-responsive-check.ts` | 206 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/summary-check.ts` | 63 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/support-report-check.ts` | 74 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/task-ledger-check.ts` | 115 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/tool-calling-check.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/ui-a11y-check.ts` | 142 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/updated-check.ts` | 485 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/validate-wgsl-check.ts` | 203 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/voice-check.ts` | 138 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/worker-extensions-check.ts` | 104 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/contracts/workspaces-check.ts` | 18 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/eval/document_measure.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/eval/perplexity.ts` | 73 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/cache.ts` | 68 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/fetch.ts` | 61 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-answers.ts` | 337 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-model.ts` | 209 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/gpu-plans.ts` | 144 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/pyodide.ts` | 69 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/token-clock.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/webgpu.ts` | 95 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/fakes/worker.ts` | 84 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu-check/engines.ts` | 182 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/harness-probes.ts` | 159 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/harness.ts` | 632 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/lines.ts` | 127 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/measures.ts` | 72 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/models-more.ts` | 157 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/models.ts` | 268 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/reference.ts` | 332 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/gpu-check/steps.ts` | 224 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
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
| `tests/gpu/dawn-wgsl-smoke-check.ts` | 217 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/gpu/ergo-moe-shader-check.ts` | 20 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/ergo-residual-shader-check.ts` | 15 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/forward-many-logits-check.ts` | 176 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gated-residual-shader-check.ts` | 9 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-alone-check.ts` | 320 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-dry-check.ts` | 102 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-check.ts` | 30 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-more.ts` | 277 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check-parts-shared.ts` | 489 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-choice-check.ts` | 463 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-choice-more.ts` | 404 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-default-check.ts` | 165 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-fallback-e2e-check.ts` | 247 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/gpu/gpu-forms-check.ts` | 192 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-hybrid-check.ts` | 151 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-modules-check.ts` | 335 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-part-check.ts` | 8 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-reference-check.ts` | 171 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-start-check.ts` | 139 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-tokens-check.ts` | 448 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-vision-runner-check.ts` | 285 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/gpu-worker-parts-check.ts` | 33 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/kv-q8-0-dawn-check.ts` | 369 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/gpu/moe-shader-check.ts` | 76 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/pipeline-cache.test.ts` | 405 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/sampling-shader-boundary.test.ts` | 72 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/gpu/sparse-attn-shader-check.ts` | 42 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/token-extensions-dispatch-check.ts` | 294 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/video-vision-check.ts` | 248 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/vit-shader-check.ts` | 39 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/gpu/worker-vision-webgpu-check.ts` | 345 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels-browser/blocks.ts` | 165 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/kernels-browser/core.ts` | 720 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/kernels-browser/high.ts` | 118 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/kernels/activations-check.ts` | 103 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/attention-check.ts` | 226 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/attention-compare.ts` | 113 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/binary-same-check.ts` | 90 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-check.ts` | 260 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-forward-check.ts` | 341 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/blocks-model.ts` | 233 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/conv-check.ts` | 112 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/delta-check.ts` | 178 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/finite-check.ts` | 161 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/int8-check.ts` | 293 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-check.ts` | 334 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-more.ts` | 248 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernel-registry-shared.ts` | 86 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kernels-same.ts` | 117 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/kv-q8-0-check.ts` | 217 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/mxfp4-wasm-check.ts` | 142 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/nextgen-gpu-check.ts` | 587 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/nextgen-simd-check.ts` | 155 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/rotate-check.ts` | 106 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/simd-relaxed-parity-check.ts` | 344 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/kernels/stateful-drift-check.ts` | 339 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/kernels/ternary-check.ts` | 372 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-compare.ts` | 53 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-forms.ts` | 403 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-plain-forms.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/ternary-relaxed-forms.ts` | 230 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/unfinite-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/kernels/wasm64-regression-check.ts` | 504 | Layer 2: Python テスト統一 | T975 pytest 統一 |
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
| `tests/lib/likecpu.ts` | 184 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/lib/limited.ts` | 44 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/logits.ts` | 49 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/other-tree.ts` | 65 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/overhead.ts` | 244 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/pairs-choice.ts` | 56 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/plans.ts` | 112 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/reports.ts` | 10 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/screenshots.ts` | 262 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/serving.ts` | 91 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/shader-makers.ts` | 26 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/stock-firefox.ts` | 64 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/summary.ts` | 56 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/unisolated.ts` | 26 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/untyped.ts` | 32 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/wake.ts` | 133 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/lib/wikipedia.ts` | 36 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/folder.ts` | 370 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/model.ts` | 276 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/opening.ts` | 225 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page-parts/shared.ts` | 31 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/hf-mirror-retry.test.ts` | 101 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/page/page-27b-helpers.ts` | 215 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/page-27b-modes.ts` | 410 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/page/page-27b.ts` | 461 | Layer 2: Python テスト統一 | T976 Playwright Python 統一 |
| `tests/runtime/answer_check.ts` | 148 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/answers.ts` | 123 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/atomics-recovery-check.ts` | 170 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/runtime/chat_fluency.ts` | 94 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/draft_check.ts` | 85 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ergo-moe-check.ts` | 89 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ergo-residual-check.ts` | 59 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/expert-cache-check.ts` | 81 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/expert-cache-tuning-check.ts` | 111 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/extensions-dispatch-check.ts` | 378 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/forward-check-more.ts` | 323 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/forward-check.ts` | 312 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/frame-check.ts` | 61 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/gated-residual-check.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/gpuside-contract-check.ts` | 233 | Layer 2: Python テスト統一 | T975/T1415 契約・GPU・カーネル回帰テスト（TS テスト整理対象） |
| `tests/runtime/kept-check.ts` | 607 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/kv-snapshot-opfs-check.ts` | 287 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ladder-check.ts` | 38 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ladder.ts` | 75 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-check.ts` | 379 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-more.ts` | 197 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/layer-parts-shared.ts` | 72 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/lazy-chunks-check.ts` | 46 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/memory-check.ts` | 555 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/mlx4-shader-check.ts` | 37 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/moe-forward-check.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/ngram-ple-check.ts` | 67 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/opfs-moe-offload-check.ts` | 287 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/runtime/opfs-quota-eviction-check.ts` | 192 | Layer 2: Python テスト統一 | T975 pytest 統一 |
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
| `tests/smoke.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/core.ts` | 500 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/kernels.ts` | 441 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/smoke/options.ts` | 501 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/tests.d.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/tree.ts` | 168 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/types.ts` | 231 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-bench.ts` | 28 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-calls.ts` | 82 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-choices.ts` | 64 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged-gpusteps.ts` | 152 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/unchanged/unchanged.ts` | 449 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/alone.ts` | 511 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/form.ts` | 327 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker-sink/shared.ts` | 88 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-check.ts` | 636 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-check.ts` | 466 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-more.ts` | 457 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-conduct-shared.ts` | 126 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-fetches-check.ts` | 364 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-harness.ts` | 156 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-init-check.ts` | 305 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-memory-check.ts` | 580 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-modules-check.ts` | 175 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-outdated-check.ts` | 295 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-check.ts` | 246 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-more.ts` | 411 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-parts-shared.ts` | 34 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-sink-check.ts` | 6 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `tests/worker/worker-source.ts` | 65 | Layer 2: Python テスト統一 | T975 pytest 統一 |
| `vite.config.ts` | 380 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `vite.embed.config.ts` | 26 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・ルート型定義・エントリ |
| `vitest.config.ts` | 53 | Layer 3: TS/AS/WGSL 残留 | ビルド設定・テストランナー設定（T3157.2.2 整理済） |

## 鮮度照合メモ（T2927 / 2026-12-13）

- **全ファイル分類表・サマリ同期**: 記録済み 734 ファイルすべてがディスク上に存在することを確認し、未記載だった `src/page/chat-windowing.ts`（155 行、T2898）を追記、既存 216 ファイルの行数を実測値へ同期（合計 735 ファイル / 148,753 行）。
- **現行 Python モジュール構成**: `src/python/` 配下は 159 モジュール（`src/python/engine/` 99、`src/python/convert/` 58、直下 2）。`scripts/python_archive.py` で機能別 ZIP 6 本（`core.zip`・`engine.zip`・`converter.zip`・`benchmark.zip`・`gpu.zip`・`ui.zip`）を生成。
- **現行検証コマンド**:
  - `pytest -q tests/unit/test_python_ts_boundary.py tests/unit/test_python_ts_boundary_audit_t2697.py`
  - `npx vitest run tests/unit/boundary-audit-t29*.test.ts`

## T3136 同期サマリ（T3136.3.3 最新実測）

- **ライブ実測**: Python 正本 `src/python/**/*.py` = **204 ファイル / 83,482 行**、補助スクリプト `scripts/**/*.py` = **32 ファイル**（`scripts/*.ts` = **0 本**）、分類台帳対象 TS/TSX = **749 ファイル / 159,829 行**。
- **Python 5 分割アーカイブ実測（`python3 scripts/python_archive.py --audit` 全合格）**:
  - `[main] engine.zip`: 569,025 / 600,000 B (raw 2,053,633 B, files 116)
  - `[main] converter.zip`: 397,498 / 430,000 B (raw 1,513,028 B, files 81)
  - `[features] core.zip`: 473,918 / 500,000 B (raw 1,719,802 B, files 92)
  - `[features] converter.zip`: 397,498 / 430,000 B (raw 1,513,028 B, files 81)
  - `[features] gpu.zip`: 26,850 / 32,000 B (raw 92,747 B, files 10)
  - `[features] benchmark.zip`: 8,156 / 16,000 B (raw 22,730 B, files 5)
  - `[features] ui.zip`: 68,891 / 72,000 B (raw 241,840 B, files 16)
- **Python 正本モジュール拡充（T3136.2 / T3136.3）**: `src/python/benchmark/tables_spec.py` & `src/python/engine/benchmark_tables.py`（`benchmark.zip`）、`src/python/ui/panel_formatters.py`・`src/python/ui/opfs_plan.py` & `src/python/engine/ui_opfs_plan.py`（`ui.zip`）、`src/python/gpu/placement_plan.py` & `src/python/engine/gpu_placement.py`（`gpu.zip`）。
- **モノレポ旧スタブ撤去確認（T3136.3.3）**: 旧 `apps/` および `packages/` スタブ、`package.json` の `workspaces`、`tsconfig.json` の旧プロジェクト参照を完全撤去し、`tests/contracts/workspaces-check.ts` および `tests/unit/test_t3136_scripts_audit.py` で残存 0 件を自動検証済み。
