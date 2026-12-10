# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) と [CHANGELOG.md](CHANGELOG.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 未着手
  - [ ] T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 未着手
    - [ ] T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 未着手
    - [ ] T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 未着手
    - [ ] T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 未着手
  - [ ] T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 未着手
    - [ ] T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 未着手
    - [ ] T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 未着手
    - [ ] T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 未着手
  - [ ] T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 未着手
    - [ ] T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 未着手
    - [ ] T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 未着手
    - [ ] T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 未着手
- [ ] T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 未着手
  - [ ] T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 未着手
    - [ ] T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T972.2` 連携）で整理 — 未着手
    - [ ] T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 未着手
    - [ ] T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 未着手
  - [ ] T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 未着手
    - [ ] T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 未着手
    - [ ] T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 未着手
    - [ ] T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 未着手
  - [ ] T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 未着手
    - [ ] T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 未着手
    - [ ] T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 未着手
    - [ ] T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 未着手
- [ ] T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／TS・WASM・WGSL 3 層境界明文化と自動ゲート導入 — 未着手
  - [ ] T966.1 [終盤][監査] 全 TS／TSX 720 本の 3 層分類表（ビルド時 Python 生成／Worker Pyodide／TS・WASM・WGSL 残留）とゼロ Pyodide 経路撤去条件を `docs/notes/python-ts-boundary.md` に確定 — 未着手
  - [ ] T966.2 [終盤][Python] `/decide/` 評価ロジック（`src/page/decide-runtime.ts` 315 行のスコア計算・JSONL バッチ・CSV/JSON 出力および `src/page/decide.tsx` の `valibot` 検証）を Worker 側 `src/python/engine/decide.py` へ正本化し TS 側は薄い Worker RPC 接着のみ残留 — 未着手
  - [ ] T966.3 [終盤][CI] 純粋ロジック TS の新規追加を抑止する境界チェックを `pytest`（`tests/unit/`）へ Python 実装で導入 — 未着手
- [ ] T967 [終盤][Python][基盤] Pyodide 機能別アーカイブ分割・FFI ゼロコピー／リーク検知・遅延 import 予算の前提整備 — 未着手
  - [ ] T967.1 [終盤][Python] `scripts/python_archive.py` の現行 2 分割（`engine.zip`/`converter.zip`）を機能別 5 分割（`core`/`converter`/`gpu`/`benchmark`/`ui`）へ拡張し Pyodide オンデマンド展開 — 未着手
  - [ ] T967.2 [終盤][Python] JS↔Python ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放・リーク自動検知 — 未着手
  - [ ] T967.3 [終盤][Python] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`scripts/python_facts.py` 生成物最小化 — 未着手
- [ ] T968 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/`（7 本 1,583 行）・契約スキーマ（1,364 行）・`src/models/`（1,640 行）・ビルド／CI 群のビルド時 Python 統一 — 未着手
  - [ ] T968.1 [終盤][Python] `scripts/*.ts` 7 本（1,583 行、うち `validate_wgsl.ts` 501 行は `T972.1` の Python 生成出力へ直結）と `vite.config.ts`／`vite.embed.config.ts` 前処理・タスクランナーの Python 統一 — 未着手
  - [ ] T968.2 [終盤][Python] 既存 `scripts/gen_schema.py` を拡張し `src/runtime/contracts/`（7 本 1,137 行）・`src/runtime/schemas.ts`（227 行、`valibot` 依存解消）の Python 単一正本ビルド時自動生成化（`kernels/blocks/types.ts` は SIMD128 カーネル実装のため AssemblyScript 残留） — 未着手
  - [ ] T968.3 [終盤][Python] `src/models/` 非生成部（`picker-meta`・`builders`・`formats`・`memory`・`sampling`・`filled` = 6 本 1,519 行、`catalog`/`listed`/`licenses` 3 本は薄い JSON 読込として残留）のビルド時 Python 生成正本化と `.github/workflows/`（15 本）インラインスクリプトの `scripts/ci/` 抽出 — 未着手
- [ ] T969 [終盤][Python][重複撤去] 変換器・翻訳・トークナイザ・JS 重複サンプリング・ゼロ Pyodide 分岐の撤去（計 3,524 行、`T967` 完了後） — 未着手
  - [ ] T969.1 [終盤][Python] `src/runtime/convert/`（`gguf-reader.ts` 426 行・`stream-writer.ts` 635 行・`native-converter.ts` 163 行 = 1,224 行）の `src/python/convert/` 一本化 — 未着手
  - [ ] T969.2 [終盤][Python] 翻訳・トークナイザ（`src/runtime/translate-native.ts` 785 行・`src/runtime/tokenizer-{bin,bytebpe,unigram}.ts` 1,249 行・`src/runtime/jinja.ts` 43 行 = 2,077 行）の `src/python/engine/` 一本化 — 未着手
  - [ ] T969.3 [終盤][Python] JS 重複サンプリング（`src/runtime/shaders/likecpu.ts` 184 行）とゼロ Pyodide 分岐（`src/runtime/pyodide-optional.ts` 39 行・`tests/contracts/pyodide-optional-check.ts` 更新）を撤去し WASM `kernels/kernel/sample.ts`＋`engine/sampler.py` 正本へ統一 — 未着手
- [ ] T970 [終盤][Python][ランタイム] `src/runtime/forward/`（37 本 7,503 行）とチェックポイント解析の非ホットパス Python 化・ホットループ純化 — 未着手
  - [ ] T970.1 [終盤][Python] チェックポイント解析・ゼロ Pyodide 推論器（`src/runtime/checkpoint-layout.ts` 598 行・`src/runtime/checkpoint-dtype.ts` 213 行・`src/runtime/native-llama.ts` 720 行・`src/runtime/native-core.ts` 143 行 = 1,674 行）の Python 正本化 — 未着手
  - [ ] T970.2 [終盤][Python] `src/runtime/forward/` ロード時計画（`alone`・`aloneplan`・`architectures`・`choice`・`gpufit`・`memory`・`sizes`・`kinds`・`pairs`・`paths`・`reasons`・`gpu-recovery`・`threads.ts` 初期分割計算および `engine.ts`/`gpuside.ts` の初期化部）の Worker Pyodide 計画器分離（`cache`/`staging`/`control`/`threads` 実行部はホットパスとして TS 残留） — 未着手
  - [ ] T970.3 [終盤][Python] 新アーキテクチャ純 JS フォールバック群（`mla.ts` 247 行・`llama4.ts` 354 行・`rwkv7.ts` 391 行・`ergo.ts` 179 行・`sparse-attn.ts` 216 行・`gated-residual.ts` 111 行・`ngram-ple.ts` 126 行 = 1,624 行）の非ホットパス Python 正本統一（`rwkv7_wkv` 等ホット演算は WASM SIMD128／`engineloop.ts` 維持し `T967.2` ゼロコピー下で速度回帰なしを検証） — 未着手
- [ ] T971 [終盤][Python][Worker・ストレージ] `src/runtime/worker/`（22 本 4,443 行）・`src/runtime/kept.ts`＋`src/runtime/kept/`（866 行）の制御ロジック Python 集約 — 未着手
  - [ ] T971.1 [終盤][Python] `src/runtime/kept.ts`（200 行）＋`src/runtime/kept/`（`opfs.ts` 530 行・`cache.ts` 85 行・`place.ts` 51 行 = 計 866 行）の配置・失効計画と `src/runtime/worker/sources.ts`（342 行）・`src/runtime/worker/outdated.ts`（42 行）・`src/runtime/failure.ts`（121 行）・`src/runtime/updated.ts`（89 行）の Python 化 — 未着手
  - [ ] T971.2 [終盤][Python] `src/runtime/worker/` 計画・調整群（`ranges`・`load`・`convert`・`kv-snapshot`・`timing`・`weights`・`alone`・`conduct`・`extensions`・`runtime`・`vision`・`translate`・`template`・`native` = 14 本 3,442 行）の非 I/O 状態機械を Worker Pyodide 化（`jobs.ts`・`worker/pyodide.ts`・`worker/pool.ts` は TS 残留） — 未着手
  - [ ] T971.3 [終盤][Python] `src/runtime/worker.ts`（292 行）の Python RPC コントローラ（`engine/worker_rpc.py`）化と極薄グルー縮退 — 未着手
- [ ] T972 [終盤][Python][WGSL・WebGPU] `src/runtime/shaders/` WGSL 生成器（18 本 6,373 行）と `src/runtime/gpu/` 計画・検算・ディスパッチテープの Python 正本化 — 未着手
  - [ ] T972.1 [終盤][Python] `src/runtime/shaders/` WGSL 文字列生成器（18 本 6,373 行）および `kv-q8-0.ts`・`mlx4.ts` の CPU 参照部のビルド時 Python 生成正本化（静的 `.wgsl` 21 本 995 行保持・`tests/contracts/device-key-check.ts` バイト一致厳守）と WebGPU ワーカーバンドル削減 — 未着手
  - [ ] T972.2 [終盤][Python] `src/runtime/gpu/` ロード時配置・JS float64 参照（`reference.ts` 245 行）・パイプライン選定・静的メタ表（`weights`・`weights-route`・`vision.ts` パッチ計画部・`forms`・`tokenforms`・`start`・`block-cache`・`extensions`・`packings` の非実行部、`T951.1.1` バインドグループ定義連携）の Python 正本化（`device.ts`・`requests.ts`・`vision.ts` 実行部は TS 残留） — 未着手
  - [ ] T972.3 [終盤][Python][WebGPU] 層別コマンド発行（`block`・`tokens`・`tokenrun`・`attention`・`tokenattention`・`linear`・`moe`・`convolution`・`mxfp4`）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 未着手
- [ ] T973 [終盤][Python][ベンチマーク] `src/runtime/benchmark/`（23 本 5,410 行）と `src/benchmark/`（`.ts` 38 本 3,155 行＋`.tsx` 1 本 20 行）の計画・検算・表整形の Python 統一 — 未着手
  - [ ] T973.1 [終盤][Python] `src/runtime/benchmark/gpu/` CPU 検算群（`check`・`layercheck`・`generatecheck`・`ternary`・`halves`）と `src/runtime/benchmark/{sections,nextgen}.ts`（計 1,202 行）の Python 集約（`gpu/device.ts`・実測ランナーは WebGPU 実行接着として TS 残留） — 未着手
  - [ ] T973.2 [終盤][Python] `src/benchmark/tables/`（22 本 2,155 行）の静的定義をビルド時 Python 生成 JSON 化し、集計・Markdown 整形を `benchmark.zip` オンデマンド Worker Pyodide 正本化（`?run=quick` 低 RAM 制約を遵守） — 未着手
  - [ ] T973.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 未着手
- [ ] T974 [終盤][Python][UI] `src/page/`（`.ts` 64 本 11,678 行＋`.tsx` 8 本 1,997 行）のビルド時静的データ化と非同期パネルロジックの Worker Pyodide 委譲 — 未着手
  - [ ] T974.1 [終盤][Python] メインスレッド同期 UI 補助（`fields`・`parameters`・`i18n`・`recovery`・`choosing`・`lines`・`folder`・`thought`・`remaining`・`repository`・`picker-state` の静的テーブル・分類規則）をビルド時 Python 生成 JSON 化し同期 TS を極薄化（`markdown`/`shiki-langs`/`receiver`/`settings`/`model` 等 DOM・動的 import・Worker 接着は TS 残留） — 未着手
  - [ ] T974.2 [終盤][Python] 非同期機能パネルの重複ビジネスロジック（`asr-panel.ts`→`engine/asr.py`、`rag-panel.ts`→`engine/rag_hybrid.py`、`structured-doc.ts`→`engine/structured_doc.py`、`support-report.ts`・`checkpoint-transfer.ts`・`openai-client.ts` および `presets.ts`/`history.ts`/`branches.ts` の入出力整形）を Worker Pyodide へ委譲 — 未着手
  - [ ] T974.3 [終盤][テスト] 極薄 DOM 接着化後の UI 回帰・キー入力レイテンシ・XSS 境界検証 — 未着手
- [ ] T975 [終盤][Python][テスト] 非ブラウザ静的検査・契約・ランタイム／カーネル参照テスト（304 本 53,508 行）・`.sh`（41 本 3,086 行）の `pytest` 統一 — 未着手
  - [ ] T975.1 [終盤][Python] `tests/checks/`（20 本）・`tests/contracts/`（99 本）・`tests/tree.ts`・`tests/types.ts`（計 121 本 18,119 行）と `tests/**/*.sh`（41 本 3,086 行）の `pytest` 統合 — 未着手
  - [ ] T975.2 [終盤][Python] `tests/runtime/`（44 本）・`tests/worker/`（15 本）・`tests/worker-sink/`（3 本）・`tests/gpu/`（28 本）・`tests/gpu-default/`（3 本）・`tests/gpu-part/`（4 本）・`tests/gpu-worker-parts/`（4 本）・`tests/fakes/`（9 本）・`tests/unchanged/`（5 本）（計 115 本 22,617 行）の `pytest` 移行 — 未着手
  - [ ] T975.3 [終盤][Python] `tests/bench/`（35 本）・`tests/kernels/`（27 本）・`tests/smoke.ts`＋`tests/smoke/`（4 本）・`tests/eval/`（2 本）（計 68 本 12,772 行）の参照計算 Python 一本化 — 未着手
- [ ] T976 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス（71 本 11,033 行）の Playwright Python 統一 — 未着手
  - [ ] T976.1 [終盤][Python] `tests/lib/`（27 本）・`tests/gpu-check/`（11 本）（計 38 本 4,488 行）の Python 統一 — 未着手
  - [ ] T976.2 [終盤][Python] `tests/browser/`（23 本）・`tests/kernels-browser/`（3 本）・`tests/page/`（3 本）・`tests/page-parts/`（4 本）（計 33 本 6,545 行）の Playwright Python 化 — 未着手
  - [ ] T976.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 未着手
- [ ] T977 [終盤][整理][依存] 不要 npm 依存・TypeScript ワークスペース参照・実験プロトタイプ・旧 TS テスト設定の最終整理 — 未着手
  - [ ] T977.1 [終盤][整理] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）と不要開発依存（`@babel/parser`・`amaro`・`playwright-core`・`selenium-webdriver`・`vitest` 等）の撤去・バンドル軽量化計測 — 未着手
  - [ ] T977.2 [終盤][整理] `apps/`・`packages/` の `tsconfig*.json` プロジェクト参照（`@pyodide-llm/*`）最小化またはフラット化・`src/runtime/webnn.ts` 整理・旧 TS テスト設定（`vitest.config.ts` 等）撤去 — 未着手
  - [ ] T977.3 [終盤][検証] 最終ビルド・サイズ予算・全 CI 通過確認 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」→「終盤（Python 正本化・TS 縮退・最終整理）」の順で進める。

### T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 状態: **未着手**
- 背景: `docs/notes/owner-devices.md` のターゲット 6 端末のうち最新実機確認を終えたのは iPhone Safari（`T876`）のみ。最優先ターゲットの Android（Xiaomi 13T Pro）を含む残 5 環境の最新実測と固有制約の回帰確認を計画的に進める。

#### T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 状態: **未着手**
##### T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 状態: **未着手**
##### T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 状態: **未着手**
##### T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 状態: **未着手**

#### T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 状態: **未着手**
##### T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 状態: **未着手**
##### T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 状態: **未着手**
##### T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 状態: **未着手**

#### T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 状態: **未着手**
##### T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 状態: **未着手**
##### T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 状態: **未着手**
##### T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 状態: **未着手**

### T951 [低][WebGPU][性能] WebGPU 共通 `GPUPipelineLayout` 共有と初回起動パイプライン並列コンパイル最適化（モバイルコールドスタート短縮） — 状態: **未着手**
- 背景: 現行の WebGPU パイプライン生成は個別に `layout: "auto"` を用いており、`createPipelineLayout` の共有や `createComputePipelineAsync` の並列化による初回モデル起動・シェーダコンパイル時間短縮の余地がある。

#### T951.1 [低][WebGPU] バインドグループレイアウト整理と共通 `GPUPipelineLayout` 導入 — 状態: **未着手**
##### T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T972.2` 連携）で整理 — 状態: **未着手**
##### T951.1.2 [低][WebGPU] `device.createPipelineLayout` の共有化を `src/runtime/gpu/` へ導入 — 状態: **未着手**
##### T951.1.3 [低][WebGPU] 個別シェーダのバインドグループ番号整合と `layout: "auto"` 残存箇所の棚卸しを完了 — 状態: **未着手**

#### T951.2 [低][WebGPU] `createComputePipelineAsync` 並列コンパイルと初期化時間計測 — 状態: **未着手**
##### T951.2.1 [低][WebGPU] モデル起動時の `createComputePipelineAsync` 並列コンパイルキュー（同時実行数上限付き）を実装 — 状態: **未着手**
##### T951.2.2 [低][WebGPU] コンパイル失敗時の部分エラー報告と CPU フォールバック整合を実装 — 状態: **未着手**
##### T951.2.3 [低][ベンチマーク] GPU モデル起動時のシェーダコンパイル・パイプライン生成時間（ms）を計測・出力する指標を追加 — 状態: **未着手**

#### T951.3 [低][CI][実機] パイプライン共有の数値一致とコールドスタート短縮実測 — 状態: **未着手**
##### T951.3.1 [低][CI] Dawn CI で `createPipelineLayout` 共有後の全シェーダ数値一致を検証 — 状態: **未着手**
##### T951.3.2 [低][テスト] 並列コンパイルキューの同時実行制御・エラー回復を単体テストで検証 — 状態: **未着手**
##### T951.3.3 [低][実機] iPhone Safari・Android 実機でコールドスタート短縮効果（ms）を実測記録 — 状態: **未着手**

### T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／TS・WASM・WGSL 3 層境界明文化と自動ゲート導入 — 状態: **未着手**
- 背景: 2026-12-11 時点の全リポジトリ棚卸し結果（`.py` 398 本 91,441 行／`.ts` 711 本 126,482 行＋`.tsx` 9 本 2,017 行＝計 720 本 128,499 行／`.wgsl` 21 本 995 行／`.sh` 41 本 3,086 行）に基づき、実行層を「(1) ビルド時 Python コード生成（ランタイム Pyodide コスト 0）・(2) Worker 常駐 Pyodide（非ホットパスの変換・計画・検算・RPC・非同期パネル処理）・(3) 極薄 TS／AssemblyScript／WGSL（WASM SIMD128・WebGPU 実行・1 トークンループ・`SharedArrayBuffer` スレッド表 `jobs.ts`・メインスレッド同期 DOM／Preact 描画）」の 3 層へ明文化する。あわせてゼロ Pyodide 起動経路（`pyodide-optional.ts` 等）の撤去は `T967` の高速起動・分割配信達成を前提条件として確定する。
#### T966.1 [終盤][監査] 全 TS／TSX 720 本の 3 層分類表（ビルド時 Python 生成／Worker Pyodide／TS・WASM・WGSL 残留）とゼロ Pyodide 経路撤去条件を `docs/notes/python-ts-boundary.md` に確定 — 状態: **未着手**
#### T966.2 [終盤][Python] `/decide/` 評価ロジック（`src/page/decide-runtime.ts` 315 行のスコア計算・JSONL バッチ・CSV/JSON 出力および `src/page/decide.tsx` の `valibot` 検証）を Worker 側 `src/python/engine/decide.py` へ正本化し TS 側は薄い Worker RPC 接着のみ残留 — 状態: **未着手**
#### T966.3 [終盤][CI] 純粋ロジック TS の新規追加を抑止する境界チェックを `pytest`（`tests/unit/`）へ Python 実装で導入 — 状態: **未着手**

### T967 [終盤][Python][基盤] Pyodide 機能別アーカイブ分割・FFI ゼロコピー／リーク検知・遅延 import 予算の前提整備 — 状態: **未着手**
- 背景: 大規模な Python 正本化およびゼロ Pyodide 重複経路撤去（`T968`〜`T976`）の前提として、モバイル初回起動時間と低 RAM 安定性を守る機能別 ZIP 分割・`PyProxy` リーク防止・循環依存禁止ゲートを先行整備する（旧 `T994`〜`T996` を統合）。
#### T967.1 [終盤][Python] `scripts/python_archive.py` の現行 2 分割（`engine.zip`/`converter.zip`）を機能別 5 分割（`core`/`converter`/`gpu`/`benchmark`/`ui`）へ拡張し Pyodide オンデマンド展開 — 状態: **未着手**
#### T967.2 [終盤][Python] JS↔Python ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放・リーク自動検知 — 状態: **未着手**
#### T967.3 [終盤][Python] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`scripts/python_facts.py` 生成物最小化 — 状態: **未着手**

### T968 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/`（7 本 1,583 行）・契約スキーマ（1,364 行）・`src/models/`（1,640 行）・ビルド／CI 群のビルド時 Python 統一 — 状態: **未着手**
- 背景: ビルドツール・契約スキーマ（既存 `scripts/gen_schema.py` 拡張）・モデルカタログ・CI ワークフロー（15 本）内のスクリプトは 100% ビルド時非ホットパス（ランタイム Pyodide コスト 0）であり、最初に Python 単一正本へ統一して後続タスクの保守コストを下げる（旧 `T970`・`T980`・`T984`・`T987` を統合）。
#### T968.1 [終盤][Python] `scripts/*.ts` 7 本（1,583 行、うち `validate_wgsl.ts` 501 行は `T972.1` の Python 生成出力へ直結）と `vite.config.ts`／`vite.embed.config.ts` 前処理・タスクランナーの Python 統一 — 状態: **未着手**
#### T968.2 [終盤][Python] 既存 `scripts/gen_schema.py` を拡張し `src/runtime/contracts/`（7 本 1,137 行）・`src/runtime/schemas.ts`（227 行、`valibot` 依存解消）の Python 単一正本ビルド時自動生成化（`kernels/blocks/types.ts` は SIMD128 カーネル実装のため AssemblyScript 残留） — 状態: **未着手**
#### T968.3 [終盤][Python] `src/models/` 非生成部（`picker-meta`・`builders`・`formats`・`memory`・`sampling`・`filled` = 6 本 1,519 行、`catalog`/`listed`/`licenses` 3 本は薄い JSON 読込として残留）のビルド時 Python 生成正本化と `.github/workflows/`（15 本）インラインスクリプトの `scripts/ci/` 抽出 — 状態: **未着手**

### T969 [終盤][Python][重複撤去] 変換器・翻訳・トークナイザ・JS 重複サンプリング・ゼロ Pyodide 分岐の撤去（計 3,524 行、`T967` 完了後） — 状態: **未着手**
- 背景: 変換・翻訳・トークナイザ・JS 側サンプリング検算は既に `src/python/` に正本がある。`T967` で Pyodide 初回起動予算を満たしたうえでゼロ Pyodide 経路（`pyodide-optional.ts` 等）と重複 TS 実装を一括撤去する。なお `kernels/kernel/sample.ts`（337 行）は `src/python/engine/sampler.py` 自身が `kernels["penalize"]` / `kernels["sample"]` / `kernels["dry"]` として呼ぶ WASM SIMD128 ホットパスであるため残留させる（旧 `T967`・`T990` を統合）。
#### T969.1 [終盤][Python] `src/runtime/convert/`（`gguf-reader.ts` 426 行・`stream-writer.ts` 635 行・`native-converter.ts` 163 行 = 1,224 行）の `src/python/convert/` 一本化 — 状態: **未着手**
#### T969.2 [終盤][Python] 翻訳・トークナイザ（`src/runtime/translate-native.ts` 785 行・`src/runtime/tokenizer-{bin,bytebpe,unigram}.ts` 1,249 行・`src/runtime/jinja.ts` 43 行 = 2,077 行）の `src/python/engine/` 一本化 — 状態: **未着手**
#### T969.3 [終盤][Python] JS 重複サンプリング（`src/runtime/shaders/likecpu.ts` 184 行）とゼロ Pyodide 分岐（`src/runtime/pyodide-optional.ts` 39 行・`tests/contracts/pyodide-optional-check.ts` 更新）を撤去し WASM `kernels/kernel/sample.ts`＋`engine/sampler.py` 正本へ統一 — 状態: **未着手**

### T970 [終盤][Python][ランタイム] `src/runtime/forward/`（37 本 7,503 行）とチェックポイント解析の非ホットパス Python 化・ホットループ純化 — 状態: **未着手**
- 背景: チェックポイント解析・ロード時メモリ／GPU 適合／経路選択計画・新アーキテクチャの非ホットパスセットアップを Worker Pyodide 正本へ寄せ、TS 側は 1 トークン実行ホットループ（`engineloop.ts`・`cache.ts`・`staging.ts`・`control.ts`・`threads.ts` の `Atomics` 同期）と WASM SIMD128 カーネル呼び出しへ純化する（`T970.1` の `native-llama.ts`・`native-core.ts` 撤去は `T967` 完了後、旧 `T968.1`〜`3`・`T983`・`T988`・`T989`・`T991` を統合）。
#### T970.1 [終盤][Python] チェックポイント解析・ゼロ Pyodide 推論器（`src/runtime/checkpoint-layout.ts` 598 行・`src/runtime/checkpoint-dtype.ts` 213 行・`src/runtime/native-llama.ts` 720 行・`src/runtime/native-core.ts` 143 行 = 1,674 行）の Python 正本化 — 状態: **未着手**
#### T970.2 [終盤][Python] `src/runtime/forward/` ロード時計画（`alone`・`aloneplan`・`architectures`・`choice`・`gpufit`・`memory`・`sizes`・`kinds`・`pairs`・`paths`・`reasons`・`gpu-recovery`・`threads.ts` 初期分割計算および `engine.ts`/`gpuside.ts` の初期化部）の Worker Pyodide 計画器分離（`cache`/`staging`/`control`/`threads` 実行部はホットパスとして TS 残留） — 状態: **未着手**
#### T970.3 [終盤][Python] 新アーキテクチャ純 JS フォールバック群（`mla.ts` 247 行・`llama4.ts` 354 行・`rwkv7.ts` 391 行・`ergo.ts` 179 行・`sparse-attn.ts` 216 行・`gated-residual.ts` 111 行・`ngram-ple.ts` 126 行 = 1,624 行）の非ホットパス Python 正本統一（`rwkv7_wkv` 等ホット演算は WASM SIMD128／`engineloop.ts` 維持し `T967.2` ゼロコピー下で速度回帰なしを検証） — 状態: **未着手**

### T971 [終盤][Python][Worker・ストレージ] `src/runtime/worker/`（22 本 4,443 行）・`src/runtime/kept.ts`＋`src/runtime/kept/`（866 行）の制御ロジック Python 集約 — 状態: **未着手**
- 背景: OPFS/Cache のメタ管理・失効判定・HF Range 分割・Worker ロード／変換／Vision 調整状態機械はすべて非ホットパスであり、Worker Pyodide RPC コントローラへ集約して TS 側は薄い `onmessage`/`postMessage`・OPFS/Fetch I/O・Pyodide/スレッド起動接着のみ残す。なお `src/runtime/jobs.ts`（525 行）・`worker/pyodide.ts`（284 行）・`worker/pool.ts`（127 行）は SAB スレッド表・Pyodide 起動・WASM メモリ再利用基盤のため TS 残留とする（旧 `T968.4`・`T973`・`T981`・`T993` を統合）。
#### T971.1 [終盤][Python] `src/runtime/kept.ts`（200 行）＋`src/runtime/kept/`（`opfs.ts` 530 行・`cache.ts` 85 行・`place.ts` 51 行 = 計 866 行）の配置・失効計画と `src/runtime/worker/sources.ts`（342 行）・`src/runtime/worker/outdated.ts`（42 行）・`src/runtime/failure.ts`（121 行）・`src/runtime/updated.ts`（89 行）の Python 化 — 状態: **未着手**
#### T971.2 [終盤][Python] `src/runtime/worker/` 計画・調整群（`ranges`・`load`・`convert`・`kv-snapshot`・`timing`・`weights`・`alone`・`conduct`・`extensions`・`runtime`・`vision`・`translate`・`template`・`native` = 14 本 3,442 行）の非 I/O 状態機械を Worker Pyodide 化（`jobs.ts`・`worker/pyodide.ts`・`worker/pool.ts` は TS 残留） — 状態: **未着手**
#### T971.3 [終盤][Python] `src/runtime/worker.ts`（292 行）の Python RPC コントローラ（`engine/worker_rpc.py`）化と極薄グルー縮退 — 状態: **未着手**

### T972 [終盤][Python][WGSL・WebGPU] `src/runtime/shaders/` WGSL 生成器（18 本 6,373 行）と `src/runtime/gpu/` 計画・検算・ディスパッチテープの Python 正本化 — 状態: **未着手**
- 背景: WGSL 文字列生成・ロード時バッファ配置・float64 JS 検算（`reference.ts`）・パイプライン選定・層別ディスパッチ組立はいずれも非ホットパスであり、Python で決定論的な WGSL とディスパッチテープを生成し、TS 側は WebGPU API 呼び出し（`device.ts`・`requests.ts`・`vision.ts` 実行部等）と極薄リプレイ層のみ残す。`src/runtime/shaders/engine.ts` の `"THE ORDER IS THE KEY'S"` 不変条件に従い、WGSL 文字列と配列順序はバイト単位で完全一致させて既存デバイスキャッシュ鍵を破壊しない（旧 `T969.1`〜`2`・`T979`・`T982`・`T992` を統合）。
#### T972.1 [終盤][Python] `src/runtime/shaders/` WGSL 文字列生成器（18 本 6,373 行）および `kv-q8-0.ts`・`mlx4.ts` の CPU 参照部のビルド時 Python 生成正本化（静的 `.wgsl` 21 本 995 行保持・`tests/contracts/device-key-check.ts` バイト一致厳守）と WebGPU ワーカーバンドル削減 — 状態: **未着手**
#### T972.2 [終盤][Python] `src/runtime/gpu/` ロード時配置・JS float64 参照（`reference.ts` 245 行）・パイプライン選定・静的メタ表（`weights`・`weights-route`・`vision.ts` パッチ計画部・`forms`・`tokenforms`・`start`・`block-cache`・`extensions`・`packings` の非実行部、`T951.1.1` バインドグループ定義連携）の Python 正本化（`device.ts`・`requests.ts`・`vision.ts` 実行部は TS 残留） — 状態: **未着手**
#### T972.3 [終盤][Python][WebGPU] 層別コマンド発行（`block`・`tokens`・`tokenrun`・`attention`・`tokenattention`・`linear`・`moe`・`convolution`・`mxfp4`）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 状態: **未着手**

### T973 [終盤][Python][ベンチマーク] `src/runtime/benchmark/`（23 本 5,410 行）と `src/benchmark/`（`.ts` 38 本 3,155 行＋`.tsx` 1 本 20 行）の計画・検算・表整形の Python 統一 — 状態: **未着手**
- 背景: GPU/CPU ベンチマークのセクション計画・CPU リファレンス検算・結果集計・表フォーマット（`src/benchmark/tables/` 22 本 2,155 行）はすべて非ホットパスである。ただし `/benchmark/` の軽量セクション（特に iPhone Safari `?run=quick`）は Pyodide 未起動でも完結させるため、静的定義はビルド時 Python 生成 JSON とし、検算・集計・レポート生成は `T967.1` の `benchmark.zip` オンデマンド Worker Pyodide へ統一する（旧 `T969.3`・`T970.3.2`・`T972` を統合）。
#### T973.1 [終盤][Python] `src/runtime/benchmark/gpu/` CPU 検算群（`check`・`layercheck`・`generatecheck`・`ternary`・`halves`）と `src/runtime/benchmark/{sections,nextgen}.ts`（計 1,202 行）の Python 集約（`gpu/device.ts`・実測ランナーは WebGPU 実行接着として TS 残留） — 状態: **未着手**
#### T973.2 [終盤][Python] `src/benchmark/tables/`（22 本 2,155 行）の静的定義をビルド時 Python 生成 JSON 化し、集計・Markdown 整形を `benchmark.zip` オンデマンド Worker Pyodide 正本化（`?run=quick` 低 RAM 制約を遵守） — 状態: **未着手**
#### T973.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 状態: **未着手**

### T974 [終盤][Python][UI] `src/page/`（`.ts` 64 本 11,678 行＋`.tsx` 8 本 1,997 行）のビルド時静的データ化と非同期パネルロジックの Worker Pyodide 委譲 — 状態: **未着手**
- 背景: Pyodide は Web Worker（`worker/pyodide.ts`）常駐でありメインスレッドでは動かない。そのためキー入力・描画ごとに同期実行される UI 補助は Worker RPC にせず「ビルド時 Python 生成 JSON／静的定義＋極薄同期 TS」へ分離し、非同期・バッチ実行される機能パネルのビジネスロジックのみ Worker Pyodide へ委譲する。Preact 描画コンポーネント（`src/page/*.tsx`・`src/page/components/*.tsx` 8 本 1,997 行）と純 DOM 接着は TS/TSX に残留する（旧 `T971.2.1`・`T978`・`T985` と新規パネル分を統合）。
#### T974.1 [終盤][Python] メインスレッド同期 UI 補助（`fields`・`parameters`・`i18n`・`recovery`・`choosing`・`lines`・`folder`・`thought`・`remaining`・`repository`・`picker-state` の静的テーブル・分類規則）をビルド時 Python 生成 JSON 化し同期 TS を極薄化（`markdown`/`shiki-langs`/`receiver`/`settings`/`model` 等 DOM・動的 import・Worker 接着は TS 残留） — 状態: **未着手**
#### T974.2 [終盤][Python] 非同期機能パネルの重複ビジネスロジック（`asr-panel.ts`→`engine/asr.py`、`rag-panel.ts`→`engine/rag_hybrid.py`、`structured-doc.ts`→`engine/structured_doc.py`、`support-report.ts`・`checkpoint-transfer.ts`・`openai-client.ts` および `presets.ts`/`history.ts`/`branches.ts` の入出力整形）を Worker Pyodide へ委譲 — 状態: **未着手**
#### T974.3 [終盤][テスト] 極薄 DOM 接着化後の UI 回帰・キー入力レイテンシ・XSS 境界検証 — 状態: **未着手**

### T975 [終盤][Python][テスト] 非ブラウザ静的検査・契約・ランタイム／カーネル参照テスト（304 本 53,508 行）・`.sh`（41 本 3,086 行）の `pytest` 統一 — 状態: **未着手**
- 背景: `tests/` 内の非ブラウザ TS テスト全 304 本（53,508 行）と `.sh` ハーネス 41 本を `pytest` 基盤へ段階移行（`T968`〜`T974` と並行実施可）し、TS テストは最小限の WASM/ブラウザ接着試験のみ残す（旧 `T971.1`・`T971.2.2`・`T974`・`T976`・`T977` を統合）。
#### T975.1 [終盤][Python] `tests/checks/`（20 本）・`tests/contracts/`（99 本）・`tests/tree.ts`・`tests/types.ts`（計 121 本 18,119 行）と `tests/**/*.sh`（41 本 3,086 行）の `pytest` 統合 — 状態: **未着手**
#### T975.2 [終盤][Python] `tests/runtime/`（44 本）・`tests/worker/`（15 本）・`tests/worker-sink/`（3 本）・`tests/gpu/`（28 本）・`tests/gpu-default/`（3 本）・`tests/gpu-part/`（4 本）・`tests/gpu-worker-parts/`（4 本）・`tests/fakes/`（9 本）・`tests/unchanged/`（5 本）（計 115 本 22,617 行）の `pytest` 移行 — 状態: **未着手**
#### T975.3 [終盤][Python] `tests/bench/`（35 本）・`tests/kernels/`（27 本）・`tests/smoke.ts`＋`tests/smoke/`（4 本）・`tests/eval/`（2 本）（計 68 本 12,772 行）の参照計算 Python 一本化 — 状態: **未着手**

### T976 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス（71 本 11,033 行）の Playwright Python 統一 — 状態: **未着手**
- 背景: ブラウザ E2E と GPU 検算ハーネス全 71 本（11,033 行、`T975` と合わせて `tests/**/*.ts` 全 375 本＋型定義 `tests.d.ts` 1 本を 100% 網羅）を Playwright Python（`pytest-playwright`）へ統一する（旧 `T975`）。
#### T976.1 [終盤][Python] `tests/lib/`（27 本）・`tests/gpu-check/`（11 本）（計 38 本 4,488 行）の Python 統一 — 状態: **未着手**
#### T976.2 [終盤][Python] `tests/browser/`（23 本）・`tests/kernels-browser/`（3 本）・`tests/page/`（3 本）・`tests/page-parts/`（4 本）（計 33 本 6,545 行）の Playwright Python 化 — 状態: **未着手**
#### T976.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 状態: **未着手**

### T977 [終盤][整理][依存] 不要 npm 依存・TypeScript ワークスペース参照・実験プロトタイプ・旧 TS テスト設定の最終整理 — 状態: **未着手**
- 背景: Python 正本化完了後に不要となったランタイム／開発 npm 依存（`@huggingface/jinja`・`fflate`・`valibot`・`@babel/parser`・`amaro`・`playwright-core`・`selenium-webdriver`・`vitest` 等）、`tsconfig*.json` の `composite: true` プロジェクト参照（`apps/`・`packages/`）、`src/runtime/webnn.ts`（78 行）実験コード、旧 TS 設定ファイルを最終整理する（旧 `T971.3`・`T986`・`T989.2` を統合）。
#### T977.1 [終盤][整理] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）と不要開発依存（`@babel/parser`・`amaro`・`playwright-core`・`selenium-webdriver`・`vitest` 等）の撤去・バンドル軽量化計測 — 状態: **未着手**
#### T977.2 [終盤][整理] `apps/`・`packages/` の `tsconfig*.json` プロジェクト参照（`@pyodide-llm/*`）最小化またはフラット化・`src/runtime/webnn.ts` 整理・旧 TS テスト設定（`vitest.config.ts` 等）撤去 — 状態: **未着手**
#### T977.3 [終盤][検証] 最終ビルド・サイズ予算・全 CI 通過確認 — 状態: **未着手**

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
