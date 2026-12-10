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
    - [ ] T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 未着手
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
- [ ] T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／TS・WASM・WGSL 境界明文化と自動ゲート導入 — 未着手
  - [ ] T966.1 [終盤][監査] 全 TS 701 本の残留（ホットパス／ブラウザ接着）vs Python 移行分類表を `docs/notes/python-ts-boundary.md` に確定 — 未着手
  - [ ] T966.2 [終盤][Python] `/decide/` ロジック（`src/page/decide-runtime.ts` 315 行）の `src/python/engine/decide.py` 正本化 — 未着手
  - [ ] T966.3 [終盤][CI] 純粋ロジック TS の新規追加を抑止する境界チェックを `tests/checks/` へ導入 — 未着手
- [ ] T967 [終盤][Python][基盤] Pyodide 機能別アーカイブ分割・FFI ゼロコピー／リーク検知・遅延 import 予算の前提整備 — 未着手
  - [ ] T967.1 [終盤][Python] `scripts/python_archive.py` の機能別再現可能 ZIP 分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 未着手
  - [ ] T967.2 [終盤][Python] JS↔Python ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放・リーク自動検知 — 未着手
  - [ ] T967.3 [終盤][Python] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`scripts/python_facts.py` 生成物最小化 — 未着手
- [ ] T968 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/`（7 本 1,583 行）・契約スキーマ（1,364 行）・`src/models/`（1,640 行）・ビルド／CI 群の Python 統一 — 未着手
  - [ ] T968.1 [終盤][Python] `scripts/*.ts` 7 本（1,583 行）と `vite.config.ts` 前処理・タスクランナーの Python 統一 — 未着手
  - [ ] T968.2 [終盤][Python] `src/runtime/contracts/`（7 本 1,137 行）・`schemas.ts`（227 行）・`kernels/blocks/types.ts`（378 行）の Python 単一正本自動生成化 — 未着手
  - [ ] T968.3 [終盤][Python] `src/models/`（9 本 1,640 行）の Python 化と `.github/workflows/`（15 本）インラインスクリプトの `scripts/ci/` 抽出 — 未着手
- [ ] T969 [終盤][Python][重複撤去] 変換器・翻訳・トークナイザ・サンプリングの重複 TS／AS 実装撤去（計 3,638 行） — 未着手
  - [ ] T969.1 [終盤][Python] `src/runtime/convert/`（`gguf-reader.ts` 426 行・`stream-writer.ts` 635 行・`native-converter.ts` 163 行）の `src/python/convert/` 一本化 — 未着手
  - [ ] T969.2 [終盤][Python] 翻訳・トークナイザ（`translate-native.ts` 785 行・`tokenizer-{bin,bytebpe,unigram}.ts` 1,249 行・`jinja.ts` 43 行）の `src/python/engine/` 一本化 — 未着手
  - [ ] T969.3 [終盤][Python] `kernels/kernel/sample.ts`（337 行）の重複サンプリング撤去と `engine/sampler.py` 単一正本化（`argmax` / 大語彙 Top-K 抽出のみ WASM 残留） — 未着手
- [ ] T970 [終盤][Python][ランタイム] `src/runtime/forward/`（37 本 7,503 行）とチェックポイント解析の非ホットパス Python 化・ホットループ純化 — 未着手
  - [ ] T970.1 [終盤][Python] チェックポイント解析・起動制御（`checkpoint-layout.ts` 598 行・`checkpoint-dtype.ts` 213 行・`native-llama.ts` 720 行・`native-core.ts` 143 行）の Python 正本化 — 未着手
  - [ ] T970.2 [終盤][Python] `forward/` ロード時計画（`alone`・`gpufit`・`memory`・`cache`・`sizes`・`kinds`・`reasons`・`staging`・`control`・`threads` および `engine.ts`/`gpuside.ts` の初期化部）の Python 計画器分離 — 未着手
  - [ ] T970.3 [終盤][Python] 新アーキテクチャ純 JS フォールバック群（`mla.ts` 247 行・`llama4.ts` 354 行・`rwkv7.ts` 391 行・`ergo.ts` 179 行・`sparse-attn.ts` 216 行・`gated-residual.ts` 111 行・`ngram-ple.ts` 126 行 = 計 1,624 行）の Python 正本統一と `engineloop.ts` Python 駆動評価 — 未着手
- [ ] T971 [終盤][Python][Worker・ストレージ] `src/runtime/worker/`（22 本 4,443 行）・`jobs.ts`（525 行）・`src/runtime/kept/`（666 行）の制御ロジック Python 集約 — 未着手
  - [ ] T971.1 [終盤][Python] `src/runtime/kept/`（666 行）の配置・失効計画と `worker/sources.ts`（342 行）・`failure.ts`（121 行）・`updated.ts`（89 行）の Python 化 — 未着手
  - [ ] T971.2 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/{ranges,load,convert,kv-snapshot,timing,weights}.ts` の計画・状態機械 Python 化 — 未着手
  - [ ] T971.3 [終盤][Python] `src/runtime/worker.ts`（292 行）の Python RPC コントローラ（`engine/worker_rpc.py`）化と極薄グルー縮退 — 未着手
- [ ] T972 [終盤][Python][WGSL・WebGPU] `src/runtime/shaders/` WGSL 生成器（6,900 行）と `src/runtime/gpu/` 計画・ディスパッチテープの Python 正本化 — 未着手
  - [ ] T972.1 [終盤][Python] `src/runtime/shaders/` WGSL 文字列生成器（26 本約 6,900 行）の Python 移行（静的 `.wgsl` 21 本 995 行は保持）と `shaders.js` 削減 — 未着手
  - [ ] T972.2 [終盤][Python] `src/runtime/gpu/` ロード時配置・Vision パッチ・パイプライン選定・静的メタ表（`weights`・`vision`・`device`・`forms`・`tokenforms`・`start`・`block-cache`・`extensions`・`packings`・`reference` の非実行部）の Python 計画正本化 — 未着手
  - [ ] T972.3 [終盤][Python][WebGPU] 層別コマンド発行（`tokens`・`tokenrun`・`attention`・`tokenattention`・`linear`・`moe`・`convolution`・`mxfp4`）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 未着手
- [ ] T973 [終盤][Python][ベンチマーク] `src/runtime/benchmark/`（23 本 5,410 行）と `src/benchmark/`（38 本 3,155 行）の計画・検算・表整形の Python 統一 — 未着手
  - [ ] T973.1 [終盤][Python] `src/runtime/benchmark/gpu/` CPU 検算群（`check`・`layercheck`・`generatecheck`・`ternary`・`halves`）とセクション計画（`sections`・`nextgen`・`device`）の Python 集約 — 未着手
  - [ ] T973.2 [終盤][Python] `src/benchmark/tables/`（23 本約 2,100 行）とページ制御非 DOM ロジックの Python 正本化 — 未着手
  - [ ] T973.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 未着手
- [ ] T974 [終盤][Python][UI] `src/page/`（64 本 11,678 行）の非 DOM 純粋ロジックと機能パネル重複ロジックの Python 正本化 — 未着手
  - [ ] T974.1 [終盤][Python] 純粋ロジック群（`repository`・`fields`・`model`・`lines`・`parameters`・`folder`・`thought`・`choosing`・`remaining`・`markdown`・`shiki-langs`・`picker-state`・`receiver`・`settings` 等）の Python 化 — 未着手
  - [ ] T974.2 [終盤][Python] 機能パネル内の重複ビジネスロジック（`asr-panel.ts`→`engine/asr.py`、`rag-panel.ts`→`engine/rag_hybrid.py`、`structured-doc.ts`→`engine/structured_doc.py`、`support-report.ts`・`presets.ts`・`history.ts`・`branches.ts`・`openai-client.ts`・`checkpoint-transfer.ts` 非 DOM 部）の Python 委譲 — 未着手
  - [ ] T974.3 [終盤][テスト] 極薄 DOM 接着化後の UI 回帰・XSS 境界検証 — 未着手
- [ ] T975 [終盤][Python][テスト] 非ブラウザ静的検査・契約・ランタイム／カーネル参照テスト・`.sh`（41 本 3,086 行）の `pytest` 統一 — 未着手
  - [ ] T975.1 [終盤][Python] `tests/checks/`（20 本 2,978 行）・`tests/contracts/`（99 本 14,820 行）・`tests/tree.ts`・`tests/types.ts`・`tests/**/*.sh`（41 本 3,086 行）の `pytest` 統合 — 未着手
  - [ ] T975.2 [終盤][Python] `tests/runtime/`・`tests/worker/`・`tests/gpu/`・`tests/fakes/`・`tests/unchanged/` の `pytest` 移行 — 未着手
  - [ ] T975.3 [終盤][Python] `tests/bench/`（35 本 5,408 行）・`tests/kernels/`（27 本 5,762 行）・`tests/smoke/` の参照計算 Python 一本化 — 未着手
- [ ] T976 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/`）の Playwright Python 統一 — 未着手
  - [ ] T976.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 未着手
  - [ ] T976.2 [終盤][Python] `tests/browser/`（23 本 3,567 行）と `tests/page/`（3 本 1,086 行）の Playwright Python 化 — 未着手
  - [ ] T976.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 未着手
- [ ] T977 [終盤][整理][依存] 不要 npm 依存・モノレポ骨格・実験プロトタイプ・旧 TS テスト設定の最終撤去 — 未着手
  - [ ] T977.1 [終盤][整理] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）と不要開発依存の撤去・バンドル軽量化計測 — 未着手
  - [ ] T977.2 [終盤][整理] `apps/`・`packages/` スタブ・`webnn.ts`・旧 TS テスト設定（`vitest.config.ts` 等）の整理 — 未着手
  - [ ] T977.3 [終盤][検証] 最終ビルド・サイズ予算・全 CI 通過確認 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」の順で進める。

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
##### T951.1.1 [低][Python] 共通バインドグループ構成（重み・活性・uniform・KV）のレイアウト定義を Python 静的メタ表（`T969` 連携）で整理 — 状態: **未着手**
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

### T966 [終盤][Python優先][設計] 全コードベース棚卸し・Python／TS・WASM・WGSL 境界明文化と自動ゲート導入 — 状態: **未着手**
- 背景: 2026-12-11 時点の全リポジトリ棚卸し結果（`.py` 398 本 91,442 行／`.ts` 701 本 124,840 行／`.wgsl` 21 本 995 行／`.sh` 41 本 3,086 行）に基づき、「速度を犠牲にできない真の計算ホットパス（WASM SIMD128・WebGPU/WGSL 実行・1 トークン実行ループ）と極薄 DOM／Worker／OPFS 接着のみ TS、それ以外はすべて Python」という境界を明文化し、後続 `T967`〜`T977` の基準を確定する。
#### T966.1 [終盤][監査] 全 TS 701 本の残留（ホットパス／ブラウザ接着）vs Python 移行分類表を `docs/notes/python-ts-boundary.md` に確定 — 状態: **未着手**
#### T966.2 [終盤][Python] `/decide/` ロジック（`src/page/decide-runtime.ts` 315 行）の `src/python/engine/decide.py` 正本化 — 状態: **未着手**
#### T966.3 [終盤][CI] 純粋ロジック TS の新規追加を抑止する境界チェックを `tests/checks/` へ導入 — 状態: **未着手**

### T967 [終盤][Python][基盤] Pyodide 機能別アーカイブ分割・FFI ゼロコピー／リーク検知・遅延 import 予算の前提整備 — 状態: **未着手**
- 背景: 大規模な Python 正本化（`T968`〜`T976`）に先立ち、モバイル初回起動時間と低 RAM 安定性を守るための配信分割・`PyProxy` リーク防止・循環依存禁止ゲートを先行整備する（旧 `T994`〜`T996` を前提フェーズへ前倒し統合）。
#### T967.1 [終盤][Python] `scripts/python_archive.py` の機能別再現可能 ZIP 分割（`core` / `converter` / `gpu` / `benchmark` / `ui`）と Pyodide オンデマンド展開 — 状態: **未着手**
#### T967.2 [終盤][Python] JS↔Python ゼロコピー `memoryview` / `TypedArray` 橋渡しと `PyProxy` 自動解放・リーク自動検知 — 状態: **未着手**
#### T967.3 [終盤][Python] `src/python/` 遅延 import 最適化・循環依存禁止ゲート・`scripts/python_facts.py` 生成物最小化 — 状態: **未着手**

### T968 [終盤][Python][ビルド・スキーマ・カタログ] `scripts/`（7 本 1,583 行）・契約スキーマ（1,364 行）・`src/models/`（1,640 行）・ビルド／CI 群の Python 統一 — 状態: **未着手**
- 背景: ビルドツール・契約型・モデルカタログ・WASM メタ定義・CI ワークフロー（15 本）内のスクリプトは 100% 非ホットパスであり、最初に Python 単一正本へ統一することで後続タスクの保守コストを大幅に下げる（旧 `T970`・`T980`・`T984`・`T987` を統合）。
#### T968.1 [終盤][Python] `scripts/*.ts` 7 本（1,583 行）と `vite.config.ts` 前処理・タスクランナーの Python 統一 — 状態: **未着手**
#### T968.2 [終盤][Python] `src/runtime/contracts/`（7 本 1,137 行）・`schemas.ts`（227 行）・`kernels/blocks/types.ts`（378 行）の Python 単一正本自動生成化 — 状態: **未着手**
#### T968.3 [終盤][Python] `src/models/`（9 本 1,640 行）の Python 化と `.github/workflows/`（15 本）インラインスクリプトの `scripts/ci/` 抽出 — 状態: **未着手**

### T969 [終盤][Python][重複撤去] 変換器・翻訳・トークナイザ・サンプリングの重複 TS／AS 実装撤去（計 3,638 行） — 状態: **未着手**
- 背景: 変換・翻訳・トークナイザ・サンプリングは既に `src/python/` に正本があり、重複する TS／AssemblyScript 実装を撤去して単一ソースへ一本化する（旧 `T967`・`T990` を統合）。
#### T969.1 [終盤][Python] `src/runtime/convert/`（`gguf-reader.ts` 426 行・`stream-writer.ts` 635 行・`native-converter.ts` 163 行）の `src/python/convert/` 一本化 — 状態: **未着手**
#### T969.2 [終盤][Python] 翻訳・トークナイザ（`translate-native.ts` 785 行・`tokenizer-{bin,bytebpe,unigram}.ts` 1,249 行・`jinja.ts` 43 行）の `src/python/engine/` 一本化 — 状態: **未着手**
#### T969.3 [終盤][Python] `kernels/kernel/sample.ts`（337 行）の重複サンプリング撤去と `engine/sampler.py` 単一正本化（`argmax` / 大語彙 Top-K 抽出のみ WASM 残留） — 状態: **未着手**

### T970 [終盤][Python][ランタイム] `src/runtime/forward/`（37 本 7,503 行）とチェックポイント解析の非ホットパス Python 化・ホットループ純化 — 状態: **未着手**
- 背景: チェックポイント解析・ロード時メモリ／GPU 適合／スレッド分割計画・新アーキテクチャ純 JS フォールバック群（直近追加の `mla.ts`・`llama4.ts`・`rwkv7.ts` 含む）を Python 正本へ寄せ、TS 側は 1 トークン実行ホットループのみへ純化する（旧 `T968.1`〜`3`・`T983`・`T988`・`T989`・`T991` を統合）。
#### T970.1 [終盤][Python] チェックポイント解析・起動制御（`checkpoint-layout.ts` 598 行・`checkpoint-dtype.ts` 213 行・`native-llama.ts` 720 行・`native-core.ts` 143 行）の Python 正本化 — 状態: **未着手**
#### T970.2 [終盤][Python] `forward/` ロード時計画（`alone`・`gpufit`・`memory`・`cache`・`sizes`・`kinds`・`reasons`・`staging`・`control`・`threads` および `engine.ts`/`gpuside.ts` の初期化部）の Python 計画器分離 — 状態: **未着手**
#### T970.3 [終盤][Python] 新アーキテクチャ純 JS フォールバック群（`mla.ts` 247 行・`llama4.ts` 354 行・`rwkv7.ts` 391 行・`ergo.ts` 179 行・`sparse-attn.ts` 216 行・`gated-residual.ts` 111 行・`ngram-ple.ts` 126 行 = 計 1,624 行）の Python 正本統一と `engineloop.ts` Python 駆動評価 — 状態: **未着手**

### T971 [終盤][Python][Worker・ストレージ] `src/runtime/worker/`（22 本 4,443 行）・`jobs.ts`（525 行）・`src/runtime/kept/`（666 行）の制御ロジック Python 集約 — 状態: **未着手**
- 背景: OPFS/Cache のメタ管理・失効判定・HF Range 分割・ダウンロード計画・Worker ロード状態機械はすべて非ホットパスであり、Python RPC コントローラへ集約して TS 側は薄い `onmessage`/`postMessage`・OPFS/Fetch I/O 接着のみ残す（旧 `T968.4`・`T973`・`T981`・`T993` を統合）。
#### T971.1 [終盤][Python] `src/runtime/kept/`（666 行）の配置・失効計画と `worker/sources.ts`（342 行）・`failure.ts`（121 行）・`updated.ts`（89 行）の Python 化 — 状態: **未着手**
#### T971.2 [終盤][Python] `src/runtime/jobs.ts`（525 行）・`worker/{ranges,load,convert,kv-snapshot,timing,weights}.ts` の計画・状態機械 Python 化 — 状態: **未着手**
#### T971.3 [終盤][Python] `src/runtime/worker.ts`（292 行）の Python RPC コントローラ（`engine/worker_rpc.py`）化と極薄グルー縮退 — 状態: **未着手**

### T972 [終盤][Python][WGSL・WebGPU] `src/runtime/shaders/` WGSL 生成器（6,900 行）と `src/runtime/gpu/` 計画・ディスパッチテープの Python 正本化 — 状態: **未着手**
- 背景: WGSL 文字列生成・ロード時バッファ配置・Vision パッチ計画・パイプライン選定・層別ディスパッチ組立はいずれも非ホットパスであり、Python で決定論的な WGSL とディスパッチテープを生成し、TS 側は WebGPU API 呼び出しと極薄リプレイ層のみ残す（旧 `T969.1`〜`2`・`T979`・`T982`・`T992` を統合）。
#### T972.1 [終盤][Python] `src/runtime/shaders/` WGSL 文字列生成器（26 本約 6,900 行）の Python 移行（静的 `.wgsl` 21 本 995 行は保持）と `shaders.js` 削減 — 状態: **未着手**
#### T972.2 [終盤][Python] `src/runtime/gpu/` ロード時配置・Vision パッチ・パイプライン選定・静的メタ表（`weights`・`vision`・`device`・`forms`・`tokenforms`・`start`・`block-cache`・`extensions`・`packings`・`reference` の非実行部）の Python 計画正本化 — 状態: **未着手**
#### T972.3 [終盤][Python][WebGPU] 層別コマンド発行（`tokens`・`tokenrun`・`attention`・`tokenattention`・`linear`・`moe`・`convolution`・`mxfp4`）の Python ディスパッチテープ生成＋極薄 TS リプレイ層化 — 状態: **未着手**

### T973 [終盤][Python][ベンチマーク] `src/runtime/benchmark/`（23 本 5,410 行）と `src/benchmark/`（38 本 3,155 行）の計画・検算・表整形の Python 統一 — 状態: **未着手**
- 背景: GPU/CPU ベンチマークのセクション計画・CPU リファレンス検算・結果集計・表フォーマット（`src/benchmark/tables/` 23 本約 2,100 行）はすべて非ホットパスであり Python 正本へ統一する（旧 `T969.3`・`T970.3.2`・`T972` を統合）。
#### T973.1 [終盤][Python] `src/runtime/benchmark/gpu/` CPU 検算群（`check`・`layercheck`・`generatecheck`・`ternary`・`halves`）とセクション計画（`sections`・`nextgen`・`device`）の Python 集約 — 状態: **未着手**
#### T973.2 [終盤][Python] `src/benchmark/tables/`（23 本約 2,100 行）とページ制御非 DOM ロジックの Python 正本化 — 状態: **未着手**
#### T973.3 [終盤][テスト] 3 モードベンチマーク出力一致・回帰検証 — 状態: **未着手**

### T974 [終盤][Python][UI] `src/page/`（64 本 11,678 行）の非 DOM 純粋ロジックと機能パネル重複ロジックの Python 正本化 — 状態: **未着手**
- 背景: `src/page/` には DOM 描画と混在する非 DOM 純粋ロジック（ピッカー検索・ストリーム還元・設定既定値・Markdown 前処理）および直近追加パネルの重複ロジック（`asr-panel.ts` の SRT/VTT 整形、`rag-panel.ts`・`structured-doc.ts`・`support-report.ts`・`presets.ts`・`history.ts`・`branches.ts`・`openai-client.ts`・`checkpoint-transfer.ts` 等）が存在する。非 DOM 計算を `src/python/` へ寄せ、TS 側を純粋 DOM／ブラウザ API 接着層とする（旧 `T971.2.1`・`T978`・`T985` と新規パネル分を統合）。
#### T974.1 [終盤][Python] 純粋ロジック群（`repository`・`fields`・`model`・`lines`・`parameters`・`folder`・`thought`・`choosing`・`remaining`・`markdown`・`shiki-langs`・`picker-state`・`receiver`・`settings` 等）の Python 化 — 状態: **未着手**
#### T974.2 [終盤][Python] 機能パネル内の重複ビジネスロジック（`asr-panel.ts`→`engine/asr.py`、`rag-panel.ts`→`engine/rag_hybrid.py`、`structured-doc.ts`→`engine/structured_doc.py`、`support-report.ts`・`presets.ts`・`history.ts`・`branches.ts`・`openai-client.ts`・`checkpoint-transfer.ts` 非 DOM 部）の Python 委譲 — 状態: **未着手**
#### T974.3 [終盤][テスト] 極薄 DOM 接着化後の UI 回帰・XSS 境界検証 — 状態: **未着手**

### T975 [終盤][Python][テスト] 非ブラウザ静的検査・契約・ランタイム／カーネル参照テスト・`.sh`（41 本 3,086 行）の `pytest` 統一 — 状態: **未着手**
- 背景: `tests/` 内の非ブラウザ TS テスト（約 270 本・5 万行超）と `.sh` ハーネス 41 本を `pytest` 基盤へ統一し、TS テストは最小限の WASM/ブラウザ接着試験のみ残す（旧 `T971.1`・`T971.2.2`・`T974`・`T976`・`T977` を統合）。
#### T975.1 [終盤][Python] `tests/checks/`（20 本 2,978 行）・`tests/contracts/`（99 本 14,820 行）・`tests/tree.ts`・`tests/types.ts`・`tests/**/*.sh`（41 本 3,086 行）の `pytest` 統合 — 状態: **未着手**
#### T975.2 [終盤][Python] `tests/runtime/`・`tests/worker/`・`tests/gpu/`・`tests/fakes/`・`tests/unchanged/` の `pytest` 移行 — 状態: **未着手**
#### T975.3 [終盤][Python] `tests/bench/`（35 本 5,408 行）・`tests/kernels/`（27 本 5,762 行）・`tests/smoke/` の参照計算 Python 一本化 — 状態: **未着手**

### T976 [終盤][Python][E2E] ブラウザ E2E・GPU 検算ハーネス（`tests/browser/`・`tests/page/`・`tests/gpu-check/`・`tests/lib/`）の Playwright Python 統一 — 状態: **未着手**
- 背景: ブラウザ E2E と GPU 検算ハーネスを Playwright Python（`pytest-playwright`）へ統一し、テスト基盤全体を Python へ集約する（旧 `T975`）。
#### T976.1 [終盤][Python] `tests/lib/`（27 本 1,971 行）と `tests/gpu-check/`（11 本 2,517 行）の Python 統一 — 状態: **未着手**
#### T976.2 [終盤][Python] `tests/browser/`（23 本 3,567 行）と `tests/page/`（3 本 1,086 行）の Playwright Python 化 — 状態: **未着手**
#### T976.3 [終盤][CI] Playwright Python CI 切替と 3 ブラウザ回帰確認 — 状態: **未着手**

### T977 [終盤][整理][依存] 不要 npm 依存・モノレポ骨格・実験プロトタイプ・旧 TS テスト設定の最終撤去 — 状態: **未着手**
- 背景: Python 正本化完了後に不要となったランタイム／開発 npm 依存（`@huggingface/jinja`・`fflate`・`valibot`・旧 TS テスト依存等）、`apps/`・`packages/` モノレポスタブ、`webnn.ts` 実験コード、旧 TS 設定ファイルを最終整理する（旧 `T971.3`・`T986`・`T989.2` を統合）。
#### T977.1 [終盤][整理] ランタイム npm 依存（`@huggingface/jinja`・`fflate`・`valibot`）と不要開発依存の撤去・バンドル軽量化計測 — 状態: **未着手**
#### T977.2 [終盤][整理] `apps/`・`packages/` スタブ・`webnn.ts`・旧 TS テスト設定（`vitest.config.ts` 等）の整理 — 状態: **未着手**
#### T977.3 [終盤][検証] 最終ビルド・サイズ予算・全 CI 通過確認 — 状態: **未着手**

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
