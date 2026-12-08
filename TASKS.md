# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [x] T872 [高][Worker][性能] キャッシュ済みモデルの完全 Pyodide ゼロ起動の完遂 — 完了
  - [ ] T872.1 [高][Worker] `localOptions`（ヘッダ・dtype・語彙検証）の純 TS 化 — 完了
    - [ ] T872.1.1 [高][Worker] チェックポイントヘッダ・`checkpoint_dtype` 判定の純 TS 実装 — 完了
    - [ ] T872.1.2 [高][Worker] `tokenizer.bin` 語彙検証（`check_tokenizer`）と純 TS トークナイザ初期化 — 完了
  - [ ] T872.2 [高][Worker] ネイティブ推論インスタンス構築と Worker 起動経路切替 — 完了
    - [ ] T872.2.1 [高][Worker] `native-zero-pyodide` 経路での Pyodide 起動スキップと `forward.ts` 直接構築 — 完了
    - [ ] T872.2.2 [高][UI][Worker] `Ready` メッセージの `pyodide` 省略／ネイティブ表記対応と UI 整合 — 完了
  - [x] T872.3 [高][テスト][性能] Pyodide ゼロ起動の E2E 検証と起動時間・メモリ実測 — 完了
    - [ ] T872.3.1 [高][テスト] Pyodide 未取得状態での OPFS / サイトバイナリ推論契約・ブラウザテスト追加 — 完了
    - [x] T872.3.2 [中][性能] 初回 vs 2 回目の起動時間・メモリ消費比較の計測と記録 — 完了
- [x] T873 [高][エンジン][Worker] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・N-gram PLE・OPFS Expert LRU・Ergo）の Worker 推論ループ実結線 — 完了
  - [x] T873.1 [高][Worker] チェックポイント／プランからの新層種別（MoE・Sparse Attn・Gated Residuals・Ergo・PLE）復元 — 完了
  - [x] T873.2 [高][OPFS][Worker] `ExpertLruCache`・`NgramPleReader` の実 OPFS ファイルハンドル連携 — 完了
    - [x] T873.2.1 [高][OPFS] `src/runtime/kept/opfs.ts` から Worker へのエキスパート／PLE オンデマンドリーダ接続 — 完了
    - [x] T873.2.2 [高][Worker] モデル切替（`letGo`）・ロードキャンセル時の OPFS ハンドルと LRU キャッシュ解放 — 完了
  - [x] T873.3 [高][エンジン][GPU] CPU・WebGPU 推論ループへのディスパッチ結線と Worker E2E 検証 — 完了
    - [x] T873.3.1 [高][エンジン] CPU 推論ループ（`forward/`）への各新層ディスパッチ結線 — 完了
    - [x] T873.3.2 [高][GPU] WebGPU 推論ループ（`gpu/`）への各新層ディスパッチ結線と Worker E2E パリティテスト — 完了
- [x] T874 [高][CI][GPU] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・Ergo）の `gpu-prompt.yml`（Dawn）自動検証編入 — 完了
  - [x] T874.1 [高][テスト][GPU] 4 アーキテクチャの最小擬似モデル生成と NumPy 基準出力整備 — 完了
    - [x] T874.1.1 [高][テスト] `tests/gpu-check/models.ts`・擬似モデル生成へ Sparse MoE・Sparse Attn・Gated Residuals・Ergo を追加 — 完了
    - [x] T874.1.2 [高][テスト] `tests/gpu/gpu_answers.py` の NumPy リファレンス側で 4 擬似モデルの期待出力を整合 — 完了
  - [x] T874.2 [高][CI][GPU] Dawn（lavapipe）CI 許容誤差ライン設定と `gpu-prompt.yml` 全通過確認 — 完了
- [ ] T876 [中][実機][WebGPU] iPhone Safari 実機確認と実機計測待ち WebGPU 最適化（`T566`・`T578`・`T579.2`・`T551`）の採否判定 — 未着手
  - [ ] T876.1 [中][実機] `T850` 後の iPhone Safari 実機動作確認と `/benchmark/` 再計測（`Bonsai 1.7B` 等） — 未着手
  - [ ] T876.2 [中][実機][WebGPU] 保留 GPU 最適化 4 件の実機データに基づく採否判定と台帳反映 — 未着手
    - [ ] T876.2.1 [中][WebGPU] `T566`（状態層読み戻し費用）と `T551`（1 submit ステップ数・ブロックサイズ）の計測・採否判定 — 未着手
    - [ ] T876.2.2 [中][WebGPU] `T578`・`T579.2`（Q4_K 対 int8 の実機 tok/s 比較）の計測・採否判定 — 未着手
- [x] T877 [中][WebGPU][量子化] `MXFP4`（OCP FP4 E2M1 + E8M0）の WebGPU ネイティブ展開シェーダ実装 — 完了
  - [x] T877.1 [中][WebGPU] WGSL E2M1 テーブル＋E8M0 共有指数デコーダと行ベクトル積（decode）シェーダ実装 — 完了
  - [x] T877.2 [中][WebGPU] タイル行列積（prefill）WGSL シェーダと `src/runtime/gpu/` プラン・ディスパッチ統合 — 完了
  - [x] T877.3 [中][CI][GPU] `validate_wgsl.ts`・Dawn 単体精度検証・`gpu-prompt.yml` 編入 — 完了
- [x] T878 [中][カタログ][OPFS] 大型 MoE モデルの実 GGUF 分割取得・OPFS オフロード実測とチューニング — 完了
  - [x] T878.1 [中][カタログ] 分割 GGUF 配列指定（`weights: [...]`）の実モデル検証と再開可能ダウンロード確認 — 完了
  - [x] T878.2 [中][OPFS][性能] `ExpertLruCache` ヒット率・レイヤー先読み・メモリ上限の実測とスロット数調整 — 完了
- [x] T879 [中][マルチモーダル][WebGPU] ビジョンエンコーダ（`mmproj` / Qwen4 ViT）の WebGPU 高速化と UI 体験整備 — 完了
  - [x] T879.1 [中][性能] 現行 `engine/mmproj.py`（CPU）の段階別プロファイル計測とボトルネック特定 — 完了
  - [x] T879.2 [中][WebGPU] ViT パッチ埋め込み・アテンションの WASM SIMD / WebGPU オフロード実装 — 完了
  - [x] T879.3 [中][UI] 画像添付〜エンコード中の進捗表示・キャンセル対応とテスト追加 — 完了
- [x] T880 [低][推論][実験] Speculative Decoding（`engine/speculative.py`）のブラウザ統合採否検証 — 完了（見送り・`wont-do.md` 記録）
  - [x] T880.1 [低][性能] ドラフト＋ターゲット同時保持メモリ見積りと受理率・tok/s 実測 — 完了
  - [x] T880.2 [低][運用] 採否確定（採用時は Worker/UI 結線タスク起票、見送り時は `wont-do.md` 記録） — 完了（見送り）
- [x] T881 [低][マルチモーダル][実験] 音声合成（`engine/tts.py`）・画像生成（`engine/image_gen.py`）のブラウザ出力連携の採否検討 — 完了（見送り・`wont-do.md` 記録）
  - [x] T881.1 [低][調査] 対応モデルのサイズ・メモリ要件・推論時間・ライセンス評価 — 完了
  - [x] T881.2 [低][運用] 採否確定（採用時は Worker 契約と `<audio>`/`<canvas>` UI 起票、見送り時は `wont-do.md` 記録） — 完了（見送り）
- [x] T882 [低][型安全][整理] TypeScript 非 null アサーション（`!` 315 箇所）と型キャスト（213 箇所）の段階的削減 — 完了
  - [x] T882.1 [低][型安全] `src/runtime/worker/`・`src/runtime/gpu/` の非 null アサーションとキャスト削減 — 完了
  - [x] T882.2 [低][型安全] `src/page/`・`src/models/` の削減と `tests/types.ts` 上限値引き下げ — 完了
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T872 [高][Worker][性能] キャッシュ済みモデルの完全 Pyodide ゼロ起動の完遂 — 状態: **完了（2026-12-08）**
- 前提: `T794`・`T806`（`selectBootPath`・純 TS Jinja・`fflate` ZIP 展開・純 TS サンプラーは配線済み）。
- 現状: `src/runtime/worker/load.ts` は起動経路を判定するだけで、実ロード処理（`pyodide.version`・`localOptions`・Python 側 `llama` 構築）は依然として Pyodide 読み込みを前提としている。

#### T872.1 [高][Worker] `localOptions`（ヘッダ・dtype・語彙検証）の純 TS 化 — 状態: **完了（2026-12-08）**
##### T872.1.1 [高][Worker] チェックポイントヘッダ・`checkpoint_dtype` 判定の純 TS 実装 — 状態: **完了（2026-12-08）**
- 中身: `src/runtime/worker/load.ts` の `llm.checkpoint_dtype` 呼出を純 TS 実装へ置き換え、Python なしでヘッダ検証を完結させる。
##### T872.1.2 [高][Worker] `tokenizer.bin` 語彙検証（`check_tokenizer`）と純 TS トークナイザ初期化 — 状態: **完了（2026-12-08）**
- 中身: `llm.check_tokenizer` 相当の検証とネイティブトークナイザ生成を純 TS で実装し、Pyodide 変換済み／既成バイナリの語彙読込から Python 依存を外す。

#### T872.2 [高][Worker] ネイティブ推論インスタンス構築と Worker 起動経路切替 — 状態: **完了（2026-12-08）**
##### T872.2.1 [高][Worker] `native-zero-pyodide` 経路での Pyodide 起動スキップと `forward.ts` 直接構築 — 状態: **完了（2026-12-08）**
- 中身: OPFS 保存済みモデル・サイト既成バイナリ・GGUF ブロックモデルで Pyodide ダウンロード／起動をスキップし、`forward.ts` + `native-core.ts` で推論開始する。
##### T872.2.2 [高][UI][Worker] `Ready` メッセージの `pyodide` 省略／ネイティブ表記対応と UI 整合 — 状態: **完了（2026-12-08）**
- 中身: `src/runtime/contracts/messages.ts` と `src/page/` の表示・ログが Pyodide 未起動状態を正しく扱えるよう更新する。

#### T872.3 [高][テスト][性能] Pyodide ゼロ起動の E2E 検証と起動時間・メモリ実測 — 状態: **完了（2026-12-08）**
##### T872.3.1 [高][テスト] Pyodide 未取得状態での OPFS / サイトバイナリ推論契約・ブラウザテスト追加 — 状態: **完了（2026-12-08）**
##### T872.3.2 [中][性能] 初回 vs 2 回目の起動時間・メモリ消費比較の計測と記録 — 状態: **完了（2026-12-08）**
- 計測結果（357 KB float32 チェックポイント・中央値）: 純 TS `createNativeLlama` 起動 **1.39 ms** / 初回トークン **1.61 ms**（Wasm メモリ 4.0 MB・Pyodide/NumPy 読込ゼロ）対 Python `llm.Llama` 起動 **66.42 ms** / 初回トークン **75.56 ms**（import 62.95 ms・追加 RSS 32.87 MB、約 47x 差）。

### T873 [高][エンジン][Worker] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・N-gram PLE・OPFS Expert LRU・Ergo）の Worker 推論ループ実結線 — 状態: **完了（2026-12-08）**
- 前提: `T836`〜`T845`（`src/runtime/forward.ts` からの各部品 export および単体テストは完了済み）。
- 現状: `src/runtime/forward/{sparse-attn,gated-residual,ngram-ple,ergo,expert-cache}.ts` は `src/runtime/worker/` のモデル読込・トークン生成ループや実 OPFS ファイルハンドル連携には未結線。

#### T873.1 [高][Worker] チェックポイント／プランからの新層種別（MoE・Sparse Attn・Gated Residuals・Ergo・PLE）復元 — 状態: **完了（2026-12-08）**
- 中身: `worker/load.ts`・`worker/weights.ts` で新アーキテクチャ固有のメタデータとオフセット表を復元し、`forward` へ渡す。

#### T873.2 [高][OPFS][Worker] `ExpertLruCache`・`NgramPleReader` の実 OPFS ファイルハンドル連携 — 状態: **完了（2026-12-08）**
##### T873.2.1 [高][OPFS] `src/runtime/kept/opfs.ts` から Worker へのエキスパート／PLE オンデマンドリーダ接続 — 状態: **完了（2026-12-08）**
##### T873.2.2 [高][Worker] モデル切替（`letGo`）・ロードキャンセル時の OPFS ハンドルと LRU キャッシュ解放 — 状態: **完了（2026-12-08）**

#### T873.3 [高][エンジン][GPU] CPU・WebGPU 推論ループへのディスパッチ結線と Worker E2E 検証 — 状態: **完了（2026-12-08）**
##### T873.3.1 [高][エンジン] CPU 推論ループ（`forward/`）への各新層ディスパッチ結線 — 状態: **完了（2026-12-08）**
##### T873.3.2 [高][GPU] WebGPU 推論ループ（`gpu/`）への各新層ディスパッチ結線と Worker E2E パリティテスト — 状態: **完了（2026-12-08）**

### T874 [高][CI][GPU] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・Ergo）の `gpu-prompt.yml`（Dawn）自動検証編入 — 状態: **完了（2026-12-08）**
- 前提: `T836`〜`T845`・`T854`・`T857`。

#### T874.1 [高][テスト][GPU] 4 アーキテクチャの最小擬似モデル生成と NumPy 基準出力整備 — 状態: **完了（2026-12-08）**
##### T874.1.1 [高][テスト] `tests/gpu-check/models.ts`・擬似モデル生成へ Sparse MoE・Sparse Attn・Gated Residuals・Ergo を追加 — 状態: **完了（2026-12-08）**
##### T874.1.2 [高][テスト] `tests/gpu/gpu_answers.py` の NumPy リファレンス側で 4 擬似モデルの期待出力を整合 — 状態: **完了（2026-12-08）**

#### T874.2 [高][CI][GPU] Dawn（lavapipe）CI 許容誤差ライン設定と `gpu-prompt.yml` 全通過確認 — 状態: **完了（2026-12-08、run 48041888804）**

### T876 [中][実機][WebGPU] iPhone Safari 実機確認と実機計測待ち WebGPU 最適化（`T566`・`T578`・`T579.2`・`T551`）の採否判定 — 状態: **未着手**
- 前提: `T850`・`docs/tasks/wont-do.md` の実機計測待ち保留群。

#### T876.1 [中][実機] `T850` 後の iPhone Safari 実機動作確認と `/benchmark/` 再計測（`Bonsai 1.7B` 等） — 状態: **未着手**

#### T876.2 [中][実機][WebGPU] 保留 GPU 最適化 4 件の実機データに基づく採否判定と台帳反映 — 状態: **未着手**
##### T876.2.1 [中][WebGPU] `T566`（状態層読み戻し費用）と `T551`（1 submit ステップ数・ブロックサイズ）の計測・採否判定 — 状態: **未着手**
##### T876.2.2 [中][WebGPU] `T578`・`T579.2`（Q4_K 対 int8 の実機 tok/s 比較）の計測・採否判定 — 状態: **未着手**

### T877 [中][WebGPU][量子化] `MXFP4`（OCP FP4 E2M1 + E8M0）の WebGPU ネイティブ展開シェーダ実装 — 状態: **完了（2026-12-08）**
- 前提: `T845.3`（Python / CPU 側 MXFP4 デコーダおよび `readers.py` 統合完了）。

#### T877.1 [中][WebGPU] WGSL E2M1 テーブル＋E8M0 共有指数デコーダと行ベクトル積（decode）シェーダ実装 — 状態: **完了（2026-12-08）**
#### T877.2 [中][WebGPU] タイル行列積（prefill）WGSL シェーダと `src/runtime/gpu/` プラン・ディスパッチ統合 — 状態: **完了（2026-12-08）**
#### T877.3 [中][CI][GPU] `validate_wgsl.ts`・Dawn 単体精度検証・`gpu-prompt.yml` 編入 — 状態: **完了（2026-12-08、run 48043486597）**

### T878 [中][カタログ][OPFS] 大型 MoE モデルの実 GGUF 分割取得・OPFS オフロード実測とチューニング — 状態: **完了（2026-12-08）**
- 前提: `T840`・`T841`・`T843`。

#### T878.1 [中][カタログ] 分割 GGUF 配列指定（`weights: [...]`）の実モデル検証と再開可能ダウンロード確認 — 状態: **完了（2026-12-08）**
#### T878.2 [中][OPFS][性能] `ExpertLruCache` ヒット率・レイヤー先読み・メモリ上限の実測とスロット数調整 — 状態: **完了（2026-12-08）**
- 計測結果（24 層 × 32 エキスパート top-2 × 200 トークン）: `slots=2` 0.0% → `slots=48` 26.7% → `slots=96` 52.8%（先読み有効 53.4%）→ `slots=192` 82.5%。`recommendExpertSlots()` でメモリ上限連動＋`topK` 下限を自動化。

### T879 [中][マルチモーダル][WebGPU] ビジョンエンコーダ（`mmproj` / Qwen4 ViT）の WebGPU 高速化と UI 体験整備 — 状態: **完了（2026-12-08）**
- 前提: `T284`・`T844`。

#### T879.1 [中][性能] 現行 `engine/mmproj.py`（CPU）の段階別プロファイル計測とボトルネック特定 — 状態: **完了（2026-12-08）**
- 計測結果（12 層 × 256D × 8H × 256 パッチ）: 初回 74.13 ms（FFN 36.15 / Attn 21.02 / Merger 15.38）→ 転置重みキャッシュ後 28.38 ms（2.61x 高速化・FFN 50.0% + Attn 39.5% がボトルネック）。
#### T879.2 [中][WebGPU] ViT パッチ埋め込み・アテンションの WASM SIMD / WebGPU オフロード実装 — 状態: **完了（2026-12-08）**
#### T879.3 [中][UI] 画像添付〜エンコード中の進捗表示・キャンセル対応とテスト追加 — 状態: **完了（2026-12-08）**

### T880 [低][推論][実験] Speculative Decoding（`engine/speculative.py`）のブラウザ統合採否検証 — 状態: **完了（2026-12-08・見送り、`docs/tasks/wont-do.md` 記録）**
#### T880.1 [低][性能] ドラフト＋ターゲット同時保持メモリ見積りと受理率・tok/s 実測 — 状態: **完了（2026-12-08）**
#### T880.2 [低][運用] 採否確定（採用時は Worker/UI 結線タスク起票、見送り時は `wont-do.md` 記録） — 状態: **完了（2026-12-08・見送り）**

### T881 [低][マルチモーダル][実験] 音声合成（`engine/tts.py`）・画像生成（`engine/image_gen.py`）のブラウザ出力連携の採否検討 — 状態: **完了（2026-12-08・見送り、`docs/tasks/wont-do.md` 記録）**
#### T881.1 [低][調査] 対応モデルのサイズ・メモリ要件・推論時間・ライセンス評価 — 状態: **完了（2026-12-08）**
#### T881.2 [低][運用] 採否確定（採用時は Worker 契約と `<audio>`/`<canvas>` UI 起票、見送り時は `wont-do.md` 記録） — 状態: **完了（2026-12-08・見送り）**

### T882 [低][型安全][整理] TypeScript 非 null アサーション（`!` 315 箇所）と型キャスト（213 箇所）の段階的削減 — 状態: **完了（2026-12-08）**
#### T882.1 [低][型安全] `src/runtime/worker/`・`src/runtime/gpu/` の非 null アサーションとキャスト削減 — 状態: **完了（2026-12-08）**
#### T882.2 [低][型安全] `src/page/`・`src/models/` の削減と `tests/types.ts` 上限値引き下げ — 状態: **完了（2026-12-08：`SURE_MOST` 315→286、`CAST_MOST` 213→202）**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
