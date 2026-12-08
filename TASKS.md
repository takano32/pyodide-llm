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
- [ ] T883 [高][Worker][脱Pyodide] `createNativeLlama` 本番経路結線と主要アーキテクチャ・`ByteBpeTokenizer` の純 TS 化 — 未着手
  - [ ] T883.1 [高][Worker] `worker/load.ts`・`worker/weights.ts` で `canBootNativeLlama()` 適合時に `pyodideReady()` をバイパスして本番起動＋フォールバック検証 — 未着手
  - [ ] T883.2 [高][Worker] 純 TS `ByteBpeTokenizer`（GPT-2 / Qwen2 / Qwen3 / Llama 3 バイトレベル BPE＋プリトークナイザ）実装と Python 100% パリティ検証 — 未着手
  - [ ] T883.3 [高][エンジン] `native-llama.ts` の対応アーキテクチャ拡張（Qwen2 bias・Qwen3 qk_norm/head_dim・Gemma3/4 local RoPE & GEGLU・LFM2・YaRN） — 未着手
- [ ] T884 [高][WebGPU][推論] `gpu/tokens.ts`（decode）と `gpufit.ts` への新アーキテクチャ群・MXFP4 実結線と ViT Dawn CI 編入 — 未着手
  - [ ] T884.1 [高][GPU] `gpu/tokens.ts` のトークン生成ステップへ `moePasses`・`mxfp4MatvecPass`・`sparseAttnPasses`・`gatedResidualPass`・`ergoResidualPass` をディスパッチ結線 — 未着手
  - [ ] T884.2 [高][GPU] `forward/gpufit.ts` の `extras` 判定から対応済み MoE を解除し `gpu/block.ts` の `extensions` 実ディスパッチを有効化 — 未着手
  - [ ] T884.3 [高][CI][GPU] `tests/kernels/nextgen-gpu-check.ts` へ `VIT_PATCH_EMBED`・`VIT_ATTN` の Dawn 実機パリティを追加し全 11 シェーダ自動検証化 — 未着手
- [ ] T885 [高][OPFS][MoE] `ExpertLruCache` 返却アドレス（`CachedExpertAddrs`）による実 OPFS オンデマンド MoE 推論の完全統合と OPFS クォータ管理 — 未着手
  - [ ] T885.1 [高][エンジン] `forward/ffn.ts` の `moeFfn` を `expertCache.get(l, eid)` が返す Wasm 線形メモリアドレスから直接 `matmuls` 実行するよう結線 — 未着手
  - [ ] T885.2 [高][Worker][OPFS] `worker/weights.ts` で大型 MoE ロード時に `recommendExpertSlots()`・`attachOpfsExperts()`・`prefetchLayer()` を自動有効化＋E2E 検証 — 未着手
  - [ ] T885.3 [高][OPFS] `navigator.storage.estimate()` 連動の OPFS 空き容量事前チェックと古いキャッシュモデルの LRU 自動退避導線 — 未着手
- [ ] T886 [中][CPU][WASM] `MXFP4`（OCP FP4 E2M1 + E8M0）および新アーキテクチャ演算の WASM SIMD カーネル実装 — 未着手
  - [ ] T886.1 [中][CPU] `kernels/blocks/` へ `MXFP4`（32 要素・E8M0 共有指数＋E2M1 LUT）WASM SIMD / Relaxed SIMD 行列ベクトル積カーネル実装と `jobs.ts` 登録 — 未着手
  - [ ] T886.2 [中][CPU] Sparse Attention インデクサ・Gated Residuals・Ergo Sigmoid Router のホットループ WASM SIMD 化と CPU パリティ・速度計測 — 未着手
- [ ] T887 [中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGPU オフロード実装と動画フレーム入力（`engine/video.py`）のブラウザ結線 — 未着手
  - [ ] T887.1 [中][GPU] `src/runtime/gpu/vision.ts`（スタンドアロン WebGPU ViT ランナー: パッチ投影・2D RoPE・双方向アテンション・FFN・Merger）実装 — 未着手
  - [ ] T887.2 [中][Worker] `worker/vision.ts` で WebGPU 利用可能時に `gpu/vision.ts` を自動選択し非対応端末は `engine/mmproj.py` へフォールバック＋パリティテスト — 未着手
  - [ ] T887.3 [中][UI][Worker] 動画ファイル添付（フレームサンプリング＋`generate_with_video` 結線）と進捗・キャンセル対応 — 未着手
- [ ] T888 [中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert/gguf.py`・`convert/stream.py`）の純 TS 化による完全 Pyodide ゼロ化 — 未着手
  - [ ] T888.1 [中][変換] 純 TS GGUF v3 ヘッダ／メタデータ／テンソル表パーサ（単一・分割シャード両対応）実装と Python `gguf.py` パリティ検証 — 未着手
  - [ ] T888.2 [中][変換] 純 TS ストリーミング量子化・チェックポイント書き出し（int8 / int6 / ternary / binary / llama.cpp blocks 透過配置）実装 — 未着手
  - [ ] T888.3 [中][Worker] `worker/convert.ts` で純 TS コンバータを既定経路へ切替し Pyodide を任意フォールバック（未対応形式専用）へ縮退 — 未着手
- [ ] T889 [中][脱Pyodide][翻訳] 翻訳・文書処理パイプライン（`translating.py`・`document.py`・`pretokenize.py`）の純 TS 化 — 未着手
  - [ ] T889.1 [中][翻訳] `engine/translating.py`・`engine/document.py` の段落分割・翻訳プロンプト組立・ストリーミング復元を純 TS 化し PLaMo 3 Translate を Pyodide ゼロ化 — 未着手
  - [ ] T889.2 [中][トークナイザ] `engine/pretokenize.py` の `Charsmap` / `Unigram` / `SparkClasses` / `TekkenClasses` を純 TS 化し全カタログ 237 モデルのトークナイザをカバー — 未着手
- [ ] T890 [中][UI][性能] バンドルサイズ削減（`shiki-langs` 834 kB 動的分割）と肥大モジュール分割 — 未着手
  - [ ] T890.1 [中][性能] `shiki-langs`（834 kB）の言語別オンデマンド動的 import 化（Vite 500 kB 超チャンク警告の解消と初期ロード短縮） — 未着手
  - [ ] T890.2 [中][整理] `src/page/components/ModelPicker.tsx`（945 行）をフィルタ／カード／詳細パネルへ分割 — 未着手
  - [ ] T890.3 [中][整理] `src/runtime/checkpoint-dtype.ts`（797 行）・`src/runtime/gpu/block.ts`（590 行）・`src/runtime/forward/engine.ts`（569 行）の責務分割 — 未着手
- [ ] T891 [中][型安全] TypeScript 非 null アサーション（286→150 以下）と型キャスト（202→120 以下）の第 2 段階削減 — 未着手
  - [ ] T891.1 [中][型安全] `src/runtime/gpu/{weights,reference,tokens,tokenattention,forms,start}.ts` の `!` 削減（約 55 箇所） — 未着手
  - [ ] T891.2 [中][型安全] `src/runtime/worker/{alone,convert,conduct,sources,load,runtime,timing}.ts` の `!`・`as` 削減（約 40 箇所） — 未着手
  - [ ] T891.3 [中][型安全] `src/runtime/forward/`・`src/page/` の残存 `!`・`as` 削減と `tests/types.ts` 上限（`SURE_MOST` / `CAST_MOST`）再引き下げ — 未着手
- [ ] T892 [中][CI][品質] CI の WGSL 実コンパイラ検証（`naga` CLI）導入とネイティブ起動・画像エンコードのブラウザ E2E 追加 — 未着手
  - [ ] T892.1 [中][CI] `tests.yml` の高速契約ジョブで `naga` CLI による全 18 `.wgsl`＋351 生成シェーダの厳密構文・型検証を有効化 — 未着手
  - [ ] T892.2 [中][テスト] `tests/browser/` へ Pyodide ゼロネイティブ起動と画像エンコード進捗・キャンセルの Playwright E2E テストを追加 — 未着手
  - [ ] T892.3 [中][CI] `browsers.yml`・`gpu-prompt.yml` の実行時間・フレーク監視と失敗時アーティファクト（ログ／スクリーンショット）保全強化 — 未着手
- [ ] T893 [中][UI][UX] モデルピッカー・会話画面のアクセシビリティ強化・OPFS ストレージ管理 UI・エラー復旧導線改善 — 未着手
  - [ ] T893.1 [中][UI] `ModelPicker`・コンポーザ・ステータス領域のキーボード操作・ARIA 属性・フォーカス管理の整備とテスト追加 — 未着手
  - [ ] T893.2 [中][UI][OPFS] 保存済みモデル一覧の個別削除・総使用量表示・OPFS 容量逼迫警告 UI の整備 — 未着手
  - [ ] T893.3 [中][UI] ネットワーク断・OOM・WebGPU デバイスロスト時のワンクリック再試行／CPU 自動フォールバック導線の洗練 — 未着手
- [ ] T894 [低][カタログ][運用] `catalog-links.yml` 死活異常の自動 Issue 起票・リビジョン更新支援と新世代モデル追従パイプライン整備 — 未着手
  - [ ] T894.1 [低][CI] `catalog-links.yml` で 404 / gated 化を検出した際に重複防止付きで GitHub Issue を自動起票するステップ追加 — 未着手
  - [ ] T894.2 [低][運用] HF リポジトリのリビジョン更新・SHA ピン留め・サイズ再計算を半自動化する `scripts/update_catalog_entry.ts` 整備 — 未着手
- [ ] T895 [低][計測][WebGPU] `/benchmark/` ページへの新アーキテクチャ（MoE・MXFP4・Sparse Attn・ViT）計測セクション追加 — 未着手
  - [ ] T895.1 [低][計測] `src/runtime/benchmark/` へ MXFP4・Sparse MoE・Sparse Attention・ViT の WebGPU vs CPU マイクロベンチマーク追加 — 未着手
  - [ ] T895.2 [低][UI] `/benchmark/` 結果 JSON エクスポートへ新アーキテクチャ計測値とデバイスキーを含める — 未着手
- [ ] T896 [低][運用][整理] 完了済みタスク `T872`〜`T882` の `docs/tasks/` 個別アーカイブと台帳整合チェック常設化 — 未着手
  - [ ] T896.1 [低][運用] `T872`〜`T874`・`T877`〜`T882` を `docs/tasks/Txxx.md` へアーカイブし `docs/tasks/README.md` 索引と `TASKS.md` を整理 — 未着手
  - [ ] T896.2 [低][CI] `tests/contracts/` へ未採番コミット・完了タスクアーカイブ漏れを検出する台帳自動検証を追加 — 未着手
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

### T883 [高][Worker][脱Pyodide] `createNativeLlama` 本番経路結線と主要アーキテクチャ・`ByteBpeTokenizer` の純 TS 化 — 状態: **未着手**
- 全履歴傾向（`T93`→`T350`→`T794`→`T806`→`T872`）: 純 TS 推論は起動 1.39 ms（Python 比約 47x 高速）を達成したが、`canBootNativeLlama()` は `arch === "llama"` かつ `bpe` に限定され、`worker/load.ts` の実ロード経路も未切替。カタログ 237 モデルの大多数をカバーする `ByteBpeTokenizer` と主要アーキテクチャ拡張で脱 Pyodide を本番化する。
#### T883.1 [高][Worker] `worker/load.ts`・`worker/weights.ts` で `canBootNativeLlama()` 適合時に `pyodideReady()` をバイパスして本番起動＋フォールバック検証 — 状態: **未着手**
#### T883.2 [高][Worker] 純 TS `ByteBpeTokenizer`（GPT-2 / Qwen2 / Qwen3 / Llama 3 バイトレベル BPE＋プリトークナイザ）実装と Python 100% パリティ検証 — 状態: **未着手**
#### T883.3 [高][エンジン] `native-llama.ts` の対応アーキテクチャ拡張（Qwen2 bias・Qwen3 qk_norm/head_dim・Gemma3/4 local RoPE & GEGLU・LFM2・YaRN） — 状態: **未着手**

### T884 [高][WebGPU][推論] `gpu/tokens.ts`（decode）と `gpufit.ts` への新アーキテクチャ群・MXFP4 実結線と ViT Dawn CI 編入 — 状態: **未着手**
- 全履歴傾向（`T94`→`T152`→`T232`→`T547`→`T836`〜`T845`→`T873`→`T874`→`T877`）: Prefill（`gpu/block.ts`）と 9 本の WGSL シェーダの Dawn CI 検証は完了したが、Decode（`gpu/tokens.ts`）側ディスパッチ・`gpufit.ts` の `extras` 解除・`VIT_PATCH_EMBED`/`VIT_ATTN` の Dawn 実機検証が未接続。
#### T884.1 [高][GPU] `gpu/tokens.ts` のトークン生成ステップへ `moePasses`・`mxfp4MatvecPass`・`sparseAttnPasses`・`gatedResidualPass`・`ergoResidualPass` をディスパッチ結線 — 状態: **未着手**
#### T884.2 [高][GPU] `forward/gpufit.ts` の `extras` 判定から対応済み MoE を解除し `gpu/block.ts` の `extensions` 実ディスパッチを有効化 — 状態: **未着手**
#### T884.3 [高][CI][GPU] `tests/kernels/nextgen-gpu-check.ts` へ `VIT_PATCH_EMBED`・`VIT_ATTN` の Dawn 実機パリティを追加し全 11 シェーダ自動検証化 — 状態: **未着手**

### T885 [高][OPFS][MoE] `ExpertLruCache` 返却アドレス（`CachedExpertAddrs`）による実 OPFS オンデマンド MoE 推論の完全統合と OPFS クォータ管理 — 状態: **未着手**
- 全履歴傾向（`T329`→`T840`→`T841`→`T843`→`T873.2`→`T878`）: `ExpertLruCache`・先読み・スロット推奨は実装済みだが、`moeFfn` は依然インメモリ `w1/w2/w3` を参照している。`CachedExpertAddrs` からの直接 `matmuls` 実行と OPFS 空き容量監視・LRU 退避まで繋いで 20B〜60B MoE の実用化を完結させる。
#### T885.1 [高][エンジン] `forward/ffn.ts` の `moeFfn` を `expertCache.get(l, eid)` が返す Wasm 線形メモリアドレスから直接 `matmuls` 実行するよう結線 — 状態: **未着手**
#### T885.2 [高][Worker][OPFS] `worker/weights.ts` で大型 MoE ロード時に `recommendExpertSlots()`・`attachOpfsExperts()`・`prefetchLayer()` を自動有効化＋E2E 検証 — 状態: **未着手**
#### T885.3 [高][OPFS] `navigator.storage.estimate()` 連動の OPFS 空き容量事前チェックと古いキャッシュモデルの LRU 自動退避導線 — 状態: **未着手**

### T886 [中][CPU][WASM] `MXFP4`（OCP FP4 E2M1 + E8M0）および新アーキテクチャ演算の WASM SIMD カーネル実装 — 状態: **未着手**
- 全履歴傾向（`T62`→`T98`→`T197`→`T231`→`T363`→`T845.3`→`T877`）: WebGPU 側には `MXFP4` ネイティブ展開シェーダが入ったが、CPU / WASM SIMD 側（`kernels/`）は未対応。非 WebGPU 環境（Firefox / モバイル / Safari 制限端末）でも MXFP4・Sparse Attn・Gated Residuals を高速化する。
#### T886.1 [中][CPU] `kernels/blocks/` へ `MXFP4`（32 要素・E8M0 共有指数＋E2M1 LUT）WASM SIMD / Relaxed SIMD 行列ベクトル積カーネル実装と `jobs.ts` 登録 — 状態: **未着手**
#### T886.2 [中][CPU] Sparse Attention インデクサ・Gated Residuals・Ergo Sigmoid Router のホットループ WASM SIMD 化と CPU パリティ・速度計測 — 状態: **未着手**

### T887 [中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGPU オフロード実装と動画フレーム入力（`engine/video.py`）のブラウザ結線 — 状態: **未着手**
- 全履歴傾向（`T284`→`T324`→`T698`→`T844`→`T879`）: `T879.1` で ViT エンコードの 89.5% が FFN＋Attention と特定され、`T879.2` で ViT WGSL シェーダ 2 本を整備済み。WebGPU ランナー化と既存の `engine/video.py` の UI 結線を進める。
#### T887.1 [中][GPU] `src/runtime/gpu/vision.ts`（スタンドアロン WebGPU ViT ランナー: パッチ投影・2D RoPE・双方向アテンション・FFN・Merger）実装 — 状態: **未着手**
#### T887.2 [中][Worker] `worker/vision.ts` で WebGPU 利用可能時に `gpu/vision.ts` を自動選択し非対応端末は `engine/mmproj.py` へフォールバック＋パリティテスト — 状態: **未着手**
#### T887.3 [中][UI][Worker] 動画ファイル添付（フレームサンプリング＋`generate_with_video` 結線）と進捗・キャンセル対応 — 状態: **未着手**

### T888 [中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert/gguf.py`・`convert/stream.py`）の純 TS 化による完全 Pyodide ゼロ化 — 状態: **未着手**
- 全履歴傾向（`T74`→`T105`→`T136`→`T363`→`T872`）: キャッシュ済みモデルの推論に続き、初回変換パス（`converter.zip` 159 KB＋Pyodide 読込）も純 TS 化することで、初回アクセスから完全 Pyodide ゼロ動作を実現する。
#### T888.1 [中][変換] 純 TS GGUF v3 ヘッダ／メタデータ／テンソル表パーサ（単一・分割シャード両対応）実装と Python `gguf.py` パリティ検証 — 状態: **未着手**
#### T888.2 [中][変換] 純 TS ストリーミング量子化・チェックポイント書き出し（int8 / int6 / ternary / binary / llama.cpp blocks 透過配置）実装 — 状態: **未着手**
#### T888.3 [中][Worker] `worker/convert.ts` で純 TS コンバータを既定経路へ切替し Pyodide を任意フォールバック（未対応形式専用）へ縮退 — 状態: **未着手**

### T889 [中][脱Pyodide][翻訳] 翻訳・文書処理パイプライン（`translating.py`・`document.py`・`pretokenize.py`）の純 TS 化 — 状態: **未着手**
- 全履歴傾向（`T671`→`T794`→`T872`）: PLaMo 3 Translate 等の翻訳モデル群と Unigram / Tekken / Spark 系プリトークナイザを純 TS 化し、カタログ 237 モデル全件を Pyodide ゼロ対象へ引き上げる。
#### T889.1 [中][翻訳] `engine/translating.py`・`engine/document.py` の段落分割・翻訳プロンプト組立・ストリーミング復元を純 TS 化し PLaMo 3 Translate を Pyodide ゼロ化 — 状態: **未着手**
#### T889.2 [中][トークナイザ] `engine/pretokenize.py` の `Charsmap` / `Unigram` / `SparkClasses` / `TekkenClasses` を純 TS 化し全カタログ 237 モデルのトークナイザをカバー — 状態: **未着手**

### T890 [中][UI][性能] バンドルサイズ削減（`shiki-langs` 834 kB 動的分割）と肥大モジュール分割 — 状態: **未着手**
- 全履歴傾向（`[整理]` 139 件・`[解析分割]` 19 件・`T759`・`T774`・`T775`・`T790`）: `dist/_astro/shiki-langs.js`（833.59 kB、Vite 500 kB 超警告源）と言語チャンク肥大、および 500 行超の最大ファイル群（`ModelPicker.tsx` 945 行・`checkpoint-dtype.ts` 797 行・`gpu/block.ts` 590 行・`forward/engine.ts` 569 行）を継続分割する。
#### T890.1 [中][性能] `shiki-langs`（834 kB）の言語別オンデマンド動的 import 化（Vite 500 kB 超チャンク警告の解消と初期ロード短縮） — 状態: **未着手**
#### T890.2 [中][整理] `src/page/components/ModelPicker.tsx`（945 行）をフィルタ／カード／詳細パネルへ分割 — 状態: **未着手**
#### T890.3 [中][整理] `src/runtime/checkpoint-dtype.ts`（797 行）・`src/runtime/gpu/block.ts`（590 行）・`src/runtime/forward/engine.ts`（569 行）の責務分割 — 状態: **未着手**

### T891 [中][型安全] TypeScript 非 null アサーション（286→150 以下）と型キャスト（202→120 以下）の第 2 段階削減 — 状態: **未着手**
- 全履歴傾向（`T368`→`T882`）: `T882` で `!` 315→286・`as` 213→202 に削減し `src/models/` を 0 化した。残存密集箇所の `src/runtime/gpu/`・`src/runtime/worker/`・`src/runtime/forward/`・`src/page/` を段階的に削減し `tests/types.ts` 上限をさらに引き下げる。
#### T891.1 [中][型安全] `src/runtime/gpu/{weights,reference,tokens,tokenattention,forms,start}.ts` の `!` 削減（約 55 箇所） — 状態: **未着手**
#### T891.2 [中][型安全] `src/runtime/worker/{alone,convert,conduct,sources,load,runtime,timing}.ts` の `!`・`as` 削減（約 40 箇所） — 状態: **未着手**
#### T891.3 [中][型安全] `src/runtime/forward/`・`src/page/` の残存 `!`・`as` 削減と `tests/types.ts` 上限（`SURE_MOST` / `CAST_MOST`）再引き下げ — 状態: **未着手**

### T892 [中][CI][品質] CI の WGSL 実コンパイラ検証（`naga` CLI）導入とネイティブ起動・画像エンコードのブラウザ E2E 追加 — 状態: **未着手**
- 全履歴傾向（`[遠隔試験]` 90 件・`[試験]` 32 件・`[CI]` 19 件・`T856`・`T857`・`T874`・`T875`）: `validate_wgsl.ts` は `naga` 不在時に簡易チェックへフォールバックしており、また新設した Pyodide ゼロ起動と画像エンコード進捗・キャンセルの Playwright ブラウザ E2E が未追加。
#### T892.1 [中][CI] `tests.yml` の高速契約ジョブで `naga` CLI による全 18 `.wgsl`＋351 生成シェーダの厳密構文・型検証を有効化 — 状態: **未着手**
#### T892.2 [中][テスト] `tests/browser/` へ Pyodide ゼロネイティブ起動と画像エンコード進捗・キャンセルの Playwright E2E テストを追加 — 状態: **未着手**
#### T892.3 [中][CI] `browsers.yml`・`gpu-prompt.yml` の実行時間・フレーク監視と失敗時アーティファクト（ログ／スクリーンショット）保全強化 — 状態: **未着手**

### T893 [中][UI][UX] モデルピッカー・会話画面のアクセシビリティ強化・OPFS ストレージ管理 UI・エラー復旧導線改善 — 状態: **未着手**
- 全履歴傾向（`[描画]` 30 件・`[UI]` 15 件・`src/page/` 383 回変更）: 237 モデルの探索性・キーボード操作・OPFS 保存容量の可視化と個別削除、およびネットワーク断／OOM／WebGPU ロスト時の復帰体験を底上げする。
#### T893.1 [中][UI] `ModelPicker`・コンポーザ・ステータス領域のキーボード操作・ARIA 属性・フォーカス管理の整備とテスト追加 — 状態: **未着手**
#### T893.2 [中][UI][OPFS] 保存済みモデル一覧の個別削除・総使用量表示・OPFS 容量逼迫警告 UI の整備 — 状態: **未着手**
#### T893.3 [中][UI] ネットワーク断・OOM・WebGPU デバイスロスト時のワンクリック再試行／CPU 自動フォールバック導線の洗練 — 状態: **未着手**

### T894 [低][カタログ][運用] `catalog-links.yml` 死活異常の自動 Issue 起票・リビジョン更新支援と新世代モデル追従パイプライン整備 — 状態: **未着手**
- 全履歴傾向（`[モデル]` 71 件・`[運用]` 85 件・`T855`・`T875`）: 週次 395 URL 死活監視は稼働済み。異常検出時の自動 Issue 起票とリビジョンピン留め更新スクリプトを整備し保守負荷を下げる。
#### T894.1 [低][CI] `catalog-links.yml` で 404 / gated 化を検出した際に重複防止付きで GitHub Issue を自動起票するステップ追加 — 状態: **未着手**
#### T894.2 [低][運用] HF リポジトリのリビジョン更新・SHA ピン留め・サイズ再計算を半自動化する `scripts/update_catalog_entry.ts` 整備 — 状態: **未着手**

### T895 [低][計測][WebGPU] `/benchmark/` ページへの新アーキテクチャ（MoE・MXFP4・Sparse Attn・ViT）計測セクション追加 — 状態: **未着手**
- 全履歴傾向（`[計測]` 26 件・`[計測実行]` 27 件・`src/benchmark/` 203 回変更）: 実機ベンチマーク基盤へ新世代シェーダ群を追加し、iPhone Safari / Mac / Windows 実機での最適化判断（`T876` 連携）に使えるデータを取れるようにする。
#### T895.1 [低][計測] `src/runtime/benchmark/` へ MXFP4・Sparse MoE・Sparse Attention・ViT の WebGPU vs CPU マイクロベンチマーク追加 — 状態: **未着手**
#### T895.2 [低][UI] `/benchmark/` 結果 JSON エクスポートへ新アーキテクチャ計測値とデバイスキーを含める — 状態: **未着手**

### T896 [低][運用][整理] 完了済みタスク `T872`〜`T882` の `docs/tasks/` 個別アーカイブと台帳整合チェック常設化 — 状態: **未着手**
- 全履歴傾向（`docs/tasks/` 3,999 回変更・`TASKS.md` 1,200 回変更・`T858`〜`T871`）: 全履歴 100% 採番の運用規律を維持するため、完了済みタスク群の個別アーカイブと未採番・アーカイブ漏れの自動検知を常設化する。
#### T896.1 [低][運用] `T872`〜`T874`・`T877`〜`T882` を `docs/tasks/Txxx.md` へアーカイブし `docs/tasks/README.md` 索引と `TASKS.md` を整理 — 状態: **未着手**
#### T896.2 [低][CI] `tests/contracts/` へ未採番コミット・完了タスクアーカイブ漏れを検出する台帳自動検証を追加 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
