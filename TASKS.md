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
- [x] T883 [高][Worker][脱Pyodide] `createNativeLlama` 本番経路結線と主要アーキテクチャ・`ByteBpeTokenizer` の純 TS 化 — 完了
  - [x] T883.1 [高][Worker] `worker/load.ts`・`worker/weights.ts` で `canBootNativeLlama()` 適合時に `pyodideReady()` をバイパスして本番起動＋フォールバック検証 — 完了
    - [x] T883.1.1 [高][Worker] `worker/load.ts` のキャッシュ済みモデル・既成バイナリ経路で `canBootNativeLlama()` 適合時に `pyodideReady()` を呼ばず `createNativeLlama()` を起動する分岐結線 — 完了
    - [x] T883.1.2 [高][テスト] Pyodide 未初期化状態で `load`→`generate`→`letGo` と非対応モデル時の Pyodide 自動フォールバックを検証する契約テスト追加 — 完了
  - [x] T883.2 [高][Worker] 純 TS `ByteBpeTokenizer`（GPT-2 / Qwen2 / Qwen3 / Llama 3 バイトレベル BPE＋プリトークナイザ）実装と Python 100% パリティ検証 — 完了
    - [x] T883.2.1 [高][Worker] `src/runtime/tokenizer-bytebpe.ts` に GPT-2 バイト表・マージ優先度・特殊トークン分割・正規表現プリトークナイザを実装 — 完了
    - [x] T883.2.2 [高][テスト] 日本語・絵文字・コード片を含むコーパスで Python `engine/tokenizer.py` との 100% トークン ID 一致テストを追加 — 完了
  - [x] T883.3 [高][エンジン] `native-llama.ts` の対応アーキテクチャ拡張（Qwen2 bias・Qwen3 qk_norm/head_dim・Gemma3/4 local RoPE & GEGLU・LFM2・YaRN） — 完了
    - [x] T883.3.1 [高][エンジン] `buildNativeLlamaPlan()` に Qwen2/3・Gemma3/4・LFM2 の層メタデータ・局所 RoPE テーブル・YaRN スケーリング生成を追加 — 完了
    - [x] T883.3.2 [高][テスト] Qwen2・Qwen3・Gemma3・LFM2 合成チェックポイントで Python `forward_plan()` との完全キー／値パリティ検証 — 完了
- [x] T884 [高][WebGPU][推論] `gpu/tokens.ts`（decode）と `gpufit.ts` への新アーキテクチャ群・MXFP4 実結線と ViT Dawn CI 編入 — 完了
  - [x] T884.1 [高][GPU] `gpu/tokens.ts` のトークン生成ステップへ `moePasses`・`mxfp4MatvecPass`・`sparseAttnPasses`・`gatedResidualPass`・`ergoResidualPass` をディスパッチ結線 — 完了
    - [x] T884.1.1 [高][GPU] `gpu/tokens.ts` の層ループへ MoE（`dense_layers` 分岐含む）と MXFP4 行ベクトル積のトークンステップディスパッチを結線 — 完了
    - [x] T884.1.2 [高][GPU] `gpu/tokens.ts` へ Sparse Attention・Gated Residuals・Ergo per-dim residual のトークンステップディスパッチを結線＋モック GPU テスト — 完了
  - [x] T884.2 [高][GPU] `forward/gpufit.ts` の `extras` 判定から対応済み MoE を解除し `gpu/block.ts` の `extensions` 実ディスパッチを有効化 — 完了
    - [x] T884.2.1 [高][GPU] `forward/gpufit.ts` で対応済み MoE・Sparse Attn・Gated Residuals の GPU 適合条件を精査し `extras` 除外を段階解除 — 完了
    - [x] T884.2.2 [高][GPU] `gpu/block.ts` の `void extensions` を実バッファ存在時の `sparseAttnPasses` / `gatedResidualPass` / `ergoResidualPass` ディスパッチへ置換 — 完了
  - [x] T884.3 [高][CI][GPU] `tests/kernels/nextgen-gpu-check.ts` へ `VIT_PATCH_EMBED`・`VIT_ATTN` の Dawn 実機パリティを追加し全 11 シェーダ自動検証化 — 完了
    - [x] T884.3.1 [高][テスト] `tests/gpu/gpu_answers.py` に `vit_patch_embed`・`vit_attn` の NumPy リファレンスを追加し `nextgen-gpu-check.ts` へ統合 — 完了
    - [x] T884.3.2 [高][CI] `gpu-prompt.yml` の Dawn ジョブで全 11 シェーダ（MoE・Ergo・Sparse Attn・Gated Residuals・MXFP4・ViT）の通過を確認 — 完了
- [x] T885 [高][OPFS][MoE] `ExpertLruCache` 返却アドレス（`CachedExpertAddrs`）による実 OPFS オンデマンド MoE 推論の完全統合と OPFS クォータ管理 — 完了
  - [x] T885.1 [高][エンジン] `forward/ffn.ts` の `moeFfn` を `expertCache.get(l, eid)` が返す Wasm 線形メモリアドレスから直接 `matmuls` 実行するよう結線 — 完了
    - [x] T885.1.1 [高][エンジン] `forward/ffn.ts` に `CachedExpertAddrs`（`w1/w2/w3`＋scales）を `Held` 互換ビューとして渡す軽量アダプタを実装し直接 `matmuls` 実行 — 完了
    - [x] T885.1.2 [高][テスト] 重み本体を Wasm メモリに置かず OPFS 模擬リーダのみから推論しインメモリ版と `1e-5` 以内一致する E2E テストを追加 — 完了
  - [x] T885.2 [高][Worker][OPFS] `worker/weights.ts` で大型 MoE ロード時に `recommendExpertSlots()`・`attachOpfsExperts()`・`prefetchLayer()` を自動有効化＋E2E 検証 — 完了
    - [x] T885.2.1 [高][Worker] `worker/weights.ts` でチェックポイントサイズと `deviceMemory` からオンデマンド MoE オフロード要否と推奨スロット数を自動算出 — 完了
    - [x] T885.2.2 [高][エンジン] `engineloop.ts` の層 `l` 実行中に層 `l+1` のホットエキスパートを `prefetchLayer()` で先読みするフックを結線 — 完了
  - [x] T885.3 [高][OPFS] `navigator.storage.estimate()` 連動の OPFS 空き容量事前チェックと古いキャッシュモデルの LRU 自動退避導線 — 完了
    - [x] T885.3.1 [高][OPFS] `src/runtime/kept/opfs.ts` に空き容量見積り・不足時エラーメッセージ整形・最終利用時刻ベースの退避候補算出を追加 — 完了
    - [x] T885.3.2 [高][テスト] 容量不足・自動退避・退避後リトライの単体コントラクトテストを追加 — 完了
- [x] T886 [中][CPU][WASM] `MXFP4`（OCP FP4 E2M1 + E8M0）および新アーキテクチャ演算の WASM SIMD カーネル実装 — 完了
  - [x] T886.1 [中][CPU] `kernels/blocks/` へ `MXFP4`（32 要素・E8M0 共有指数＋E2M1 LUT）WASM SIMD / Relaxed SIMD 行列ベクトル積カーネル実装と `jobs.ts` 登録 — 完了
    - [x] T886.1.1 [中][CPU] `kernels/blocks/` に E2M1 16 要素 SIMD シャッフル展開＋E8M0 ビットシフトスケーリングの `matmul_mxfp4` を実装し `build.py` へ編入 — 完了
    - [x] T886.1.2 [中][テスト] `jobs.ts` 登録・`tests/kernels/` パリティ検証（NumPy `convert/mxfp4.py` 対比 `1e-5` 以内）と `kernel-registry-check` 通過 — 完了
  - [x] T886.2 [中][CPU] Sparse Attention インデクサ・Gated Residuals・Ergo Sigmoid Router のホットループ WASM SIMD 化と CPU パリティ・速度計測 — 完了
    - [x] T886.2.1 [中][CPU] `kernels/kernel/` にブロック平均・スコア内積・4 ストリーム混合の SIMD ヘルパを追加 — 完了
    - [x] T886.2.2 [中][性能] JS ループ版対 WASM SIMD 版のマイクロベンチマーク比較と回帰テスト追加 — 完了
- [x] T887 [中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGPU オフロード実装と動画フレーム入力（`engine/video.py`）のブラウザ結線 — 完了
  - [x] T887.1 [中][GPU] `src/runtime/gpu/vision.ts`（スタンドアロン WebGPU ViT ランナー: パッチ投影・2D RoPE・双方向アテンション・FFN・Merger）実装 — 完了
    - [x] T887.1.1 [中][GPU] `src/runtime/gpu/vision.ts` に mmproj テンソル転送・`VIT_PATCH_EMBED`・`VIT_ATTN`・LayerNorm/GELU/FFN パイプライン実行を実装 — 完了
    - [x] T887.1.2 [中][GPU] 2x2 Spatial Merger MLP 出力読み戻しと層別進捗コールバック・`AbortSignal` キャンセル対応を実装 — 完了
  - [x] T887.2 [中][Worker] `worker/vision.ts` で WebGPU 利用可能時に `gpu/vision.ts` を自動選択し非対応端末は `engine/mmproj.py` へフォールバック＋パリティテスト — 完了
    - [x] T887.2.1 [中][Worker] `worker/vision.ts` に WebGPU ViT 優先分岐とデバイスロスト／未対応時の `mmproj.py` フォールバックを結線 — 完了
    - [x] T887.2.2 [中][テスト] 合成 ViT で WebGPU（モック／Dawn）対 `mmproj.py` の埋め込みパリティテストを追加 — 完了
  - [x] T887.3 [中][UI][Worker] 動画ファイル添付（フレームサンプリング＋`generate_with_video` 結線）と進捗・キャンセル対応 — 完了
    - [x] T887.3.1 [中][UI] `src/page/image.ts` を動画ファイル（MP4/WebM）対応へ拡張し `<video>`＋`<canvas>` で最大 `max_frames` 枚の RGBA フレームを抽出 — 完了
    - [x] T887.3.2 [中][Worker] `worker/vision.ts` に `videoGenerate()`（`engine.mmproj.generate_with_video` 呼出＋フレーム別進捗・キャンセル）を追加 — 完了
- [x] T888 [中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert/gguf.py`・`convert/stream.py`）の純 TS 化による完全 Pyodide ゼロ化 — 完了
  - [x] T888.1 [中][変換] 純 TS GGUF v3 ヘッダ／メタデータ／テンソル表パーサ（単一・分割シャード両対応）実装と Python `gguf.py` パリティ検証 — 完了
    - [x] T888.1.1 [中][変換] `src/runtime/convert/gguf-reader.ts` に GGUF v2/v3 バイナリヘッダ・KV メタデータ・テンソル情報・分割シャード結合を実装 — 完了
    - [x] T888.1.2 [中][テスト] 実 GGUF フィクスチャと分割 GGUF で Python `convert/gguf.py` との 100% パリティテストを追加 — 完了
  - [x] T888.2 [中][変換] 純 TS ストリーミング量子化・チェックポイント書き出し（int8 / int6 / ternary / binary / llama.cpp blocks 透過配置）実装 — 完了
    - [x] T888.2.1 [中][変換] `src/runtime/convert/stream-writer.ts` にチャンク単位の int8/int6 量子化と llama.cpp ブロック透過コピーを実装 — 完了
    - [x] T888.2.2 [中][テスト] 合成モデルで Python `convert/stream.py` 出力との bit-for-bit 比較テストを追加 — 完了
  - [x] T888.3 [中][Worker] `worker/convert.ts` で純 TS コンバータを既定経路へ切替し Pyodide を任意フォールバック（未対応形式専用）へ縮退 — 完了
    - [x] T888.3.1 [中][Worker] `worker/convert.ts` へ純 TS 変換優先ルート＋OPFS 途中再開対応を結線 — 完了
    - [x] T888.3.2 [中][性能] 初回アクセス（未キャッシュ GGUF）の Pyodide あり対ゼロ起動時間・転送量比較を計測・記録（2 シャード合成 GGUF: 純 TS 2.51 ms / ソース 40.0 KiB 対 Python 91.6 ms / `converter.zip` 155.1 KiB + `engine.zip` 177.9 KiB + Pyodide WASM/NumPy） — 完了
- [x] T889 [中][脱Pyodide][翻訳] 翻訳・文書処理パイプライン（`translating.py`・`document.py`・`pretokenize.py`）の純 TS 化 — 完了
  - [x] T889.1 [中][翻訳] `engine/translating.py`・`engine/document.py` の段落分割・翻訳プロンプト組立・ストリーミング復元を純 TS 化し PLaMo 3 Translate を Pyodide ゼロ化 — 完了
    - [x] T889.1.1 [中][翻訳] `src/runtime/translate-native.ts` に段落チャンク分割・PLaMo 3 翻訳テンプレート・出力ストリーム結合を実装 — 完了
    - [x] T889.1.2 [中][テスト] Python `engine/translating.py`・`document.py` の既存テストケース全件に対する TS パリティテストを追加 — 完了
  - [x] T889.2 [中][トークナイザ] `engine/pretokenize.py` の `Charsmap` / `Unigram` / `SparkClasses` / `TekkenClasses` を純 TS 化し全カタログ 237 モデルのトークナイザをカバー — 完了
    - [x] T889.2.1 [中][トークナイザ] `src/runtime/tokenizer-unigram.ts` に Viterbi 最適分割・Charsmap 正規化・Spark/Tekken 文字クラス分割を実装 — 完了
    - [x] T889.2.2 [中][テスト] Unigram 3 モデル＋Tekken/Spark モデルで Python トークナイザとの一致率 100% 検証を追加 — 完了
- [x] T890 [中][UI][性能] バンドルサイズ削減（`shiki-langs` 834 kB 動的分割）と肥大モジュール分割 — 完了
  - [x] T890.1 [中][性能] `shiki-langs`（834 kB）の言語別オンデマンド動的 import 化（Vite 500 kB 超チャンク警告の解消と初期ロード短縮） — 完了
    - [x] T890.1.1 [中][性能] `src/page/shiki-langs.ts` を言語名ごとの遅延 `import()` マップへ書き換え主要チャンクから分離 — 完了
    - [x] T890.1.2 [中][テスト] `npm run build && dist-check` で 500 kB 超警告ゼロ化とコードハイライト回帰なしを確認 — 完了
  - [x] T890.2 [中][整理] `src/page/components/ModelPicker.tsx`（945 行）をフィルタ／カード／詳細パネルへ分割 — 完了
    - [x] T890.2.1 [中][整理] `ModelPickerFilters.tsx`・`ModelCard.tsx`・`ModelDetails.tsx` へ責務分割し各ファイル 300 行以下へ整理 — 完了
    - [x] T890.2.2 [中][テスト] `picker-ui-check`・`picker-meta-check`・`page-modules-check` 全通過を確認 — 完了
  - [x] T890.3 [中][整理] `src/runtime/checkpoint-dtype.ts`（797 行）・`src/runtime/gpu/block.ts`（590 行）・`src/runtime/forward/engine.ts`（569 行）の責務分割 — 完了
    - [x] T890.3.1 [中][整理] `checkpoint-dtype.ts` をヘッダ／dtype 判定とテンソル配置計算（`checkpoint-layout.ts`）へ分割 — 完了
    - [x] T890.3.2 [中][整理] `gpu/block.ts` のキャッシュ管理（`grow` / `keysIn` / `keysOut`）を `gpu/block-cache.ts` へ分離し `gpu-modules-check` を維持 — 完了
- [x] T891 [中][型安全] TypeScript 非 null アサーション（286→150 以下）と型キャスト（202→120 以下）の第 2 段階削減 — 完了
  - [x] T891.1 [中][型安全] `src/runtime/gpu/{weights,reference,tokens,tokenattention,forms,start}.ts` の `!` 削減（約 55 箇所） — 完了
    - [x] T891.1.1 [中][型安全] `gpu/weights.ts`（18）・`gpu/reference.ts`（10）・`gpu/start.ts`（5）の `!` を明示的ガードへ置換 — 完了
    - [x] T891.1.2 [中][型安全] `gpu/tokens.ts`（9）・`gpu/tokenattention.ts`（8）・`gpu/forms.ts`（6）の `!` を型絞り込みへ置換 — 完了
  - [x] T891.2 [中][型安全] `src/runtime/worker/{alone,convert,conduct,sources,load,runtime,timing}.ts` の `!`・`as` 削減（約 40 箇所） — 完了
    - [x] T891.2.1 [中][型安全] `worker/alone.ts`（8）・`worker/load.ts`（5）・`worker/runtime.ts`（4）・`worker/timing.ts`（4）の `!` を削減 — 完了
    - [x] T891.2.2 [中][型安全] `worker/convert.ts`（! 5 / as 6）・`worker/conduct.ts`（! 2 / as 6）・`worker/sources.ts`（! 3 / as 4）の型絞り込み化 — 完了
  - [x] T891.3 [中][型安全] `src/runtime/forward/`・`src/page/` の残存 `!`・`as` 削減と `tests/types.ts` 上限（`SURE_MOST` / `CAST_MOST`）再引き下げ — 完了
    - [x] T891.3.1 [中][型安全] `src/page/{settings,target,draw,translating,address}.ts` へ `$el()` 適用と型ガード導入でキャスト削減 — 完了
    - [x] T891.3.2 [中][型安全] `tests/types.ts` の `SURE_MOST`（286→150 以下）・`CAST_MOST`（202→120 以下）を引き下げ全契約テスト通過確認 — 完了
- [x] T892 [中][CI][品質] CI の WGSL 実コンパイラ検証（`naga` CLI）導入とネイティブ起動・画像エンコードのブラウザ E2E 追加 — 完了
  - [x] T892.1 [中][CI] `tests.yml` の高速契約ジョブで `naga` CLI による全 18 `.wgsl`＋351 生成シェーダの厳密構文・型検証を有効化 — 完了
    - [x] T892.1.1 [中][CI] `.github/workflows/tests.yml` で `naga-cli` をキャッシュ導入し `scripts/validate_wgsl.ts` を実コンパイラモードで実行 — 完了
    - [x] T892.1.2 [中][テスト] `validate_wgsl.ts` に `--strict-naga` オプションを追加し CI でのフォールバック見逃しを防止 — 完了
  - [x] T892.2 [中][テスト] `tests/browser/` へ Pyodide ゼロネイティブ起動と画像エンコード進捗・キャンセルの Playwright E2E テストを追加 — 完了
    - [x] T892.2.1 [中][テスト] ネットワークで Pyodide URL を遮断した状態で既成バイナリ推論が完走するブラウザ E2E テストを追加 — 完了
    - [x] T892.2.2 [中][テスト] 画像添付→層別進捗表示→途中キャンセル→再実行が破綻しないブラウザ E2E テストを追加 — 完了
  - [x] T892.3 [中][CI] `browsers.yml`・`gpu-prompt.yml` の実行時間・フレーク監視と失敗時アーティファクト（ログ／スクリーンショット）保全強化 — 完了
    - [x] T892.3.1 [中][CI] 失敗時に Playwright トレース・コンソールログ・スクリーンショットを自動アップロードする設定を `browsers.yml` へ追加 — 完了
    - [x] T892.3.2 [中][CI] `gpu-prompt.yml` のステップ別所要時間サマリーを `$GITHUB_STEP_SUMMARY` へ表形式で出力 — 完了
- [x] T893 [中][UI][UX] モデルピッカー・会話画面のアクセシビリティ強化・OPFS ストレージ管理 UI・エラー復旧導線改善 — 完了
  - [x] T893.1 [中][UI] `ModelPicker`・コンポーザ・ステータス領域のキーボード操作・ARIA 属性・フォーカス管理の整備とテスト追加 — 完了
    - [x] T893.1.1 [中][UI] モデル検索・フィルタ・一覧選択の矢印キー操作・`aria-live` ステータス通知・モーダル閉時のフォーカス復帰を実装 — 完了
    - [x] T893.1.2 [中][テスト] キーボードナビゲーションと主要 ARIA 属性を検証する UI 契約テストを追加 — 完了
  - [x] T893.2 [中][UI][OPFS] 保存済みモデル一覧の個別削除・総使用量表示・OPFS 容量逼迫警告 UI の整備 — 完了
    - [x] T893.2.1 [中][UI] OPFS 保存済みモデルの容量内訳表示・個別削除ボタン・一括クリア確認ダイアログを実装 — 完了
    - [x] T893.2.2 [中][UI] 空き容量不足時に不要キャッシュ削除を促すインラインバナーと再試行導線を実装 — 完了
  - [x] T893.3 [中][UI] ネットワーク断・OOM・WebGPU デバイスロスト時のワンクリック再試行／CPU 自動フォールバック導線の洗練 — 完了
    - [x] T893.3.1 [中][UI] 失敗メッセージに原因別の回復アクション（「再試行」「6-bit で再読込」「CPU で続行」）ボタンを表示 — 完了
    - [x] T893.3.2 [中][テスト] 各種エラー種別に対する回復ボタン表示と動作のユニットテストを追加 — 完了
- [x] T894 [低][カタログ][運用] `catalog-links.yml` 死活異常の自動 Issue 起票・リビジョン更新支援と新世代モデル追従パイプライン整備 — 完了
  - [x] T894.1 [低][CI] `catalog-links.yml` で 404 / gated 化を検出した際に重複防止付きで GitHub Issue を自動起票するステップ追加 — 完了
    - [x] T894.1.1 [低][CI] `scripts/check_hf_links.ts` に `--json` 構造化出力を追加し異常 URL 一覧を抽出可能にする — 完了
    - [x] T894.1.2 [低][CI] `.github/workflows/catalog-links.yml` に既存オープン Issue 確認＋新規 Issue 起票／復旧時クローズを追加 — 完了
  - [x] T894.2 [低][運用] HF リポジトリのリビジョン更新・SHA ピン留め・サイズ再計算を半自動化する `scripts/update_catalog_entry.ts` 整備 — 完了
    - [x] T894.2.1 [低][運用] HF API から最新コミット SHA とファイルバイト数を取得し `catalog/models.json` を更新する CLI を実装 — 完了
    - [x] T894.2.2 [低][テスト] `scripts/build_catalog_split.ts`・`verify_catalog.ts` と連携した dry-run テストを追加 — 完了
- [x] T895 [低][計測][WebGPU] `/benchmark/` ページへの新アーキテクチャ（MoE・MXFP4・Sparse Attn・ViT）計測セクション追加 — 完了（2026-12-08）
  - [x] T895.1 [低][計測] `src/runtime/benchmark/` へ MXFP4・Sparse MoE・Sparse Attention・ViT の WebGPU vs CPU マイクロベンチマーク追加 — 完了（2026-12-08）
    - [x] T895.1.1 [低][計測] `src/runtime/benchmark/nextgen.ts` に MXFP4・Ergo MoE・Sparse Attn・ViT の tok/s & GFLOP/s 計測セクションを実装 — 完了（2026-12-08）
    - [x] T895.1.2 [低][テスト] `bench-modules-check` とモック GPU での完走テストを追加 — 完了（2026-12-08）
  - [x] T895.2 [低][UI] `/benchmark/` 結果 JSON エクスポートへ新アーキテクチャ計測値とデバイスキーを含める — 完了（2026-12-08）
    - [x] T895.2.1 [低][UI] ベンチマーク結果スキーマへ `nextgen` セクションと `deviceKey`・WebGPU adapter 情報を追加 — 完了（2026-12-08）
    - [x] T895.2.2 [低][UI] 結果コピー／JSON ダウンロードで実機データ（`T876` 連携用）を 1 クリック取得可能にする — 完了（2026-12-08）
- [ ] T896 [低][運用][整理] 完了済みタスク `T872`〜`T882` の `docs/tasks/` 個別アーカイブと台帳整合チェック常設化 — 未着手
  - [ ] T896.1 [低][運用] `T872`〜`T874`・`T877`〜`T882` を `docs/tasks/Txxx.md` へアーカイブし `docs/tasks/README.md` 索引と `TASKS.md` を整理 — 未着手
    - [ ] T896.1.1 [低][運用] `T872`・`T873`・`T874`・`T877`〜`T882` の詳細・コミット SHA・CI Run URL を `docs/tasks/Txxx.md` へ切り出し — 未着手
    - [ ] T896.1.2 [低][運用] `docs/tasks/README.md` を再生成し `TASKS.md` から完了済み本文を削除して未着手タスク中心へ整理 — 未着手
  - [ ] T896.2 [低][CI] `tests/contracts/` へ未採番コミット・完了タスクアーカイブ漏れを検出する台帳自動検証を追加 — 未着手
    - [ ] T896.2.1 [低][CI] `tests/contracts/task-ledger-check.ts` を実装し `TASKS.md`・`docs/tasks/`・直近コミットの採番整合性を自動検証 — 未着手
    - [ ] T896.2.2 [低][CI] `tests/contracts/contracts.test.ts` へ登録し毎回の `npm run contracts` で台帳ドリフトを防止 — 未着手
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

### T883 [高][Worker][脱Pyodide] `createNativeLlama` 本番経路結線と主要アーキテクチャ・`ByteBpeTokenizer` の純 TS 化 — 状態: **完了（2026-12-08）**
#### T883.1 [高][Worker] `worker/load.ts`・`worker/weights.ts` で `canBootNativeLlama()` 適合時に `pyodideReady()` をバイパスして本番起動＋フォールバック検証 — 状態: **完了（2026-12-08）**
##### T883.1.1 [高][Worker] `worker/load.ts` のキャッシュ済みモデル・既成バイナリ経路で `canBootNativeLlama()` 適合時に `pyodideReady()` を呼ばず `createNativeLlama()` を起動する分岐結線 — 状態: **完了（2026-12-08）**
##### T883.1.2 [高][テスト] Pyodide 未初期化状態で `load`→`generate`→`letGo` と非対応モデル時の Pyodide 自動フォールバックを検証する契約テスト追加 — 状態: **完了（2026-12-08）**
#### T883.2 [高][Worker] 純 TS `ByteBpeTokenizer`（GPT-2 / Qwen2 / Qwen3 / Llama 3 バイトレベル BPE＋プリトークナイザ）実装と Python 100% パリティ検証 — 状態: **完了（2026-12-08）**
##### T883.2.1 [高][Worker] `src/runtime/tokenizer-bytebpe.ts` に GPT-2 バイト表・マージ優先度・特殊トークン分割・正規表現プリトークナイザを実装 — 状態: **完了（2026-12-08）**
##### T883.2.2 [高][テスト] 日本語・絵文字・コード片を含むコーパスで Python `engine/tokenizer.py` との 100% トークン ID 一致テストを追加 — 状態: **完了（2026-12-08）**
#### T883.3 [高][エンジン] `native-llama.ts` の対応アーキテクチャ拡張（Qwen2 bias・Qwen3 qk_norm/head_dim・Gemma3/4 local RoPE & GEGLU・LFM2・YaRN） — 状態: **完了（2026-12-08）**
##### T883.3.1 [高][エンジン] `buildNativeLlamaPlan()` に Qwen2/3・Gemma3/4・LFM2 の層メタデータ・局所 RoPE テーブル・YaRN スケーリング生成を追加 — 状態: **完了（2026-12-08）**
##### T883.3.2 [高][テスト] Qwen2・Qwen3・Gemma3・LFM2 合成チェックポイントで Python `forward_plan()` との完全キー／値パリティ検証 — 状態: **完了（2026-12-08）**
### T884 [高][WebGPU][推論] `gpu/tokens.ts`（decode）と `gpufit.ts` への新アーキテクチャ群・MXFP4 実結線と ViT Dawn CI 編入 — 状態: **完了（2026-12-08）**
#### T884.1 [高][GPU] `gpu/tokens.ts` のトークン生成ステップへ `moePasses`・`mxfp4MatvecPass`・`sparseAttnPasses`・`gatedResidualPass`・`ergoResidualPass` をディスパッチ結線 — 状態: **完了（2026-12-08）**
##### T884.1.1 [高][GPU] `gpu/tokens.ts` の層ループへ MoE（`dense_layers` 分岐含む）と MXFP4 行ベクトル積のトークンステップディスパッチを結線 — 状態: **完了（2026-12-08）**
##### T884.1.2 [高][GPU] `gpu/tokens.ts` へ Sparse Attention・Gated Residuals・Ergo per-dim residual のトークンステップディスパッチを結線＋モック GPU テスト — 状態: **完了（2026-12-08）**
#### T884.2 [高][GPU] `forward/gpufit.ts` の `extras` 判定から対応済み MoE を解除し `gpu/block.ts` の `extensions` 実ディスパッチを有効化 — 状態: **完了（2026-12-08）**
##### T884.2.1 [高][GPU] `forward/gpufit.ts` で対応済み MoE・Sparse Attn・Gated Residuals の GPU 適合条件を精査し `extras` 除外を段階解除 — 状態: **完了（2026-12-08）**
##### T884.2.2 [高][GPU] `gpu/block.ts` の `void extensions` を実バッファ存在時の `sparseAttnPasses` / `gatedResidualPass` / `ergoResidualPass` ディスパッチへ置換 — 状態: **完了（2026-12-08）**
#### T884.3 [高][CI][GPU] `tests/kernels/nextgen-gpu-check.ts` へ `VIT_PATCH_EMBED`・`VIT_ATTN` の Dawn 実機パリティを追加し全 11 シェーダ自動検証化 — 状態: **完了（2026-12-08）**
##### T884.3.1 [高][テスト] `tests/gpu/gpu_answers.py` に `vit_patch_embed`・`vit_attn` の NumPy リファレンスを追加し `nextgen-gpu-check.ts` へ統合 — 状態: **完了（2026-12-08）**
##### T884.3.2 [高][CI] `gpu-prompt.yml` の Dawn ジョブで全 11 シェーダ（MoE・Ergo・Sparse Attn・Gated Residuals・MXFP4・ViT）の通過を確認 — 状態: **完了（2026-12-08・run 48057264388）**
### T885 [高][OPFS][MoE] `ExpertLruCache` 返却アドレス（`CachedExpertAddrs`）による実 OPFS オンデマンド MoE 推論の完全統合と OPFS クォータ管理 — 状態: **完了（2026-12-08）**
#### T885.1 [高][エンジン] `forward/ffn.ts` の `moeFfn` を `expertCache.get(l, eid)` が返す Wasm 線形メモリアドレスから直接 `matmuls` 実行するよう結線 — 状態: **完了（2026-12-08）**
##### T885.1.1 [高][エンジン] `forward/ffn.ts` に `CachedExpertAddrs`（`w1/w2/w3`＋scales）を `Held` 互換ビューとして渡す軽量アダプタを実装し直接 `matmuls` 実行 — 状態: **完了（2026-12-08）**
##### T885.1.2 [高][テスト] 重み本体を Wasm メモリに置かず OPFS 模擬リーダのみから推論しインメモリ版と `1e-5` 以内一致する E2E テストを追加 — 状態: **完了（2026-12-08）**
#### T885.2 [高][Worker][OPFS] `worker/weights.ts` で大型 MoE ロード時に `recommendExpertSlots()`・`attachOpfsExperts()`・`prefetchLayer()` を自動有効化＋E2E 検証 — 状態: **完了（2026-12-08）**
##### T885.2.1 [高][Worker] `worker/weights.ts` でチェックポイントサイズと `deviceMemory` からオンデマンド MoE オフロード要否と推奨スロット数を自動算出 — 状態: **完了（2026-12-08）**
##### T885.2.2 [高][エンジン] `engineloop.ts` の層 `l` 実行中に層 `l+1` のホットエキスパートを `prefetchLayer()` で先読みするフックを結線 — 状態: **完了（2026-12-08）**
#### T885.3 [高][OPFS] `navigator.storage.estimate()` 連動の OPFS 空き容量事前チェックと古いキャッシュモデルの LRU 自動退避導線 — 状態: **完了（2026-12-08）**
##### T885.3.1 [高][OPFS] `src/runtime/kept/opfs.ts` に空き容量見積り・不足時エラーメッセージ整形・最終利用時刻ベースの退避候補算出を追加 — 状態: **完了（2026-12-08）**
##### T885.3.2 [高][テスト] 容量不足・自動退避・退避後リトライの単体コントラクトテストを追加 — 状態: **完了（2026-12-08）**
### T886 [中][CPU][WASM] `MXFP4`（OCP FP4 E2M1 + E8M0）および新アーキテクチャ演算の WASM SIMD カーネル実装 — 状態: **完了（2026-12-08）**
#### T886.1 [中][CPU] `kernels/blocks/` へ `MXFP4`（32 要素・E8M0 共有指数＋E2M1 LUT）WASM SIMD / Relaxed SIMD 行列ベクトル積カーネル実装と `jobs.ts` 登録 — 状態: **完了（2026-12-08）**
##### T886.1.1 [中][CPU] `kernels/blocks/` に E2M1 16 要素 SIMD シャッフル展開＋E8M0 ビットシフトスケーリングの `matmul_mxfp4` を実装し `build.py` へ編入 — 状態: **完了（2026-12-08）**
##### T886.1.2 [中][テスト] `jobs.ts` 登録・`tests/kernels/` パリティ検証（NumPy `convert/mxfp4.py` 対比 `1e-5` 以内）と `kernel-registry-check` 通過 — 状態: **完了（2026-12-08）**
#### T886.2 [中][CPU] Sparse Attention インデクサ・Gated Residuals・Ergo Sigmoid Router のホットループ WASM SIMD 化と CPU パリティ・速度計測 — 状態: **完了（2026-12-08）**
##### T886.2.1 [中][CPU] `kernels/kernel/` にブロック平均・スコア内積・4 ストリーム混合の SIMD ヘルパを追加 — 状態: **完了（2026-12-08）**
##### T886.2.2 [中][性能] JS ループ版対 WASM SIMD 版のマイクロベンチマーク比較と回帰テスト追加 — 状態: **完了（2026-12-08）**
### T887 [中][WebGPU][マルチモーダル] `worker/vision.ts` の ViT エンコード WebGPU オフロード実装と動画フレーム入力（`engine/video.py`）のブラウザ結線 — 状態: **進行中**
#### T887.1 [中][GPU] `src/runtime/gpu/vision.ts`（スタンドアロン WebGPU ViT ランナー: パッチ投影・2D RoPE・双方向アテンション・FFN・Merger）実装 — 状態: **完了（2026-12-08）**
##### T887.1.1 [中][GPU] `src/runtime/gpu/vision.ts` に mmproj テンソル転送・`VIT_PATCH_EMBED`・`VIT_ATTN`・LayerNorm/GELU/FFN パイプライン実行を実装 — 状態: **完了（2026-12-08）**
##### T887.1.2 [中][GPU] 2x2 Spatial Merger MLP 出力読み戻しと層別進捗コールバック・`AbortSignal` キャンセル対応を実装 — 状態: **完了（2026-12-08）**
#### T887.2 [中][Worker] `worker/vision.ts` で WebGPU 利用可能時に `gpu/vision.ts` を自動選択し非対応端末は `engine/mmproj.py` へフォールバック＋パリティテスト — 状態: **未着手**
##### T887.2.1 [中][Worker] `worker/vision.ts` に WebGPU ViT 優先分岐とデバイスロスト／未対応時の `mmproj.py` フォールバックを結線 — 状態: **未着手**
##### T887.2.2 [中][テスト] 合成 ViT で WebGPU（モック／Dawn）対 `mmproj.py` の埋め込みパリティテストを追加 — 状態: **未着手**
#### T887.3 [中][UI][Worker] 動画ファイル添付（フレームサンプリング＋`generate_with_video` 結線）と進捗・キャンセル対応 — 状態: **未着手**
##### T887.3.1 [中][UI] `src/page/image.ts` を動画ファイル（MP4/WebM）対応へ拡張し `<video>`＋`<canvas>` で最大 `max_frames` 枚の RGBA フレームを抽出 — 状態: **未着手**
##### T887.3.2 [中][Worker] `worker/vision.ts` に `videoGenerate()`（`engine.mmproj.generate_with_video` 呼出＋フレーム別進捗・キャンセル）を追加 — 状態: **未着手**
### T888 [中][脱Pyodide][変換] ブラウザ内 GGUF / safetensors コンバータ（`convert/gguf.py`・`convert/stream.py`）の純 TS 化による完全 Pyodide ゼロ化 — 状態: **未着手**
#### T888.1 [中][変換] 純 TS GGUF v3 ヘッダ／メタデータ／テンソル表パーサ（単一・分割シャード両対応）実装と Python `gguf.py` パリティ検証 — 状態: **未着手**
##### T888.1.1 [中][変換] `src/runtime/convert/gguf-reader.ts` に GGUF v2/v3 バイナリヘッダ・KV メタデータ・テンソル情報・分割シャード結合を実装 — 状態: **未着手**
##### T888.1.2 [中][テスト] 実 GGUF フィクスチャと分割 GGUF で Python `convert/gguf.py` との 100% パリティテストを追加 — 状態: **未着手**
#### T888.2 [中][変換] 純 TS ストリーミング量子化・チェックポイント書き出し（int8 / int6 / ternary / binary / llama.cpp blocks 透過配置）実装 — 状態: **未着手**
##### T888.2.1 [中][変換] `src/runtime/convert/stream-writer.ts` にチャンク単位の int8/int6 量子化と llama.cpp ブロック透過コピーを実装 — 状態: **未着手**
##### T888.2.2 [中][テスト] 合成モデルで Python `convert/stream.py` 出力との bit-for-bit 比較テストを追加 — 状態: **未着手**
#### T888.3 [中][Worker] `worker/convert.ts` で純 TS コンバータを既定経路へ切替し Pyodide を任意フォールバック（未対応形式専用）へ縮退 — 状態: **未着手**
##### T888.3.1 [中][Worker] `worker/convert.ts` へ純 TS 変換優先ルート＋OPFS 途中再開対応を結線 — 状態: **未着手**
##### T888.3.2 [中][性能] 初回アクセス（未キャッシュ GGUF）の Pyodide あり対ゼロ起動時間・転送量比較を計測・記録 — 状態: **未着手**
### T889 [中][脱Pyodide][翻訳] 翻訳・文書処理パイプライン（`translating.py`・`document.py`・`pretokenize.py`）の純 TS 化 — 状態: **未着手**
#### T889.1 [中][翻訳] `engine/translating.py`・`engine/document.py` の段落分割・翻訳プロンプト組立・ストリーミング復元を純 TS 化し PLaMo 3 Translate を Pyodide ゼロ化 — 状態: **未着手**
##### T889.1.1 [中][翻訳] `src/runtime/translate-native.ts` に段落チャンク分割・PLaMo 3 翻訳テンプレート・出力ストリーム結合を実装 — 状態: **未着手**
##### T889.1.2 [中][テスト] Python `engine/translating.py`・`document.py` の既存テストケース全件に対する TS パリティテストを追加 — 状態: **未着手**
#### T889.2 [中][トークナイザ] `engine/pretokenize.py` の `Charsmap` / `Unigram` / `SparkClasses` / `TekkenClasses` を純 TS 化し全カタログ 237 モデルのトークナイザをカバー — 状態: **未着手**
##### T889.2.1 [中][トークナイザ] `src/runtime/tokenizer-unigram.ts` に Viterbi 最適分割・Charsmap 正規化・Spark/Tekken 文字クラス分割を実装 — 状態: **未着手**
##### T889.2.2 [中][テスト] Unigram 3 モデル＋Tekken/Spark モデルで Python トークナイザとの一致率 100% 検証を追加 — 状態: **未着手**
### T890 [中][UI][性能] バンドルサイズ削減（`shiki-langs` 834 kB 動的分割）と肥大モジュール分割 — 状態: **完了（2026-12-08）**
#### T890.1 [中][性能] `shiki-langs`（834 kB）の言語別オンデマンド動的 import 化（Vite 500 kB 超チャンク警告の解消と初期ロード短縮） — 状態: **完了（2026-12-08）**
##### T890.1.1 [中][性能] `src/page/shiki-langs.ts` を言語名ごとの遅延 `import()` マップへ書き換え主要チャンクから分離 — 状態: **完了（2026-12-08）**
##### T890.1.2 [中][テスト] `npm run build && dist-check` で 500 kB 超警告ゼロ化とコードハイライト回帰なしを確認 — 状態: **完了（2026-12-08）**
#### T890.2 [中][整理] `src/page/components/ModelPicker.tsx`（945 行）をフィルタ／カード／詳細パネルへ分割 — 状態: **完了（2026-12-08）**
##### T890.2.1 [中][整理] `ModelPickerFilters.tsx`・`ModelCard.tsx`・`ModelDetails.tsx` へ責務分割し各ファイル 300 行以下へ整理 — 状態: **完了（2026-12-08）**
##### T890.2.2 [中][テスト] `picker-ui-check`・`picker-meta-check`・`page-modules-check` 全通過を確認 — 状態: **完了（2026-12-08）**
#### T890.3 [中][整理] `src/runtime/checkpoint-dtype.ts`（797 行）・`src/runtime/gpu/block.ts`（590 行）・`src/runtime/forward/engine.ts`（569 行）の責務分割 — 状態: **完了（2026-12-08）**
##### T890.3.1 [中][整理] `checkpoint-dtype.ts` をヘッダ／dtype 判定とテンソル配置計算（`checkpoint-layout.ts`）へ分割 — 状態: **完了（2026-12-08）**
##### T890.3.2 [中][整理] `gpu/block.ts` のキャッシュ管理（`grow` / `keysIn` / `keysOut`）を `gpu/block-cache.ts` へ分離し `gpu-modules-check` を維持 — 状態: **完了（2026-12-08）**
### T891 [中][型安全] TypeScript 非 null アサーション（286→150 以下）と型キャスト（202→120 以下）の第 2 段階削減 — 状態: **完了（2026-12-08：`SURE_MOST` 283→141、`CAST_MOST` 202→118）**
#### T891.1 [中][型安全] `src/runtime/gpu/{weights,reference,tokens,tokenattention,forms,start}.ts` の `!` 削減（約 55 箇所） — 状態: **完了（2026-12-08）**
##### T891.1.1 [中][型安全] `gpu/weights.ts`（18）・`gpu/reference.ts`（10）・`gpu/start.ts`（5）の `!` を明示的ガードへ置換 — 状態: **完了（2026-12-08）**
##### T891.1.2 [中][型安全] `gpu/tokens.ts`（9）・`gpu/tokenattention.ts`（8）・`gpu/forms.ts`（6）の `!` を型絞り込みへ置換 — 状態: **完了（2026-12-08）**
#### T891.2 [中][型安全] `src/runtime/worker/{alone,convert,conduct,sources,load,runtime,timing}.ts` の `!`・`as` 削減（約 40 箇所） — 状態: **完了（2026-12-08）**
##### T891.2.1 [中][型安全] `worker/alone.ts`（8）・`worker/load.ts`（5）・`worker/runtime.ts`（4）・`worker/timing.ts`（4）の `!` を削減 — 状態: **完了（2026-12-08）**
##### T891.2.2 [中][型安全] `worker/convert.ts`（! 5 / as 6）・`worker/conduct.ts`（! 2 / as 6）・`worker/sources.ts`（! 3 / as 4）の型絞り込み化 — 状態: **完了（2026-12-08）**
#### T891.3 [中][型安全] `src/runtime/forward/`・`src/page/` の残存 `!`・`as` 削減と `tests/types.ts` 上限（`SURE_MOST` / `CAST_MOST`）再引き下げ — 状態: **完了（2026-12-08）**
##### T891.3.1 [中][型安全] `src/page/{settings,target,draw,translating,address}.ts` へ `$el()` 適用と型ガード導入でキャスト削減 — 状態: **完了（2026-12-08）**
##### T891.3.2 [中][型安全] `tests/types.ts` の `SURE_MOST`（286→150 以下）・`CAST_MOST`（202→120 以下）を引き下げ全契約テスト通過確認 — 状態: **完了（2026-12-08：`SURE_MOST=141`・`CAST_MOST=118`）**
### T892 [中][CI][品質] CI の WGSL 実コンパイラ検証（`naga` CLI）導入とネイティブ起動・画像エンコードのブラウザ E2E 追加 — 状態: **完了（2026-12-08）**
#### T892.1 [中][CI] `tests.yml` の高速契約ジョブで `naga` CLI による全 18 `.wgsl`＋351 生成シェーダの厳密構文・型検証を有効化 — 状態: **完了（2026-12-08）**
##### T892.1.1 [中][CI] `.github/workflows/tests.yml` で `naga-cli` をキャッシュ導入し `scripts/validate_wgsl.ts` を実コンパイラモードで実行 — 状態: **完了（2026-12-08）**
##### T892.1.2 [中][テスト] `validate_wgsl.ts` に `--strict-naga` オプションを追加し CI でのフォールバック見逃しを防止 — 状態: **完了（2026-12-08）**
#### T892.2 [中][テスト] `tests/browser/` へ Pyodide ゼロネイティブ起動と画像エンコード進捗・キャンセルの Playwright E2E テストを追加 — 状態: **完了（2026-12-08）**
##### T892.2.1 [中][テスト] ネットワークで Pyodide URL を遮断した状態で既成バイナリ推論が完走するブラウザ E2E テストを追加 — 状態: **完了（2026-12-08）**
##### T892.2.2 [中][テスト] 画像添付→層別進捗表示→途中キャンセル→再実行が破綻しないブラウザ E2E テストを追加 — 状態: **完了（2026-12-08）**
#### T892.3 [中][CI] `browsers.yml`・`gpu-prompt.yml` の実行時間・フレーク監視と失敗時アーティファクト（ログ／スクリーンショット）保全強化 — 状態: **完了（2026-12-08）**
##### T892.3.1 [中][CI] 失敗時に Playwright トレース・コンソールログ・スクリーンショットを自動アップロードする設定を `browsers.yml` へ追加 — 状態: **完了（2026-12-08）**
##### T892.3.2 [中][CI] `gpu-prompt.yml` のステップ別所要時間サマリーを `$GITHUB_STEP_SUMMARY` へ表形式で出力 — 状態: **完了（2026-12-08）**
### T893 [中][UI][UX] モデルピッカー・会話画面のアクセシビリティ強化・OPFS ストレージ管理 UI・エラー復旧導線改善 — 状態: **完了（2026-12-08）**
#### T893.1 [中][UI] `ModelPicker`・コンポーザ・ステータス領域のキーボード操作・ARIA 属性・フォーカス管理の整備とテスト追加 — 状態: **完了（2026-12-08）**
##### T893.1.1 [中][UI] モデル検索・フィルタ・一覧選択の矢印キー操作・`aria-live` ステータス通知・モーダル閉時のフォーカス復帰を実装 — 状態: **完了（2026-12-08）**
##### T893.1.2 [中][テスト] キーボードナビゲーションと主要 ARIA 属性を検証する UI 契約テストを追加 — 状態: **完了（2026-12-08）**
#### T893.2 [中][UI][OPFS] 保存済みモデル一覧の個別削除・総使用量表示・OPFS 容量逼迫警告 UI の整備 — 状態: **完了（2026-12-08）**
##### T893.2.1 [中][UI] OPFS 保存済みモデルの容量内訳表示・個別削除ボタン・一括クリア確認ダイアログを実装 — 状態: **完了（2026-12-08）**
##### T893.2.2 [中][UI] 空き容量不足時に不要キャッシュ削除を促すインラインバナーと再試行導線を実装 — 状態: **完了（2026-12-08）**
#### T893.3 [中][UI] ネットワーク断・OOM・WebGPU デバイスロスト時のワンクリック再試行／CPU 自動フォールバック導線の洗練 — 状態: **完了（2026-12-08）**
##### T893.3.1 [中][UI] 失敗メッセージに原因別の回復アクション（「再試行」「6-bit で再読込」「CPU で続行」）ボタンを表示 — 状態: **完了（2026-12-08）**
##### T893.3.2 [中][テスト] 各種エラー種別に対する回復ボタン表示と動作のユニットテストを追加 — 状態: **完了（2026-12-08）**
### T894 [低][カタログ][運用] `catalog-links.yml` 死活異常の自動 Issue 起票・リビジョン更新支援と新世代モデル追従パイプライン整備 — 状態: **完了（2026-12-08）**
#### T894.1 [低][CI] `catalog-links.yml` で 404 / gated 化を検出した際に重複防止付きで GitHub Issue を自動起票するステップ追加 — 状態: **完了（2026-12-08）**
##### T894.1.1 [低][CI] `scripts/check_hf_links.ts` に `--json` 構造化出力を追加し異常 URL 一覧を抽出可能にする — 状態: **完了（2026-12-08）**
##### T894.1.2 [低][CI] `.github/workflows/catalog-links.yml` に既存オープン Issue 確認＋新規 Issue 起票／復旧時クローズを追加 — 状態: **完了（2026-12-08）**
#### T894.2 [低][運用] HF リポジトリのリビジョン更新・SHA ピン留め・サイズ再計算を半自動化する `scripts/update_catalog_entry.ts` 整備 — 状態: **完了（2026-12-08）**
##### T894.2.1 [低][運用] HF API から最新コミット SHA とファイルバイト数を取得し `catalog/models.json` を更新する CLI を実装 — 状態: **完了（2026-12-08）**
##### T894.2.2 [低][テスト] `scripts/build_catalog_split.ts`・`verify_catalog.ts` と連携した dry-run テストを追加 — 状態: **完了（2026-12-08）**
### T895 [低][計測][WebGPU] `/benchmark/` ページへの新アーキテクチャ（MoE・MXFP4・Sparse Attn・ViT）計測セクション追加 — 状態: **未着手**
#### T895.1 [低][計測] `src/runtime/benchmark/` へ MXFP4・Sparse MoE・Sparse Attention・ViT の WebGPU vs CPU マイクロベンチマーク追加 — 状態: **未着手**
##### T895.1.1 [低][計測] `src/runtime/benchmark/nextgen.ts` に MXFP4・Ergo MoE・Sparse Attn・ViT の tok/s & GFLOP/s 計測セクションを実装 — 状態: **未着手**
##### T895.1.2 [低][テスト] `bench-modules-check` とモック GPU での完走テストを追加 — 状態: **未着手**
#### T895.2 [低][UI] `/benchmark/` 結果 JSON エクスポートへ新アーキテクチャ計測値とデバイスキーを含める — 状態: **未着手**
##### T895.2.1 [低][UI] ベンチマーク結果スキーマへ `nextgen` セクションと `deviceKey`・WebGPU adapter 情報を追加 — 状態: **未着手**
##### T895.2.2 [低][UI] 結果コピー／JSON ダウンロードで実機データ（`T876` 連携用）を 1 クリック取得可能にする — 状態: **未着手**
### T896 [低][運用][整理] 完了済みタスク `T872`〜`T882` の `docs/tasks/` 個別アーカイブと台帳整合チェック常設化 — 状態: **未着手**
#### T896.1 [低][運用] `T872`〜`T874`・`T877`〜`T882` を `docs/tasks/Txxx.md` へアーカイブし `docs/tasks/README.md` 索引と `TASKS.md` を整理 — 状態: **未着手**
##### T896.1.1 [低][運用] `T872`・`T873`・`T874`・`T877`〜`T882` の詳細・コミット SHA・CI Run URL を `docs/tasks/Txxx.md` へ切り出し — 状態: **未着手**
##### T896.1.2 [低][運用] `docs/tasks/README.md` を再生成し `TASKS.md` から完了済み本文を削除して未着手タスク中心へ整理 — 状態: **未着手**
#### T896.2 [低][CI] `tests/contracts/` へ未採番コミット・完了タスクアーカイブ漏れを検出する台帳自動検証を追加 — 状態: **未着手**
##### T896.2.1 [低][CI] `tests/contracts/task-ledger-check.ts` を実装し `TASKS.md`・`docs/tasks/`・直近コミットの採番整合性を自動検証 — 状態: **未着手**
##### T896.2.2 [低][CI] `tests/contracts/contracts.test.ts` へ登録し毎回の `npm run contracts` で台帳ドリフトを防止 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
