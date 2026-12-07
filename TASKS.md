# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T872 [高][Worker][性能] キャッシュ済みモデルの完全 Pyodide ゼロ起動の完遂 — 未着手
- [ ] T873 [高][エンジン][Worker] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・N-gram PLE・OPFS Expert LRU・Ergo）の Worker 推論ループ実結線 — 未着手
- [ ] T874 [高][CI][GPU] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・Ergo）の `gpu-prompt.yml`（Dawn）自動検証編入 — 未着手
- [ ] T875 [高][CI][カタログ] Hugging Face カタログ 224 件の gated 化・リンク切れ軽量検知チェック追加 — 未着手
- [ ] T876 [中][実機][WebGPU] iPhone Safari 実機確認と実機計測待ち WebGPU 最適化（`T566`・`T578`・`T579.2`・`T551`）の採否判定 — 未着手
- [ ] T877 [中][WebGPU][量子化] `MXFP4`（OCP FP4 E2M1 + E8M0）の WebGPU ネイティブ展開シェーダ実装 — 未着手
- [ ] T878 [中][カタログ][OPFS] 大型 MoE モデルの実 GGUF 分割取得・OPFS オフロード実測とチューニング — 未着手
- [ ] T879 [中][マルチモーダル][WebGPU] ビジョンエンコーダ（`mmproj` / Qwen4 ViT）の WebGPU 高速化と UI 体験整備 — 未着手
- [ ] T880 [低][推論][実験] Speculative Decoding（`engine/speculative.py`）のブラウザ統合採否検証 — 未着手
- [ ] T881 [低][マルチモーダル][実験] 音声合成（`engine/tts.py`）・画像生成（`engine/image_gen.py`）のブラウザ出力連携の採否検討 — 未着手
- [ ] T882 [低][型安全][整理] TypeScript 非 null アサーション（`!` 315 箇所）と型キャスト（213 箇所）の段階的削減 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T872 [高][Worker][性能] キャッシュ済みモデルの完全 Pyodide ゼロ起動の完遂 — 状態: **未着手**
- 前提: `T794`・`T806`（`selectBootPath`・純 TS Jinja・`fflate` ZIP 展開・純 TS サンプラーは配線済み）。
- 現状: `src/runtime/worker/load.ts` は起動経路を判定するだけで、実ロード処理（`pyodide.version`・`localOptions`・Python 側 `llama` 構築）は依然として Pyodide 読み込みを前提としている。
- 中身: OPFS / Cache API に保存済みの変換済みモデル・サイト既成バイナリ・GGUF ブロックモデルについて、Pyodide を一切ロードせず純 TS + WASM/WebGPU だけで推論開始できる実起動パスを完成させ、起動時間とメモリ削減効果を検証する。

### T873 [高][エンジン][Worker] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・N-gram PLE・OPFS Expert LRU・Ergo）の Worker 推論ループ実結線 — 状態: **未着手**
- 前提: `T836`〜`T845`（`src/runtime/forward.ts` からの各部品 export および単体テストは完了済み）。
- 現状: `src/runtime/forward/{sparse-attn,gated-residual,ngram-ple,ergo,expert-cache}.ts` は `src/runtime/worker/` のモデル読込・トークン生成ループや実 OPFS ファイルハンドル連携には未結線。
- 中身: チェックポイント読込〜ステップ実行〜OPFS エキスパート／PLE オンデマンド読込までを Worker・Forward 本線へ統合し、ブラウザ Worker 経路での E2E 動作を保証する。

### T874 [高][CI][GPU] 新アーキテクチャ群（Sparse MoE・Sparse Attention・Gated Residuals・Ergo）の `gpu-prompt.yml`（Dawn）自動検証編入 — 状態: **未着手**
- 前提: `T836`〜`T845`・`T854`・`T857`。
- 現状: `tests/gpu-check/models.ts` の `made-up` スイートに MoE・Sparse Attention・Gated Residuals・Ergo の擬似モデルが含まれておらず、Dawn CI 上でのシェーダ回帰が自動検知されない。
- 中身: 各アーキテクチャの最小擬似モデルを `tests/gpu-check/models.ts` に追加し、`gpu-prompt.yml`（Dawn / lavapipe）で NumPy リファレンスと突き合わせる。

### T875 [高][CI][カタログ] Hugging Face カタログ 224 件の gated 化・リンク切れ軽量検知チェック追加 — 状態: **未着手**
- 前提: `T855`（`utter-project/EuroLLM-1.7B-Instruct` の後発 gated 化による `Browsers` CI 失敗）。
- 現状: `catalog/models.json`（237 モデル、うち `hf.vocabulary` 指定 193 件）の外部リポジトリ到達性や gated 化を短時間で検知する手段がなく、長時間の `Browsers` CI を回すまで気づけない。
- 中身: HEAD リクエストで 401/403/404 や gated 化を一括点検する軽量検証スクリプトと定期チェックを追加する。

### T876 [中][実機][WebGPU] iPhone Safari 実機確認と実機計測待ち WebGPU 最適化（`T566`・`T578`・`T579.2`・`T551`）の採否判定 — 状態: **未着手**
- 前提: `T850`（WebKit / iPhone Safari の `"The model is not ready."` 根治完了）・`docs/tasks/wont-do.md` の実機計測待ち保留群。
- 中身: iPhone Safari・Android・Chromebook で最新デプロイ（`T850` 以降）を実測し、実機 GPU データ待ちで保留していた `T566`（状態層読み戻し削減）・`T578` / `T579.2`（Q4_K シェーダ高速化）・`T551`（1 submit ステップ数/ブロックサイズ選択）の採用または却下を確定する。

### T877 [中][WebGPU][量子化] `MXFP4`（OCP FP4 E2M1 + E8M0）の WebGPU ネイティブ展開シェーダ実装 — 状態: **未着手**
- 前提: `T845.3`（Python / CPU 側 MXFP4 デコーダおよび `readers.py` 統合完了）。
- 現状: `src/runtime/shaders/`・`src/runtime/gpu/` に MXFP4 のネイティブ WGSL 展開シェーダが存在しない。
- 中身: E2M1 ルックアップ＋E8M0 共有指数展開を行う行ベクトル積／タイル行列積 WGSL シェーダを実装し、Dawn CI で NumPy 基準との精度を検証する。

### T878 [中][カタログ][OPFS] 大型 MoE モデルの実 GGUF 分割取得・OPFS オフロード実測とチューニング — 状態: **未着手**
- 前提: `T840`・`T841`・`T843`（`Qwen3-30B-A3B`・`Qwen3.5-35B-A3B`・`gpt-oss-20b`・`Qwen4-35B-A3B` カタログ登録済み）。
- 現状: 分割 GGUF 配列指定（`weights: [...]`）の実エントリは 0 件で、実 GGUF での OPFS Expert LRU ヒット率・先読み・メモリ使用量の実測が未完。
- 中身: 実 GGUF からの取得・変換・OPFS オフロード推論を計測し、LRU スロット数やレイヤー先読み戦略を調整する。

### T879 [中][マルチモーダル][WebGPU] ビジョンエンコーダ（`mmproj` / Qwen4 ViT）の WebGPU 高速化と UI 体験整備 — 状態: **未着手**
- 前提: `T284`・`T844`（カタログに `mmproj` 対応モデル 5 件登録済み）。
- 現状: `src/runtime/worker/vision.ts` は Pyodide 上の `engine.mmproj`（CPU）でエンコードしており WebGPU 未対応。
- 中身: 画像エンコードのボトルネックを計測し、WASM SIMD または WebGPU パスへのオフロードと画像処理中の進捗表示を整備する。

### T880 [低][推論][実験] Speculative Decoding（`engine/speculative.py`）のブラウザ統合採否検証 — 状態: **未着手**
- 現状: `src/python/engine/speculative.py` と単体テストは存在するが、`src/runtime/`・`src/page/` には未接続。
- 中身: ドラフト＋ターゲットの 2 モデル同時保持メモリ要件と実効速度向上を検証し、Worker/UI 統合を進めるか `wont-do.md` へ見送るかを確定する。

### T881 [低][マルチモーダル][実験] 音声合成（`engine/tts.py`）・画像生成（`engine/image_gen.py`）のブラウザ出力連携の採否検討 — 状態: **未着手**
- 現状: Python コアと単体テストは存在するが、Worker メッセージ契約および UI 再生／表示（`<audio>`・`<canvas>`）は未接続。
- 中身: ブラウザ実メモリ枠内での対応モデルと実効速度を評価し、Worker/UI 結線へ進むか実験エンジン留まりとしてスコープ外にするかを確定する。

### T882 [低][型安全][整理] TypeScript 非 null アサーション（`!` 315 箇所）と型キャスト（213 箇所）の段階的削減 — 状態: **未着手**
- 現状: `npm run types` で `any` は 0 件だが、非 null アサーション 315 件・型キャスト 213 件が残存している。
- 中身: `src/runtime/worker/`・`src/runtime/gpu/`・`src/page/` の主要境界から型ガードへ置き換え、`tests/types.ts` の上限値を段階的に引き下げる。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
