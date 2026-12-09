# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T901 [最優先][脱Pyodide][変換] `hf-safetensors` 初回変換の純 TypeScript 化による完全 Pyodide ゼロ化の完遂 — 未着手
  - [ ] T901.1 [最優先][変換] 純 TS `safetensors` ストリーミングヘッダ解析・シャード読み込み（`src/runtime/convert/safetensors-reader.ts`）と F32/F16/BF16→Q8_0/Q4_0 量子化 — 未着手
  - [ ] T901.2 [高][変換] `native-converter.ts`・`worker/load.ts` への `hf-safetensors` 純 TS 変換結線と `selectBootPath("hf-safetensors")` の Pyodide ゼロ化 — 未着手
  - [ ] T901.3 [中][整理] ブラウザ本番経路からの Pyodide 依存（`engine.zip`・`converter.zip`・CDN ロード）の任意化または撤廃と契約テスト更新 — 未着手
- [ ] T902 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 未着手
  - [ ] T902.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` へ `maxBufferSize` とモバイルメモリ上限ガードを追加し `GPU: full breakdown` 実行時の OOM リロードを防止 — 未着手
  - [ ] T902.2 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` を作成し 2026-12-03 実測との差分および `Next-gen kernels` 実測を記録 — 未着手
- [ ] T903 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 未着手
  - [ ] T903.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動選択（小規模コンテキスト・パッチ数での CPU 経路選択） — 未着手
  - [ ] T903.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用による Apple GPU オーバーヘッド削減 — 未着手
- [ ] T904 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 未着手
  - [ ] T904.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 契約テスト追加 — 未着手
  - [ ] T904.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価と採否再判定 — 未着手
- [ ] T905 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 未着手
  - [ ] T905.1 [中][UI] `katex`（数式出力時のみ）と `wake.js` のオンデマンド動的インポート化 — 未着手
  - [ ] T905.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張（MXFP4・ViT・MoE・3 値）チャンクの動的分割 — 未着手
- [ ] T906 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 未着手
- [ ] T907 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 未着手
- [ ] T908 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 未着手
- [ ] T909 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T901 [最優先][脱Pyodide][変換] `hf-safetensors` 初回変換の純 TypeScript 化による完全 Pyodide ゼロ化の完遂 — 状態: **未着手**
- 背景: `T883`・`T888`・`T889` により推論・翻訳・GGUF 変換は純 TS 化済みで、ブラウザ経路で Pyodide を起動するのは `selectBootPath("hf-safetensors")` の初回変換のみとなった。
#### T901.1 [最優先][変換] 純 TS `safetensors` ストリーミングヘッダ解析・シャード読み込み（`src/runtime/convert/safetensors-reader.ts`）と F32/F16/BF16→Q8_0/Q4_0 量子化 — 状態: **未着手**
#### T901.2 [高][変換] `native-converter.ts`・`worker/load.ts` への `hf-safetensors` 純 TS 変換結線と `selectBootPath("hf-safetensors")` の Pyodide ゼロ化 — 状態: **未着手**
#### T901.3 [中][整理] ブラウザ本番経路からの Pyodide 依存（`engine.zip`・`converter.zip`・CDN ロード）の任意化または撤廃と契約テスト更新 — 状態: **未着手**

### T902 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 状態: **未着手**
- 背景: `T876` 実機計測で iPhone Safari の `max buffer 683 MiB`・タブメモリ上限（2〜3 GB）により `GPU: full breakdown`（19 段階・`Llama 3.2 1B` 約 1.24 GB）が強制リロードされることが判明した。
#### T902.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` へ `maxBufferSize` とモバイルメモリ上限ガードを追加し `GPU: full breakdown` 実行時の OOM リロードを防止 — 状態: **未着手**
#### T902.2 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` を作成し 2026-12-03 実測との差分および `Next-gen kernels` 実測を記録 — 状態: **未着手**

### T903 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 状態: **未着手**
- 背景: `T876` 実機計測で `MXFP4`（1.71×）・`Ergo Sparse MoE`（1.30×）は GPU 優位だが、`Sparse Attention`（0.10×）と `ViT patch + attn`（0.50×）は Apple GPU で CPU より低速だった。
#### T903.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動選択（小規模コンテキスト・パッチ数での CPU 経路選択） — 状態: **未着手**
#### T903.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用による Apple GPU オーバーヘッド削減 — 状態: **未着手**

### T904 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 状態: **未着手**
- 背景: `T880` 見送りの主因だったバッチ全位置ロジット未対応を解消し、一括検証・perplexity 計測・Speculative Decoding 再評価の土台を整える。
#### T904.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 契約テスト追加 — 状態: **未着手**
#### T904.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価と採否再判定 — 状態: **未着手**

### T905 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 状態: **未着手**
- 背景: `T890` の `shiki-langs` 分割後も `gpu.js`・`wake.js`・`shaders.js`・`katex.js` が大きくモバイル初回起動とメモリ使用量を圧迫している。
#### T905.1 [中][UI] `katex`（数式出力時のみ）と `wake.js` のオンデマンド動的インポート化 — 状態: **未着手**
#### T905.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張（MXFP4・ViT・MoE・3 値）チャンクの動的分割 — 状態: **未着手**

### T906 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 状態: **未着手**
- 背景: `T898.1.2`（`71a10dba`）で `naga-cli 31.0.1` 未対応の `enable subgroups;` を一時スキップしている。上流 `wgpu`/`naga` 対応後にバージョン更新し全シェーダを `naga` コンパイル検証へ戻す。

### T907 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 状態: **未着手**
- 背景: `T891` で `SURE_MOST=141`・`CAST_MOST=118` まで削減済み。`src/benchmark/`・`src/page/`・`src/runtime/` の残存箇所をさらに削減し `tests/types.ts` 上限を引き下げる。

### T908 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 状態: **未着手**
- 背景: `T691` で保留だった 4 GB / 8 GB / 16 GB 警告文面の食い違いを整理し、iPhone Safari の `max buffer 683 MiB` 等と連動した端末適合表示を `ModelPicker` へ整備する。

### T909 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 状態: **未着手**
- 背景: `T900` で追加した軽量・モバイル安全モードの回帰を防止するため `tests/bench/bench-check.ts` に `?run=quick` 完走および JSON エクスポート検証を追加する。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
