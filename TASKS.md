# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T901 [最優先][Python優先][整理] 速度を少し犠牲にできる領域の Python 正本化と重複 TypeScript 実装の棚卸し — 未着手
  - [ ] T901.1 [最優先][監査] 非ホットパス TypeScript 実装と Python 実装の重複棚卸しと方針策定 — 未着手
    - [ ] T901.1.1 [最優先][監査] `src/runtime/convert/`・`src/runtime/translate-native.ts`・`src/runtime/native-llama.ts` 等の Python（`src/python/`）との重複箇所・速度差を一覧化 — 未着手
    - [ ] T901.1.2 [最優先][設計] 「Python へ戻す領域（変換・翻訳・文書処理・トークナイザ・制御）」と「WASM/WebGPU/TS に残すホットパス（行列積・Attention・シェーダ・Worker 接着）」の境界を `AGENTS.md` / `docs/architecture.md` へ明文化 — 未着手
  - [ ] T901.2 [高][Python] 非ホットパスの Python 正本への一本化 — 未着手
    - [ ] T901.2.1 [高][Python] 変換（`convert/gguf.py`・`convert/stream.py`）および翻訳・文書処理（`translating.py`・`document.py`）の呼び出し経路を Pyodide Python 正本へ統一 — 未着手
    - [ ] T901.2.2 [高][整理] Python へ一本化した重複 TS モジュールを縮退・削除し単一ソース（Single Source of Truth）へ整理 — 未着手
    - [ ] T901.2.3 [高][テスト] `npm run lint`・`npm run types`・`npm run contracts`・pytest・ブラウザ E2E を Python 正本構成へ整合化 — 未着手
- [ ] T902 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 未着手
  - [ ] T902.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` への `maxBufferSize`・モバイルメモリ上限ガード追加 — 未着手
    - [ ] T902.1.1 [高][ベンチマーク] `gpuPlan()` で `adapter.maxBufferSize` と `deviceMemory` 不明（Safari）時に `Llama 3.2 1B` フル確保ステップを自動除外・スキップ理由記録 — 未着手
    - [ ] T902.1.2 [中][UI] `benchmark/index.html` の `GPU: full breakdown` 周辺にモバイルメモリ警告と `Run quick` 推奨表示を追加 — 未着手
    - [ ] T902.1.3 [中][テスト] `tests/bench/gpuplan.ts` に低 `maxBufferSize`（683 MiB）条件でのステップ除外テストを追加 — 未着手
  - [ ] T902.2 [中][記録] 2026-12-10 iPhone Safari 実測レポートのアーカイブ — 未着手
    - [ ] T902.2.1 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に `Run quick`（`9edd852`）全計測表を保存 — 未着手
    - [ ] T902.2.2 [低][記録] `2026-12-03-iphone-safari.md` との比較差分（`matmul_t2` 修正・`Next-gen kernels`・`T551`/`T566`/`T578`/`T579.2` 判定根拠）を追記 — 未着手
- [ ] T903 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 未着手
  - [ ] T903.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動ルーティング — 未着手
    - [ ] T903.1.1 [高][WebGPU] `Sparse Attention` で小規模コンテキスト長・選択ブロック数時に CPU 経路を自動選択する閾値判定を実装 — 未着手
    - [ ] T903.1.2 [高][WebGPU] `src/runtime/worker/vision.ts` でパッチ数・実測速度に基づき `ViT` を CPU/GPU 自動振り分け — 未着手
    - [ ] T903.1.3 [中][テスト] `tests/gpu/worker-vision-webgpu-check.ts`・`tests/runtime/extensions-dispatch-check.ts` に閾値ルーティング検証を追加 — 未着手
  - [ ] T903.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用 — 未着手
    - [ ] T903.2.1 [中][WebGPU] `src/runtime/gpu/vit.ts` のパッチ埋め込み・LayerNorm・双方向 Attention のコマンドエンコーダ単一 submit 化とバッファ再利用 — 未着手
    - [ ] T903.2.2 [中][WebGPU] `Sparse Attention` ブロックインデクサ＋選択 Flash Attention の 1 エンコーダ統合と `benchmark/nextgen.ts` 再計測 — 未着手
- [ ] T904 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 未着手
  - [ ] T904.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 検証 — 未着手
    - [ ] T904.1.1 [中][WebGPU] `src/runtime/gpu/block.ts` で全位置 hidden state に対する一括 classifier 投影・ロジット読み戻し経路を実装 — 未着手
    - [ ] T904.1.2 [中][ランタイム] `src/runtime/forward.ts` へ `forwardManyLogits()` API を追加し CPU フォールバックと数値一致を確認 — 未着手
    - [ ] T904.1.3 [中][CI] `gpu-prompt.yml`（Dawn）へ `forward_many_logits` 数値一致検証を編入 — 未着手
  - [ ] T904.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価 — 未着手
    - [ ] T904.2.1 [低][推論] `k=4` ドラフト一括検証プロトタイプで受理率 α 別（0.5 / 0.7 / 0.85）の実効 tok/s を実測 — 未着手
    - [ ] T904.2.2 [低][運用] 実測結果に基づき `T880` のブラウザ統合採否を再判定し台帳へ反映 — 未着手
- [ ] T905 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 未着手
  - [ ] T905.1 [中][UI] `katex`・`wake.js` のオンデマンド動的インポート化 — 未着手
    - [ ] T905.1.1 [中][UI] 数式デリミタ検出時のみ `katex`（259 kB＋フォント群）を動的読み込みするよう `src/page/` の Markdown 描画を改修 — 未着手
    - [ ] T905.1.2 [中][UI] `wake.js`（345 kB）の肥大要因を分析し初期表示不要モジュールを遅延インポートへ分離 — 未着手
  - [ ] T905.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張チャンクの動的分割 — 未着手
    - [ ] T905.2.1 [中][Worker] `shaders.js`（279 kB）から MXFP4・ViT・MoE・3 値専用シェーダを動的チャンクへ分離 — 未着手
    - [ ] T905.2.2 [中][Worker] `gpu.js`（392 kB）の拡張カーネル群をモデル特性に応じた遅延ロードへ変更し `dist-check.ts` ルール 12 を維持 — 未着手
- [ ] T906 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 未着手
  - [ ] T906.1 [中][CI] 上流 `wgpu` / `naga-cli` の `subgroups` 対応版への更新 — 未着手
    - [ ] T906.1.1 [中][CI] `.github/workflows/tests.yml` の `naga-cli` バージョンを `subgroups` 対応リリースへ更新 — 未着手
    - [ ] T906.1.2 [中][WGSL] `scripts/validate_wgsl.ts` の `subgroups` スキップ分岐を撤去し全 351 生成シェーダ＋18 `.wgsl` を `naga` 完全検証化 — 未着手
- [ ] T907 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 未着手
  - [ ] T907.1 [低][型安全] `src/benchmark/`・`src/page/` の非 null アサーションとキャスト削減 — 未着手
    - [ ] T907.1.1 [低][型安全] `src/benchmark/` の DOM 要素取得・テーブル整形の `!` と `as` を型ガードへ置換 — 未着手
    - [ ] T907.1.2 [低][型安全] `src/page/` のコンポーネント・状態管理の `!` と `as` を削減 — 未着手
  - [ ] T907.2 [低][型安全] `src/runtime/` の削減と `tests/types.ts` 上限引き下げ — 未着手
    - [ ] T907.2.1 [低][型安全] `src/runtime/` の GPU・Worker 境界における残存 `!` と `as` を整理 — 未着手
    - [ ] T907.2.2 [低][CI] `tests/types.ts` の `SURE_MOST`（≤80）・`CAST_MOST`（≤60）を引き下げ `npm run types` 通過を確認 — 未着手
- [ ] T908 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 未着手
  - [ ] T908.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 未着手
    - [ ] T908.1.1 [低][カタログ] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の閾値仕様を確定し `src/models/memory.ts` を更新 — 未着手
    - [ ] T908.1.2 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新 — 未着手
  - [ ] T908.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 未着手
    - [ ] T908.2.1 [低][UI] `ModelPicker.tsx` で端末メモリ／`maxBufferSize` 超過モデルに事前注意バッジと軽量代替案内を表示 — 未着手
    - [ ] T908.2.2 [低][テスト] `tests/contracts/picker-ui-check.ts` へ互換バッジ表示の契約検証を追加 — 未着手
- [ ] T909 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 未着手
  - [ ] T909.1 [低][CI] `tests/bench/bench-check.ts` への `?run=quick` 実行モード追加 — 未着手
    - [ ] T909.1.1 [低][CI] `tests/bench/bench-check.ts` で `?run=quick` を実行し `device`・`cpu`・`gpu`・`nextgen` の 4 セクション完走と 5 段階 GPU 計画を検証 — 未着手
    - [ ] T909.1.2 [低][CI] `?run=quick` 終了後の Markdown・JSON エクスポート整合検証と `.github/workflows/benchmark.yml` 編入 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」の順で進める。

### T901 [最優先][Python優先][整理] 速度を少し犠牲にできる領域の Python 正本化と重複 TypeScript 実装の棚卸し — 状態: **未着手**
- 背景: 本リポジトリ（`pyodide-llm`）は「なるべく Python（速度を少し犠牲にできる部分はすべて Python）、ホットパス（WASM SIMD・WebGPU/WGSL）と最小限のブラウザ／Worker 接着のみ TypeScript」が基本方針（`AGENTS.md`）。`T883`・`T888`・`T889` 等で増加した TS 側重複実装（変換・翻訳・文書処理・トークナイザ・オーケストレーション等）を棚卸しし Python 正本へ寄せる。

#### T901.1 [最優先][監査] 非ホットパス TypeScript 実装と Python 実装の重複棚卸しと方針策定 — 状態: **未着手**
##### T901.1.1 [最優先][監査] `src/runtime/convert/`・`src/runtime/translate-native.ts`・`src/runtime/native-llama.ts` 等の Python（`src/python/`）との重複箇所・速度差を一覧化 — 状態: **未着手**
##### T901.1.2 [最優先][設計] 「Python へ戻す領域（変換・翻訳・文書処理・トークナイザ・制御）」と「WASM/WebGPU/TS に残すホットパス（行列積・Attention・シェーダ・Worker 接着）」の境界を `AGENTS.md` / `docs/architecture.md` へ明文化 — 状態: **未着手**

#### T901.2 [高][Python] 非ホットパスの Python 正本への一本化 — 状態: **未着手**
##### T901.2.1 [高][Python] 変換（`convert/gguf.py`・`convert/stream.py`）および翻訳・文書処理（`translating.py`・`document.py`）の呼び出し経路を Pyodide Python 正本へ統一 — 状態: **未着手**
##### T901.2.2 [高][整理] Python へ一本化した重複 TS モジュールを縮退・削除し単一ソース（Single Source of Truth）へ整理 — 状態: **未着手**
##### T901.2.3 [高][テスト] `npm run lint`・`npm run types`・`npm run contracts`・pytest・ブラウザ E2E を Python 正本構成へ整合化 — 状態: **未着手**

### T902 [高][実機][ベンチマーク] iPhone Safari 実機保護（`maxBufferSize` / Jetsam OOM ガード）と 2026-12-10 実測記録アーカイブ — 状態: **未着手**
- 背景: `T876` 実機計測で iPhone Safari の `max buffer 683 MiB`・タブメモリ上限（2〜3 GB）により `GPU: full breakdown`（19 段階・`Llama 3.2 1B` 約 1.24 GB）が強制リロードされることが判明した。

#### T902.1 [高][ベンチマーク] `gpuPlan`・`src/benchmark/gpu.ts` への `maxBufferSize`・モバイルメモリ上限ガード追加 — 状態: **未着手**
##### T902.1.1 [高][ベンチマーク] `gpuPlan()` で `adapter.maxBufferSize` と `deviceMemory` 不明（Safari）時に `Llama 3.2 1B` フル確保ステップを自動除外・スキップ理由記録 — 状態: **未着手**
##### T902.1.2 [中][UI] `benchmark/index.html` の `GPU: full breakdown` 周辺にモバイルメモリ警告と `Run quick` 推奨表示を追加 — 状態: **未着手**
##### T902.1.3 [中][テスト] `tests/bench/gpuplan.ts` に低 `maxBufferSize`（683 MiB）条件でのステップ除外テストを追加 — 状態: **未着手**

#### T902.2 [中][記録] 2026-12-10 iPhone Safari 実測レポートのアーカイブ — 状態: **未着手**
##### T902.2.1 [中][記録] `docs/notes/benchmarks/2026-12-10-iphone-safari.md` に `Run quick`（`9edd852`）全計測表を保存 — 状態: **未着手**
##### T902.2.2 [低][記録] `2026-12-03-iphone-safari.md` との比較差分（`matmul_t2` 修正・`Next-gen kernels`・`T551`/`T566`/`T578`/`T579.2` 判定根拠）を追記 — 状態: **未着手**

### T903 [高][WebGPU][性能] iPhone Safari 実測に基づく `Sparse Attention`（0.10×）・`ViT`（0.50×）の CPU/GPU 自動ルーティングとシェーダ最適化 — 状態: **未着手**
- 背景: `T876` 実機計測で `MXFP4`（1.71×）・`Ergo Sparse MoE`（1.30×）は GPU 優位だが、`Sparse Attention`（0.10×）と `ViT patch + attn`（0.50×）は Apple GPU で CPU より低速だった。

#### T903.1 [高][WebGPU] 方針 9 準拠の `Sparse Attention`・`ViT` 実測ベース CPU/GPU 自動ルーティング — 状態: **未着手**
##### T903.1.1 [高][WebGPU] `Sparse Attention` で小規模コンテキスト長・選択ブロック数時に CPU 経路を自動選択する閾値判定を実装 — 状態: **未着手**
##### T903.1.2 [高][WebGPU] `src/runtime/worker/vision.ts` でパッチ数・実測速度に基づき `ViT` を CPU/GPU 自動振り分け — 状態: **未着手**
##### T903.1.3 [中][テスト] `tests/gpu/worker-vision-webgpu-check.ts`・`tests/runtime/extensions-dispatch-check.ts` に閾値ルーティング検証を追加 — 状態: **未着手**

#### T903.2 [中][WebGPU] `ViT`・`Sparse Attention` のマルチステップ dispatch 統合とバッファ再利用 — 状態: **未着手**
##### T903.2.1 [中][WebGPU] `src/runtime/gpu/vit.ts` のパッチ埋め込み・LayerNorm・双方向 Attention のコマンドエンコーダ単一 submit 化とバッファ再利用 — 状態: **未着手**
##### T903.2.2 [中][WebGPU] `Sparse Attention` ブロックインデクサ＋選択 Flash Attention の 1 エンコーダ統合と `benchmark/nextgen.ts` 再計測 — 状態: **未着手**

### T904 [中][WebGPU][推論] WebGPU 全位置ロジット一括出力（`forward_many_logits`）の実装と Speculative Decoding（`T880`）再評価基盤 — 状態: **未着手**
- 背景: `T880` 見送りの主因だったバッチ全位置ロジット未対応を解消し、一括検証・perplexity 計測・Speculative Decoding 再評価の土台を整える。

#### T904.1 [中][WebGPU] `gpu/block.ts`・`forward.ts` への `forward_many_logits` 実装と Dawn CI 検証 — 状態: **未着手**
##### T904.1.1 [中][WebGPU] `src/runtime/gpu/block.ts` で全位置 hidden state に対する一括 classifier 投影・ロジット読み戻し経路を実装 — 状態: **未着手**
##### T904.1.2 [中][ランタイム] `src/runtime/forward.ts` へ `forwardManyLogits()` API を追加し CPU フォールバックと数値一致を確認 — 状態: **未着手**
##### T904.1.3 [中][CI] `gpu-prompt.yml`（Dawn）へ `forward_many_logits` 数値一致検証を編入 — 状態: **未着手**

#### T904.2 [低][推論] `forward_many_logits` 上での Speculative Decoding（`k=4` 一括検証）実測評価 — 状態: **未着手**
##### T904.2.1 [低][推論] `k=4` ドラフト一括検証プロトタイプで受理率 α 別（0.5 / 0.7 / 0.85）の実効 tok/s を実測 — 状態: **未着手**
##### T904.2.2 [低][運用] 実測結果に基づき `T880` のブラウザ統合採否を再判定し台帳へ反映 — 状態: **未着手**

### T905 [中][UI][性能] 初期バンドル軽量化（`gpu.js` 392 kB・`wake.js` 345 kB・`shaders.js` 279 kB・`katex.js` 259 kB の遅延分割） — 状態: **未着手**
- 背景: `T890` の `shiki-langs` 分割後も `gpu.js`・`wake.js`・`shaders.js`・`katex.js` が大きくモバイル初回起動とメモリ使用量を圧迫している。

#### T905.1 [中][UI] `katex`・`wake.js` のオンデマンド動的インポート化 — 状態: **未着手**
##### T905.1.1 [中][UI] 数式デリミタ検出時のみ `katex`（259 kB＋フォント群）を動的読み込みするよう `src/page/` の Markdown 描画を改修 — 状態: **未着手**
##### T905.1.2 [中][UI] `wake.js`（345 kB）の肥大要因を分析し初期表示不要モジュールを遅延インポートへ分離 — 状態: **未着手**

#### T905.2 [中][Worker] `gpu.js`・`shaders.js` の標準量子化チャンクと新世代拡張チャンクの動的分割 — 状態: **未着手**
##### T905.2.1 [中][Worker] `shaders.js`（279 kB）から MXFP4・ViT・MoE・3 値専用シェーダを動的チャンクへ分離 — 状態: **未着手**
##### T905.2.2 [中][Worker] `gpu.js`（392 kB）の拡張カーネル群をモデル特性に応じた遅延ロードへ変更し `dist-check.ts` ルール 12 を維持 — 状態: **未着手**

### T906 [中][CI][WGSL] `naga-cli` の `enable subgroups;` 対応追従と `validate_wgsl.ts` スキップ分岐の撤廃 — 状態: **未着手**
- 背景: `T898.1.2`（`71a10dba`）で `naga-cli 31.0.1` 未対応の `enable subgroups;` を一時スキップしている。

#### T906.1 [中][CI] 上流 `wgpu` / `naga-cli` の `subgroups` 対応版への更新 — 状態: **未着手**
##### T906.1.1 [中][CI] `.github/workflows/tests.yml` の `naga-cli` バージョンを `subgroups` 対応リリースへ更新 — 状態: **未着手**
##### T906.1.2 [中][WGSL] `scripts/validate_wgsl.ts` の `subgroups` スキップ分岐を撤去し全 351 生成シェーダ＋18 `.wgsl` を `naga` 完全検証化 — 状態: **未着手**

### T907 [低][型安全][整理] TypeScript 非 null アサーション（`!` 141→80 以下）と型キャスト（118→60 以下）の第 3 段階削減 — 状態: **未着手**
- 背景: `T891` で `SURE_MOST=141`・`CAST_MOST=118` まで削減済み。残存箇所を領域別に削減し型安全性をさらに高める。

#### T907.1 [低][型安全] `src/benchmark/`・`src/page/` の非 null アサーションとキャスト削減 — 状態: **未着手**
##### T907.1.1 [低][型安全] `src/benchmark/` の DOM 要素取得・テーブル整形の `!` と `as` を型ガードへ置換 — 状態: **未着手**
##### T907.1.2 [低][型安全] `src/page/` のコンポーネント・状態管理の `!` と `as` を削減 — 状態: **未着手**

#### T907.2 [低][型安全] `src/runtime/` の削減と `tests/types.ts` 上限引き下げ — 状態: **未着手**
##### T907.2.1 [低][型安全] `src/runtime/` の GPU・Worker 境界における残存 `!` と `as` を整理 — 状態: **未着手**
##### T907.2.2 [低][CI] `tests/types.ts` の `SURE_MOST`（≤80）・`CAST_MOST`（≤60）を引き下げ `npm run types` 通過を確認 — 状態: **未着手**

### T908 [低][カタログ][UX] 大型・3 値モデルのメモリ警告閾値統一（`T691` 残課題）と `maxBufferSize` 連動互換ガイド — 状態: **未着手**
- 背景: `T691` で保留だった 4 GB / 8 GB / 16 GB 警告文面の食い違いを整理し、iPhone Safari の `max buffer 683 MiB` 等と連動した端末適合表示を整備する。

#### T908.1 [低][カタログ] 4 GB / 8 GB / 16 GB 警告閾値と文面の統一（`T691` 残課題解消） — 状態: **未着手**
##### T908.1.1 [低][カタログ] Ternary Bonsai 4B（4 GB 端末）・Saluki 27B（8 GB 端末）・約 8,000 MB 対 16 GB 表記の閾値仕様を確定し `src/models/memory.ts` を更新 — 状態: **未着手**
##### T908.1.2 [低][テスト] `tests/contracts/models-check.ts` を新閾値に合わせて更新 — 状態: **未着手**

#### T908.2 [低][UI] WebGPU `maxBufferSize`・モバイル上限に連動した `ModelPicker` 互換バッジ表示 — 状態: **未着手**
##### T908.2.1 [低][UI] `ModelPicker.tsx` で端末メモリ／`maxBufferSize` 超過モデルに事前注意バッジと軽量代替案内を表示 — 状態: **未着手**
##### T908.2.2 [低][テスト] `tests/contracts/picker-ui-check.ts` へ互換バッジ表示の契約検証を追加 — 状態: **未着手**

### T909 [低][CI][ベンチマーク] `Run quick`（`?run=quick`・`T900`）の `bench-check.ts` ブラウザ E2E 編入 — 状態: **未着手**
- 背景: `T900` で追加した軽量・モバイル安全モードの回帰を防止するため CI で自動検証する。

#### T909.1 [低][CI] `tests/bench/bench-check.ts` への `?run=quick` 実行モード追加 — 状態: **未着手**
##### T909.1.1 [低][CI] `tests/bench/bench-check.ts` で `?run=quick` を実行し `device`・`cpu`・`gpu`・`nextgen` の 4 セクション完走と 5 段階 GPU 計画を検証 — 状態: **未着手**
##### T909.1.2 [低][CI] `?run=quick` 終了後の Markdown・JSON エクスポート整合検証と `.github/workflows/benchmark.yml` 編入 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
