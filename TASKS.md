# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T901 [最優先][Python優先][整理] 速度を少し犠牲にできる全領域の Python 正本化と重複・非ホットパス TypeScript の徹底整理 — 未着手
  - [ ] T901.1 [最優先][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 未着手
    - [ ] T901.1.1 [最優先][監査] `src/runtime/`・`scripts/`・`src/models/`・`src/benchmark/tables/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 未着手
    - [ ] T901.1.2 [最優先][設計] 「Python 正本（変換・翻訳・文書処理・トークナイザ・チェックポイント解析・制御・ビルド/検証スクリプト・カタログ生成）」と「WASM/WGSL/最小 TS（行列積・Attention・シェーダ・forward ループ・DOM/Worker/OPFS 接着）」の境界を `AGENTS.md`・`docs/architecture.md` へ明文化 — 未着手
  - [ ] T901.2 [最優先][Python] 変換・翻訳・文書処理・トークナイザの Python 正本一本化（約 3,258 行の重複 TS 削減） — 未着手
    - [ ] T901.2.1 [最優先][Python] 変換器（`src/runtime/convert/` 3 ファイル 1,224 行: `gguf-reader.ts`・`native-converter.ts`・`stream-writer.ts`）を `src/python/convert/` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T901.2.2 [最優先][Python] 翻訳・文書処理（`src/runtime/translate-native.ts` 785 行）を `src/python/engine/`（`translating.py`・`document.py`・`pretokenize.py`・`pfml.py`）正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T901.2.3 [高][Python] トークナイザ群（`src/runtime/tokenizer-bin.ts`・`tokenizer-bytebpe.ts`・`tokenizer-unigram.ts` 計 1,249 行）を `src/python/engine/tokenizer.py` 正本へ一本化し重複 TS を撤去 — 未着手
    - [ ] T901.2.4 [高][テスト] 変換・翻訳・トークナイザの契約テスト・pytest・ブラウザ E2E を Python 正本構成へ整合化 — 未着手
  - [ ] T901.3 [高][Python] チェックポイント解析・モデル起動制御・Jinja テンプレートの Python 正本一本化（約 1,852 行の重複 TS 削減） — 未着手
    - [ ] T901.3.1 [高][Python] チェックポイント解析（`checkpoint-dtype.ts` 213 行・`checkpoint-layout.ts` 598 行）を `src/python/engine/`（`checkpoint.py`・`dtypes.py`・`layout.py`・`layouts.py`）正本へ統一 — 未着手
    - [ ] T901.3.2 [高][Python] モデル起動・サンプリング制御・テンプレート（`native-llama.ts` 720 行・`native-core.ts` 143 行・`pyodide-optional.ts` 39 行・`jinja.ts` 43 行・`worker/native.ts` 67 行・`worker/template.ts` 60 行）を `src/python/engine/`（`model.py`・`generation.py`・`sampler.py`・`convert/template.py`）正本へ統一し計算ホットパスのみ `forward.ts` / `gpu/` を呼ぶ構造へ整理 — 未着手
    - [ ] T901.3.3 [高][テスト] `worker`・`native-*`・`pyodide-optional` 契約テストとブラウザ E2E を Python 正本構成へ更新 — 未着手
  - [ ] T901.4 [中][Python][ビルド] `scripts/` の非ホットパス TS ツール 7 本（1,442 行）の Python 統一 — 未着手
    - [ ] T901.4.1 [中][Python] WGSL ツール 2 本（`build_wgsl.ts` 71 行・`validate_wgsl.ts` 360 行）を `scripts/build_wgsl.py`・`scripts/validate_wgsl.py` へ移行 — 未着手
    - [ ] T901.4.2 [中][Python] カタログ検証・分割・更新ツール 5 本（`build_catalog_split.ts` 254 行・`verify_catalog.ts` 276 行・`check_hf_links.ts` 228 行・`update_catalog_entry.ts` 180 行・`export_catalog.ts` 73 行）を Python へ移行 — 未着手
    - [ ] T901.4.3 [中][CI] `package.json`・`Makefile`・`.github/workflows/` の呼び出し先を新 Python スクリプトへ切替え旧 `.ts` を削除 — 未着手
  - [ ] T901.5 [中][Python][整理] カタログ定義生成（`src/models/` 1,572 行）とベンチマーク表整形（`src/benchmark/tables/` 2,098 行）の Python 化範囲確定と移行 — 未着手
    - [ ] T901.5.1 [中][Python] `src/models/`（`builders.ts`・`formats.ts`・`picker-meta.ts`・`memory.ts` 等 1,572 行）のカタログ・メタデータ・メモリ計算生成を Python ビルド時生成へ移行しブラウザ側は静的 JSON 読込＋薄い型定義へ縮小 — 未着手
    - [ ] T901.5.2 [低][評価] `src/benchmark/tables/`（22 ファイル 2,098 行）の Markdown/JSON 整形を Pyodide Python 側へ移す場合の `/benchmark/` 起動コストとメリットを検証し採否を確定 — 未着手
    - [ ] T901.5.3 [低][Python] 採択した範囲の移行と `tests/bench/`・`tests/contracts/models-check.ts`・`picker-meta-check.ts` の整合化 — 未着手
  - [ ] T901.6 [高][Python][ランタイム] `src/runtime/forward/` ロード時プランニング・メモリ計算・GPU 適合判定（13 ファイル 1,724 行）の Python 正本化 — 未着手
    - [ ] T901.6.1 [高][Python] メモリ見積り・アーキテクチャ定義・サイズ計算（`memory.ts` 401 行・`architectures.ts`・`sizes.ts`・`kinds.ts`・`perlayer.ts`）を `src/python/engine/`（`plan.py`・`layout.py`・`modelsetup.py`）へ統合 — 未着手
    - [ ] T901.6.2 [高][Python] GPU 適合判定・経路選択・スキップ理由生成（`gpufit.ts` 290 行・`aloneplan.ts` 151 行・`choice.ts` 142 行・`backend.ts` 143 行・`reasons.ts` 89 行・`paths.ts`・`pairs.ts`・`blocks.ts`）を Python 正本へ統合し、`forward/` は 1 トークン実行ホットループのみへ縮退 — 未着手
    - [ ] T901.6.3 [中][テスト] `tests/runtime/`・`tests/contracts/plan-keys-check.ts`・`reasons-check.ts` を Python プラン正本構成へ整合化 — 未着手
  - [ ] T901.7 [中][Python][WGSL] `src/runtime/shaders/` の WGSL コード生成器（27 ファイル 6,980 行）の Python 化 — 未着手
    - [ ] T901.7.1 [中][Python] `src/runtime/shaders/*.ts`（静的・パラメータ化 WGSL 文字列生成）の生成方式を棚卸しし、ビルド時 Python 生成（`.wgsl` / バンドル）と Pyodide ロード時 Python 生成に分類 — 未着手
    - [ ] T901.7.2 [中][Python] 標準カーネル群（`matvec`・`attention`・`fused`・`prompt`・`sample` 等）の WGSL 生成器を Python へ移行し `shaders.js`（279 kB）を大幅削減 — 未着手
    - [ ] T901.7.3 [中][Python] 拡張カーネル群（`moe`・`mxfp4`・`sparse-attn`・`vit`・`superblocks`・`stateful` 等）の WGSL 生成器を Python へ移行し `naga` 検証・Dawn CI 一致を確認 — 未着手
  - [ ] T901.8 [低][Python][テスト] `tests/checks/`・`tests/contracts/` の静的検査・台帳・カタログ検証の `pytest`（Python）統合 — 未着手
    - [ ] T901.8.1 [低][テスト] `tests/checks/`（19 ファイル 2,846 行）のうちファイル・JSON・YAML・ドキュメント・台帳検査（`workflows-check`・`docs-check`・`dist-check` 等）を `pytest` へ移行 — 未着手
    - [ ] T901.8.2 [低][テスト] `tests/contracts/`（67 ファイル 10,757 行）のうち非ブラウザ・非 JS 固有のカタログ・スキーマ・台帳契約検査（`task-ledger-check`・`catalog-check`・`models-check`・`hf-links-check` 等）を `pytest` へ移行 — 未着手
    - [ ] T901.8.3 [低][CI] `package.json` の `contracts` スクリプトと `.github/workflows/tests.yml` を Python 静的検査＋最小 TS/ブラウザ検査構成へ整理 — 未着手
  - [ ] T901.9 [高][Python][Worker] `src/runtime/worker/` の非ホットパス制御・オーケストレーション（約 2,000 行）の Python 側寄せ — 未着手
    - [ ] T901.9.1 [高][Python] 変換進行・拡張メタ復元・重み配置判断（`convert.ts` 465 行・`conduct.ts` 200 行・`extensions.ts` 159 行・`alone.ts` 302 行・`weights.ts` 389 行）の判断ロジックを `src/python/` へ集約 — 未着手
    - [ ] T901.9.2 [中][Python] `worker/vision.ts`（404 行）の `mmproj` メタ解析・前処理制御を `src/python/engine/mmproj.py`・`video.py` へ寄せ、Worker TS は fetch/Cache/WebGPU 接着のみへ縮退 — 未着手
    - [ ] T901.9.3 [中][テスト] `tests/worker/`・`tests/worker-sink/` の契約テストを薄い Worker 接着構成へ更新 — 未着手
  - [ ] T901.10 [中][Python][スキーマ] `src/runtime/contracts/`（1,121 行）・`schemas.ts`（219 行）の Python 単一正本自動生成化 — 未着手
    - [ ] T901.10.1 [中][Python] `scripts/gen_schema.py` を拡張し Python 正本定義から `contracts/form.ts`・`plan.ts`・`conduct.ts`・`messages.ts`・`gpu/protocol.ts` を自動生成 — 未着手
    - [ ] T901.10.2 [中][Python] `src/runtime/schemas.ts` の Valibot 検証定義を Python スキーマ正本から自動生成し手書き二重管理を解消 — 未着手
    - [ ] T901.10.3 [中][CI] `python3 scripts/gen_schema.py --check` で全契約型・スキーマのドリフト 0 を CI 常時保証 — 未着手
  - [ ] T901.11 [低][Python][ベンチマーク] `src/runtime/benchmark/gpu/` の CPU リファレンス検算群（1,364 行）の Python 集約 — 未着手
    - [ ] T901.11.1 [低][評価] `check.ts`（236 行）・`layercheck.ts`（370 行）・`generatecheck.ts`（425 行）・`gpu/reference.ts`（246 行）・`halves.ts`（87 行）の検算ロジックと `src/python/engine/` の重複を整理 — 未着手
    - [ ] T901.11.2 [低][Python] 非ホットパスの CPU リファレンス検算を Python（Pyodide / pytest）正本へ集約し、TS 側は GPU 実行結果の受け渡しのみへ簡素化 — 未着手
    - [ ] T901.11.3 [低][テスト] `tests/bench/`・`tests/gpu-check/` を Python 検算正本へ整合化 — 未着手
  - [ ] T901.12 [低][Python][整理] `src/page/` 非 DOM ロジック（約 814 行）と `tests/**/*.sh` ハーネス（41 本 3,086 行）の Python 統一 — 未着手
    - [ ] T901.12.1 [低][評価] `src/page/` の非 DOM 純粋ロジック（`repository.ts` 240 行・`translating.ts` 94 行・`lines.ts` 91 行・`parameters.ts` 80 行・`address.ts` 63 行・`fields.ts` 60 行・`thought.ts` 54 行・`recovery.ts` 47 行・`remaining.ts` 42 行）のうち Python 側へ寄せられる範囲を判定 — 未着手
    - [ ] T901.12.2 [低][Python] `tests/browser/*.sh`・`tests/page/*.sh`・`tests/reference/*.sh`・`tests/scripts/*.sh`・`tests/suite/*.sh`（41 本 3,086 行）のテストランナー・ハーネスを Python（`pytest` / `tests/lib/`）へ段階統合 — 未着手
    - [ ] T901.12.3 [低][CI] `.github/workflows/` と `Makefile` から旧シェルスクリプト呼び出しを整理し Python ランナーへ統一 — 未着手
  - [ ] T901.13 [中][Python][ランタイム] `src/runtime/forward/` の新アーキテクチャ純 JS フォールバック群（1,008 行）の Python 正本統一 — 未着手
    - [ ] T901.13.1 [中][Python] `ergo.ts`（179 行）・`gated-residual.ts`（111 行）・`ngram-ple.ts`（126 行）・`sparse-attn.ts`（140 行）の純 JS フォールバックを `src/python/engine/`（`ergo_ops.py`・`gated_residual.py`・`ngram_ple.py`・`sparse_attn.py`）正本へ統一 — 未着手
    - [ ] T901.13.2 [中][Python] `expert-cache.ts`（233 行）・`tensors.ts`（219 行）のインデックス・レイアウト管理を `expert_index.py`・`tensors.py` へ寄せ、TS 側は OPFS バイナリ読み出しと WASM/WebGPU 渡しのみへ簡素化 — 未着手
    - [ ] T901.13.3 [中][テスト] `tests/runtime/extensions-dispatch-check.ts`・`expert-cache-tuning-check.ts`・`opfs-moe-offload-check.ts`・`tensors-check.ts` を Python 正本構成へ整合化 — 未着手
  - [ ] T901.14 [低][Python][GPU] `src/runtime/gpu/` のロード時静的メタ・ルーティング表（541 行）の Python 自動生成化 — 未着手
    - [ ] T901.14.1 [低][Python] `gpu/weights-route.ts`（116 行）・`packings.ts`（83 行）・`kinds.ts`（147 行）・`activations.ts`（12 行）の静的定義を `src/python/engine/`（`packing.py`・`dtypes.py`・`layers.py`）から `scripts/gen_schema.py` で自動生成 — 未着手
    - [ ] T901.14.2 [低][Python] `gpu/requests.ts`（119 行）・`timing.ts`（64 行）の集計・要求構築のうち非ホットパスを整理し `gpu/` を純粋な WebGPU コマンド実行層へ集約 — 未着手
    - [ ] T901.14.3 [低][テスト] `tests/gpu/`・`tests/contracts/plan-keys-check.ts` で自動生成表の整合を検証 — 未着手
  - [ ] T901.15 [低][整理][構成] `apps/`・`packages/` モノレポ骨格と実験プロトタイプ（`webnn.ts` 等）の Python 中心構成への整理 — 未着手
    - [ ] T901.15.1 [低][監査] `apps/web/`・`packages/{contracts,kernels,models,runtime,python}/` の実参照有無を調査し、Python 中心構成と矛盾する未使用 TS スタブを整理 — 未着手
    - [ ] T901.15.2 [低][整理] `src/runtime/webnn.ts`（72 行）等の未使用実験プロトタイプの存廃・配置を整理し `tests/contracts/webnn-check.ts` と整合化 — 未着手
    - [ ] T901.15.3 [低][ドキュメント] `README.md`・`docs/architecture.md` のディレクトリ構成図を整理後の Python 中心アーキテクチャへ更新 — 未着手
  - [ ] T901.16 [中][Python][整合] `/decide/` ロジックの `decide.py` 正本化とドキュメント（`README.md`・`docs/`）の Python 優先整合 — 未着手
    - [ ] T901.16.1 [中][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ寄せ UI を描画専用へ縮退 — 未着手
    - [ ] T901.16.2 [中][ドキュメント] `README.md`・`docs/architecture.md`・`docs/performance.md`・`docs/webgpu.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 未着手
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
- [ ] T910 [中][UX][オフライン] 完全オフライン動作（PWA・Service Worker アプリシェル／Pyodide ランタイムキャッシュ） — 未着手
  - [ ] T910.1 [中][オフライン] Web App Manifest と `public/coi.js` によるアプリシェル・WASM・Pyodide キャッシュ — 未着手
    - [ ] T910.1.1 [中][オフライン] `manifest.webmanifest` 追加と `public/coi.js` でのアプリシェル（HTML・JS・CSS・WASM）事前キャッシュ実装 — 未着手
    - [ ] T910.1.2 [中][オフライン] Pyodide ランタイム（WASM・stdlib・wheel）の Cache API 永続キャッシュとバージョン更新時の安全な入れ替え — 未着手
    - [ ] T910.1.3 [中][テスト] `tests/contracts/coi-js-check.ts` へオフラインキャッシュ契約テストを追加 — 未着手
  - [ ] T910.2 [低][UX] オフライン状態検知とキャッシュ済みモデル自動フィルタ — 未着手
    - [ ] T910.2.1 [低][UX] `navigator.onLine` 変化検知バナーとオフライン時の OPFS 保存済みモデル自動絞り込み表示 — 未着手
    - [ ] T910.2.2 [低][テスト] オフライン状態でのキャッシュ済みモデル起動 E2E 検証 — 未着手
- [ ] T911 [中][UX][永続化] 会話履歴のローカル永続化（リロード復元・マルチスレッド）と Python シリアライズ書き出し — 未着手
  - [ ] T911.1 [中][UX] ローカル会話履歴の永続化とスレッド切替 — 未着手
    - [ ] T911.1.1 [中][UX] IndexedDB / OPFS による会話スレッド保存・リロード時自動復元・スレッド新規作成／削除 — 未着手
    - [ ] T911.1.2 [低][UI] サイドバー／ドロワーによるスレッド一覧切替とモバイル操作性対応 — 未着手
  - [ ] T911.2 [低][Python] 会話履歴の Markdown / JSON エクスポート・インポート — 未着手
    - [ ] T911.2.1 [低][Python] Python 側での会話履歴 Markdown / JSON シリアライズ・デシリアライズ実装 — 未着手
    - [ ] T911.2.2 [低][テスト] 永続化・書き出し・読み込みラウンドトリップの単体テスト追加 — 未着手
- [ ] T912 [中][推論][Python] JSON Schema / 文法制約付きサンプリングの Python 正本実装と `/decide/` 強化 — 未着手
  - [ ] T912.1 [中][Python] Python 文法ベースロジットマスク（`src/python/engine/grammar.py`）の実装 — 未着手
    - [ ] T912.1.1 [中][Python] 軽量 JSON / JSON Schema 状態機械と許可トークンマスク生成を `src/python/engine/grammar.py` に実装 — 未着手
    - [ ] T912.1.2 [中][Python] `src/python/engine/sampler.py` へロジットマスクフックを結線し 1 トークンあたりのオーバーヘッドを計測 — 未着手
  - [ ] T912.2 [中][UI] `/decide/` への構造化出力強制モード統合と検証 — 未着手
    - [ ] T912.2.1 [中][Python] `src/python/engine/decide.py`・`decide.tsx` へ JSON Schema 強制オプションを結線 — 未着手
    - [ ] T912.2.2 [中][テスト] `pytest` で複雑 JSON Schema に対する 100% パース成功を自動検証 — 未着手
- [ ] T913 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 未着手
  - [ ] T913.1 [低][UI] 画像添付導線とパッチトークン予算表示の強化 — 未着手
    - [ ] T913.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V）・ドラッグ＆ドロップ・複数画像プレビューを追加 — 未着手
    - [ ] T913.1.2 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示 — 未着手
  - [ ] T913.2 [低][実機] モバイル高解像度画像の自動軽量リサイズと E2E 検証 — 未着手
    - [ ] T913.2.1 [低][実機] iPhone カメラ／写真ライブラリ由来の高解像度画像をモデル上限解像度へ事前縮小しメモリ消費を抑制 — 未着手
    - [ ] T913.2.2 [低][テスト] `tests/browser/` の画像添付・リサイズ・キャンセル E2E 検証を拡充 — 未着手
- [ ] T914 [高][メモリ][推論] KV キャッシュ Q8_0 量子化による長文メモリ半減（iPhone Safari・低 RAM 端末向け） — 未着手
  - [ ] T914.1 [高][Python] Python 正本での Q8_0 KV キャッシュ設計と品質検証 — 未着手
    - [ ] T914.1.1 [高][Python] `src/python/engine/` にブロック単位 Q8_0 KV キャッシュ量子化・逆量子化のリファレンス実装を追加 — 未着手
    - [ ] T914.1.2 [高][評価] 主要モデル（Llama 3.2・Qwen3・Gemma 3）で FP16 KV 対 Q8_0 KV の perplexity 差分とメモリ削減量を実測 — 未着手
  - [ ] T914.2 [中][カーネル][WebGPU] WASM SIMD・WebGPU Attention の Q8_0 KV 対応と自動切替 — 未着手
    - [ ] T914.2.1 [中][CPU] `kernels/` の `flash_attn` へ Q8_0 KV 読み書き経路を追加し `pytest` で数値一致を検証 — 未着手
    - [ ] T914.2.2 [中][WebGPU] WebGPU Attention シェーダの Q8_0 KV 対応と低メモリ端末／長文コンテキストでの自動有効化 — 未着手
- [ ] T915 [高][性能][Python] マルチターン Prefix KV キャッシュ再利用とシステムプロンプト KV の OPFS 永続化 — 未着手
  - [ ] T915.1 [高][Python] 共通プレフィックス一致判定と KV 位置巻き戻し再利用 — 未着手
    - [ ] T915.1.1 [高][Python] `src/python/engine/model.py`・`generation.py` に前回トークン列との最長共通プレフィックス検出と KV 位置巻き戻しを実装 — 未着手
    - [ ] T915.1.2 [高][テスト] マルチターン会話・編集再送信時の出力一致（フル prefill 対 Prefix 再利用）を `pytest` で検証 — 未着手
  - [ ] T915.2 [中][OPFS] 固定システムプロンプト／翻訳テンプレート KV の OPFS 保存・復元 — 未着手
    - [ ] T915.2.1 [中][Python] KV スナップショットのシリアライズ形式（モデル版・トークナイザハッシュ・プレフィックスハッシュ付き）を Python で定義 — 未着手
    - [ ] T915.2.2 [中][Worker] OPFS への KV スナップショット保存・読み込み・モデル更新時自動無効化を実装 — 未着手
- [ ] T916 [中][Python][エコシステム] `pyodide-llm` Python パッケージ公開 API（Pure Python Wheel・JupyterLite / Pyodide 3 行利用） — 未着手
  - [ ] T916.1 [中][Python] 公開 Python API ファサードと `pyproject.toml` パッケージ化 — 未着手
    - [ ] T916.1.1 [中][Python] `pyodide_llm` パッケージの公開 API（`load()`・`generate()`・`translate()`・`decide()`）を `src/python/` 上に整備 — 未着手
    - [ ] T916.1.2 [中][ビルド] `pyproject.toml` で Pure Python Wheel（`.whl`）をビルド可能にし、ビルド成果物と依存関係を検証 — 未着手
  - [ ] T916.2 [低][ドキュメント] JupyterLite / 汎用 Pyodide からの利用検証と導入ガイド — 未着手
    - [ ] T916.2.1 [低][テスト] 独立した Pyodide 環境で `.whl` 読み込み→モデル推論の最小 E2E 動作を確認 — 未着手
    - [ ] T916.2.2 [低][ドキュメント] `README.md`・`docs/` に Python API リファレンスと 3 行クイックスタートを追記 — 未着手
- [ ] T917 [中][CI][運用] 14 GitHub Actions ワークフローの実行時間・キャッシュ最適化とパイプライン簡素化 — 未着手
  - [ ] T917.1 [中][CI] ビルド・`naga`・WASM・Pyodide キャッシュ効率化とパスフィルタ最適化 — 未着手
    - [ ] T917.1.1 [中][CI] `deploy.yml`・`tests.yml`・`browsers.yml` のボトルネック工程を計測しキャッシュ鍵と並列ジョブ分割を最適化 — 未着手
    - [ ] T917.1.2 [中][CI] ドキュメント／台帳のみ変更時の不要ビルド・不要テストを安全にスキップするパス条件を整備 — 未着手
  - [ ] T917.2 [低][CI] `T901` 進行に連動した重複 TS 契約ジョブの `pytest` 集約 — 未着手
    - [ ] T917.2.1 [低][CI] Python へ移行完了した静的検査を `pytest` 単一ジョブへ統合し Node/Vitest 起動コストを削減 — 未着手
    - [ ] T917.2.2 [低][CI] 各ワークフローの実行時間サマリ出力を統一し遅延回帰を早期検知 — 未着手
- [ ] T918 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 未着手
  - [ ] T918.1 [低][Python] 多言語・タスク横断ミニ評価セットと Perplexity / 出力一致ランナー — 未着手
    - [ ] T918.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の再現可能な固定評価セットと Python スコアリングランナーを整備 — 未着手
    - [ ] T918.1.2 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン Perplexity とトークン一致率を記録 — 未着手
  - [ ] T918.2 [低][CI] 品質劣化閾値チェックと回帰レポート自動生成 — 未着手
    - [ ] T918.2.1 [低][Python] ベースライン比の Perplexity 悪化閾値チェックと Markdown 比較表生成を実装 — 未着手
    - [ ] T918.2.2 [低][CI] 量子化・カーネル変更 PR／ワークフロー手動起動で回帰レポートを出力 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」の順で進める。

### T901 [最優先][Python優先][整理] 速度を少し犠牲にできる全領域の Python 正本化と重複・非ホットパス TypeScript の徹底整理 — 状態: **未着手**
- 背景: 本リポジトリ（`pyodide-llm`）は「なるべく Python（速度を少し犠牲にできる部分はすべて Python）、真の計算ホットパス（WASM SIMD・WebGPU/WGSL・トークン実行ループ）と最小限のブラウザ／Worker／UI 接着のみ TypeScript」が基本方針（`AGENTS.md`）。全ファイル棚卸しの結果、`src/runtime/` の重複 TS（約 5,110 行）・`scripts/*.ts`（1,442 行）・`src/models/`（1,572 行）・`src/benchmark/tables/`（2,098 行）に加え、`src/runtime/forward/` のロード時プランニング群（1,724 行）・`src/runtime/shaders/` の WGSL コード生成器（6,980 行）・`tests/checks/` と `tests/contracts/` の静的検査群（約 13,600 行の一部）まで Python 集約範囲が広がることが判明した。

#### T901.1 [最優先][監査] 全 TS ファイルのホットパス／非ホットパス分類と境界明文化 — 状態: **未着手**
##### T901.1.1 [最優先][監査] `src/runtime/`・`scripts/`・`src/models/`・`src/benchmark/tables/` の全 TS ファイルと `src/python/` の重複・速度影響一覧を作成 — 状態: **未着手**
##### T901.1.2 [最優先][設計] 「Python 正本（変換・翻訳・文書処理・トークナイザ・チェックポイント解析・制御・ビルド/検証スクリプト・カタログ生成）」と「WASM/WGSL/最小 TS（行列積・Attention・シェーダ・forward ループ・DOM/Worker/OPFS 接着）」の境界を `AGENTS.md`・`docs/architecture.md` へ明文化 — 状態: **未着手**

#### T901.2 [最優先][Python] 変換・翻訳・文書処理・トークナイザの Python 正本一本化（約 3,258 行の重複 TS 削減） — 状態: **未着手**
##### T901.2.1 [最優先][Python] 変換器（`src/runtime/convert/` 3 ファイル 1,224 行: `gguf-reader.ts`・`native-converter.ts`・`stream-writer.ts`）を `src/python/convert/` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T901.2.2 [最優先][Python] 翻訳・文書処理（`src/runtime/translate-native.ts` 785 行）を `src/python/engine/`（`translating.py`・`document.py`・`pretokenize.py`・`pfml.py`）正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T901.2.3 [高][Python] トークナイザ群（`src/runtime/tokenizer-bin.ts`・`tokenizer-bytebpe.ts`・`tokenizer-unigram.ts` 計 1,249 行）を `src/python/engine/tokenizer.py` 正本へ一本化し重複 TS を撤去 — 状態: **未着手**
##### T901.2.4 [高][テスト] 変換・翻訳・トークナイザの契約テスト・pytest・ブラウザ E2E を Python 正本構成へ整合化 — 状態: **未着手**

#### T901.3 [高][Python] チェックポイント解析・モデル起動制御・Jinja テンプレートの Python 正本一本化（約 1,852 行の重複 TS 削減） — 状態: **未着手**
##### T901.3.1 [高][Python] チェックポイント解析（`checkpoint-dtype.ts` 213 行・`checkpoint-layout.ts` 598 行）を `src/python/engine/`（`checkpoint.py`・`dtypes.py`・`layout.py`・`layouts.py`）正本へ統一 — 状態: **未着手**
##### T901.3.2 [高][Python] モデル起動・サンプリング制御・テンプレート（`native-llama.ts` 720 行・`native-core.ts` 143 行・`pyodide-optional.ts` 39 行・`jinja.ts` 43 行・`worker/native.ts` 67 行・`worker/template.ts` 60 行）を `src/python/engine/`（`model.py`・`generation.py`・`sampler.py`・`convert/template.py`）正本へ統一し計算ホットパスのみ `forward.ts` / `gpu/` を呼ぶ構造へ整理 — 状態: **未着手**
##### T901.3.3 [高][テスト] `worker`・`native-*`・`pyodide-optional` 契約テストとブラウザ E2E を Python 正本構成へ更新 — 状態: **未着手**

#### T901.4 [中][Python][ビルド] `scripts/` の非ホットパス TS ツール 7 本（1,442 行）の Python 統一 — 状態: **未着手**
##### T901.4.1 [中][Python] WGSL ツール 2 本（`build_wgsl.ts` 71 行・`validate_wgsl.ts` 360 行）を `scripts/build_wgsl.py`・`scripts/validate_wgsl.py` へ移行 — 状態: **未着手**
##### T901.4.2 [中][Python] カタログ検証・分割・更新ツール 5 本（`build_catalog_split.ts` 254 行・`verify_catalog.ts` 276 行・`check_hf_links.ts` 228 行・`update_catalog_entry.ts` 180 行・`export_catalog.ts` 73 行）を Python へ移行 — 状態: **未着手**
##### T901.4.3 [中][CI] `package.json`・`Makefile`・`.github/workflows/` の呼び出し先を新 Python スクリプトへ切替え旧 `.ts` を削除 — 状態: **未着手**

#### T901.5 [中][Python][整理] カタログ定義生成（`src/models/` 1,572 行）とベンチマーク表整形（`src/benchmark/tables/` 2,098 行）の Python 化範囲確定と移行 — 状態: **未着手**
##### T901.5.1 [中][Python] `src/models/`（`builders.ts`・`formats.ts`・`picker-meta.ts`・`memory.ts` 等 1,572 行）のカタログ・メタデータ・メモリ計算生成を Python ビルド時生成へ移行しブラウザ側は静的 JSON 読込＋薄い型定義へ縮小 — 状態: **未着手**
##### T901.5.2 [低][評価] `src/benchmark/tables/`（22 ファイル 2,098 行）の Markdown/JSON 整形を Pyodide Python 側へ移す場合の `/benchmark/` 起動コストとメリットを検証し採否を確定 — 状態: **未着手**
##### T901.5.3 [低][Python] 採択した範囲の移行と `tests/bench/`・`tests/contracts/models-check.ts`・`picker-meta-check.ts` の整合化 — 状態: **未着手**

#### T901.6 [高][Python][ランタイム] `src/runtime/forward/` ロード時プランニング・メモリ計算・GPU 適合判定（13 ファイル 1,724 行）の Python 正本化 — 状態: **未着手**
##### T901.6.1 [高][Python] メモリ見積り・アーキテクチャ定義・サイズ計算（`memory.ts` 401 行・`architectures.ts`・`sizes.ts`・`kinds.ts`・`perlayer.ts`）を `src/python/engine/`（`plan.py`・`layout.py`・`modelsetup.py`）へ統合 — 状態: **未着手**
##### T901.6.2 [高][Python] GPU 適合判定・経路選択・スキップ理由生成（`gpufit.ts` 290 行・`aloneplan.ts` 151 行・`choice.ts` 142 行・`backend.ts` 143 行・`reasons.ts` 89 行・`paths.ts`・`pairs.ts`・`blocks.ts`）を Python 正本へ統合し、`forward/` は 1 トークン実行ホットループのみへ縮退 — 状態: **未着手**
##### T901.6.3 [中][テスト] `tests/runtime/`・`tests/contracts/plan-keys-check.ts`・`reasons-check.ts` を Python プラン正本構成へ整合化 — 状態: **未着手**

#### T901.7 [中][Python][WGSL] `src/runtime/shaders/` の WGSL コード生成器（27 ファイル 6,980 行）の Python 化 — 状態: **未着手**
##### T901.7.1 [中][Python] `src/runtime/shaders/*.ts`（静的・パラメータ化 WGSL 文字列生成）の生成方式を棚卸しし、ビルド時 Python 生成（`.wgsl` / バンドル）と Pyodide ロード時 Python 生成に分類 — 状態: **未着手**
##### T901.7.2 [中][Python] 標準カーネル群（`matvec`・`attention`・`fused`・`prompt`・`sample` 等）の WGSL 生成器を Python へ移行し `shaders.js`（279 kB）を大幅削減 — 状態: **未着手**
##### T901.7.3 [中][Python] 拡張カーネル群（`moe`・`mxfp4`・`sparse-attn`・`vit`・`superblocks`・`stateful` 等）の WGSL 生成器を Python へ移行し `naga` 検証・Dawn CI 一致を確認 — 状態: **未着手**

#### T901.8 [低][Python][テスト] `tests/checks/`・`tests/contracts/` の静的検査・台帳・カタログ検証の `pytest`（Python）統合 — 状態: **未着手**
##### T901.8.1 [低][テスト] `tests/checks/`（19 ファイル 2,846 行）のうちファイル・JSON・YAML・ドキュメント・台帳検査（`workflows-check`・`docs-check`・`dist-check` 等）を `pytest` へ移行 — 状態: **未着手**
##### T901.8.2 [低][テスト] `tests/contracts/`（67 ファイル 10,757 行）のうち非ブラウザ・非 JS 固有のカタログ・スキーマ・台帳契約検査（`task-ledger-check`・`catalog-check`・`models-check`・`hf-links-check` 等）を `pytest` へ移行 — 状態: **未着手**
##### T901.8.3 [低][CI] `package.json` の `contracts` スクリプトと `.github/workflows/tests.yml` を Python 静的検査＋最小 TS/ブラウザ検査構成へ整理 — 状態: **未着手**

#### T901.9 [高][Python][Worker] `src/runtime/worker/` の非ホットパス制御・オーケストレーション（約 2,000 行）の Python 側寄せ — 状態: **未着手**
##### T901.9.1 [高][Python] 変換進行・拡張メタ復元・重み配置判断（`convert.ts` 465 行・`conduct.ts` 200 行・`extensions.ts` 159 行・`alone.ts` 302 行・`weights.ts` 389 行）の判断ロジックを `src/python/` へ集約 — 状態: **未着手**
##### T901.9.2 [中][Python] `worker/vision.ts`（404 行）の `mmproj` メタ解析・前処理制御を `src/python/engine/mmproj.py`・`video.py` へ寄せ、Worker TS は fetch/Cache/WebGPU 接着のみへ縮退 — 状態: **未着手**
##### T901.9.3 [中][テスト] `tests/worker/`・`tests/worker-sink/` の契約テストを薄い Worker 接着構成へ更新 — 状態: **未着手**

#### T901.10 [中][Python][スキーマ] `src/runtime/contracts/`（1,121 行）・`schemas.ts`（219 行）の Python 単一正本自動生成化 — 状態: **未着手**
##### T901.10.1 [中][Python] `scripts/gen_schema.py` を拡張し Python 正本定義から `contracts/form.ts`・`plan.ts`・`conduct.ts`・`messages.ts`・`gpu/protocol.ts` を自動生成 — 状態: **未着手**
##### T901.10.2 [中][Python] `src/runtime/schemas.ts` の Valibot 検証定義を Python スキーマ正本から自動生成し手書き二重管理を解消 — 状態: **未着手**
##### T901.10.3 [中][CI] `python3 scripts/gen_schema.py --check` で全契約型・スキーマのドリフト 0 を CI 常時保証 — 状態: **未着手**

#### T901.11 [低][Python][ベンチマーク] `src/runtime/benchmark/gpu/` の CPU リファレンス検算群（1,364 行）の Python 集約 — 状態: **未着手**
##### T901.11.1 [低][評価] `check.ts`（236 行）・`layercheck.ts`（370 行）・`generatecheck.ts`（425 行）・`gpu/reference.ts`（246 行）・`halves.ts`（87 行）の検算ロジックと `src/python/engine/` の重複を整理 — 状態: **未着手**
##### T901.11.2 [低][Python] 非ホットパスの CPU リファレンス検算を Python（Pyodide / pytest）正本へ集約し、TS 側は GPU 実行結果の受け渡しのみへ簡素化 — 状態: **未着手**
##### T901.11.3 [低][テスト] `tests/bench/`・`tests/gpu-check/` を Python 検算正本へ整合化 — 状態: **未着手**

#### T901.12 [低][Python][整理] `src/page/` 非 DOM ロジック（約 814 行）と `tests/**/*.sh` ハーネス（41 本 3,086 行）の Python 統一 — 状態: **未着手**
##### T901.12.1 [低][評価] `src/page/` の非 DOM 純粋ロジック（`repository.ts` 240 行・`translating.ts` 94 行・`lines.ts` 91 行・`parameters.ts` 80 行・`address.ts` 63 行・`fields.ts` 60 行・`thought.ts` 54 行・`recovery.ts` 47 行・`remaining.ts` 42 行）のうち Python 側へ寄せられる範囲を判定 — 状態: **未着手**
##### T901.12.2 [低][Python] `tests/browser/*.sh`・`tests/page/*.sh`・`tests/reference/*.sh`・`tests/scripts/*.sh`・`tests/suite/*.sh`（41 本 3,086 行）のテストランナー・ハーネスを Python（`pytest` / `tests/lib/`）へ段階統合 — 状態: **未着手**
##### T901.12.3 [低][CI] `.github/workflows/` と `Makefile` から旧シェルスクリプト呼び出しを整理し Python ランナーへ統一 — 状態: **未着手**

#### T901.13 [中][Python][ランタイム] `src/runtime/forward/` の新アーキテクチャ純 JS フォールバック群（1,008 行）の Python 正本統一 — 状態: **未着手**
##### T901.13.1 [中][Python] `ergo.ts`（179 行）・`gated-residual.ts`（111 行）・`ngram-ple.ts`（126 行）・`sparse-attn.ts`（140 行）の純 JS フォールバックを `src/python/engine/`（`ergo_ops.py`・`gated_residual.py`・`ngram_ple.py`・`sparse_attn.py`）正本へ統一 — 状態: **未着手**
##### T901.13.2 [中][Python] `expert-cache.ts`（233 行）・`tensors.ts`（219 行）のインデックス・レイアウト管理を `expert_index.py`・`tensors.py` へ寄せ、TS 側は OPFS バイナリ読み出しと WASM/WebGPU 渡しのみへ簡素化 — 状態: **未着手**
##### T901.13.3 [中][テスト] `tests/runtime/extensions-dispatch-check.ts`・`expert-cache-tuning-check.ts`・`opfs-moe-offload-check.ts`・`tensors-check.ts` を Python 正本構成へ整合化 — 状態: **未着手**

#### T901.14 [低][Python][GPU] `src/runtime/gpu/` のロード時静的メタ・ルーティング表（541 行）の Python 自動生成化 — 状態: **未着手**
##### T901.14.1 [低][Python] `gpu/weights-route.ts`（116 行）・`packings.ts`（83 行）・`kinds.ts`（147 行）・`activations.ts`（12 行）の静的定義を `src/python/engine/`（`packing.py`・`dtypes.py`・`layers.py`）から `scripts/gen_schema.py` で自動生成 — 状態: **未着手**
##### T901.14.2 [低][Python] `gpu/requests.ts`（119 行）・`timing.ts`（64 行）の集計・要求構築のうち非ホットパスを整理し `gpu/` を純粋な WebGPU コマンド実行層へ集約 — 状態: **未着手**
##### T901.14.3 [低][テスト] `tests/gpu/`・`tests/contracts/plan-keys-check.ts` で自動生成表の整合を検証 — 状態: **未着手**

#### T901.15 [低][整理][構成] `apps/`・`packages/` モノレポ骨格と実験プロトタイプ（`webnn.ts` 等）の Python 中心構成への整理 — 状態: **未着手**
##### T901.15.1 [低][監査] `apps/web/`・`packages/{contracts,kernels,models,runtime,python}/` の実参照有無を調査し、Python 中心構成と矛盾する未使用 TS スタブを整理 — 状態: **未着手**
##### T901.15.2 [低][整理] `src/runtime/webnn.ts`（72 行）等の未使用実験プロトタイプの存廃・配置を整理し `tests/contracts/webnn-check.ts` と整合化 — 状態: **未着手**
##### T901.15.3 [低][ドキュメント] `README.md`・`docs/architecture.md` のディレクトリ構成図を整理後の Python 中心アーキテクチャへ更新 — 状態: **未着手**

#### T901.16 [中][Python][整合] `/decide/` ロジックの `decide.py` 正本化とドキュメント（`README.md`・`docs/`）の Python 優先整合 — 状態: **未着手**
##### T901.16.1 [中][Python] `src/page/decide.tsx`（198 行）のプロンプト構築・結果パース・検証ロジックを `src/python/engine/decide.py` 正本へ寄せ UI を描画専用へ縮退 — 状態: **未着手**
##### T901.16.2 [中][ドキュメント] `README.md`・`docs/architecture.md`・`docs/performance.md`・`docs/webgpu.md` の「Pyodide-zero」前提表現を Python 優先方針へ整合更新 — 状態: **未着手**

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

### T910 [中][UX][オフライン] 完全オフライン動作（PWA・Service Worker アプリシェル／Pyodide ランタイムキャッシュ） — 状態: **未着手**
- 背景: 変換済みモデルは OPFS に保存されるが、アプリ本体や Pyodide ランタイムはオンライン前提のまま。機内モードでもキャッシュ済みモデルをそのまま推論できるようにする。

#### T910.1 [中][オフライン] Web App Manifest と `public/coi.js` によるアプリシェル・WASM・Pyodide キャッシュ — 状態: **未着手**
##### T910.1.1 [中][オフライン] `manifest.webmanifest` 追加と `public/coi.js` でのアプリシェル（HTML・JS・CSS・WASM）事前キャッシュ実装 — 状態: **未着手**
##### T910.1.2 [中][オフライン] Pyodide ランタイム（WASM・stdlib・wheel）の Cache API 永続キャッシュとバージョン更新時の安全な入れ替え — 状態: **未着手**
##### T910.1.3 [中][テスト] `tests/contracts/coi-js-check.ts` へオフラインキャッシュ契約テストを追加 — 状態: **未着手**

#### T910.2 [低][UX] オフライン状態検知とキャッシュ済みモデル自動フィルタ — 状態: **未着手**
##### T910.2.1 [低][UX] `navigator.onLine` 変化検知バナーとオフライン時の OPFS 保存済みモデル自動絞り込み表示 — 状態: **未着手**
##### T910.2.2 [低][テスト] オフライン状態でのキャッシュ済みモデル起動 E2E 検証 — 状態: **未着手**

### T911 [中][UX][永続化] 会話履歴のローカル永続化（リロード復元・マルチスレッド）と Python シリアライズ書き出し — 状態: **未着手**
- 背景: iPhone Safari のタブ再読み込み等で会話履歴が消えてしまうため、ブラウザローカル完結の永続化とエクスポート機能を整備する。

#### T911.1 [中][UX] ローカル会話履歴の永続化とスレッド切替 — 状態: **未着手**
##### T911.1.1 [中][UX] IndexedDB / OPFS による会話スレッド保存・リロード時自動復元・スレッド新規作成／削除 — 状態: **未着手**
##### T911.1.2 [低][UI] サイドバー／ドロワーによるスレッド一覧切替とモバイル操作性対応 — 状態: **未着手**

#### T911.2 [低][Python] 会話履歴の Markdown / JSON エクスポート・インポート — 状態: **未着手**
##### T911.2.1 [低][Python] Python 側での会話履歴 Markdown / JSON シリアライズ・デシリアライズ実装 — 状態: **未着手**
##### T911.2.2 [低][テスト] 永続化・書き出し・読み込みラウンドトリップの単体テスト追加 — 状態: **未着手**

### T912 [中][推論][Python] JSON Schema / 文法制約付きサンプリングの Python 正本実装と `/decide/` 強化 — 状態: **未着手**
- 背景: `/decide/` の構造化判定はプロンプト指示のみに依存しており出力崩れが起こりうる。Python 側ロジットマスクで 100% 妥当な JSON 出力を保証する。

#### T912.1 [中][Python] Python 文法ベースロジットマスク（`src/python/engine/grammar.py`）の実装 — 状態: **未着手**
##### T912.1.1 [中][Python] 軽量 JSON / JSON Schema 状態機械と許可トークンマスク生成を `src/python/engine/grammar.py` に実装 — 状態: **未着手**
##### T912.1.2 [中][Python] `src/python/engine/sampler.py` へロジットマスクフックを結線し 1 トークンあたりのオーバーヘッドを計測 — 状態: **未着手**

#### T912.2 [中][UI] `/decide/` への構造化出力強制モード統合と検証 — 状態: **未着手**
##### T912.2.1 [中][Python] `src/python/engine/decide.py`・`decide.tsx` へ JSON Schema 強制オプションを結線 — 状態: **未着手**
##### T912.2.2 [中][テスト] `pytest` で複雑 JSON Schema に対する 100% パース成功を自動検証 — 状態: **未着手**

### T913 [低][マルチモーダル][UX] マルチモーダル添付 UX 拡充（貼付・複数画像・パッチ予算表示・モバイル軽量リサイズ） — 状態: **未着手**
- 背景: `T887` で画像・動画フレーム入力は動作するが、クリップボード貼付・複数画像・パッチ消費トークン可視化・iPhone 高解像度写真の軽量リサイズを整備して実用性を高める。

#### T913.1 [低][UI] 画像添付導線とパッチトークン予算表示の強化 — 状態: **未着手**
##### T913.1.1 [低][UI] `src/page/image.ts` へクリップボード貼付（Ctrl+V）・ドラッグ＆ドロップ・複数画像プレビューを追加 — 状態: **未着手**
##### T913.1.2 [低][Python] Python 側 `mmproj.py` のパッチ計算と連動した想定消費トークン数・メモリ目安表示 — 状態: **未着手**

#### T913.2 [低][実機] モバイル高解像度画像の自動軽量リサイズと E2E 検証 — 状態: **未着手**
##### T913.2.1 [低][実機] iPhone カメラ／写真ライブラリ由来の高解像度画像をモデル上限解像度へ事前縮小しメモリ消費を抑制 — 状態: **未着手**
##### T913.2.2 [低][テスト] `tests/browser/` の画像添付・リサイズ・キャンセル E2E 検証を拡充 — 状態: **未着手**

### T914 [高][メモリ][推論] KV キャッシュ Q8_0 量子化による長文メモリ半減（iPhone Safari・低 RAM 端末向け） — 状態: **未着手**
- 背景: 現行の KV キャッシュは FP16 固定。iPhone Safari（`max buffer 683 MiB`・タブ上限 2〜3 GB）で長文コンテキストを安全に伸ばすため Q8_0 KV 量子化を導入する。

#### T914.1 [高][Python] Python 正本での Q8_0 KV キャッシュ設計と品質検証 — 状態: **未着手**
##### T914.1.1 [高][Python] `src/python/engine/` にブロック単位 Q8_0 KV キャッシュ量子化・逆量子化のリファレンス実装を追加 — 状態: **未着手**
##### T914.1.2 [高][評価] 主要モデル（Llama 3.2・Qwen3・Gemma 3）で FP16 KV 対 Q8_0 KV の perplexity 差分とメモリ削減量を実測 — 状態: **未着手**

#### T914.2 [中][カーネル][WebGPU] WASM SIMD・WebGPU Attention の Q8_0 KV 対応と自動切替 — 状態: **未着手**
##### T914.2.1 [中][CPU] `kernels/` の `flash_attn` へ Q8_0 KV 読み書き経路を追加し `pytest` で数値一致を検証 — 状態: **未着手**
##### T914.2.2 [中][WebGPU] WebGPU Attention シェーダの Q8_0 KV 対応と低メモリ端末／長文コンテキストでの自動有効化 — 状態: **未着手**

### T915 [高][性能][Python] マルチターン Prefix KV キャッシュ再利用とシステムプロンプト KV の OPFS 永続化 — 状態: **未着手**
- 背景: 複数ターンの会話や固定システムプロンプト・翻訳プロンプトで先頭共通トークンを毎回再 prefill しないことで、特に iPhone の初回応答時間（TTFT）を大幅に短縮する。

#### T915.1 [高][Python] 共通プレフィックス一致判定と KV 位置巻き戻し再利用 — 状態: **未着手**
##### T915.1.1 [高][Python] `src/python/engine/model.py`・`generation.py` に前回トークン列との最長共通プレフィックス検出と KV 位置巻き戻しを実装 — 状態: **未着手**
##### T915.1.2 [高][テスト] マルチターン会話・編集再送信時の出力一致（フル prefill 対 Prefix 再利用）を `pytest` で検証 — 状態: **未着手**

#### T915.2 [中][OPFS] 固定システムプロンプト／翻訳テンプレート KV の OPFS 保存・復元 — 状態: **未着手**
##### T915.2.1 [中][Python] KV スナップショットのシリアライズ形式（モデル版・トークナイザハッシュ・プレフィックスハッシュ付き）を Python で定義 — 状態: **未着手**
##### T915.2.2 [中][Worker] OPFS への KV スナップショット保存・読み込み・モデル更新時自動無効化を実装 — 状態: **未着手**

### T916 [中][Python][エコシステム] `pyodide-llm` Python パッケージ公開 API（Pure Python Wheel・JupyterLite / Pyodide 3 行利用） — 状態: **未着手**
- 背景: プロジェクト名通り Pyodide 上の Python ライブラリとして再利用しやすくし、デモページ以外（JupyterLite・独立 HTML・ローカル Python）からも統一 API で呼べるようにする。

#### T916.1 [中][Python] 公開 Python API ファサードと `pyproject.toml` パッケージ化 — 状態: **未着手**
##### T916.1.1 [中][Python] `pyodide_llm` パッケージの公開 API（`load()`・`generate()`・`translate()`・`decide()`）を `src/python/` 上に整備 — 状態: **未着手**
##### T916.1.2 [中][ビルド] `pyproject.toml` で Pure Python Wheel（`.whl`）をビルド可能にし、ビルド成果物と依存関係を検証 — 状態: **未着手**

#### T916.2 [低][ドキュメント] JupyterLite / 汎用 Pyodide からの利用検証と導入ガイド — 状態: **未着手**
##### T916.2.1 [低][テスト] 独立した Pyodide 環境で `.whl` 読み込み→モデル推論の最小 E2E 動作を確認 — 状態: **未着手**
##### T916.2.2 [低][ドキュメント] `README.md`・`docs/` に Python API リファレンスと 3 行クイックスタートを追記 — 状態: **未着手**

### T917 [中][CI][運用] 14 GitHub Actions ワークフローの実行時間・キャッシュ最適化とパイプライン簡素化 — 状態: **未着手**
- 背景: `Deploy to GitHub Pages` が約 5 分かかるなど 14 ワークフロー全体の所要時間と重複実行が大きい。キャッシュ効率化と Python 統合後の構成整理で回転速度を上げる。

#### T917.1 [中][CI] ビルド・`naga`・WASM・Pyodide キャッシュ効率化とパスフィルタ最適化 — 状態: **未着手**
##### T917.1.1 [中][CI] `deploy.yml`・`tests.yml`・`browsers.yml` のボトルネック工程を計測しキャッシュ鍵と並列ジョブ分割を最適化 — 状態: **未着手**
##### T917.1.2 [中][CI] ドキュメント／台帳のみ変更時の不要ビルド・不要テストを安全にスキップするパス条件を整備 — 状態: **未着手**

#### T917.2 [低][CI] `T901` 進行に連動した重複 TS 契約ジョブの `pytest` 集約 — 状態: **未着手**
##### T917.2.1 [低][CI] Python へ移行完了した静的検査を `pytest` 単一ジョブへ統合し Node/Vitest 起動コストを削減 — 状態: **未着手**
##### T917.2.2 [低][CI] 各ワークフローの実行時間サマリ出力を統一し遅延回帰を早期検知 — 状態: **未着手**

### T918 [低][品質][評価] Python 正本による量子化フォーマット横断の自動品質回帰ベンチ（Q8_0 / Q4_K / MXFP4 / 3 値 / 1-bit） — 状態: **未着手**
- 背景: 量子化方式・カーネル・シェーダ変更時に品質劣化を見落とさないよう、日本語・英語・コード・翻訳の小規模評価セットを Python で一元実行できる回帰ベンチを整備する。

#### T918.1 [低][Python] 多言語・タスク横断ミニ評価セットと Perplexity / 出力一致ランナー — 状態: **未着手**
##### T918.1.1 [低][Python] `tests/eval/` に日本語・英語・コード・翻訳の再現可能な固定評価セットと Python スコアリングランナーを整備 — 状態: **未着手**
##### T918.1.2 [低][評価] Q8_0・Q4_K・MXFP4・3 値・1-bit 各形式のベースライン Perplexity とトークン一致率を記録 — 状態: **未着手**

#### T918.2 [低][CI] 品質劣化閾値チェックと回帰レポート自動生成 — 状態: **未着手**
##### T918.2.1 [低][Python] ベースライン比の Perplexity 悪化閾値チェックと Markdown 比較表生成を実装 — 状態: **未着手**
##### T918.2.2 [低][CI] 量子化・カーネル変更 PR／ワークフロー手動起動で回帰レポートを出力 — 状態: **未着手**

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
