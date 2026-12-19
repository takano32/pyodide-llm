# 過去履歴の圧縮分析レポート（T1〜T3153・累計 6,518 コミット）

作成日: 2026-12-18

## 1. 履歴の 3 フェーズ圧縮サマリ

| フェーズ | タスク帯 | 主な到達点 | 固定化された不変条件・教訓 |
|---|---|---|---|
| **基盤構築期** | `T1`〜`T899` | Pyodide 推論エンジン・WASM SIMD / Memory64 カーネル・WebGPU パイプライン・COI Service Worker・台帳システム確立 | 依存バージョン非固定・Python 優先方針・`any`/`@ts-*` 0 件・実機 Jetsam/COI 制約の契約テスト化 |
| **機能拡張・境界整備期** | `T900`〜`T2821` | 3 層境界（Python / Worker Pyodide / TS・AS・WGSL）明文化・RAG/MCP/音声/ViT/LoRA/Prefix KV/SDK/15 CI 整備 | 実測で費用対効果の低い最適化（`T551`/`T566`/`T578`/`T579.2`/`T880`/`T881`）を `wont-do.md` へ明示隔離 |
| **大規模モデル・飽和検証期** | `T2822`〜`T3153` | 152 ファミリー・2,121 カタログモデル・410+29 WGSL・Vitest 655/3,400・pytest 13,885 全通過・Vite 動的 import 警告 0 件 | `TASKS.md` / `docs/tasks/README.md` / `CHANGELOG.md` が直近 300 コミットの約 67% を占め、台帳・境界・規約ズレが CI 失敗の主因 |

## 2. 定量分析で抽出した 6 つの構造的ボトルネック

1. **事前ゲート漏れによる CI 再発**: 直近の `Deploy to GitHub Pages` 失敗は `silent-check`・`python-ts-boundary.md` 未登録・`task-ledger-check.ts` の `T<num>` プレフィックス欠落に集中（→ `T3154`）。
2. **Python アーカイブ予算の逼迫**: `ui.zip`（69.1 / 72.0 KB・占有率 96.0%）・`engine.zip`（570.5 / 600.0 KB・95.1%）・`core.zip`（475.1 / 500.0 KB・95.0%）・`converter.zip`（399.1 / 430.0 KB・92.8%）が上限直前で、docstring 比率 7〜11% の圧縮なしでは次段の Python 移行が詰まる（→ `T3155`）。
3. **Layer 2 大型 TS UI パネルの残留**: `docs/notes/python-ts-boundary.md` 上に Layer 2 Worker Pyodide が 109 ファイル / 34,092 行残存し、上位を `src/page/json-schema-ui.ts`（1,332 行）・`rag-panel.ts`（983 行）・`history.ts`（869 行）・`support-report.ts`（769 行）が占める（→ `T3156`）。
4. **ベンチマーク表 TS 残留と唯一の整理対象**: `src/benchmark/tables/*`（Layer 1+2・22 ファイル / 2,207 行）と唯一の `整理対象 (T977.2)` である `vitest.config.ts`（56 行）が未完了（→ `T3157`）。
5. **次世代 WebGPU 拡張の未着手領域**: `T2999` ロードマップのうち Q4 KV キャッシュ・Dynamic Buffer Offsets / Indirect Dispatch・`timestamp-query` 計測統合が残存（→ `T3158`）。
6. **大型疎 MoE / ハイブリッド SSM / 自己投機の次段基盤**: `memory.ts`（942 行）・`opfs.ts`（906 行）の計画ロジック Python 化と MoE 先読み・SSM 共通抽象化・マルチトークン自己投機評価が残存（→ `T3159`）。

## 3. 全期間深層スキャン（反復分析 2・3 次）の追加圧縮知見

- **全 6,519 コミットのテーマ分布**: Pyodide/境界 443・GGUF/量子化 428・WebGPU/WGSL 301・CI/Pages/COI 285・WASM/SIMD 268・モバイルUI/a11y 131・Safari/WebKit 66・Revert 2。
- **コード内 TODO/FIXME/HACK**: `src/`・`scripts/` で **0 件**、過去アーカイブ内未完了チェックボックスも **0 件**。
- **全 2,121 モデル中最後の `UNCONVERTIBLE`**: `hf-deepseek-coder-v2-lite-base-q4` 1 件のみ（`q_proj.weight` 形状 `(3072, 2048)` vs `(2048, 2048)`）→ 解消で変換率 100%（→ `T3160`）。
- **ブラウザ E2E の 3 エンジン偏り**: `docs/notes/browser-test-matrix.md` 全 29 本中 **13 本が Chromium 専用（Firefox/WebKit 非対応）**。Safari/WebKit 関連コミットが 66 件発生した履歴に対して E2E 網羅が薄い（→ `T3161`）。
- **巨大 Python モジュールの再膨張**: `src/` 配下に 500 行超の `.py` が **61 本**、うち 1,000 行超が **8 本**（最大 `grammar.py` 1,416 行・`families/__init__.py` 1,375 行・`modelforward.py` 1,339 行・`imatrix.py` 1,220 行）（→ `T3162`）。
- **全期間最高頻度変更ランタイム群**: `forward/engine.ts`（95 回）・`gpuside.ts`（74 回・37.5 KB）・`alone.ts`（61 回・35.9 KB）・`worker/weights.ts`（61 回）に計 291 回の修正が集中（→ `T3163`）。
- **未収載ファミリーのライブ検証済み候補**: `docs/notes/new-family-catalog-candidates.md` の Tier 1〜3 候補がカタログ未編入のまま残存（→ `T3164`）。
- **TS 型安全ラチェット到達**: `tests/types.ts` は `ANY_MOST = 0`・`SURE_MOST = 0`・`CAST_MOST = 0` に完全到達済み（型負債ゼロ）。
- **TS テスト比率（44%）と大型シェーダ TS**: `Layer 2: Python テスト統一` が 387 ファイル / 70,826 行（500 行超 16 本）、`src/runtime/shaders/` に 500 行超 TS が 5 本（`extended-kernels-2.ts` 715 行・`superblocks.ts` 691 行ほか）残存（→ `T3165`・`T3166`）。

## 4. 周辺領域・運用基盤スキャン（反復分析 5・6 次）の追加圧縮知見

- **`tests/unit/` のタスク番号テスト蓄積と CI 所要時間**: `tests/unit/*.py` は **529 ファイル / 105,501 行**に達し、うち **124 本がタスク番号付き単発ファイル（`*_tNNNN.py`）**として残存（最大 `test_t3138_1_wiring.py` 694 行・`test_t3138_3_runtime.py` 645 行）。`light.sh` は `pytest -n auto` 稼働中でも 13,885 テスト実行に約 5 分半（329s）を要しており、機能別統合と低速ケース最適化の余地が大きい（→ `T3167`）。
- **`.github/workflows/` の重複と大型化**: 全 15 ワークフロー合計 **3,426 行**（`tests.yml` 682 行・`browsers.yml` 472 行・`gpu-prompt.yml` 447 行・`bench.yml` 273 行・`deploy.yml` 258 行）。8 ワークフローに個別 `pip install` ステップが分散しており、Composite Action 化による重複削減が有効（→ `T3167`）。
- **`src/styles/` 初期 CSS 帯域と二重入口**: 全 18 CSS / **101.4 KB** のうち `chat/panels.css`（20.8 KB）は遅延読込済みだが、同期読込される `chat-critical.css` 合計が **44.1 KB**（`mobile.css` 13.1 KB・`messages.css` 10.8 KB・`composer.css` 8.3 KB 等）と大きく、本番未使用の `chat.css` が契約テスト群の参照口として残存している（→ `T3168`）。
- **大型保守スクリプト 4 本（500 行超）**: `scripts/` 全 32 本中未参照は 0 本と健全だが、`validate_wgsl.py`（1,192 行）・`gen_schema.py`（701 行）・`quantize.py`（614 行）・`verify_catalog.py`（557 行）の 4 本が肥大化している（→ `T3169`）。
- **変換器 650〜930 行級モジュール群**: `src/python/convert/`（全 80 本 / 33,776 行）では `T3162` 対象の 1,000 行超の直下に `families/encoders.py`（926 行）・`families/audio_models.py`（870 行）・`families/frontier2.py`（752 行）・`families/qwen4.py`（737 行）・`families/seq2seq.py`（729 行）・`superblocks.py`（725 行）・`gguf_tokenizer.py`（678 行）・`readers.py`（667 行）が集中している（→ `T3170`）。
- **健全確認済み領域（追加タスク不要）**: `kernels/*.ts`（31 本 / 4,240 行・最大 `attention.ts` 407 行）および `src/pyodide_llm/`（11 本・最大 `api.py` 498 行）はいずれも 500 行未満に収まっており良好。

## 5. バンドル実測・Layer 2 GPU/UI 残存・直近変更集中分析（反復分析 7・8 次）

- **ビルド出力最大チャンク `models.*.js`（2.4 MB / `dist/_astro/` 8.8 MB の約 27%）**: `src/models/catalog.ts` が `catalog/generated/index.json`（754.7 KB / gz 60.4 KB）だけでなく `catalog/generated/recipes.json`（**1,763.8 KB / gz 211.6 KB**）も静的 import しており、一覧表示に不要な変換レシピ全量が単一 JS チャンクへ同梱されている（→ `T3171`）。
- **`gpu.*.js`（556 KB）と Layer 2 GPU/Worker 大型 5 本（計 3,161 行）**: `src/runtime/gpu/`（35 本 / 10,626 行）の上位 4 本（`extensions.ts` 748 行・`block.ts` 601 行・`weights.ts` 599 行・`moe.ts` 574 行）と `src/runtime/worker/convert.ts`（639 行）はいずれも `Layer 2: Worker Pyodide` 分類で、`block.ts` と `pipeline-cache.ts`（666 行）は直近 1,000 コミットの修正集中上位にも入っている（→ `T3172`）。
- **Layer 3 大型 UI 4 本（計 3,738 行）**: `T3156` 対象外で 650 行超のメインスレッド DOM 接着が 4 本残存（`audio.ts` 1,263 行・`mobile-ui.ts` 1,116 行・`markdown-enhance.ts` 702 行・`voice.ts` 657 行）。うち `mobile-ui.ts` は直近 1,000 コミットで 11 回変更された高頻度編集ファイル（→ `T3173`）。
- **契約テスト群の保守コストとマイルストーン文書整理**: `tests/contracts/`（106 本 / 17,830 行）では `plan-keys-more.ts`（524 行）が直近 1,000 コミットで 10 回変更されており、また `docs/notes/milestones/` 配下にタスク番号付き監査レポートが 18 本蓄積している（→ `T3174`）。
- **健全確認済み領域**: `src/benchmark/` 非表モジュール（17 本 / 1,092 行・最大 217 行）および `docs/` 本編のファミリー数表記は最新化済みで乖離なし。

## 6. 全 3,126 タスク再作業クラスタ・WGSL 三重同梱・Python エンジン品質分析（反復分析 9・10 次）

- **全 3,126 アーカイブタスクの系統別頻度（重複計上あり）**: 台帳/CI/契約ドリフト **798 件**・Python 移行/境界整理 **683 件**・メモリ/OOM/Wasm64/スレッド **649 件**・量子化/GGUF/パリティ **423 件**・モバイル UI/a11y **302 件**・トークナイザ/テンプレート **274 件**・COI/SW/CORS/キャッシュ **178 件**・Safari/WebKit/iOS **144 件**・WGSL/WebGPU バグ修正 **134 件**。台帳/CI ドリフトと Python 境界整備が全履歴の二大コスト源であることが定量確定。
- **`dist/_astro/` の `WGSL_MODULES` 三重同梱**: `wgsl-bundle.ts`（56.2 KB・うちコメント 6.3%）が `wgsl-bundle.*.js`（56.2 KB）・`shaders.*.js`（418.1 KB）・`gpu.*.js`（568.8 KB）の **3 チャンクすべてに重複埋め込み**されており、約 112 KB（gzip 約 25 KB）の冗長配信が発生している（→ `T3175`）。
- **`src/python/engine/`（115 本 / 48,812 行）の 500〜999 行帯 33 本**: `T3162` 対象（1,000 行超）の直下に 33 本が集中し、特に上位群（`seq2seq.py` 923 行・`gpu_extended_shaders.py` 829 行・`asr.py` 819 行・`support_report.py` 811 行・`pretokenize.py` 767 行・`tool_calling.py` 763 行・`tokenizer.py` 757 行・`rag.py` 746 行）が `engine.zip`（95.1% 占有）の保守・容量負荷になっている（→ `T3176`）。
- **Python 静的抑止コメント残数（`src/` 計 32 件）**: TS 側が `ANY_MOST=0` / `SURE_MOST=0` / `CAST_MOST=0` に完全到達済みである一方、Python 側 `src/` には `# noqa` **13 件**（最大 `gguf.py` 5 件）・`# pyright: ignore` **19 件**（最大 `mxfp4.py` 4 件・`proxy.py` 3 件）・`# type: ignore` **0 件**が残存している（→ `T3177`）。

## 7. 全バンドル重複網羅・WASM 20 バイナリ・テスト全 29 ディレクトリ分析（反復分析 11・12 次）

- **`dist/_astro/*.js` 全体で 38 モジュール / 推定 1,321.5 KB（1.32 MB）のクロスチャンク重複**: `//#region` 全量スキャンにより、`wgsl-bundle.ts`（×4: 168.7 KB 重複）だけでなく、`shaders/{superblocks,steps,prompt,attention,moe,extended-kernels-2,attentionvec,run,fused,sample,prompttiles}.ts`（各 ×3〜×4）・`gpu/pipeline-cache.ts`（×4: 67.4 KB）・`failure.ts`（×7: 57.2 KB）・`jobs.ts`（46.1 KB ×2）が Worker/ページ別エントリへ重複同梱されていることが判明（→ `T3178`）。
- **WASM 20 バイナリ（計 845.0 KB）の偏り**: `blockkernel_relaxed_{shared64,plain64,shared,plain}.wasm` の 4 本だけで **438.9 KB（52%）**を占め、`shared64` と `plain64` の差分はわずか 3 バイト（`shared`/`plain` 間も 3 バイト）にとどまる（→ `T3179`）。
- **テスト全 29 サブディレクトリと `tests/unit/*.ts` の規模**: `tests/unit/` は `.py` 529 本（105,501 行）に加えて **`.ts`（Vitest）651 本 / 135,119 行**を抱えており、`tests/` 全体では 29 サブディレクトリ（`gpu*` 5 分割・`worker*` 2 分割・`page*` 2 分割・`reference*` 2 分割等）に 36 万行超のテストが分散している（→ `T3180`）。
- **`src/runtime/` 直下最大ファイル `jobs.ts`（640 行 / 46.1 KB）と `src/runtime/benchmark/`（28 本 / 5,914 行）**: `jobs.ts` は `forward` と `helper` の両チャンクに二重同梱される大型 SAB/Worker 接着であり、`src/runtime/benchmark/device.ts`（505 行）も 500 行超に達している（→ `T3181`）。

## 8. Python 依存グラフ・未結線 ZIP 占有・カタログメタデータ分析（反復分析 13・14 次）

- **`engine.zip` 内の未結線 Python 13 モジュール（圧縮 47.8 KB / 原文 186.1 KB・占有 8.4%）**: AST インポート解析により `src/`・`scripts/`・`src/pyodide_llm/` のどこからも参照されない 13 本（`expert_index.py`・`openai_compat.py`・`moe_offload.py`・`ui_panels.py`・`cache_health.py`・`storage_plan.py`・`sentence_stream.py`・`ergo_ops.py`・`arch_setup.py`・`benchmark_check.py`・`gpu_shaders.py`・`context_window.py`・`gpu_tape.py`）が `engine.zip`（95.1% 逼迫）へ丸ごと同梱されていることが判明（`converter.zip` にも未結線 `hf_mirror.py` 2.6 KB）。本結線・オンデマンド移管・ZIP 除外の仕分けだけで即座に約 48 KB の余力を生み出せる（→ `T3182`）。
- **`src/python/` 循環インポート 4 組**: パッケージ横断循環 `convert.superblocks` ↔ `engine.dtypes` に加え、エンジン内 3 組（`audio_projectors` ↔ `tts`・`grammar` ↔ `grammar_mask`・`layout_defs` ↔ `layouts`）の相互依存が残存（→ `T3183`）。
- **`catalog/models.json`（2,121 件）のファミリー偏りとメタデータ欠損**: 実装済み 152 ファミリーのうちカタログ収載は 96 ファミリー（上位 4 系統 `qwen`/`llama`/`gemma`/`mistral` で 60% 占有）。また `group` 欠落 9 件・`hf`/`download` 欠落 12 件が残存（→ `T3184`）。

## 9. TS 依存グラフ・未結線 TS 実装・静的抑止監査（反復分析 15・16 次）

- **テスト済みだが本番未結線の孤立 TS 実装 3 本（計 678 行）**: `src/` の静的到達性解析により、`src/page/embed-element.ts`（483 行・テスト参照 13 件）・`src/runtime/gpu/lazy-extensions.ts`（161 行・テスト参照 14 件）・`src/page/thermal-badge.ts`（34 行・テスト参照 8 件）の 3 本が本番ページ・ランタイム・`vite.config.ts` のいずれからも接続されていないことが判明。特に `lazy-extensions.ts` の本結線は `gpu.*.js`（556 KB）の初期負荷低減に直結する（→ `T3186`）。
- **TS 循環インポート構造**: 値レベル循環は **0 件**と健全だが、`import type` 経由の型レベル循環が **27 組**（`forward/kinds.ts` ハブ 10 組・`gpu/device.ts` & `gpu/kinds.ts` ハブ 10 組・その他 7 組）に集中している（→ `T3185`）。
- **健全確認済み領域**: `src/` の TS 静的抑止（`biome-ignore`・`@ts-expect-error`・`@ts-ignore`・`eslint-disable`）は全項目 **0 件**で完全クリーン。

## 10. コード重複ブロック・DOM 整合・テストヘルパ精密監査（反復分析 17・18 次）

- **`src/runtime/` 横断コピー＆ペースト重複 17 ブロック**: 12 行正規化スライディング窓解析で、`benchmark/gpu/generatecheck.ts` ↔ `gpu/tokenforms.ts`（5 ブロック）・`forward/{convolution,cross-attention,mamba2}.ts`（5 ブロック）・`shaders/{sample,stages,attentionvec,fused,fuseddp4a,matvec,attention,prompttiles}.ts`（7 ブロック）の完全一致重複を検出（→ `T3187`）。
- **`src/python/` 横断コピー＆ペースト重複 5 ブロック**: `convert/families/frontier.py` ↔ `frontier2.py`（2 ブロック）・`classic.py` ↔ `regional.py`・`ergo.py` ↔ `qwen1.py`・`engine/image_tiling.py` ↔ `video.py` に一致重複が存在（→ `T3188`）。
- **`index.html`（157 ID）の孤立 DOM ID 4 件**: `reasoning-row`・`json-schema-section`・`system-template-bar`・`image-attach` は `src/`・`tests/` 双方から未参照（重複 ID は 0 件）（→ `T3188`）。
- **健全確認済み領域**: `tests/lib/`（42 本）・`tests/fakes/`（9 本）の未参照デッドファイルは **0 本**（単独 CLI / `bunfig.toml` / `fetch.yml` 経由ですべて有効）。

## 11. Git 追跡ファイル肥大・`subprocess` テスト遅延・ブラウザ例外安全監査（反復分析 19・20 次）

- **Git 追跡ファイル上位 5 本で 9.78 MB（全 5,741 本・44.5 MB の 22%）を占有**: 最大は **`docs/tasks/README.md`（3,757,716 B / 3.76 MB）** で GitHub Web UI の描画上限（512 KB）を大幅に超え、毎タスク完了ごとに 3.76 MB テキストが更新されている。さらに `vite.config.ts` が毎回生成する派生 JSON（`catalog/generated/recipes.json` 1.76 MB・`index.json` 754.7 KB・計 2.52 MB）が `catalog/models.json`（3.02 MB）と三重に Git 追跡されており、`CHANGELOG.md` も 491.9 KB に達している（→ `T3189`）。
- **`tests/unit/*.py` の `subprocess` 起動 86 箇所**: `test_python_archive_t2618.py`（10 回）・`test_python_facts_t2619.py`（5 回）・`test_family_constraints_t1191.py`（5 回）・`test_t3136_scripts_audit.py`（4 回）・`test_build_ui_static_t2605.py`（4 回）等が毎テストで別 Python プロセスを起動しており、`light` スイート所要時間（329 秒）を押し上げている（→ `T3190`）。
- **健全確認済み領域**: `src/` 内の `localStorage` / `sessionStorage` は例外捕捉済み（未保護 0 件）、`setInterval` も 5 箇所のみ、`src/runtime/shaders/wgsl/`（29 本 / 53.9 KB・最大 108 行）は小粒で整理済み。

## 12. Python 公開型注釈カバレッジ・Preact/DOM 混在・スキーマ整合監査（反復分析 21・22 次）

- **`src/python/` 公開関数の戻り値型注釈欠落 26.8%（533 / 1,988 本）**: TS 側が型負債・静的抑止ともに 0 件へ到達済みであるのに対し、Python 側公開関数（`_` 非開始）の約 4 分の 1 に戻り値型注釈が未付与で `pyright` の推論依存が残る（→ `T3191`）。
- **`src/page/` の Preact TSX（8 本）と生 DOM 参照（251 箇所）の混在**: `.tsx` は 8 本（最大 `decide.tsx` 583 行・`ModelPicker.tsx` 547 行）にとどまり、78 本の `.ts` に `getElementById` 197 箇所・`querySelector(All)` 54 箇所が散在している（→ `T3192`）。
- **健全確認済み領域**: `schema/families.json`（145 定義が `model_types` 配列で 152 ファミリーを網羅）・`src/runtime/built/facts/`（12 本 / 49.9 KB・ビルド生成専用で Git 非追跡）・`.git` パック（86.2 MiB・garbage 0 B）はいずれも健全。

## 13. 全 22 次圧縮分析の推奨着手順（クリティカルパス要約）

1. **即時再発防止・容量解放（最優先 6 本）**: `T3154`（CI 事前一括ゲート・境界自動同期）→ `T3182`（`engine.zip` 未結線 13 本 / 47.8 KB 整理）→ `T3155`（AST docstring 除去・ZIP 予算余力確保）→ `T3160`（最後の `UNCONVERTIBLE` 解消で変換率 100%）→ `T3171`（`models.*.js` 2.4 MB の `recipes.json` 分離）→ `T3178`（クロスチャンク重複 38 本 / 1.32 MB 解消）
2. **高 ROI 構造改善（高 5 本）**: `T3186`（未結線 `lazy-extensions.ts` 等 3 本の本結線）→ `T3175`（WGSL 単一チャンク化・圧縮）→ `T3156` / `T3157` / `T3172`（Layer 2 大型 UI・ベンチ表・GPU/Worker 計画の Python 集約）→ `T3161`（Chromium 専用 E2E 13 本の 3 エンジン化）
3. **中・低優先の継続保守・性能拡張（中・低 28 本）**: `T3158`・`T3159`（次世代 WebGPU・MoE/SSM/自己投機）→ `T3167`・`T3190`（テスト統合・`subprocess` 86 箇所 in-process 化）→ `T3162`・`T3163`・`T3168`・`T3173`・`T3176`・`T3179`・`T3180`・`T3183`・`T3185`・`T3187`・`T3189`・`T3191`・`T3192` ほか順次消化

## 14. Python サイレント例外・孤立文書・依存衛生・大型参照テスト監査（反復分析 23・24 次）

- **Python サイレント例外の最終 1 件**: `src/python/`・`src/pyodide_llm/`・`scripts/` 全量 AST 監査で bare `except:` は **0 件**、`except Exception: pass` は **`src/python/engine/mmproj.py:193` の 1 件のみ**と確認。明示的例外型（`TypeError`/`KeyError`/`ValueError`）への絞り込みと Python 版サイレント例外ゼロ契約テスト追加で TS 側 `silent-check.ts` と水準を揃えられる（→ `T3193`）。
- **非単体・非契約テストの 500 行超 18 本**: `tests/gpu/gpu_answers.py`（851 行）・`tests/eval/format_check.py`（679 行・直近 1,000 コミットで最多 21 回変更）・`tests/reference/reference_{gemma4,qwen35,plamo3,llama}.py`（602〜647 行・計 2,502 行）・`tests/kernels/nextgen-gpu-check.ts`（587 行）が集中（→ `T3194`）。
- **健全確認済み領域**: `docs/` の未リンク孤立文書 **0 件**・`package.json` の未使用パッケージ **0 件**・Python bare `except:` **0 件**。

## 15. 単一関数複雑度・リソース解放ライフサイクル監査（反復分析 25・26 次）

- **150 行超の単一モノリシック Python 関数 23 本**: ファイル全体は中規模でも単一関数が 186〜309 行に肥大化している箇所を検出（`qwen4.py:qwen4_gguf_config` 309 行・`generation.py:generate` 295 行・`modelforward.py:forward` 286 行・`cache_health.py:validate_checkpoint_manifest` 271 行・`model.py:__init__` 269 行・`grammar.py:_step_branch` 254 行・`tool_calling.py:run_tool_loop` 212 行・`worker_rpc.py:dispatch` 207 行・`llama4.py:convert_llama4_layer_weights` 206 行・`ssm_recurrent.py:normalize_ssm_recurrent_config` 195 行・`embed_protocol.py:validate_embed_message` 191 行・`external.py:__init__` 186 行）（→ `T3195`）。
- **健全確認済み領域**: `createObjectURL`（11）vs `revokeObjectURL`（12）の不均衡ファイル **0 件**・`src/runtime/gpu/` の `.destroy()` 欠落ファイル **0 件**・本番 `console.log` は `src/page/receiver.ts` の 1 箇所のみ。

## 16. TS/TSX 単一関数複雑度・CSS 品質監査（反復分析 27・28 次）

- **TS/TSX 150 行超の単一モノリシック関数 41 本（最大 555 行）**: Babel AST 監査で、ファイル総行数だけでは見えなかった中核クロージャ群の極端な単一関数集中を検出（`gpuside.ts:gpuSide` 555 行・`ModelPicker.tsx:ModelPicker` 476 行・`audio.ts:mountAudioInputUI` 444 行・`engine.ts:createForward` 404 行・`engineloop.ts:createEngineLoop` 396 行・`tokenrun.ts:tokenPass` 353 行・`threads.ts:softwareThreads` 314 行・`block.ts:block` 287 行・`mobile-ui.ts:mountAttachSheetUI` 274 行・`cache.ts:keyValueCache` 270 行・`HistoryDrawer.tsx:HistoryDrawer` 258 行・`layerparts.ts:layerParts` 253 行・`ffn.ts:moeFfn` 242 行）（→ `T3196`）。
- **健全確認済み領域**: `src/styles/` 全 18 CSS の `!important` はわずか **5 件**（`composer.css` 3・`print.css` 1・`mobile.css` 1）、`tokens.css` のカスタムプロパティ 25 件は未使用 **0 件**と極めて健全。

## 17. `fetch()` 耐障害性・Worker 契約・AS カーネル最終精密監査（反復分析 29・30 次）

- **`src/page/hf-mirror.ts:204` `fetchHfWithMirrorRetry()` のミラーフェイルオーバー欠陥**: `src/` 全 14 箇所の `fetch()` のうち唯一 `AbortSignal` / タイムアウト保護がなく、さらに `await fetchFn(url)` にネットワーク例外（DNS 失敗・接続拒否・タイムアウト）の捕捉がないため、主ミラー到達不能時にバックアップミラーへフェイルオーバーせず即例外終了する（→ `T3197`）。
- **健全確認済み領域**: `catalog/models.json`（2,121 件）の `params_b <= 0`・`context_length <= 0`・重複 `name` はいずれも **0 件**、`src/runtime/contracts/messages.ts`（21 種）の未使用メッセージは **0 件**、`kernels/*.ts` の 100 行超関数も `bytesOf`（233 行）と `flash_attn_f16_sinks`（192 行）の 2 本のみ。

## 18. セキュリティ・非同期・Windows UTF-8・`python -O` 耐性 6 軸監査（反復分析 31〜36 次）

- **`src/python/` の実行時 `assert` 文 58 箇所**: `checkpoint.py`・`conduct.py`・`config.py`・`families/gemma4.py`・`families/qwen4.py` 等に 58 箇所の `assert` が残存しており、`python -O` 実行時に検証が無効化される（→ `T3198`）。
- **テキストモード `open()` の `encoding="utf-8"` 未指定 8 箇所**: `src/python/convert/{checkpoint,manifest}.py`（4 箇所）・`src/pyodide_llm/commands/{__init__,convert}.py`（2 箇所）・`scripts/{check_hf_links,convert_hf}.py`（2 箇所）で明示的 UTF-8 指定が欠落しており、Windows 非 UTF-8 ロケール環境で文字化け・`UnicodeDecodeError` リスクがある（→ `T3199`）。
- **`src/` 内の `.innerHTML =` 代入 21 箇所**: `replaceChildren()` 置換可能な空文字クリアと HTML 文字列組み立て箇所（`asr-panel.ts`・`benchmark/run.ts` 等）のサニタイズ境界を統一し XSS 耐性を底上げできる（→ `T3200`）。
- **健全確認済み領域**: `postMessage("*")` **0 件**・`target="_blank"` `noopener` 欠落 **0 件**・`forEach(async)` / `new Promise(async)` **0 件**・Python ミュータブルデフォルト引数 **0 件**・`shell=True` **0 件**・WebGPU `dispatchWorkgroups` 65535 上限検査も 5 ファイルで実装済み。

## 19. ローカル入力 JSON 耐性・イベント解放・`Path.read_text` 監査（反復分析 37〜40 次）

- **`src/page/folder.ts:39` の無保護 `JSON.parse()`**: ローカルフォルダ内の任意 `.json` ファイルを `try/catch` や plain-object 検証なしで `JSON.parse(await settings.text())` しており、破損 JSON や配列/`null` JSON 混入時に不明瞭な `SyntaxError`/`TypeError` で失敗する（→ `T3201`）。
- **`src/page/audio.ts` のイベントリスナー解放不在**: 10 箇所の `addEventListener` に対して `removeEventListener` / `AbortController` が 0 件（→ `T3201`）。
- **`scripts/convert_hf.py` の `Path.read_text`/`write_text` 4 箇所**: `encoding="utf-8"` が未指定（`T3199` と同系統）（→ `T3201`）。
- **健全確認済み領域**: `public/coi.js`（旧キャッシュ削除・`skipWaiting`・`clients.claim`・例外捕捉あり）・`src/models/catalog-cache.ts:128`（外側 `try/catch` 保護済み）。

## 20. `ruff` 拡張静的解析（McCabe 循環的複雑度・`RUF`/`SIM` 監査・反復分析 41〜44 次）

- **極端な McCabe 循環的複雑度（`C901 > 30`）18 関数（最大 88）**: 行数監査（`T3195`）では見えなかった密な分岐集中を検出（`grammar.py:_step_branch` 88・`generation.py:generate` 63・`modelforward.py:forward` 53・`verify_catalog.py:validate_catalog_semantics` 53・`grammar_schema.py:validate_schema` 51・`grammar.py:_allowed_first_chars_branch` 47・`embed_protocol.py:validate_embed_message` 45・`worker_rpc.py:dispatch` 45・`grammar_schema.py:validate_json_value` 44・`tools.py:safe_decimal_calculate` 43 ほか）（→ `T3202`）。
- **`ruff RUF` / `SIM` 実用改善点**: `RUF012`（mutable class default）**2 件**・`RUF100`（未使用 `# noqa`）**14 件**・`RUF046`（不要 `int()` キャスト）45 件・`RUF005`（リスト連結）39 件・`RUF022`（`__all__` 未整列）31 件・`SIM` 33 件を検出（→ `T3203`）。
- **健全確認済み領域**: `ruff --select B,PERF,UP`（Bugbear・Performance・pyupgrade）は `src/python/`・`src/pyodide_llm/`・`scripts/` 全量で **0 件**。

## 21. `pyright strict` 適用率・Biome 全量監査（反復分析 45〜48 次）

- **`pyproject.toml` `[tool.pyright] strict` の未適用領域**: 全 52 エントリの内訳を計測した結果、公開 SDK **`src/pyodide_llm/` は 0 / 11 本（0%）**・`src/python/` は **41 / 204 本（20.1%・未適用 `engine/` 89 本 / `convert/` 71 本）**・`scripts/` は **10 / 32 本（31.3%・未適用 22 本）**にとどまることが判明（→ `T3204`・`T3205`）。
- **健全確認済み領域**: `npx biome lint src/` は全 351 ファイルで **診断 0 件（397ms）**。

## 22. PWA マニフェスト・Dockerfile・WGSL ワークグループ上限監査（反復分析 49〜52 次）

- **`public/manifest.webmanifest` の PNG アイコン欠落**: `icon.svg`（`image/svg+xml`）のみで `192x192` / `512x512` PNG アイコンが未提供であり、iOS Safari ホーム画面アイコンおよび Lighthouse PWA インストール基準を満たせない（→ `T3206`）。
- **`Dockerfile` のコンテキスト・ヘルスチェック整理**: 33 行のマルチステージ構成は堅牢だが、`.dockerignore` 最適化と `HEALTHCHECK` の明示終了コード化（`assert` 非依存）に改善余地がある（→ `T3206`）。
- **健全確認済み領域**: `src/runtime/shaders/` の `@workgroup_size > 256` は **0 件**、`scripts/*.py` の `__main__` ガード欠落も **0 件**。

## 23. 未着手タスクの 3 階層圧縮（`T3154`〜`T3206` → `T3154`〜`T3163`）

第 1〜52 次で抽出した未着手タスク 53 本（旧 `T3154`〜`T3206`）を漏れなく **親タスク 10 本（`T3154`〜`T3163`）・子タスク 30 本・孫タスク 68 本** の 3 階層へ再編し、最大タスク番号を 43 番号引き下げた。

| 新親タスク | 領域 | 統合された旧番号 |
|---|---|---|
| `T3154` | CI 再発防止・テスト高速化・ワークフロー・リポジトリ肥大抑制 | 旧 `T3154`, `T3167`, `T3174`, `T3180`, `T3189`, `T3190`, `T3194` |
| `T3155` | Python ZIP 予算・`models.*.js` 分離・クロスチャンク重複・WASM | 旧 `T3155`, `T3171`, `T3175`, `T3178`, `T3179`, `T3182` |
| `T3156` | 全モデル変換率 100%・カタログ欠損・未収載ファミリー追加 | 旧 `T3160`, `T3164`, `T3184` |
| `T3157` | 残存 Layer 2（UI・ベンチ表・GPU/Worker・TS テスト）Python 化 | 旧 `T3156`, `T3157`, `T3163`, `T3165`, `T3172` |
| `T3158` | 実不具合修正・未結線 TS 本結線・3 エンジン E2E・耐性/XSS | 旧 `T3161`, `T3186`, `T3197`, `T3198`, `T3199`, `T3200`, `T3201` |
| `T3159` | Python 型安全（`pyright strict`・戻り値型・循環・抑止・`ruff`） | 旧 `T3177`, `T3183`, `T3191`, `T3193`, `T3203`, `T3204`, `T3205` |
| `T3160` | 次世代 WebGPU・MoE 先読み・SSM 統一・自己投機・WGSL 分離 | 旧 `T3158`, `T3159`, `T3166` |
| `T3161` | 大型 Python モジュール・巨大関数・`C901 > 30`・重複・スクリプト | 旧 `T3162`, `T3169`, `T3170`, `T3176`, `T3188.1`, `T3195`, `T3202` |
| `T3162` | TS 巨大関数 41 本・型循環 27 組・重複 17 ブロック・`jobs.ts` | 旧 `T3181`, `T3185`, `T3187`, `T3196` |
| `T3163` | 初期 CSS 軽量化・Layer 3 大型 UI/DOM・PWA PNG・Dockerfile | 旧 `T3168`, `T3173`, `T3188.2`, `T3192`, `T3206` |
