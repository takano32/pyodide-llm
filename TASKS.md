# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T796 [改革][運用] 依存バージョンの非固定化（常に最新追従）と方針文書化 — 未着手
- T797 [改革][品質] Biome の導入と `tests/checks/` 汎用静的検査の委譲 — 未着手
- T789 [改革][構成] `tests/` ルート残存 141 ファイルの完全階層化と `@types/node`・Vitest 基盤への移行 — 未着手
- T790 [改革][構成] モデルカタログ（217 件・`src/models/`）のデータ駆動化と分割配信 — 未着手
- T791 [改革][GPU] WGSL シェーダの `.wgsl` 実ファイル化・WESL 導入とビルド時静的検証（`naga`） — 未着手
- T798 [改革][TS] Valibot による外部境界バリデーション統一と `as`/`!` ラチェット削減 — 未着手
- T792 [改革][設計] 量子化仕様・レイアウト・メモリ見積もりの単一スキーマ駆動（SSOT）化 — 未着手
- T795 [改革][UI] Astro 依存廃止・素の Vite（MPA）＋ Preact & Signals による UI 全面刷新 — 未着手
- T799 [改革][UI] チャット描画のリファービッシュ（`marked` + `DOMPurify` + 遅延 `KaTeX` / `Shiki`） — 未着手
- T793 [改革][構成] `packages/` + `apps/` のモノレポ / ワークスペース化と TypeScript Project References による境界強制 — 未着手
- T794 [改革][性能] 推論ランタイムの「脱 Pyodide 必須」化（`@huggingface/jinja` + `fflate` + 純 TS/WASM 推論コア） — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T796 [改革][運用] 依存バージョンの非固定化（常に最新追従）と方針文書化 — 状態: **未着手**
- 中身: `package.json`・`pyproject.toml` の固定バージョン指定を解除して常に最新ライブラリを使う方針へ統一し、`docs/agents/policy.md` へ依存選定・最新追従ルール（計算コアは自前維持・周辺は最新ライブラリを活用）を明記する。
- 検証: `npm run check`・`tests/ledger.py --check`。

### T797 [改革][品質] Biome の導入と `tests/checks/` 汎用静的検査の委譲 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: 最新版 `@biomejs/biome` を導入してフォーマット・Lint（未使用変数・サイレント catch・import 規約等）を標準化し、`tests/checks/` の汎用 AST 検査のうち重複する責務を Biome へ委譲する（Worker 契約・`dist-check` など固有ルールは維持）。
- 検証: `biome check`・`npm run check`。

### T789 [改革][構成] `tests/` ルート残存 141 ファイルの完全階層化と `@types/node`・Vitest 基盤への移行 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: `tests/` 直下に残る 141 ファイル（TS 101・Py 29・sh 9）を `tests/runtime/`・`tests/contracts/`・`tests/lib/` 等へ完全整理し、ルート直下を `suite.sh`・`types.ts`・`ledger.py`・`conftest.py` 中心へ絞る。あわせて `tests/tests.d.ts` の手書き Node `any` 宣言を `@types/node` へ置換し、テストランナーを最新 **Vitest** へ段階移行する。
- 検証: `npm run check`・`vitest run`・全スイートのパス解決確認。

### T790 [改革][構成] モデルカタログ（217 件・`src/models/`）のデータ駆動化と分割配信 — 状態: **未着手**
- 中身: `src/models/` に TS コードとして直書きされている 217 モデル・ライセンス・書式定義を宣言的データ（JSON/JSONL＋スキーマ検証）へ分離し、ビルド時に一覧表示用の軽量インデックスと選択時詳細レシピへ分割生成する。
- 検証: `npm run check`・`tests/models-check.ts`・`tests/checks/docs-check.ts`・`npm run build && node tests/checks/dist-check.ts`。

### T791 [改革][GPU] WGSL シェーダの `.wgsl` 実ファイル化・WESL 導入とビルド時静的検証（`naga`） — 状態: **未着手**
- 依存: T796 完了後。
- 中身: `src/runtime/shaders/` の 21 ファイルで TS 文字列テンプレート組み立てされている WGSL を、共通プリミティブ（dequant・dot・subgroup・rmsnorm 等）を含む `.wgsl` / **WESL** モジュール群へ分離し、ビルド時結合と `naga` による静的コンパイル検証を `npm run contracts` へ組み込む。
- 検証: `npm run check`・`tests/shaders-catalogue-check.ts`・`tests/shaders-modules-check.ts`・`naga` 全シェーダ検証。

### T798 [改革][TS] Valibot による外部境界バリデーション統一と `as`/`!` ラチェット削減 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: 最新版 `valibot` を導入し、HF `config.json`・OPFS 保存データ・Worker メッセージ・URL パラメータの外部境界をスキーマ検証＋型推論へ統一する。`tests/types.ts` の `SURE_MOST`（338）・`CAST_MOST`（224）を大幅に引き下げる。
- 検証: `npm run check`・`tests/contracts-check.ts`・`tests/worker/worker-modules-check.ts`。

### T792 [改革][設計] 量子化仕様・レイアウト・メモリ見積もりの単一スキーマ駆動（SSOT）化 — 状態: **未着手**
- 中身: 17 種のパッキング仕様・テンソルレイアウト・`footprint()`・20 モデル家族の定義を `schema/` の単一スキーマへ集約し、Python 定数・TS 型/定数・AssemblyScript 定数・ドキュメント表をコード生成で同期するパイプラインを構築する。
- 検証: `npm run check`・`tests/kernels/kernel-registry-check.ts`・`tests/plan-keys-check.ts`・`tests/frame-check.ts`。

### T795 [改革][UI] Astro 依存廃止・素の Vite（MPA）＋ Preact & Signals による UI 全面刷新 — 状態: **未着手**
- 依存: T796・T798 完了後。
- 中身: 静的 HTML 3 ページ（計 406 行）のためだけに依存している `astro` を廃止し、最新版 **Vite**（MPA：`index.html`・`benchmark/index.html`・`decide/index.html`）＋ **Preact & `@preact/signals`** へ移行する。`src/page/`（28 ファイル）・`src/benchmark/`（33 ファイル）の命令的 DOM 操作をリアクティブなコンポーネントへ再構築しつつ、`pythonArchives()` プラグイン・Worker バンドル・COOP/COEP 開発サーバ・`public/coi.js` キャッシュ互換性を維持する。
- 検証: `npm run check`・`npm run build`・`node tests/checks/dist-check.ts`・`tests/coi-js-check.ts`・`tests/updated-check.ts`・ブラウザ E2E。

### T799 [改革][UI] チャット描画のリファービッシュ（`marked` + `DOMPurify` + 遅延 `KaTeX` / `Shiki`） — 状態: **未着手**
- 依存: T795 完了後。
- 中身: 自前の簡易パーサ（`src/page/markdown.ts`）を最新版 `marked` + `DOMPurify` に置き換えて XSS 耐性と GFM 表・見出し・リスト描画を強化し、数式（`katex`）とシンタックスハイライト（`shiki`）を出現時のみ動的 import する遅延ロード経路を追加する。
- 検証: `npm run check`・`tests/markdown-check.ts`・`tests/browser/markdown-in-browser.ts`・`node tests/checks/dist-check.ts`。

### T793 [改革][構成] `packages/` + `apps/` のモノレポ / ワークスペース化と TypeScript Project References による境界強制 — 状態: **未着手**
- 依存: T789・T790・T792・T795 完了後。
- 中身: `src/` と `kernels/` を `packages/kernels`・`packages/contracts`・`packages/models`・`packages/runtime`・`packages/python`・`apps/web` のワークスペース構造へ再編し、TypeScript Project References でレイヤー間依存と循環参照をコンパイル時に強制する。
- 検証: `npm run check`・`npm run build`・`node tests/checks/dist-check.ts`・`tests/checks/imports-check.ts`。

### T794 [改革][性能] 推論ランタイムの「脱 Pyodide 必須」化（`@huggingface/jinja` + `fflate` + 純 TS/WASM 推論コア） — 状態: **未着手**
- 依存: T792・T793・T798 完了後。
- 中身: 最新版 `@huggingface/jinja`（チャットテンプレート）・`fflate`（ZIP 展開）と純 TS/WASM のトークナイザ・サンプラ・推論ループ制御を組み合わせ、変換済み OPFS キャッシュや GGUF 直接実行では Pyodide を一切ロードせず即座に起動・推論できる経路を構築する。`src/python/` は初回変換時のみ遅延ロードされる変換器＋数値参照オラクルへ役割を限定する。
- 検証: `npm run check`・主要モデルの greedy 出力一致・ブラウザ E2E（Pyodide 未ロード経路の起動時間/メモリ計測）。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
