# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T803.1 [運用][文書] 完了済みタスク T1〜T100 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.2 [運用][文書] 完了済みタスク T101〜T200 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.3 [運用][文書] 完了済みタスク T201〜T300 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.4 [運用][文書] 完了済みタスク T301〜T400 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.5 [運用][文書] 完了済みタスク T401〜T500 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.6 [運用][文書] 完了済みタスク T501〜T600 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.7 [運用][文書] 完了済みタスク T601〜T700 全件の本文再構成と子/孫タスク階層化 — 進行中
- T803.8 [運用][文書] 完了済みタスク T701〜T802 全件の本文再構成と子/孫タスク階層化 — 進行中
- T796 [改革][運用] 依存バージョンの非固定化（常に最新追従）と方針文書化 — 未着手
- T797.1 [改革][品質] Biome 導入・設定と `npm run lint` 組み込み — 未着手
- T797.2 [改革][品質] `tests/checks/` 汎用静的検査の Biome への段階委譲 — 未着手
- T789.1 [改革][構成] `tests/` ルート残存 141 ファイルの完全階層化 — 未着手
- T789.2 [改革][TS] `tests/tests.d.ts` の `@types/node` 置換とテスト型精度引き上げ — 未着手
- T789.3 [改革][構成] 最新 Vitest 導入とテストランナーの段階移行 — 未着手
- T790.1 [改革][構成] モデルカタログ（217 件）のデータスキーマ設計と JSON/JSONL 抽出 — 未着手
- T790.2 [改革][構成] モデルカタログのビルド時分割生成（軽量インデックス＋詳細レシピ） — 未着手
- T790.3 [改革][構成] `src/models/` 呼び出し元のデータ駆動カタログへの移行と検証 — 未着手
- T791.1 [改革][GPU] 共通 WGSL プリミティブの `.wgsl` / WESL モジュール分離 — 未着手
- T791.2 [改革][GPU] `src/runtime/shaders/` 21 ファイルの WESL ビルド時結合移行 — 未着手
- T791.3 [改革][GPU] `naga` による全 WGSL シェーダ静的コンパイル検証の導入 — 未着手
- T798.1 [改革][TS] Valibot 導入と外部境界スキーマ定義 — 未着手
- T798.2 [改革][TS] 外部境界への Valibot 適用と `as`/`!` 除去 — 未着手
- T798.3 [改革][TS] `SURE_MOST`・`CAST_MOST` ラチェット大幅引き下げと契約検証 — 未着手
- T792.1 [改革][設計] `schema/` 単一スキーマ定義（17 種パッキング・レイアウト・20 モデル家族） — 未着手
- T792.2 [改革][設計] 3 言語定数・型・ドキュメント表のコード生成パイプライン構築 — 未着手
- T792.3 [改革][設計] 既存手書き定数・`python_facts.py` の SSOT 生成物参照への切替 — 未着手
- T795.1 [改革][UI] Astro 依存廃止と素の Vite（MPA）基盤への移行 — 未着手
- T795.2 [改革][UI] Preact & `@preact/signals` 導入と `/decide/` ページの先行コンポーネント化 — 未着手
- T795.3 [改革][UI] チャットページ（`src/page/` 28 ファイル）の Preact & Signals 刷新 — 未着手
- T795.4 [改革][UI] ベンチマークページ（`src/benchmark/` 33 ファイル）の Preact & Signals 刷新 — 未着手
- T799.1 [改革][UI] チャット Markdown 描画の `marked` + `DOMPurify` 化 — 未着手
- T799.2 [改革][UI] 数式（`KaTeX`）とシンタックスハイライト（`Shiki`）の遅延ロード導入 — 未着手
- T793.1 [改革][構成] `npm workspaces`・TS Project References 骨格と `packages/{contracts,kernels}` 切り出し — 未着手
- T793.2 [改革][構成] `packages/{models,runtime,python}`・`apps/web` 再編と依存境界強制 — 未着手
- T793.3 [改革][構成] モノレポ化後の CI・テスト・ビルドスクリプト全面同期 — 未着手
- T794.1 [改革][性能] `@huggingface/jinja` によるチャットテンプレートの純 TS 化 — 未着手
- T794.2 [改革][性能] `fflate`・純 TS/WASM トークナイザ・サンプラ・推論ループ制御の実装 — 未着手
- T794.3 [改革][性能] OPFS 変換済みキャッシュ・GGUF 直接実行の Pyodide ゼロ起動経路 — 未着手
- T794.4 [改革][性能] 脱 Pyodide 経路のブラウザ E2E・起動時間・メモリ計測検証 — 未着手
- T800.1 [改革][UI] モデルメタデータの正規化と端末動作可否・サイズ帯の自動判定 — 未着手
- T800.2 [改革][UI] 検索モーダル（Command Palette）・ショートカット棚・ファセット絞り込みの実装 — 未着手
- T800.3 [改革][UI] モデル家族ごとの折りたたみ表示（家族 → バリアント 2 段階選択） — 未着手
- T800.4 [改革][UI] 選択前スペックプレビューカード（容量・推定メモリ・OPFS・ライセンス表示） — 未着手
- T800.5 [改革][UI] モデルピッカーの E2E・URL パラメータ・OPFS 互換検証 — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T803.1 [運用][文書] 完了済みタスク T1〜T100 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T1〜T100 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.2 [運用][文書] 完了済みタスク T101〜T200 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T101〜T200 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.3 [運用][文書] 完了済みタスク T201〜T300 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T201〜T300 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.4 [運用][文書] 完了済みタスク T301〜T400 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T301〜T400 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.5 [運用][文書] 完了済みタスク T401〜T500 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T401〜T500 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.6 [運用][文書] 完了済みタスク T501〜T600 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T501〜T600 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.7 [運用][文書] 完了済みタスク T601〜T700 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T601〜T700 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T803.8 [運用][文書] 完了済みタスク T701〜T802 全件の本文再構成と子/孫タスク階層化 — 状態: **進行中**
- 中身: `docs/tasks/` の T701〜T802 に含まれる**既分割分を含む全ファイル**を読解し、長大な親見出しや冗長なログ負債を整理しつつ、重要な数値・事実・コミット SHA・判断理由を保持したうえで親→子（`#### Txx.yy`）→孫（`##### Txx.yy.zz`）へ再構成する（ファイル分割なし）。
- 検証: 担当範囲 100% の階層化確認・`python3 tests/ledger.py --check`。

### T796 [改革][運用] 依存バージョンの非固定化（常に最新追従）と方針文書化 — 状態: **未着手**
- 中身: `package.json`・`pyproject.toml` の固定バージョン指定を解除して常に最新ライブラリを使う方針へ統一し、`docs/agents/policy.md` へ依存選定・最新追従ルール（計算コアは自前維持・周辺は最新ライブラリを活用）を明記する。
- 検証: `npm run check`・`tests/ledger.py --check`。

### T797.1 [改革][品質] Biome 導入・設定と `npm run lint` 組み込み — 状態: **未着手**
- 依存: T796 完了後。
- 中身: 最新版 `@biomejs/biome` を導入して `biome.json` を整備し、フォーマット・Lint（未使用変数・サイレント catch・import 規約等）を `npm run lint` へ組み込む。
- 検証: `biome check`・`npm run check`。

### T797.2 [改革][品質] `tests/checks/` 汎用静的検査の Biome への段階委譲 — 状態: **未着手**
- 依存: T797.1 完了後。
- 中身: `tests/checks/` に残る手書き AST 検査のうち Biome と重複する汎用ルールを委譲・簡素化する（Worker 契約・`dist-check` など固有ルールは維持）。
- 検証: `biome check`・`npm run check`・`tests/checks/` 残存テスト全件。

### T789.1 [改革][構成] `tests/` ルート残存 141 ファイルの完全階層化 — 状態: **未着手**
- 中身: `tests/` 直下に残る 141 ファイル（TS 101・Py 29・sh 9）を `tests/runtime/`・`tests/contracts/`・`tests/lib/` 等へ完全整理し、ルート直下を `suite.sh`・`types.ts`・`ledger.py`・`conftest.py` 中心へ絞る。
- 検証: `npm run check`・全スイートのパス解決確認。

### T789.2 [改革][TS] `tests/tests.d.ts` の `@types/node` 置換とテスト型精度引き上げ — 状態: **未着手**
- 依存: T796・T789.1 完了後。
- 中身: `tests/tests.d.ts` に `any` で手書きしている Node 標準 API 宣言を最新版 `@types/node` へ置換し、テストコードの型不整合を解消して型精度を引き上げる。
- 検証: `npm run types`（0 errors）。

### T789.3 [改革][構成] 最新 Vitest 導入とテストランナーの段階移行 — 状態: **未着手**
- 依存: T789.2 完了後。
- 中身: 最新版 `vitest` を導入し、純 Node/TS の契約・単体テスト群を Vitest 実行（並列実行・フィルタ・統一レポート）へ段階移行する。
- 検証: `vitest run`・`npm run check`。

### T790.1 [改革][構成] モデルカタログ（217 件）のデータスキーマ設計と JSON/JSONL 抽出 — 状態: **未着手**
- 中身: `src/models/` に TS コードとして直書きされている 217 モデル・ライセンス・書式定義のデータスキーマを設計し、宣言的データファイル群へ抽出する。
- 検証: スキーマ検証・既存 `MODELS` との 1 対 1 一致確認。

### T790.2 [改革][構成] モデルカタログのビルド時分割生成（軽量インデックス＋詳細レシピ） — 状態: **未着手**
- 依存: T790.1 完了後。
- 中身: ビルド時に一覧表示用の軽量インデックスと選択時詳細レシピへ分割生成するパイプラインを構築する。
- 検証: 生成物サイズ確認・`npm run build && node tests/checks/dist-check.ts`。

### T790.3 [改革][構成] `src/models/` 呼び出し元のデータ駆動カタログへの移行と検証 — 状態: **未着手**
- 依存: T790.2 完了後。
- 中身: ページ・Worker・テストの `src/models/` 参照を分割カタログへ切り替え、不要になった手書き定義ファイルを削除する。
- 検証: `npm run check`・`tests/models-check.ts`・`tests/checks/docs-check.ts`。

### T791.1 [改革][GPU] 共通 WGSL プリミティブの `.wgsl` / WESL モジュール分離 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: `src/runtime/shaders/` 内で文字列組み立てされている共通プリミティブ（dequant・dot・subgroup・rmsnorm 等）を `.wgsl` / WESL モジュール実ファイルへ分離する。
- 検証: `npm run check`・生成 WGSL 文字列の同値性確認。

### T791.2 [改革][GPU] `src/runtime/shaders/` 21 ファイルの WESL ビルド時結合移行 — 状態: **未着手**
- 依存: T791.1 完了後。
- 中身: 残り全 21 シェーダファイルを `.wgsl` / WESL ベースへ移行し、ビルド時にバリエーション展開・結合するパイプラインを整備する。
- 検証: `npm run check`・`tests/shaders-catalogue-check.ts`・`tests/shaders-modules-check.ts`。

### T791.3 [改革][GPU] `naga` による全 WGSL シェーダ静的コンパイル検証の導入 — 状態: **未着手**
- 依存: T791.2 完了後。
- 中身: 全生成シェーダを `naga` で静的検証するチェックを `npm run contracts` と CI へ組み込み、WebGPU 実機なしで構文・型エラーを検出できるようにする。
- 検証: `npm run contracts`（全シェーダ `naga` 0 errors）。

### T798.1 [改革][TS] Valibot 導入と外部境界スキーマ定義 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: 最新版 `valibot` を導入し、HF `config.json`・OPFS 保存データ・Worker メッセージ・URL パラメータの外部境界スキーマを定義する。
- 検証: `npm run check`・スキーマ境界の単体テスト。

### T798.2 [改革][TS] 外部境界への Valibot 適用と `as`/`!` 除去 — 状態: **未着手**
- 依存: T798.1 完了後。
- 中身: `src/page/`・`src/runtime/worker/`・`src/runtime/kept/` の手書きパースとキャストを Valibot スキーマ検証＋型推論へ置き換える。
- 検証: `npm run check`・`tests/contracts-check.ts`・`tests/worker/worker-modules-check.ts`。

### T798.3 [改革][TS] `SURE_MOST`・`CAST_MOST` ラチェット大幅引き下げと契約検証 — 状態: **未着手**
- 依存: T798.2 完了後。
- 中身: 削減結果を反映して `tests/types.ts` の `SURE_MOST`（現在 338）・`CAST_MOST`（現在 224）を実測値まで引き下げ、回帰防止を固定する。
- 検証: `npm run types`。

### T792.1 [改革][設計] `schema/` 単一スキーマ定義（17 種パッキング・レイアウト・20 モデル家族） — 状態: **未着手**
- 中身: 17 種のパッキング仕様・テンソルレイアウト・`footprint()` 計算規則・20 モデル家族の仕様を `schema/` の単一スキーマへ集約する。
- 検証: スキーマ整合性チェック。

### T792.2 [改革][設計] 3 言語定数・型・ドキュメント表のコード生成パイプライン構築 — 状態: **未着手**
- 依存: T792.1 完了後。
- 中身: `schema/` から Python 定数・TS 型/定数・AssemblyScript 定数・ドキュメント表を自動生成し、差分検出チェックを組み込む。
- 検証: 生成スクリプト実行・生成物差分 0 チェック。

### T792.3 [改革][設計] 既存手書き定数・`python_facts.py` の SSOT 生成物参照への切替 — 状態: **未着手**
- 依存: T792.2 完了後。
- 中身: `src/python/`・`src/runtime/`・`kernels/`・`scripts/python_facts.py` の重複定数を生成物参照へ切り替え、全契約テストで一致を検証する。
- 検証: `npm run check`・`tests/kernels/kernel-registry-check.ts`・`tests/plan-keys-check.ts`・`tests/frame-check.ts`。

### T795.1 [改革][UI] Astro 依存廃止と素の Vite（MPA）基盤への移行 — 状態: **未着手**
- 依存: T796 完了後。
- 中身: 静的 HTML 3 ページ（計 406 行）のためだけに依存している `astro` を外し、最新版 `vite`（MPA：`index.html`・`benchmark/index.html`・`decide/index.html`）へ移行する。`pythonArchives()` プラグイン・Worker バンドル・COOP/COEP 開発サーバ・`public/coi.js` キャッシュ互換性を維持する。
- 検証: `npm run check`・`npm run build`・`node tests/checks/dist-check.ts`・`tests/coi-js-check.ts`・`tests/updated-check.ts`。

### T795.2 [改革][UI] Preact & `@preact/signals` 導入と `/decide/` ページの先行コンポーネント化 — 状態: **未着手**
- 依存: T795.1・T798.1 完了後。
- 中身: 最新版 `preact`・`@preact/signals` を導入し、最も小規模な `/decide/` ページ（`src/page/decide.ts`）を先行してコンポーネント化して設計パターンと型検査・バンドル構成を確立する。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`。

### T795.3 [改革][UI] チャットページ（`src/page/` 28 ファイル）の Preact & Signals 刷新 — 状態: **未着手**
- 依存: T795.2・T798.2 完了後。
- 中身: `src/page/` の命令的 DOM 操作を Preact コンポーネント＋Signals 状態管理へ全面刷新し、高頻度なトークン毎ストリーミング描画を軽量に保つ。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`・ブラウザ E2E。

### T795.4 [改革][UI] ベンチマークページ（`src/benchmark/` 33 ファイル）の Preact & Signals 刷新 — 状態: **未着手**
- 依存: T795.2 完了後。
- 中身: `src/benchmark/` のセクション実行・表描画・レポート出力を Preact & Signals コンポーネントへ刷新する。
- 検証: `npm run check`・`tests/bench/bench-modules-check.ts`・`npm run build && node tests/checks/dist-check.ts`。

### T799.1 [改革][UI] チャット Markdown 描画の `marked` + `DOMPurify` 化 — 状態: **未着手**
- 依存: T795.3 完了後。
- 中身: 自前の簡易パーサ（`src/page/markdown.ts`）を最新版 `marked` + `DOMPurify` へ置き換え、XSS 耐性と GFM 表・見出し・リスト描画を強化する。
- 検証: `npm run check`・`tests/markdown-check.ts`・`tests/browser/markdown-in-browser.ts`。

### T799.2 [改革][UI] 数式（`KaTeX`）とシンタックスハイライト（`Shiki`）の遅延ロード導入 — 状態: **未着手**
- 依存: T799.1 完了後。
- 中身: チャット出力に数式やコードブロックが現れたときのみ `katex`・`shiki` を動的 import する遅延ロード経路を実装し、初期ロードへの影響をゼロに保つ。
- 検証: `npm run check`・`node tests/checks/dist-check.ts`（lazy チャンク分離確認）。

### T793.1 [改革][構成] `npm workspaces`・TS Project References 骨格と `packages/{contracts,kernels}` 切り出し — 状態: **未着手**
- 依存: T789.1・T792.3・T795.1 完了後。
- 中身: ルート `package.json` の `workspaces` と `tsconfig.json` Project References の骨格を作り、`packages/contracts` と `packages/kernels` を独立パッケージとして切り出す。
- 検証: `npm run check`・`tsc -b --noEmit`。

### T793.2 [改革][構成] `packages/{models,runtime,python}`・`apps/web` 再編と依存境界強制 — 状態: **未着手**
- 依存: T790.3・T793.1・T795.4 完了後。
- 中身: `src/` 残余を `packages/models`・`packages/runtime`・`packages/python`・`apps/web` へ再編し、Project References でレイヤー間依存と循環参照をコンパイル時に強制する。
- 検証: `npm run check`・`npm run build`・`tests/checks/imports-check.ts`。

### T793.3 [改革][構成] モノレポ化後の CI・テスト・ビルドスクリプト全面同期 — 状態: **未着手**
- 依存: T793.2 完了後。
- 中身: `.github/workflows/`・`tests/`・`docs/agents/structure.md` のパスをワークスペース構成へ同期し、全体のビルドと配布検査を通す。
- 検証: `npm run check`・`node tests/checks/dist-check.ts`・`node tests/checks/workflows-check.ts`。

### T794.1 [改革][性能] `@huggingface/jinja` によるチャットテンプレートの純 TS 化 — 状態: **未着手**
- 依存: T796・T792.3 完了後。
- 中身: 最新版 `@huggingface/jinja` を導入し、20 モデル家族のチャットテンプレート処理をブラウザ TS だけで完結させ、Python 実装との出力一致を検証する。
- 検証: `npm run check`・`tests/template_corpus.py` 相当の全家族一致テスト。

### T794.2 [改革][性能] `fflate`・純 TS/WASM トークナイザ・サンプラ・推論ループ制御の実装 — 状態: **未着手**
- 依存: T794.1・T793.2 完了後。
- 中身: 最新版 `fflate`（ZIP 展開）と純 TS/WASM のトークナイザ・サンプラ・生成ループを実装し、`src/python/engine/` 参照オラクルとの greedy 出力一致を検証する。
- 検証: `npm run check`・主要モデルの bit/token 一致テスト。

### T794.3 [改革][性能] OPFS 変換済みキャッシュ・GGUF 直接実行の Pyodide ゼロ起動経路 — 状態: **未着手**
- 依存: T794.2・T798.2 完了後。
- 中身: 変換済みキャッシュや GGUF 直接実行では Pyodide を一切ロードせず即座に起動・推論する経路を Worker へ組み込み、`src/python/` は初回変換時のみ遅延ロードされる変換器＋参照オラクルへ限定する。
- 検証: `npm run check`・`tests/worker/` 契約テスト・`node tests/checks/dist-check.ts`。

### T794.4 [改革][性能] 脱 Pyodide 経路のブラウザ E2E・起動時間・メモリ計測検証 — 状態: **未着手**
- 依存: T794.3 完了後。
- 中身: Pyodide 未ロード経路の初回/2 回目起動時間・メモリ使用量・主要モデル（`stories15M`・`stories260K`・日本語モデル等）の回帰をブラウザ E2E で検証する。
- 検証: `node tests/browser/e2e.ts`・`npm run check`。

### T800.1 [改革][UI] モデルメタデータの正規化と端末動作可否・サイズ帯の自動判定 — 状態: **未着手**
- 依存: T790.1 完了後。
- 中身: モデルカタログへ家族 ID・ベースモデル名・用途タグ（日本語・思考・画像・翻訳・判定）・サイズ帯・おすすめプリセットフラグを追加し、`navigator.deviceMemory`・WebGPU 有無・`modelBytes`・`memoryWarning` / `memoryFailure` から「快適 / 重め（警告あり）/ メモリ超過」を返す純粋判定ロジックを実装する。
- 検証: `npm run check`・判定境界の単体テスト。

### T800.2 [改革][UI] 検索モーダル（Command Palette）・ショートカット棚・ファセット絞り込みの実装 — 状態: **未着手**
- 依存: T795.3・T800.1 完了後。
- 中身: 217 件が並ぶ `<select>` を現在モデルボタン＋検索モーダル（`Cmd/Ctrl+K` 対応）へ置換する。最上段に保存済み（OPFS）・最近使った/ピン留め・用途別おすすめ棚を置き、その下にインクリメンタル検索・用途/状態/サイズ帯チップフィルタ・「この端末で動くモデルのみ」デフォルト ON・並び替えを実装する。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`。

### T800.3 [改革][UI] モデル家族ごとの折りたたみ表示（家族 → バリアント 2 段階選択） — 状態: **未着手**
- 依存: T800.2 完了後。
- 中身: 同じモデル家族のサイズ違い・量子化違い（Q8_0・int6・ternary・thinking 版など）を家族単位カードに集約し、展開してサイズや量子化を選ぶ 2 段階 UI へ整理する。
- 検証: `npm run check`・全 217 モデルが漏れなく選択可能であるテスト。

### T800.4 [改革][UI] 選択前スペックプレビューカード（容量・推定メモリ・OPFS・ライセンス表示） — 状態: **未着手**
- 依存: T800.2 完了後。
- 中身: 選択・フォーカス中のモデルについて、ダウンロード容量・推定メモリ使用量・CPU/WebGPU 動作見込み・対応機能バッジ・ライセンス・OPFS 保存状態を 1 枚のカードで表示し、変換開始前に判断できるようにする。
- 検証: `npm run check`・UI 状態遷移テスト。

### T800.5 [改革][UI] モデルピッカーの E2E・URL パラメータ・OPFS 互換検証 — 状態: **未着手**
- 依存: T800.3・T800.4 完了後。
- 中身: `?model=` 指定・保存済み（OPFS）優先選択・最近使った履歴・スマホ幅でのレイアウト・検索/フィルタ操作を E2E および契約テストで検証し、既存導線との互換性を保証する。
- 検証: `npm run check`・`node tests/browser/e2e.ts stories260K chromium`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
