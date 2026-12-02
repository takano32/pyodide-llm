# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T804.1 [修正][テスト] `pytest` collection エラー解消（`tests/unit/test_gemma2.py`） — 未着手
- [ ] T804.2 [修正][テスト] Astro 廃止に伴う `esbuild` 欠落と `src/pages/*.astro` 参照テスト 5 件の復旧 — 未着手
- [ ] T804.3 [修正][テスト] `T789.1` 移動後の相対パスずれテスト 8 件の復旧 — 未着手
- [ ] T804.4 [修正][テスト] 残存ランタイム・カーネル・ベンチ系チェック 6 件の調査と復旧 — 未着手
- [ ] T805.1 [修正][CI] CI・Makefile・シェルスクリプトの旧 `astro` / `src/models/` / `tests/` 参照の修正 — 未着手
- [ ] T805.2 [修正][構成] ビルド・生成パイプライン（カタログ・WGSL・`tsc -b`）の本番配線 — 未着手
- [ ] T805.3 [修正][構成] `T790.3` 削除漏れの孤立ファイル 2 件の削除 — 未着手
- [ ] T806.1 [改革][性能] `src/runtime/jinja.ts` の本番チャットテンプレート経路への実配線 — 未着手
- [ ] T806.2 [改革][性能] `src/runtime/native-core.ts` の本番 Worker 推論・ZIP 展開経路への実配線 — 未着手
- [ ] T806.3 [改革][性能] `src/runtime/pyodide-optional.ts` の `worker/load.ts` 起動分岐への実配線 — 未着手
- [ ] T807.1 [文書][構成] `README.md`・`AGENTS.md`・`docs/agents/` の新構成への全面同期 — 未着手
- [ ] T808.1 [台帳][棚卸し] `docs/tasks/` 内に「未着手」表記が残る 18 件の実装確認と整理 — 未着手
- [ ] T800.1 [改革][UI] モデルメタデータの正規化と端末動作可否・サイズ帯の自動判定 — 保留
- [ ] T800.2 [改革][UI] 検索モーダル（Command Palette）・ショートカット棚・ファセット絞り込みの実装 — 保留
- [ ] T800.3 [改革][UI] モデル家族ごとの折りたたみ表示（家族 → バリアント 2 段階選択） — 保留
- [ ] T800.4 [改革][UI] 選択前スペックプレビューカード（容量・推定メモリ・OPFS・ライセンス表示） — 保留
- [ ] T800.5 [改革][UI] モデルピッカーの E2E・URL パラメータ・OPFS 互換検証 — 保留
- [ ] T800.6 [改革][UI] 変換（コンバート）途中の中断ボタン UI と Worker キャンセル配線 — 保留
- [ ] T800.7 [改革][UI] `src/page/markdown-enhance.ts`（KaTeX / Shiki 遅延ロード）の `src/page/draw.ts` 本番描画接続 — 保留
- [ ] T800.8 [改革][UI] `src/page/store.ts`・`src/benchmark/store.ts` の Signals 本番状態更新配線 — 保留
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T804.1 [修正][テスト] `pytest` collection エラー解消（`tests/unit/test_gemma2.py`） — 状態: **未着手**
- 優先度: **最優先**（Python テスト全 107 ファイルの実行を止めている）。
- 中身: `tests/unit/test_gemma2.py` の `ImportError: cannot import name 'safetensors_conversion' from 'test_gemma3'` を修正し、`pytest` 全件の collection と実行を復旧する。
- 検証: `pytest -q --ignore=tests/browser`。

### T804.2 [修正][テスト] Astro 廃止に伴う `esbuild` 欠落と `src/pages/*.astro` 参照テスト 5 件の復旧 — 状態: **未着手**
- 優先度: **最優先**。
- 中身: `tests/contracts/device-key-check.ts`・`tests/contracts/page-modules-check.ts`・`tests/contracts/page-parts-check.ts`・`tests/checks/silent-check.ts`・`tests/checks/dist-same-check.ts` を Vite MPA（`index.html`・`benchmark/index.html`）と最新 `esbuild`（または Vite/Rolldown）・Valibot 後の実装へ合わせて復旧する。
- 検証: 対象 5 テスト全件合格・`npm run types`。

### T804.3 [修正][テスト] `T789.1` 移動後の相対パスずれテスト 8 件の復旧 — 状態: **未着手**
- 優先度: **最優先**。
- 中身: `tests/contracts/plan-facts-check.ts`・`tests/kernels/blocks-forward-check.ts`・`tests/contracts/repository-check.ts`・`tests/contracts/serving-check.ts`・`tests/worker/worker-fetches-check.ts`・`tests/worker/worker-memory-check.ts`・`tests/checks/tree-check.ts`・`tests/contracts/fetching-check.ts` の移動後パスずれと `sys.path` を修正し全件通す。
- 検証: 対象 8 テスト全件合格。

### T804.4 [修正][テスト] 残存ランタイム・カーネル・ベンチ系チェック 6 件の調査と復旧 — 状態: **未着手**
- 優先度: **最優先**。
- 中身: `tests/worker/worker-conduct-check.ts`・`tests/kernels/attention-check.ts`・`tests/runtime/forward-check.ts`・`tests/contracts/slow-check.ts`・`tests/runtime/page-memory-check.ts`・`tests/bench/bench-features-check.ts` の失敗・タイムアウト原因を特定し修正する。
- 検証: 対象 6 テスト全件合格。

### T805.1 [修正][CI] CI・Makefile・シェルスクリプトの旧 `astro` / `src/models/` / `tests/` 参照の修正 — 状態: **未着手**
- 優先度: **高**。
- 中身: `.github/workflows/bench.yml`・`Makefile`・`tests/bench/compare-builds.sh`・`tests/page/page_ternary.sh`・`tests/scripts/abba-convert.sh`・`tests/page/page_saluki.py`・`tests/bench/{gpu,rounds,sections}.ts`・`tests/page-parts/folder.ts`・`tests/runtime/tokenizer_json_check.py`・`tests/suite/page_modules.sh`・`tests/unchanged/unchanged.ts` の旧参照を新構成へ同期する。
- 検証: `node tests/checks/workflows-check.ts`・`bash -n`・`npm run contracts`。

### T805.2 [修正][構成] ビルド・生成パイプライン（カタログ・WGSL・`tsc -b`）の本番配線 — 状態: **未着手**
- 優先度: **高**。
- 中身: `scripts/build_catalog_split.ts`・`scripts/build_wgsl.ts`・`scripts/validate_wgsl.ts`・`tsc -b` を `vite.config.ts`・`Makefile`・`package.json` のビルドおよび検査コマンドへ組み込む。
- 検証: `npm run build && node tests/checks/dist-check.ts && npm run contracts`。

### T805.3 [修正][構成] `T790.3` 削除漏れの孤立ファイル 2 件の削除 — 状態: **未着手**
- 優先度: **高**。
- 中身: 未参照のまま残った `src/models/hf-families-more.ts`・`src/models/hf-japanese-large-more.ts` を削除し、ラチェットと契約テストを確認する。
- 検証: `npm run types`・`node tests/contracts/models-check.ts`・`node tests/contracts/catalog-check.ts`。

### T806.1 [改革][性能] `src/runtime/jinja.ts` の本番チャットテンプレート経路への実配線 — 状態: **未着手**
- 優先度: **高**。
- 中身: 単体テスト止まりの `src/runtime/jinja.ts`（`T794.1`）を Worker/ページの本番テンプレート展開経路へ接続し、Python 参照オラクルとの出力一致を検証する。
- 検証: `npm run check`・`tests/contracts/jinja-check.ts`。

### T806.2 [改革][性能] `src/runtime/native-core.ts` の本番 Worker 推論・ZIP 展開経路への実配線 — 状態: **未着手**
- 優先度: **高**。
- 中身: 単体テスト止まりの `src/runtime/native-core.ts`（`T794.2`）を Worker の実推論ループおよび ZIP 展開へ接続する。
- 検証: `npm run check`・`tests/contracts/native-core-check.ts`・`tests/worker/worker-modules-check.ts`。

### T806.3 [改革][性能] `src/runtime/pyodide-optional.ts` の `worker/load.ts` 起動分岐への実配線 — 状態: **未着手**
- 優先度: **高**。
- 中身: 単体テスト止まりの `src/runtime/pyodide-optional.ts`（`T794.3`）を `src/runtime/worker/load.ts`・`runtime.ts` の実起動分岐へ組み込み、OPFS 変換済み・GGUF 直接実行で Pyodide を読まずに起動させる。
- 検証: `npm run check`・`tests/contracts/pyodide-optional-check.ts`・`node tests/checks/dist-check.ts`。

### T807.1 [文書][構成] `README.md`・`AGENTS.md`・`docs/agents/` の新構成への全面同期 — 状態: **未着手**
- 優先度: **中**。
- 中身: `README.md`・`AGENTS.md`・`docs/agents/{adding,design,documentation,policy,structure,workflow}.md` に残る `astro`・`src/pages/`・旧 `tests/*-check.ts` 記述を Vite MPA・分割カタログ・階層 `tests/` へ同期する。
- 検証: `node tests/checks/docs-check.ts`。

### T808.1 [台帳][棚卸し] `docs/tasks/` 内に「未着手」表記が残る 18 件の実装確認と整理 — 状態: **未着手**
- 優先度: **中**。
- 中身: `docs/tasks/` 内に「未着手」表記が残っている 18 件（T573・T574・T576・T577・T580・T581・T586・T587・T589・T670・T678・T679・T683・T684・T685・T686・T692・T693）を 1 件ずつ実装照合し、完了済みは見出し状態を正し、本当に未実装のものは `TASKS.md` へ戻す。
- 検証: `python3 tests/ledger.py --check`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T800.1 [改革][UI] モデルメタデータの正規化と端末動作可否・サイズ帯の自動判定 — 状態: **保留（2026-12-02、持ち主の判断）**
- 依存: T790.1 完了後。
- 中身: モデルカタログへ家族 ID・ベースモデル名・用途タグ（日本語・思考・画像・翻訳・判定）・サイズ帯・おすすめプリセットフラグを追加し、`navigator.deviceMemory`・WebGPU 有無・`modelBytes`・`memoryWarning` / `memoryFailure` から「快適 / 重め（警告あり）/ メモリ超過」を返す純粋判定ロジックを実装する。
- 検証: `npm run check`・判定境界の単体テスト。

### T800.2 [改革][UI] 検索モーダル（Command Palette）・ショートカット棚・ファセット絞り込みの実装 — 状態: **保留（2026-12-02、持ち主の判断）**
- 依存: T795.3・T800.1 完了後。
- 中身: 217 件が並ぶ `<select>` を現在モデルボタン＋検索モーダル（`Cmd/Ctrl+K` 対応）へ置換する。最上段に保存済み（OPFS）・最近使った/ピン留め・用途別おすすめ棚を置き、その下にインクリメンタル検索・用途/状態/サイズ帯チップフィルタ・「この端末で動くモデルのみ」デフォルト ON・並び替えを実装する。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`。

### T800.3 [改革][UI] モデル家族ごとの折りたたみ表示（家族 → バリアント 2 段階選択） — 状態: **保留（2026-12-02、持ち主の判断）**
- 依存: T800.2 完了後。
- 中身: 同じモデル家族のサイズ違い・量子化違い（Q8_0・int6・ternary・thinking 版など）を家族単位カードに集約し、展開してサイズや量子化を選ぶ 2 段階 UI へ整理する。
- 検証: `npm run check`・全 217 モデルが漏れなく選択可能であるテスト。

### T800.4 [改革][UI] 選択前スペックプレビューカード（容量・推定メモリ・OPFS・ライセンス表示） — 状態: **保留（2026-12-02、持ち主の判断）**
- 依存: T800.2 完了後。
- 中身: 選択・フォーカス中のモデルについて、ダウンロード容量・推定メモリ使用量・CPU/WebGPU 動作見込み・対応機能バッジ・ライセンス・OPFS 保存状態を 1 枚のカードで表示し、変換開始前に判断できるようにする。
- 検証: `npm run check`・UI 状態遷移テスト。

### T800.5 [改革][UI] モデルピッカーの E2E・URL パラメータ・OPFS 互換検証 — 状態: **保留（2026-12-02、持ち主の判断）**
- 依存: T800.3・T800.4 完了後。
- 中身: `?model=` 指定・保存済み（OPFS）優先選択・最近使った履歴・スマホ幅でのレイアウト・検索/フィルタ操作を E2E および契約テストで検証し、既存導線との互換性を保証する。
- 検証: `npm run check`・`node tests/browser/e2e.ts stories260K chromium`。

### T800.6 [改革][UI] 変換（コンバート）途中の中断ボタン UI と Worker キャンセル配線 — 状態: **保留（2026-12-02、UI タスクとして T800 配下へ集約）**
- 中身: Worker 側（`convert.ts`・`opfs.ts`）の `AbortSignal` 中断と `progress.json` 途中保存に対応し、変換中に明示的に中断できるキャンセルボタンを UI（`index.html`・`src/page/composer.ts`・`src/page/draw.ts`）へ追加し、中断後の途中再開・削除導線を整える。
- 検証: `npm run check`・変換中断→再開の E2E および契約テスト。

### T800.7 [改革][UI] `src/page/markdown-enhance.ts`（KaTeX / Shiki 遅延ロード）の `src/page/draw.ts` 本番描画接続 — 状態: **保留（2026-12-02、UI タスクとして T800 配下へ集約）**
- 中身: 単体テスト止まりの `enhanceRenderedMarkdown()`（`T799.2`）を `src/page/draw.ts` の Markdown 描画完了後フックへ接続し、数式・コードブロック出現時のみ遅延描画させる。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`。

### T800.8 [改革][UI] `src/page/store.ts`・`src/benchmark/store.ts` の Signals 本番状態更新配線 — 状態: **保留（2026-12-02、UI タスクとして T800 配下へ集約）**
- 中身: `src/page/receiver.ts`・`draw.ts`・`src/benchmark/running.ts` の既存イベントから `store.ts` の Signals へ状態を同期させ、ストリーミング・進捗 UI を実動作させる。
- 検証: `npm run check`・`npm run build && node tests/checks/dist-check.ts`。

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
