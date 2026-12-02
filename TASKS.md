# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T810.1 [最優先][UI] `markdown-enhance.ts` の KaTeX CSS 読込・インライン数式・Shiki 言語/テーマ実装と描画間引き — 未着手
- [ ] T810.2 [最優先][テスト] `tests/browser/markdown-in-browser.ts` のローカルバンドル対応と KaTeX/Shiki 検証 — 未着手
- [ ] T811.1 [高][UI] `src/styles/picker.css` のダークモード変数整合とモバイル幅調整 — 未着手
- [ ] T811.2 [高][UI] `ModelPicker.tsx` のフォーカス復帰・OS 別ショートカット表示・`select.disabled` Signals 同期 — 未着手
- [ ] T812 [高][テスト] `ModelPicker`・`#cancel-load`・`/decide/`・`#settings` のブラウザ E2E スモーク追加 — 未着手
- [ ] T813.1 [中][UI] `/decide/`（`src/page/decide.tsx`）の Worker `evaluate_decision` 接続または位置づけ明確化 — 未着手
- [ ] T813.2 [中][基盤] 未接続 Signals・未使用エクスポートの整理 — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T810.1 [最優先][UI] `markdown-enhance.ts` の KaTeX CSS 読込・インライン数式・Shiki 言語/テーマ実装と描画間引き — 状態: **未着手**
- 中身: `katex/dist/katex.min.css` の遅延読込、インライン `$...$` 数式対応、Shiki の主要言語/テーマ読込を実装し、`src/page/draw.ts` で生成中トークン毎ではなく間引きまたは `done` 時に `enhanceRenderedMarkdown()` を実行する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T810.2 [最優先][テスト] `tests/browser/markdown-in-browser.ts` のローカルバンドル対応と KaTeX/Shiki 検証 — 状態: **未着手**
- 依存: T810.1 完了後。
- 中身: 旧 jsDelivr（`/+esm$`）待機を削除してローカルバンドル版 `marked` / `DOMPurify` に合わせ、KaTeX 数式と Shiki コードブロック描画をブラウザで検証する。
- 検証: `node tests/browser/markdown-in-browser.ts`・`npm run contracts`。

### T811.1 [高][UI] `src/styles/picker.css` のダークモード変数整合とモバイル幅調整 — 状態: **未着手**
- 中身: `--border` / `--surface` を `chat.css` の `--line` / `--panel` / `--bg` へ統一し、ダークモード時の互換性バッジ色・`.error .bubble`・`.signal-telemetry`・`decide.css` のコントラストと狭幅レイアウトを整える。
- 検証: `npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T811.2 [高][UI] `ModelPicker.tsx` のフォーカス復帰・OS 別ショートカット表示・`select.disabled` Signals 同期 — 状態: **未着手**
- 中身: モーダルのフォーカストラップと閉じた後の `#model-picker-trigger` 復帰、OS/タッチ端末に応じた `Ctrl+K` / `⌘K` 表示、`Enter` 選択、`select.disabled` の Signal 同期を実装する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

### T812 [高][テスト] `ModelPicker`・`#cancel-load`・`/decide/`・`#settings` のブラウザ E2E スモーク追加 — 状態: **未着手**
- 依存: T811.1・T811.2 完了後。
- 中身: GB 級 DL なしで `#model-picker-trigger` / `Ctrl+K` 開閉・検索・フィルタ・ピン留め・`#cancel-load`・`/decide/` フォーム検証・スマホ幅レイアウトを検証する Playwright スモークを追加する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`。

### T813.1 [中][UI] `/decide/`（`src/page/decide.tsx`）の Worker `evaluate_decision` 接続または位置づけ明確化 — 状態: **未着手**
- 中身: 現状の均等確率（`1 / options.length`）プレースホルダを Worker の `engine.decide` 実評価へ接続するか、スキーマ検証プレビュー用途として `stateText` と UI 表示を整理する。
- 検証: `npm run types`・`npm run lint`・`npm run build && node tests/checks/dist-check.ts`。

### T813.2 [中][基盤] 未接続 Signals・未使用エクスポートの整理 — 状態: **未着手**
- 中身: `src/page/store.ts`（`progressRatio`・`hasActiveProgress`・`syncStatusFromDom`）・`src/benchmark/store.ts`（`reportReady`）・`picker-state.ts`・`translating.ts`・`repository.ts` の未使用エクスポートを接続または削除する。
- 検証: `npm run types`・`npm run lint`・`npm run contracts`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
