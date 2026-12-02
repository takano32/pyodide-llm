# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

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
