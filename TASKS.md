# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T761 [改革][構成] `tests/` ルートのカーネル検証群を `tests/kernels/` へ整理する — 未着手
- T762 [改革][構成] `tests/` ルートの CI/静的検査群と評価ツール群をサブディレクトリへ整理する — 未着手
- T767 [改革][TS] `tsconfig.tests.json` の残存未検査テスト 155 本を段階的に型検査へ組み込む — 未着手
- T768 [改革][TS] `tsconfig.tests.json` の `strict: true` と `noUnusedLocals: true` を有効化する — 未着手
- T783 [運用][進行] Wave 4（T761・T762・T767・T768・T786〜T788）並列実行・ローカル main 統合・アーカイブ — 未着手
- T784 [運用][検証] 全改革タスク完了後の横断最終検証（`npm run check`・全契約テスト・`.tmp/` 清掃） — 未着手
- T787 [改革][文書] 大規模分割・整理（T759〜T779）後の `docs/agents/structure.md`・`docs/agents/verification.md` 再同期 — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T761 [改革][構成] `tests/` ルートのカーネル検証群を `tests/kernels/` へ整理する — 状態: **未着手**
- 中身: `tests/` 直下に残る SIMD・量子化・ブロック・3 値カーネル検証（`activations-check.ts`・`attention-check.ts`・`binary-same-check.ts`・`blocks-*.ts`・`conv-check.ts`・`delta-check.ts`・`finite-check.ts`・`int8-check.ts`・`kernel-registry-check.ts`・`kernels-same.ts`・`rotate-check.ts`・`ternary-*.ts`・`unfinite-check.ts`・`kernel_signatures.py` 等）を `tests/kernels/` へ集約し `tests/suite/`・ワークフローを更新する。
- 検証: `npm run types`・`node tests/workflows-check.ts`・`bash -n tests/suite.sh tests/suite/*.sh`。

### T762 [改革][構成] `tests/` ルートの CI/静的検査群と評価ツール群をサブディレクトリへ整理する — 状態: **未着手**
- 中身: CI/静的検査（`ci*.ts`・`workflows-check.ts`・`docs-check.ts`・`dist-*.ts`・`imports*.ts`・`names*.ts`・`same-syntax*.ts`・`silent*.ts`・`tree*.ts`）と評価・計測ツール（`perplexity*`・`gguf_*`・`wllama_*`・`document_measure.*`・`format_check.py` 等）を `tests/checks/`・`tests/eval/` 等へ整理し、`tests/` ルートを主要エントリポイント中心にする。
- 検証: `npm run types`・`node tests/workflows-check.ts`・`node tests/docs-check.ts`・`node tests/serving-check.ts`。

### T767 [改革][TS] `tsconfig.tests.json` の残存未検査テスト 155 本を段階的に型検査へ組み込む — 状態: **未着手**
- 依存: T757 完了後。
- 中身: T757（30 本追加）完了後も未カバーのまま残る 155 本（`tests/` ルート 91・`tests/bench/` 19・`tests/gpu/` 13・`tests/browser/` 10・`tests/worker/` 10・`tests/unchanged/` 4・`tests/gpu-default/` 3・`tests/kernels-browser/` 3・`tests/page/` 1・`tests/smoke/` 1）の型不整合を解消し、全 TS テスト 251 本を `tsconfig.tests.json` へ組み込む。
- 検証: `npm run types`・対象テスト全件。

### T768 [改革][TS] `tsconfig.tests.json` の `strict: true` と `noUnusedLocals: true` を有効化する — 状態: **未着手**
- 依存: T757・T767 完了後。
- 中身: 現在 `strict: false`・`noUnusedLocals: false` に緩和されている `tsconfig.tests.json` を `tsconfig.base.json` と同水準の厳格設定へ引き上げ、テストコードの暗黙 `any`・null 未検査・未使用ローカル変数を解消する。
- 検証: `npm run types`。

### T783 [運用][進行] Wave 4（T761・T762・T767・T768・T786〜T788）並列実行・ローカル main 統合・アーカイブ — 状態: **未着手**
- 依存: T782 完了後。
- 中身: `tests/` サブディレクトリ整理（T761・T762）、`tsconfig.tests.json` 全件拡大・厳格化（T767・T768）、`coi-test` checkJs 化（T786）、`package.json` `engines.node` 明示（T788）、設計文書最終同期（T787）を完遂し、ローカル `main` へ一括統合・アーカイブする。
- 検証: `node tests/types.ts`・`workflows-check.ts`・`docs-check.ts`・`bash -n`。

### T784 [運用][検証] 全改革タスク完了後の横断最終検証（`npm run check`・全契約テスト・`.tmp/` 清掃） — 状態: **未着手**
- 依存: T783 完了後。
- 中身: 全改革タスク統合後のローカル `main` で `npm run types`・`npm run lint`・`npm run contracts`・主要 pytest・モジュール契約テストを横断検証し、`.tmp/` を削除してクリーンな作業ツリーを確認する（push はしない）。
- 検証: 全チェック 0 errors・`git status` クリーン。

### T787 [改革][文書] 大規模分割・整理（T759〜T779）後の `docs/agents/structure.md`・`docs/agents/verification.md` 再同期 — 状態: **未着手**
- 依存: T761・T762 完了後。
- 中身: 新規分割ファイル（`modelforward.py`・`decide.ts`・`tests/kernels/`・`tests/checks/`・`tests/eval/` 等）と最新の `package.json` スクリプト・ラチェット値を `docs/agents/structure.md`・`docs/agents/verification.md` へ反映する。
- 検証: `node tests/docs-check.ts`・`.venv/bin/python tests/ledger.py --check`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
