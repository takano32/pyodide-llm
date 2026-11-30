# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/agents/sessions.md](docs/agents/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 状態: 未着手
- 中身: T705（`tests/unit/`）・T711（`tests/reference/`・`tests/make/`）の続編として、`tests/` 直下に残る `*-check.ts`・`page_*`・補助モジュール群を `tests/checks/`・`tests/page/`・`tests/lib/` 等へ段階的に整理し、`tests/suite.sh`・`tests/tree-check.ts`・各ワークフローのパスを更新する。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
