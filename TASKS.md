# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/agents/sessions.md](docs/agents/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T719 [運用] `src/python/` の `pyright` 抑止ルールを段階的に有効化し、型注釈の穴を埋める — 未着手
- T722 [運用] `tests/smoke.ts`（1,443行 / 104KB）と残りの 800行 / 50KB 超えテスト群を分割する — 未着手
- T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 未着手
- T724 [運用] `src/` の non-null assertion（`!` 842箇所）と型キャスト（`as` 310箇所）の上位ファイルを削減する — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T719 [運用] `src/python/` の `pyright` 抑止ルールを段階的に有効化し、型注釈の穴を埋める — 状態: 未着手
- 中身: `pyproject.toml` で暫定的に無効化している `pyright` 検査（`reportAssignmentType`・`reportOptionalOperand`・`reportOptionalContextManager`・`reportOptionalMemberAccess` 等）を `src/python/engine/dtypes.py`・`layouts.py`・`generation.py`・`convert/gguf.py`・`scripts/quantize.py` 等から順に型注釈とガードを補って有効化する。

### T722 [運用] `tests/smoke.ts`（1,443行 / 104KB）と残りの 800行 / 50KB 超えテスト群を分割する — 状態: 未着手
- 中身: T712 後に残る 800行または 50KB 超えの大型テストファイル（`tests/smoke.ts` 1,443行、`tests/kernels-in-browser.ts` 1,111行、`tests/gpu-default-check.ts` 970行、`tests/gpu-worker-parts-check.ts` 944行、`tests/gpu-part-check.ts` 933行、`tests/page-parts-check.ts` 930行、`tests/page-27b.ts` 924行、`tests/worker-sink-check.ts` 917行、`tests/worker-conduct-check.ts` 887行、`tests/unit/test_gguf.py` 889行、`tests/gguf_check.py` 804行）を責務単位に分割する。

### T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 状態: 未着手
- 中身: T705（`tests/unit/`）・T711（`tests/reference/`・`tests/make/`）の続編として、`tests/` 直下に残る `*-check.ts`・`page_*`・補助モジュール群を `tests/checks/`・`tests/page/`・`tests/lib/` 等へ段階的に整理し、`tests/suite.sh`・`tests/tree-check.ts`・各ワークフローのパスを更新する。

### T724 [運用] `src/` の non-null assertion（`!` 842箇所）と型キャスト（`as` 310箇所）の上位ファイルを削減する — 状態: 未着手
- 中身: `tests/types.ts` が報告している `src/` 内の `!`（842箇所）と `as` キャスト（310箇所）をファイル別に集計し、上位のホットスポットから型ガード・narrowing へ置き換えて実行時エラーのリスクを減らす。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
