# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T756 [改革][TS] `src/` の `as T` 型アサーション上位群（計 283 件）を型推論・判別ユニオンへ置き換える — 未着手
- T757 [改革][TS] `tsconfig.tests.json` の検査対象をコア検証・偽物群へ拡大する — 未着手
- T759 [改革][設計] 40 KB 超の製品モジュール 5 本を責務分割する — 未着手
- T760 [改革][試験] 50〜75 KB 級の残存大型テスト 7 本を機能別モジュールへ分割する — 未着手
- T761 [改革][構成] `tests/` ルートのカーネル検証群を `tests/kernels/` へ整理する — 未着手
- T762 [改革][構成] `tests/` ルートの CI/静的検査群と評価ツール群をサブディレクトリへ整理する — 未着手
- T764 [改革][CI] `package.json` の `lint` / `check` に `tests/` ruff 検査と高速契約チェックを組み込む — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T756 [改革][TS] `src/` の `as T` 型アサーション上位群（計 283 件）を型推論・判別ユニオンへ置き換える — 状態: **未着手**
- 中身: `forward/alone.ts`（62）・`gpu/weights.ts`（50）・`jobs.ts`（47）・`shaders/steps.ts`（45）・`forward/gpuside.ts`（42）・`forward/engine.ts`（37）の `as T` を型安全なヘルパ・判別ユニオンへ整理し、`CAST_MOST` を引き下げる。
- 検証: `npm run types`・`node tests/forward-modules-check.ts`・`node tests/gpu/gpu-modules-check.ts`・`node tests/shaders-modules-check.ts`。

### T757 [改革][TS] `tsconfig.tests.json` の検査対象をコア検証・偽物群へ拡大する — 状態: **未着手**
- 中身: 現在 52 件の `tsconfig.tests.json` に `tests/fakes/`・`tests/gpu-check/`・`tests/page-parts/`・`tests/gpu-worker-parts/`・`tests/gpu-part/`・`tests/worker-sink/` を型整備して追加する。
- 検証: `npm run types`・対象契約テスト全件。

### T759 [改革][設計] 40 KB 超の製品モジュール 5 本を責務分割する — 状態: **未着手**
- 中身: `src/runtime/forward/engine.ts`（44.8 KB）・`src/runtime/benchmark/gpu/layerparts.ts`（44.2 KB）・`src/runtime/forward/gpuside.ts`（43.7 KB）・`src/models/hf-families.ts`（42.7 KB）・`src/runtime/gpu/weights.ts`（41.5 KB）を循環依存のない構成で分割する。
- 検証: `npm run types`・`node tests/forward-modules-check.ts`・`node tests/gpu/gpu-modules-check.ts`・`node tests/bench/bench-modules-check.ts`・`node tests/models-check.ts`。

### T760 [改革][試験] 50〜75 KB 級の残存大型テスト 7 本を機能別モジュールへ分割する — 状態: **未着手**
- 中身: `tests/page/page-27b.ts`（75.5 KB）・`tests/gpu/gpu-choice-check.ts`（64.5 KB）・`tests/gpu/gpu-check-parts-check.ts`（60.5 KB）・`tests/worker/worker-conduct-check.ts`（60.5 KB）・`tests/gguf_check.py`（56.5 KB）・`tests/kernel-registry-check.ts`（50.8 KB）・`tests/layer-parts-check.ts`（50.1 KB）を各 40 KB 以下へ整理する。
- 検証: 対象テスト全件と `npm run types`。

### T761 [改革][構成] `tests/` ルートのカーネル検証群を `tests/kernels/` へ整理する — 状態: **未着手**
- 中身: `tests/` 直下に残る SIMD・量子化・ブロック・3 値カーネル検証（`activations-check.ts`・`attention-check.ts`・`binary-same-check.ts`・`blocks-*.ts`・`conv-check.ts`・`delta-check.ts`・`finite-check.ts`・`int8-check.ts`・`kernel-registry-check.ts`・`kernels-same.ts`・`rotate-check.ts`・`ternary-*.ts`・`unfinite-check.ts`・`kernel_signatures.py` 等）を `tests/kernels/` へ集約し `tests/suite/`・ワークフローを更新する。
- 検証: `npm run types`・`node tests/workflows-check.ts`・`bash -n tests/suite.sh tests/suite/*.sh`。

### T762 [改革][構成] `tests/` ルートの CI/静的検査群と評価ツール群をサブディレクトリへ整理する — 状態: **未着手**
- 中身: CI/静的検査（`ci*.ts`・`workflows-check.ts`・`docs-check.ts`・`dist-*.ts`・`imports*.ts`・`names*.ts`・`same-syntax*.ts`・`silent*.ts`・`tree*.ts`）と評価・計測ツール（`perplexity*`・`gguf_*`・`wllama_*`・`document_measure.*`・`format_check.py` 等）を `tests/checks/`・`tests/eval/` 等へ整理し、`tests/` ルートを主要エントリポイント中心にする。
- 検証: `npm run types`・`node tests/workflows-check.ts`・`node tests/docs-check.ts`・`node tests/serving-check.ts`。

### T764 [改革][CI] `package.json` の `lint` / `check` に `tests/` ruff 検査と高速契約チェックを組み込む — 状態: **未着手**
- 依存: T752 完了後。
- 中身: `npm run lint` の ruff 対象を `tests/` 全体へ広げ、`npm run check` に `workflows-check.ts`・`docs-check.ts`・`serving-check.ts` 等の高速 Node 契約チェックを組み込む。
- 検証: `npm run check`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
