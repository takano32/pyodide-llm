# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T759 [改革][設計] 40 KB 超の製品モジュール 5 本を責務分割する — 未着手
- T760 [改革][試験] 50〜75 KB 級の残存大型テスト 7 本を機能別モジュールへ分割する — 未着手
- T761 [改革][構成] `tests/` ルートのカーネル検証群を `tests/kernels/` へ整理する — 未着手
- T762 [改革][構成] `tests/` ルートの CI/静的検査群と評価ツール群をサブディレクトリへ整理する — 未着手
- T766 [改革][TS] 残存する非 null 断定 `!`（422 件）の残余群を削減し `SURE_MOST` を 200 以下へ引き下げる — 未着手
- T767 [改革][TS] `tsconfig.tests.json` の残存未検査テスト 155 本を段階的に型検査へ組み込む — 未着手
- T768 [改革][TS] `tsconfig.tests.json` の `strict: true` と `noUnusedLocals: true` を有効化する — 未着手
- T769 [改革][TS] `tests/gpu-check/harness.js`（58.4 KB）の TypeScript 化と機能別分割 — 未着手
- T771 [改革][Python] `pyright` の検査対象を `tests/unit/`（106 本・485 errors）へ拡大する — 未着手
- T772 [改革][Python] `pyright` の検査対象を `tests/` 全体（残余 80 本・約 177 errors）へ拡大する — 未着手
- T773 [改革][設計] T759 未対象の 40 KB 超製品モジュール 2 本（`src/python/engine/model.py`・`src/models/hf-japanese-large.ts`）を分割する — 未着手
- T774 [改革][設計] 30〜40 KB 級の製品モジュール上位群を責務分割する — 未着手
- T775 [改革][試験] 40〜55 KB 級の大型テスト群 11 本（`made_up.py` 54.2 KB 含む）を分割する — 未着手
- T781 [運用][進行] Wave 2（T759・T766・T769・T771・T773）並列実行・ローカル main 統合・アーカイブ — 進行中
- T782 [運用][進行] Wave 3（T760・T772・T774・T775）並列実行・ローカル main 統合・アーカイブ — 未着手
- T783 [運用][進行] Wave 4（T761・T762・T767・T768・T786〜T788）並列実行・ローカル main 統合・アーカイブ — 未着手
- T784 [運用][検証] 全改革タスク完了後の横断最終検証（`npm run check`・全契約テスト・`.tmp/` 清掃） — 未着手
- T786 [改革][Web] `public/coi-test/{sw,worker}.js` を `tsconfig.sw.json` の `checkJs` 対象へ組み込む — 未着手
- T787 [改革][文書] 大規模分割・整理（T759〜T779）後の `docs/agents/structure.md`・`docs/agents/verification.md` 再同期 — 未着手
- T788 [改革][環境] `package.json` に `engines.node`（`>=26`）を明示する — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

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

### T766 [改革][TS] 残存する非 null 断定 `!`（422 件）の残余群を削減し `SURE_MOST` を 200 以下へ引き下げる — 状態: **未着手**
- 中身: T754・T755 後に残る 422 件のうち上位群（`gpu/weights.ts` 19・`forward/engineloop.ts` 12・`benchmark/tables/{prompt,ternary}.ts` 各 11・`page/repository.ts` 11・`worker/{alone,weights}.ts` 各 11・`page/draw.ts` 10・`forward/{engine,tensors}.ts` 各 10・`gpu/reference.ts` 10 等）を型ガード・必須型へ整理し、`SURE_MOST` を 200 以下へ引き下げる。
- 検証: `npm run types`・関連モジュール契約テスト全件。

### T767 [改革][TS] `tsconfig.tests.json` の残存未検査テスト 155 本を段階的に型検査へ組み込む — 状態: **未着手**
- 依存: T757 完了後。
- 中身: T757（30 本追加）完了後も未カバーのまま残る 155 本（`tests/` ルート 91・`tests/bench/` 19・`tests/gpu/` 13・`tests/browser/` 10・`tests/worker/` 10・`tests/unchanged/` 4・`tests/gpu-default/` 3・`tests/kernels-browser/` 3・`tests/page/` 1・`tests/smoke/` 1）の型不整合を解消し、全 TS テスト 251 本を `tsconfig.tests.json` へ組み込む。
- 検証: `npm run types`・対象テスト全件。

### T768 [改革][TS] `tsconfig.tests.json` の `strict: true` と `noUnusedLocals: true` を有効化する — 状態: **未着手**
- 依存: T757・T767 完了後。
- 中身: 現在 `strict: false`・`noUnusedLocals: false` に緩和されている `tsconfig.tests.json` を `tsconfig.base.json` と同水準の厳格設定へ引き上げ、テストコードの暗黙 `any`・null 未検査・未使用ローカル変数を解消する。
- 検証: `npm run types`。

### T769 [改革][TS] `tests/gpu-check/harness.js`（58.4 KB）の TypeScript 化と機能別分割 — 状態: **未着手**
- 中身: `tests/` 配下に残る 2 本の `.js` のうち 58.4 KB に肥大化している `tests/gpu-check/harness.js` を TypeScript 化し責務別にモジュール分割して `tsconfig.tests.json` へ組み込む（`tests/gpu-check/no-device/index.js` の扱いも整理）。
- 検証: `npm run types`・`node tests/gpu-check-dry-check.ts`。

### T771 [改革][Python] `pyright` の検査対象を `tests/unit/`（106 本・485 errors）へ拡大する — 状態: **未着手**
- 中身: 現在 `src/python` と `scripts` のみ対象の `pyright` を `tests/unit/` へ拡大する。主な指摘（`reportAttributeAccessIssue` 308・`reportArgumentType` 58・`reportOptionalSubscript` 42・`reportOptionalMemberAccess` 41）のモック・フィクスチャ型を整備し 0 errors 化する。
- 検証: `.venv/bin/pyright`（`src/python`, `scripts`, `tests/unit` 全 0 errors）・pytest。

### T772 [改革][Python] `pyright` の検査対象を `tests/` 全体（残余 80 本・約 177 errors）へ拡大する — 状態: **未着手**
- 依存: T771 完了後。
- 中身: `tests/reference/`・`tests/make/`・`tests/*.py` を含む全 Python テスト（計 186 本）を `pyproject.toml` の `[tool.pyright] include` へ組み込み 0 errors 化する。
- 検証: `.venv/bin/pyright`（全 0 errors）・pytest。

### T773 [改革][設計] T759 未対象の 40 KB 超製品モジュール 2 本（`src/python/engine/model.py`・`src/models/hf-japanese-large.ts`）を分割する — 状態: **未着手**
- 中身: T759 から漏れた 40 KB 超の製品モジュール `src/python/engine/model.py`（41.8 KB）と `src/models/hf-japanese-large.ts`（40.6 KB）を責務別・系統別に分割し 40 KB 以下へ抑える。
- 検証: `npm run types`・`npm run lint`・`node tests/models-check.ts`・pytest。

### T774 [改革][設計] 30〜40 KB 級の製品モジュール上位群を責務分割する — 状態: **未着手**
- 中身: 40 KB 超解消後に残る 30〜40 KB 帯の製品モジュール群（`src/python/convert/{grids,gguf,tokenizer}.py`・`src/runtime/gpu/block.ts`・`src/runtime/jobs.ts`・`src/runtime/shaders/{steps,superblocks}.ts`・`src/runtime/benchmark/{sections,gpu/device,gpu/generatecheck,gpu/generate}.ts`・`src/runtime/forward/alone.ts`）を機能単位へ整理する。
- 検証: `npm run types`・`npm run lint`・関連契約テスト全件。

### T775 [改革][試験] 40〜55 KB 級の大型テスト群 11 本（`made_up.py` 54.2 KB 含む）を分割する — 状態: **未着手**
- 中身: T760（50 KB 超 7 本）から漏れた `tests/make/made_up.py`（54.2 KB）と 40〜50 KB 帯の大型テスト 10 本（`tests/browser/e2e.ts`・`tests/models-check.ts`・`tests/worker/worker-parts-check.ts`・`tests/unit/test_gemma{3,4}.py`・`tests/gpu-check/models.ts`・`tests/reference/reference_27b.py`・`tests/forward-check.ts`・`tests/kernels-browser/core.ts`・`tests/plan-keys-check.ts`）を各 40 KB 以下へ分割する。
- 検証: 対象テスト全件・`npm run types`・`npm run lint`。

### T781 [運用][進行] Wave 2（T759・T766・T769・T771・T773）並列実行・ローカル main 統合・アーカイブ — 状態: **進行中**
- 中身: ファイル無衝突の 5 タスク（T759 40 KB 超 5 本分割・T766 残存 `!` 削減・T769 `harness.js` TS 化分割・T771 `pyright tests/unit/` 拡大・T773 `model.py`/`hf-japanese-large.ts` 分割）を並列 worktree で完遂し、ローカル `main` へ一括統合・アーカイブする。
- 検証: `node tests/types.ts`・`ruff`・`pyright`・関連契約テスト・pytest 全通過。

### T782 [運用][進行] Wave 3（T760・T772・T774・T775）並列実行・ローカル main 統合・アーカイブ — 状態: **未着手**
- 依存: T781 完了後。
- 中身: 大型テスト分割（T760・T775）・30〜40 KB 製品モジュール整理（T774）・`pyright tests/` 全体拡大（T772）をファイル無衝突の並列 worktree で完遂し、ローカル `main` へ一括統合・アーカイブする。
- 検証: `node tests/types.ts`・`ruff`・`pyright`・対象テスト全通過。

### T783 [運用][進行] Wave 4（T761・T762・T767・T768・T786〜T788）並列実行・ローカル main 統合・アーカイブ — 状態: **未着手**
- 依存: T782 完了後。
- 中身: `tests/` サブディレクトリ整理（T761・T762）、`tsconfig.tests.json` 全件拡大・厳格化（T767・T768）、`coi-test` checkJs 化（T786）、`package.json` `engines.node` 明示（T788）、設計文書最終同期（T787）を完遂し、ローカル `main` へ一括統合・アーカイブする。
- 検証: `node tests/types.ts`・`workflows-check.ts`・`docs-check.ts`・`bash -n`。

### T784 [運用][検証] 全改革タスク完了後の横断最終検証（`npm run check`・全契約テスト・`.tmp/` 清掃） — 状態: **未着手**
- 依存: T783 完了後。
- 中身: 全改革タスク統合後のローカル `main` で `npm run types`・`npm run lint`・`npm run contracts`・主要 pytest・モジュール契約テストを横断検証し、`.tmp/` を削除してクリーンな作業ツリーを確認する（push はしない）。
- 検証: 全チェック 0 errors・`git status` クリーン。

### T786 [改革][Web] `public/coi-test/{sw,worker}.js` を `tsconfig.sw.json` の `checkJs` 対象へ組み込む — 状態: **未着手**
- 中身: 現在 `public/coi.js` のみ対象の `tsconfig.sw.json` に `public/coi-test/sw.js`・`public/coi-test/worker.js` を追加して型検査し、`tests/types.ts` 通過を確認する。
- 検証: `npm run types`。

### T787 [改革][文書] 大規模分割・整理（T759〜T779）後の `docs/agents/structure.md`・`docs/agents/verification.md` 再同期 — 状態: **未着手**
- 依存: T761・T762 完了後。
- 中身: 新規分割ファイル（`modelforward.py`・`decide.ts`・`tests/kernels/`・`tests/checks/`・`tests/eval/` 等）と最新の `package.json` スクリプト・ラチェット値を `docs/agents/structure.md`・`docs/agents/verification.md` へ反映する。
- 検証: `node tests/docs-check.ts`・`.venv/bin/python tests/ledger.py --check`。

### T788 [改革][環境] `package.json` に `engines.node`（`>=26`）を明示する — 状態: **未着手**
- 中身: `Dockerfile` の `FROM node:26` と揃えて `package.json` に `"engines": { "node": ">=26" }` を明示し、Node バージョン要件をツールからも判別可能にする。
- 検証: `node tests/types.ts`・`node tests/docs-check.ts`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
