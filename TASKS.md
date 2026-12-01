# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T728 [改革][品質] `src/python/engine/model.py`・`layers.py`・`generation.py` の pyright 指摘（計 49 件）を解消する — 未着手
- T729 [改革][品質] `src/python/engine/tokenizer.py`・`translation.py` の pyright 指摘（計 50 件）を解消する — 未着手
- T730 [改革][品質] `src/python/convert/`・`scripts/` の pyright 指摘を解消し `pyproject.toml` の pyright 無効化 12 ルールを全廃する — 未着手
- T731 [改革][品質] `ruff` のバグ・性能・整理ルール（`B008`/`B905`/`C4`/`PERF401`/`RUF100`/`I001`）を `src/python/`・`scripts/` へ拡大する — 未着手
- T732 [改革][品質] `tests/unit/` の `ruff` 例外と `src/python/llm.py`・`llama2_convert.py` の `# noqa`（計 34 件）を整理する — 未着手
- T733 [改革][WebGPU] `src/runtime/gpu/` の非 null アサーション `!`（`tokens.ts` 65・`block.ts` 54・`weights.ts` 49 等）を型ガード・初期化保証へ置き換える — 未着手
- T734 [改革][品質] `src/benchmark/`・`src/runtime/benchmark/` の非 null アサーション `!`（約 150 件）を解消する — 未着手
- T735 [改革][品質] `src/` 内の `as unknown as` 二重キャスト（全 15 件）を型安全な表現へ置換し禁止ルール化する — 未着手
- T736 [改革][品質] `tsconfig.base.json` に `noUnusedLocals`・`noFallthroughCasesInSwitch`・`noImplicitOverride` を有効化する — 未着手
- T737 [改革][品質] `tests/` の TypeScript スクリプトを型検査する `tsconfig.tests.json` を新設し `npm run types` に組み込む — 未着手
- T738 [改革][WebGPU] 残存する大型 JS ファイル `tests/gpu-check/harness.js`（755 行・60 KB）を TypeScript 化し責務分割する — 未着手
- T739 [改革][設計] 50 KB 付近の製品コア `src/python/engine/model.py`（48.6 KB）と `src/runtime/forward/gpuside.ts`（46.6 KB）を責務分割する — 未着手
- T740 [改革][設計] `src/runtime/forward/alone.ts`（45.3 KB）・`src/runtime/gpu/tokens.ts`（45.2 KB）・`src/runtime/shaders/fused.ts`（42.5 KB）を責務分割する — 未着手
- T741 [改革][試験] 巨大モノリス試験 `tests/smoke.ts`（1,443 行・105 KB）と `tests/make/made_up.py`（1,040 行・71 KB）を機能別モジュールへ分割する — 未着手
- T742 [改革][試験] 60〜80 KB 級の大型契約テスト群（`gpu-worker-parts-check.ts`・`gpu-part-check.ts`・`gpu-default-check.ts`・`page-parts-check.ts`・`worker-sink-check.ts`・`kernels-in-browser.ts`）を分割整理する — 未着手
- T743 [改革][構成] `tests/` ルートのベンチマーク・計測スクリプト群（22 ファイル）を `tests/bench/` へ統合整理する — 未着手
- T744 [改革][構成] `tests/` ルートのブラウザ e2e 群（`*-in-browser.ts` / `*_in_browser.sh` 計 13 ファイル＋`e2e.ts`）を `tests/browser/` へ整理する — 未着手
- T745 [改革][構成] `tests/` ルートの不変検証・GPU・Worker テスト群（`unchanged*` 8・`gpu-*` 16・`worker-*` 11）をサブディレクトリへ整理する — 未着手
- T746 [改革][試験] `tests/suite.sh`（636 行・53 KB）をプロファイル定義と実行ランナーへ分離整理する — 未着手
- T747 [改革][CI] `.github/workflows/gguf.yml` を共通 setup アクションへ統一し 全ワークフローの Python バージョン固定方針を整備する — 未着手
- T748 [改革][文書] `README.md`・`docs/architecture.md` の古いパス表記を同期し 41 KB の `kernels/README.md` を蒸留する — 未着手
- T749 [改革][UI] `src/pages/index.astro`・`benchmark.astro` のインライン CSS を外部ファイルへ分離しアクセシビリティを点検する — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク


### T728 [改革][品質] `src/python/engine/model.py`・`layers.py`・`generation.py` の pyright 指摘（計 49 件）を解消する — 状態: **未着手**
- 中身: `pyproject.toml` で無効化されている pyright ルールを有効化した際に出る `model.py`（38 件）・`layers.py`（8 件）・`generation.py`（3 件）の型注釈と None ナローイングを整備する。
- 検証: `.venv/bin/python -m pytest tests -q`・一時厳格 pyright で対象 3 ファイル 0 件。

### T729 [改革][品質] `src/python/engine/tokenizer.py`・`translation.py` の pyright 指摘（計 50 件）を解消する — 状態: **未着手**
- 中身: `tokenizer.py`（37 件）・`translation.py`（13 件）の属性アクセス・Optional 添字・引数型の指摘を解消する。
- 検証: `.venv/bin/python -m pytest tests -q`・一時厳格 pyright で対象 2 ファイル 0 件。

### T730 [改革][品質] `src/python/convert/`・`scripts/` の pyright 指摘を解消し `pyproject.toml` の pyright 無効化 12 ルールを全廃する — 状態: **未着手**
- 依存: T728・T729 の完了後。
- 中身: `stream.py`（9）・`vocabulary.py`（7）・`config.py`（4）・`gemma4.py`（4）・`beginning.py`（3）・`quantize.py`（2）・`checkpoint.py`（2）等の残り約 50 件を解消し、`pyproject.toml` の `report* = false`（`reportMissingImports` を除く）をすべて削除して `pyright` basic 完全 0 エラー化する。
- 検証: `.venv/bin/pyright` 0 エラー・`.venv/bin/python -m pytest tests -q`。

### T731 [改革][品質] `ruff` のバグ・性能・整理ルール（`B008`/`B905`/`C4`/`PERF401`/`RUF100`/`I001`）を `src/python/`・`scripts/` へ拡大する — 状態: **未着手**
- 中身: `B008`（7）・`B905`（30）・`C408`/`C420`（3）・`PERF401`（2）・`RUF100`（7）・`I001`（37）を一掃し `pyproject.toml` の `select` を強化する。
- 検証: `.venv/bin/ruff check src/python scripts tests/unit`・`.venv/bin/python -m pytest tests -q`。

### T732 [改革][品質] `tests/unit/` の `ruff` 例外と `src/python/llm.py`・`llama2_convert.py` の `# noqa`（計 34 件）を整理する — 状態: **未着手**
- 中身: `pyproject.toml` の `tests/unit/*.py` 例外（`B007`/`B023`/`SIM115`/`SIM118`/`UP031`/`UP035`/`UP045`）を解消して削除し、`llm.py`（11 件）・`llama2_convert.py`（23 件）の `# noqa` を `__all__` 明示等で削減する。
- 検証: `.venv/bin/ruff check src/python scripts tests/unit`・`.venv/bin/python -m pytest tests -q`。

### T733 [改革][WebGPU] `src/runtime/gpu/` の非 null アサーション `!`（`tokens.ts` 65・`block.ts` 54・`weights.ts` 49 等）を型ガード・初期化保証へ置き換える — 状態: **未着手**
- 中身: `src/runtime/gpu/` に集中する 250 件超の `!` を、初期化済み状態の型分離や helper 関数で安全に削減する。
- 検証: `npm run check && npm run build && node tests/dist-check.ts`。

### T734 [改革][品質] `src/benchmark/`・`src/runtime/benchmark/` の非 null アサーション `!`（約 150 件）を解消する — 状態: **未着手**
- 中身: `layer.ts`（30）・`tables/gpu.ts`（24）・`sections.ts`（20）・`tables/cpu.ts`（18）・`tables/layersteps.ts`（18）・`tables/summary.ts`（16）等の `!` をナローイングへ置き換える。
- 検証: `npm run check && npm run build && node tests/dist-check.ts`。

### T735 [改革][品質] `src/` 内の `as unknown as` 二重キャスト（全 15 件）を型安全な表現へ置換し禁止ルール化する — 状態: **未着手**
- 中身: `src/benchmark/section.ts`（1）・`src/runtime/benchmark/gpu/{ceilings,device,layercheck}.ts`（6）・`src/runtime/benchmark/madeup.ts`（1）・`src/runtime/forward/memory.ts`（2）・`src/runtime/gpu/{device,forms}.ts`（3）・`src/runtime/webnn.ts`（2）の二重キャストを型定義・型ガードで解消し、`tests/types.ts` で再発を検出する。
- 検証: `npm run check && npm run build && node tests/dist-check.ts`。

### T736 [改革][品質] `tsconfig.base.json` に `noUnusedLocals`・`noFallthroughCasesInSwitch`・`noImplicitOverride` を有効化する — 状態: **未着手**
- 中身: 厳格フラグを有効化し、既存の未使用ローカル変数や switch 漏れを解消して死んだコードの混入を防ぐ。
- 検証: `npm run check && npm run build && node tests/dist-check.ts`。

### T737 [改革][品質] `tests/` の TypeScript スクリプトを型検査する `tsconfig.tests.json` を新設し `npm run types` に組み込む — 状態: **未着手**
- 中身: 現在 `tsc` の対象外になっている `tests/` 配下の `.ts` を対象にした `tsconfig.tests.json` を整備し、`tests/types.ts` から検証するようにする。
- 検証: `npm run types`。

### T738 [改革][WebGPU] 残存する大型 JS ファイル `tests/gpu-check/harness.js`（755 行・60 KB）を TypeScript 化し責務分割する — 状態: **未着手**
- 中身: 方針「JavaScript はなるべく使わない」と 50 KB / 800 行目安に沿い、`tests/gpu-check/harness.js` を `.ts` 化してモジュール分割する。
- 検証: `node tests/gpu-check-dry-check.ts`・`node tests/gpu-check-parts-check.ts`。

### T739 [改革][設計] 50 KB 付近の製品コア `src/python/engine/model.py`（48.6 KB）と `src/runtime/forward/gpuside.ts`（46.6 KB）を責務分割する — 状態: **未着手**
- 中身: `model.py` から設定検証・初期化補助を分離し、`gpuside.ts` から GPU 同期・フォールバック判定を分離して拡張余地を確保する。
- 検証: `npm run check && npm run build && node tests/dist-check.ts`・`node tests/unchanged.ts sizes`。

### T740 [改革][設計] `src/runtime/forward/alone.ts`（45.3 KB）・`src/runtime/gpu/tokens.ts`（45.2 KB）・`src/runtime/shaders/fused.ts`（42.5 KB）を責務分割する — 状態: **未着手**
- 中身: 50 KB 上限に近づいている 3 ファイルを意味の切れ目で分割する（`fused.ts` は端末鍵が変わらないようシェーダ生成文字列の完全一致を検証する）。
- 検証: `npm run check && node tests/shaders-catalogue-check.ts && node tests/device-key-check.ts && node tests/unchanged.ts sizes`。

### T741 [改革][試験] 巨大モノリス試験 `tests/smoke.ts`（1,443 行・105 KB）と `tests/make/made_up.py`（1,040 行・71 KB）を機能別モジュールへ分割する — 状態: **未着手**
- 中身: `smoke.ts` をエンジン・サンプリング・量子化・トークナイザ等の部品へ分割し、`made_up.py` をアーキテクチャ・形式ビルダーへ分割する。
- 検証: `node tests/smoke.ts`・`.venv/bin/python -m pytest tests -q`。

### T742 [改革][試験] 60〜80 KB 級の大型契約テスト群（`gpu-worker-parts-check.ts`・`gpu-part-check.ts`・`gpu-default-check.ts`・`page-parts-check.ts`・`worker-sink-check.ts`・`kernels-in-browser.ts`）を分割整理する — 状態: **未着手**
- 中身: 共通フィクスチャと検証ヘルパを抽出し、各テストファイルを 40 KB 以下・単一関心ごとへ整理する。
- 検証: 対象テスト全件と `bash tests/suite.sh light`。

### T743 [改革][構成] `tests/` ルートのベンチマーク・計測スクリプト群（22 ファイル）を `tests/bench/` へ統合整理する — 状態: **未着手**
- 中身: `tests/` 直下に散在する `*-bench.ts`・`bench-*.ts`・`profile*.ts`・`compare-engines.ts`・`compare-builds.sh` 等を `tests/bench/` へ集約し、`tests/suite.sh`・`.github/workflows/`・文書を更新する。
- 検証: `node tests/workflows-check.ts`・`node tests/paths-check.ts`・`bash tests/suite.sh light`。

### T744 [改革][構成] `tests/` ルートのブラウザ e2e 群（`*-in-browser.ts` / `*_in_browser.sh` 計 13 ファイル＋`e2e.ts`）を `tests/browser/` へ整理する — 状態: **未着手**
- 中身: ブラウザ実走スクリプトを `tests/browser/` へ移動し、`tests/suite.sh`・`.github/workflows/`・`docs/agents/verification.md` のパスを更新する。
- 検証: `node tests/workflows-check.ts`・`node tests/paths-check.ts`・小モデル Chromium e2e。

### T745 [改革][構成] `tests/` ルートの不変検証・GPU・Worker テスト群（`unchanged*` 8・`gpu-*` 16・`worker-*` 11）をサブディレクトリへ整理する — 状態: **未着手**
- 中身: `tests/unchanged/`・`tests/gpu/`・`tests/worker/` へ整理し、`tests/` ルートを主要エントリポイント中心の明快な構成にする。
- 検証: `node tests/workflows-check.ts`・`node tests/paths-check.ts`・`bash tests/suite.sh light`。

### T746 [改革][試験] `tests/suite.sh`（636 行・53 KB）をプロファイル定義と実行ランナーへ分離整理する — 状態: **未着手**
- 依存: T743〜T745 のディレクトリ整理後が望ましい。
- 中身: テストグループ定義と実行・所要時間集計・失敗サマリ出力を分離し、個別実行と保守性を高める。
- 検証: `bash -n tests/suite.sh`・`bash tests/suite.sh light`。

### T747 [改革][CI] `.github/workflows/gguf.yml` を共通 setup アクションへ統一し 全ワークフローの Python バージョン固定方針を整備する — 状態: **未着手**
- 中身: `gguf.yml` で `.github/actions/setup` を使うよう統一し、`actions/setup/action.yml` の既定 `python: '3.x'` による予期せぬ新 Python/Unicode 版への自動切替リスクを見直す。
- 検証: `node tests/workflows-check.ts`。

### T748 [改革][文書] `README.md`・`docs/architecture.md` の古いパス表記を同期し 41 KB の `kernels/README.md` を蒸留する — 状態: **未着手**
- 中身: `README.md`・`docs/architecture.md` に残る `quantize.py` を `scripts/quantize.py` へ更新（`tests/docs-check.ts` の検証文字列を維持）。41 KB に肥大化した `kernels/README.md` の過去経緯・詳細計測を `docs/notes/archive/` へ退避し現行設計とビルド手順のみ残す。
- 検証: `node tests/docs-check.ts`・相対リンク検証。

### T749 [改革][UI] `src/pages/index.astro`・`benchmark.astro` のインライン CSS を外部ファイルへ分離しアクセシビリティを点検する — 状態: **未着手**
- 中身: `index.astro`（CSS 175 行）・`benchmark.astro`（CSS 56 行）のスタイルを `src/styles/` へ分離し、チャット UI の `aria-live`・キーボード操作・ボタンのアクセシブルネームを点検・整備する。
- 検証: `npm run build && node tests/dist-check.ts`・`node tests/page-parts-check.ts`・Chromium e2e。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
