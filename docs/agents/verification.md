# 検証手順

手元は軽量検証までとし、**WebGPU・GB 級モデル・Firefox/WebKit・速度判定は CI で行う**。

## 1. 変更別の必須チェック

1. **一括確認（リポジトリ全体の基本チェック）**:
   - `npm run preflight`（`types` + `silent-check` + `workflows-check` + `ledger` + `validate_wgsl` + `build` + `dist-check` のワンコマンド事前検証、T1408）
   - `npm run check`（`types` + `lint` + `contracts` + `test` を順に実行）
   - `npm run types`：`node tests/types.ts && tsc -b`（`tsconfig.{page,worker,sw,tests}.json` の型検査とラチェット、`ANY_MOST = 0`・コメント無効化 `0`）。
   - `npm run lint`：`biome lint && ruff check src/python scripts tests kernels/build.py && pyright`。
   - `npm run contracts`：`workflows-check.ts`・`docs-check.ts`・`python3 scripts/gen_schema.py --check`・`npm run codegen:check`（分割カタログ＋WGSL バンドル）・`python3 scripts/validate_wgsl.py`・`npx vitest run`・全 `tests/**/*.sh` の `bash -n`。
   - `npm run test:unit`：`vitest run`（TS 単体・契約テストのみ実行）。
2. **Python エンジン・変換器（`src/python/`）**:
   - `.venv/bin/python -m pytest tests -q`
   - `.venv/bin/ruff check src/python scripts tests kernels/build.py` と `.venv/bin/pyright`
   - `node tests/smoke.ts`
   - 回帰確認: `stories15M`（float32）で `Once upon a time` の greedy 出力が `Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.` で始まること（`stories260K` は `...in the park.`）。
3. **TypeScript・ページ・Worker・スキーマ・WGSL（`src/`・`schema/`・`catalog/`・`public/coi*`）**:
   - `npm run codegen`（必要時: `catalog/`・`wgsl/` 変更時） / `python3 scripts/gen_schema.py`（`schema/` 変更時）
   - `npm run check && bash tests/suite.sh modules && npm run build && node tests/checks/dist-check.ts`
   - 実ブラウザ確認: `node tests/browser/e2e.ts stories260K chromium`（Run 有効化 → Enter → tok/s 表示・スマホ幅で横/縦スクロール無し・決定的出力の冒頭一致）。
4. **ドキュメント・タスク台帳（`*.md`・`docs/`）**:
   - `python3 tests/ledger.py split && python3 tests/ledger.py --check`
   - `node tests/checks/docs-check.ts`
5. **push・デプロイ後の本番確認**:
   - `node tests/checks/ci.ts deploy` で完了待ち（終了コード 5 も公開成功）。
   - `node tests/browser/e2e.ts stories260K chromium https://takano32.github.io/pyodide-llm/`

## 2. 影響範囲が大きい変更の CI 検証

- **WebGPU（`src/runtime/gpu/`・`src/runtime/shaders/`・GPU forward）**:
  - ブランチを push し CI で実行（判断前は `full=true`、実物は `engines=dawn`）:
    ```sh
    node tests/checks/ci.ts run gpu-prompt.yml full=true engines=dawn --ref <branch>
    ```
- **カーネル（`kernels/`・`src/runtime/forward/`）**:
  - `make kernels` のあと、ブラウザ実エンジン（WebKit/Firefox/Chromium）を CI で検証:
    ```sh
    node tests/checks/ci.ts run tests.yml only_extra=true extra="pip install numpy && npm ci && make kernels && npx playwright-core install --with-deps webkit && node tests/browser/kernels-in-browser.ts webkit" --ref <branch>
    ```
- **27B / Saluki の計算に影響する変更**（行列積・回転基底・3 値/塊カーネル・linear 層・GGUF・`footprint()`・GPU 配置門）:
  - ブランチを push し `tests/page/page_27b.sh`・`tests/page/page_saluki.sh` を CI で実行（まず `STAGES=dry` を通す）。
- **変換器出力（`options`・`tokenizer.bin`）・モデル一覧の `bos`/書式/`specials`**:
  - 手元: `.venv/bin/python tests/runtime/conversions_compare.py <dir>` と `tests/eval/format_check.py <dir>`（書式変更時は `tests/runtime/template_corpus.py`）。
  - CI: `node tests/checks/ci.ts run tests.yml extra="bash tests/reference/reference_qwen35.sh --only=real" --ref <branch>`

## 3. Python カバレッジ計測・HTML レポート確認（T946）

- 行・分岐カバレッジ計測とラチェット閾値（70.0%）検証:
  ```sh
  PYTHONPATH=src:src/python .venv/bin/python -m pytest -q tests/unit \
    --cov=src/python --cov-branch --cov-report=json:.tmp/coverage.json --cov-report=html:.tmp/htmlcov
  python3 scripts/coverage_report.py .tmp/coverage.json --min-total 70.0
  ```
- HTML レポートは `.tmp/htmlcov/index.html` をブラウザで開いてモジュール別の未網羅行・分岐を確認する。

## `/benchmark/?run=quick` 回帰確認（T921）

- ローカル検証: `npm run build && node tests/bench/bench-check.ts --dist chromium --quick --max-seconds 240 --artifact-dir .tmp/bench-quick-artifacts`
- 確認項目:
  1. 実行セクションが `device`・`cpu`・`gpu`・`nextgen` の 4 つに限定され `model`・`storage`・`line`・`memory` が走らないこと
  2. GPU 計画に重い full 専用ステップ（`bandwidth`・`token`・`generate`・`overhead`・`layerSteps`・`ternary`）が混入しないこと
  3. 終了後の Markdown・JSON エクスポート（`schemaVersion: 1`・`exportedAt`・`deviceKey`・`environment`・`results`）が整合すること
  4. CI（`.github/workflows/bench.yml` の `bench-quick` ジョブ）で 240 秒上限と失敗時アーティファクト保存が有効であること

## 4. 品質・境界・静的監査ゲート一覧（T1426〜T1434）

| ゲート | テストファイル | 検証内容 |
|---|---|---|
| Python/TS 3層境界 | `tests/unit/test_python_ts_boundary.py` | 未分類 TS/TSX の検出（推奨 Layer 候補付き）と `docs/notes/python-ts-boundary.md` 合計一致 |
| TS 循環依存 | `tests/unit/test_ts_circular_deps.py` | `src/page/`・`src/runtime/`・`src/models/` の実行時循環 import 0 件 |
| イベント/タイマー監査 | `tests/unit/test_event_listener_audit.py` / `test_timer_cleanup_audit.py` | 未解放 `window`/`document.addEventListener` と `setInterval`/`setTimeout` キャンセル漏れ防止 |
| CSS・HTML ID 整合 | `tests/unit/test_css_custom_properties.py` / `test_html_id_integrity.py` | 未定義 `var(--*)`（スペル提案付き）・重複 HTML ID・CSS `#id` / JS `getElementById` 参照切れ検出 |
| Python 公開 API | `tests/unit/test_python_public_api.py` | `src/python/` の `__all__` 重複・プライベート漏洩・未定義シンボル検出 |
| 依存・型厳格契約 | `tests/unit/test_package_dependencies.py` / `tsconfig-strictness-contract.test.ts` / `ambient-audit-contract.test.ts` | `package.json` の `"latest"` 非固定方針・未使用依存ゼロ・`tsconfig` 厳格設定・`AMBIENT` 棚卸し |
