# テスト戦略ガイド（`light` / `full` / `browser` / `gpu-prompt` / `quant-quality` の使い分け）

`pyodide-llm` のテストスイートと CI ワークフローの役割分担・実行コマンド・ローカルと CI の境界をまとめる。変更内容に応じて最小コストで必要な検証を選び、デプロイ前やナイトリーで網羅性を担保する設計になっている。

---

## 1. 5 つのテスト層と使い分け一覧

| スイート / ワークフロー | 主なエントリ | 自動実行タイミング | 目的・検証対象 | 目安コスト |
|---|---|---|---|---|
| **`light`** | `bash tests/suite.sh light`<br>（`.github/workflows/tests.yml` 既定 / `deploy.yml`） | `main` push 時のデプロイゲート・手動 dispatch | 通常の機能追加・修正で壊してはならない基盤（pytest・TS 契約・Pyodide smoke・WASM カーネル単体・GPU 静的検証・ビルド） | 温キャッシュ `< 240s`（CI 目標） |
| **`full`** | `bash tests/suite.sh full`<br>（`.github/workflows/tests.yml` `full=true`） | 毎晩 `03:17 JST`（`18:17 UTC`）・手動 dispatch | `light` に加え、全メモリ構成（shared / plain / half-keys / 64-bit / non-relaxed）の forward 数値一致、スレッド、`EVERY_CODE_POINT=1`、実 `transformers` テンプレート照合、ナイトリー実ブラウザ更新確認 | 数十分（timeout 90m） |
| **`browser`** | `.github/workflows/browsers.yml` | 毎週月曜 `12:17 JST`（`03:17 UTC`）・手動 dispatch | デプロイ済みサイトの 5 OS/アーキテクチャ × 各ブラウザ実機検証（WASM JIT 誤差・E2E・Selenium素の Firefox・HF 18 バケットの変換/推論・`fixed_outputs.py`） | 最大 90〜120m / job |
| **`gpu-prompt`** | `.github/workflows/gpu-prompt.yml` | 毎晩 `03:47 JST`（`18:47 UTC`）・手動 dispatch | WebGPU プロンプト推論の CPU/NumPy 照合（SwiftShader 上の Chromium 系ブラウザ＋Mesa `lavapipe` 上の Node Dawn で `shader-f16` / subgroups / 丸め誤差を検証） | light: 約 15m<br>full: 最大 90m / job |
| **`quant-quality`** | `.github/workflows/quant-quality.yml` | 量子化・変換・カーネル関連ファイルの PR・手動 dispatch | `Q8_0` / `Q4_K` / `MXFP4` / `ternary` / `1-bit` の品質回帰検知（Perplexity・exact-match・chrF・BLEU を `tests/eval/quant_baseline.json` と照合） | 数秒〜数分（timeout 15m） |

---

## 2. 変更種別ごとの推奨ルート

- **ドキュメント・UI・TypeScript 契約・小規模リファクタ**:
  1. ローカル: `npm run preflight` または `npm run check`（高速確認は `bash tests/suite.sh modules-core` / `modules-contracts`）
  2. CI（必要に応じて）: `node tests/checks/ci.ts run tests.yml --ref <branch>`（`light`）
- **Python 変換器・トークナイザ・エンジン変更**:
  1. ローカル: `python3 -m pytest tests/unit -q` + `npm run lint` + `python3 tests/eval/quant_quality.py --check`
  2. CI: `tests.yml`（`light`、大きなレイアウト・テンプレート変更時は `full=true`）＋ PR で自動起動する `quant-quality.yml`
- **WASM SIMD カーネル・64-bit メモリ・スレッド変更**:
  1. ローカル: 対象カーネルの `node tests/kernels/*-check.ts` と `python3 kernels/build.py src/runtime/built --check-budget`
  2. CI: `tests.yml` `full=true`（必要に応じて `runner=ubuntu-24.04-arm`）＋ デプロイ後に `browsers.yml`（ブラウザ別 WASM JIT 挙動確認）
- **WGSL シェーダ・WebGPU ランタイム変更**:
  1. ローカル: `python3 scripts/validate_wgsl.py`（`naga` があれば `--strict-naga`）＋ `bash tests/suite.sh modules-gpu`
  2. CI: `gpu-prompt.yml`（通常は既定の `light`、シェーダ網羅時は `full=true`、実モデル確認は `engines=dawn real=<model-id>`）
- **新規モデル追加・カタログ更新**:
  1. ローカル: `node tests/contracts/models-check.ts` + `python3 scripts/verify_catalog.py` + `npm run codegen:check`
  2. CI: `tests.yml`（`light`）＋ 必要に応じ `models.yml` / `browsers.yml`

---

## 3. 各スイートの詳細と実行コマンド

### 3.1 ローカル高速ゲート（`package.json`・`tests/suite.sh modules*`）

プッシュ前の標準チェックは `package.json` のスクリプトに集約されている。

```bash
# プッシュ前の 7 ゲート一括実行（types / silent-check / workflows-check / ledger+changelog / validate_wgsl / build / dist-check）
npm run preflight

# 型・Lint・契約・Python 単体テストの一括実行
npm run check

# 個別実行
npm run types        # node tests/types.ts && tsc -b
npm run lint         # biome lint && ruff check ... && pyright
npm run contracts    # workflows-check / docs-check / gen_schema --check / codegen:check / validate_wgsl / vitest / bash -n
npm test             # python3 -m pytest tests -q && python3 tests/ledger.py --check
npm run test:unit    # vitest run

# Node のみで並列実行できるモジュール契約サブセット（SUITE_JOBS で並列度指定可）
bash tests/suite.sh modules            # page_modules 全体
bash tests/suite.sh modules-core       # core / 型 / checks
bash tests/suite.sh modules-contracts  # worker / page / contracts
bash tests/suite.sh modules-gpu        # GPU / runtime / bench
```

### 3.2 `light`（デプロイゲート）

`tests/suite/light.sh` が定義し、`.github/workflows/deploy.yml` と `.github/workflows/tests.yml`（既定）の両方で走る最小必須セット。

- **含まれる主な検証**:
  - Python 単体テスト（`pytest tests -q`）、台帳・CSP・シェルスクリプト構文（`bash -n`）、`ruff` / `pyright`、`tests/kernels/kernel_signatures.py`、`tests/contracts/bos-check.ts`
  - `page_modules`（Node 契約テスト群）
  - 最新版 `pyodide@latest` を用いた `node tests/smoke.ts`
  - CPU カーネル単体照合（`delta` / `conv` / `ternary` / `int8` / `blocks` / `blocks-forward` / `rotate` / `finite` / `unfinite` / `attention` / `simd-relaxed-parity` / `stateful-drift`）と `atomics-recovery-check.ts` / `kernel-exports-parity-check.ts`
  - GPU なし環境で通る静的・ドライチェック（`gpu-check-dry-check.ts`・`gpu-default-check.ts --quick`・`dawn-wgsl-smoke-check.ts --static-only`・`kv-q8-0-dawn-check.ts --cpu-only`・`f16-clamp-audit-check.ts`）
  - `tests.yml` 側ではさらに `naga-cli --strict-naga`、Python カバレッジ下限（`--min-total 75.0`）、ベンチマーク同期、WASM サイズ予算・wasm64 回帰、`gen_changelog.py --check`、`npm run build` + `dist-check.ts` + `bundle-budget-check.ts` を実行する。

```bash
# ローカルで light 相当を実行（事前に make models kernels が必要）
bash tests/suite.sh light

# CI でブランチに対して実行
node tests/checks/ci.ts run tests.yml --ref <branch>
```

### 3.3 `full`（網羅・ナイトリー）

`tests/suite/full.sh` が `light` の後に続けて実行する重量級スイート。

- **追加される主な検証**:
  - `workflows-check.ts`・`unchanged.ts sizes`・`pyodide-unicode.ts`・`names-follow-check.ts`
  - `tests/runtime/forward-check.ts` による NumPy との数値照合（サイトモデルおよび合成モデル Qwen3.5 / ternary / rotated / LFM2 / Gemma 2・3・4 / Spark-X2.5 / SmolLM3 × shared / `--plain` / `--plain --half-keys` / `--wide` / `--without relaxed`）
  - フルの `gpu-default-check.ts` と、各モデル・`--wide --high`（4 GiB 超）を含む `tests/runtime/threads-check.ts`
  - `STAGES=dry` での `page_27b.sh` / `page_saluki.sh`
  - `EVERY_CODE_POINT=1` での全 Unicode 符号位置プリトークナイザ／正規化検証
  - 実 `transformers` + `numba` を使った `tests/eval/format_check.py`
  - ナイトリーまたは `updated=true` 時: 3 ブラウザ（Chromium / Firefox / WebKit）での `updated-in-browser.ts`（デプロイ跨ぎ更新）と `mobile-overflow.ts`

```bash
# CI で full を手動実行（arm64 ランナーや追加コマンドも指定可）
node tests/checks/ci.ts run tests.yml full=true --ref <branch>
node tests/checks/ci.ts run tests.yml full=true runner=ubuntu-24.04-arm --ref <branch>

# only_extra=true でモデル構築・スイートを省き任意コマンドのみ実行
node tests/checks/ci.ts run tests.yml only_extra=true extra="make kernels && node tests/bench/profile.ts" --ref <branch>
```

### 3.4 `browser`（クロス OS / 実ブラウザ / 実 HF モデル）

`.github/workflows/browsers.yml` はデプロイ済みサイト（既定 `https://takano32.github.io/pyodide-llm/`、`url=` で変更可）を対象にする。

- **`system` ジョブ**: `ubuntu-latest` / `ubuntu-24.04-arm` / `windows-latest` / `windows-11-arm` / `macos-latest` の 5 環境で Playwright 各ブラウザ（Chromium / Firefox / WebKit / Chrome / Edge。Linux ARM は Chrome/Edge なし）と Selenium 素の Firefox（`tests/lib/stock-firefox.ts`）を起動。`tests/browser/kernels-in-browser.ts` で各エンジンの WASM JIT 演算を検証し、4 つのサイトモデル（`stories260K` / `stories15M` / `tiny-lm` / `llm-jp-3-150m`）を `tests/browser/e2e.ts` で実行する。
- **`huggingface` ジョブ**: `ubuntu-latest` 上で 18 のサイズ・家族バケット（`small`〜`saluki-27b`）を Chromium で実ダウンロード・ブラウザ内変換・推論まで通す。`small` バケットでは WebKit 3 モデル（T112）、`?bench=1`（`tests/bench/bench-browser.ts`）、ネイティブ Python による出力回帰確認（`tests/lib/fixed_outputs.py`）も併せて行う。

```bash
# 公開サイト（またはプレビュー URL）に対して実行
node tests/checks/ci.ts run browsers.yml
node tests/checks/ci.ts run browsers.yml url=https://takano32.github.io/pyodide-llm/
```

### 3.5 `gpu-prompt`（WebGPU プロンプト精度検証）

`.github/workflows/gpu-prompt.yml` は `tests/gpu/gpu-check.ts` を使い、GPU 推論結果を CPU / NumPy と層ごとの K/V・ロジット比まで照合する。実機 GPU がない CI ランナー向けに 2 系統のソフトウェア実装を併用している。

- **`gpu` ジョブ（SwiftShader / ブラウザ）**: `shader-f16` 非対応。`light`（既定）は `chromium` × `synthetic` のみ、`full=true` / ナイトリーは `chromium`（2 分割 `1/2`, `2/2`）・`chrome`・`msedge` で `made-up` 群を検証。
- **`dawn` ジョブ（Node Dawn on Mesa `lavapipe`）**: `shader-f16` と subgroups を含む全シェーダ経路、および `tests/runtime/rounding-check.ts`（f32→f16 丸め方向差）を検証。`light` は全 `made-up`、`full` は全 `made-up`＋サイトモデル。

```bash
# light（既定） / full
node tests/checks/ci.ts run gpu-prompt.yml --ref <branch>
node tests/checks/ci.ts run gpu-prompt.yml full=true --ref <branch>

# 実 HF モデルを Dawn のみで高速検証（SwiftShader の 90 分上限を回避）
node tests/checks/ci.ts run gpu-prompt.yml engines=dawn real=hf-qwen2.5-0.5b-instruct --ref <branch>

# 特定シェーダ形式やステップに絞る
node tests/checks/ci.ts run gpu-prompt.yml models="synthetic tiny-lm" forms="TF.js" --ref <branch>
```

### 3.6 `quant-quality`（量子化品質回帰ゲート）

`.github/workflows/quant-quality.yml` は `src/python/convert/**`・`src/python/engine/**`・`kernels/**`・`tests/eval/**`・`tests/unit/test_quant_quality.py` を変更する PR で自動起動する軽量 Python ゲート。`Q8_0`・`Q4_K`・`MXFP4`・`ternary`・`1-bit` の 5 形式について Perplexity・exact-match・chrF・BLEU を算出し、`tests/eval/quant_baseline.json` からの劣化を検知する。

```bash
# ローカルでの実行（CI と同一コマンド）
PYTHONPATH=.:src:src/python pytest -q tests/unit/test_quant_quality.py
python3 tests/eval/quant_quality.py --check

# CI で手動実行
node tests/checks/ci.ts run quant-quality.yml --ref <branch>
```

---

## 4. ローカル実行と CI 実行の境界

開発機（2 コア共有 ARM 環境）の負荷を抑えつつ品質を守るため、以下を境界の目安とする。

| 区分 | ローカルで実行するもの | CI（GitHub Actions）に任せるもの |
|---|---|---|
| **静的・契約・単体** | `npm run preflight`・`npm run check`・`pytest tests/unit`・`vitest run`・`bash tests/suite.sh modules*` | `tests.yml` でのフル再検証、`naga-cli --strict-naga`、カバレッジ下限（75%） |
| **量子化品質** | `tests/unit/test_quant_quality.py`・`tests/eval/quant_quality.py --check` | PR ごとの自動ゲート（`quant-quality.yml`） |
| **モデル生成・WASM 統合・スレッド** | 変更箇所に絞った単体カーネルチェック（`tests/kernels/*-check.ts`） | `tests.yml`（`light` / `full`）での `make models`・`smoke.ts`・`forward-check.ts`・`threads-check.ts`・`EVERY_CODE_POINT=1` |
| **WebGPU / 実ブラウザ** | `validate_wgsl.py`・`gpu-check-dry-check.ts`・`dawn-wgsl-smoke-check.ts --static-only` | `gpu-prompt.yml`（SwiftShader / Dawn lavapipe）、`browsers.yml`（5 OS × 各ブラウザ・HF 大容量モデル 18 バケット） |

> **CI 監視の統一ツール**: ワークフローの起動と待機は `node tests/checks/ci.ts` を使う（`run`・`wait <id>`・`nightly`・`deploy`）。ID ベースで状態変化と失敗抜粋を `.tmp/ci/` に記録し、タイムアウト付きで安全に終了する。
