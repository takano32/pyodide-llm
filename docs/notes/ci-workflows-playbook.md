# CI ワークフロー一覧・トリガー・障害対応プレイブック (T2696)

`.github/workflows/` 配下の全 15 本の GitHub Actions ワークフローについて、トリガー条件・主要ジョブ・失敗時の切り分けおよび再実行手順をまとめる。

> **同期ルール**: `.github/workflows/*.yml` を追加・削除・リネームした場合は本書も更新すること（`tests/unit/test_ci_playbook_t2696.py` で双方向同期を自動検証する）。

## ワークフロー一覧

| ファイル名 | ワークフロー名 | トリガー | 主要ジョブ | 主な役割 |
|---|---|---|---|---|
| `deploy.yml` | Deploy to GitHub Pages | `push` (`main`, doc系除外), `workflow_dispatch` | `build`, `deploy`, `again` | ライトテスト・本番ビルド・GitHub Pages デプロイ・本番 HTTP 200 / バンドルハッシュ検証 |
| `tests.yml` | Tests | `schedule` (毎日 `18:17 UTC`), `workflow_dispatch` | `tests` | `tests/suite.sh` (light/full)、naga WGSL 検証、Python カバレッジ、WASM 予算・CHANGELOG 検証 |
| `gpu-prompt.yml` | The prompt on the GPU | `schedule` (毎日 `18:47 UTC`), `workflow_dispatch` | `gpu`, `dawn` | ブラウザ WebGPU・Dawn (lavapipe) での GPU 推論一致・WGSL コンパイル・KV Q8_0 / 次世代シェーダ検証 |
| `browsers.yml` | Browsers | `schedule` (毎週月曜 `03:17 UTC`), `workflow_dispatch` | `system`, `huggingface` | OS×ブラウザのサイトモデル E2E、HF モデル変換・推論・WebKit / 回帰検証 |
| `coi.yml` | Cross-origin isolation | `schedule` (毎週月曜 `04:15 UTC`), `workflow_dispatch` | `isolation` | 各 OS・ブラウザでの COOP/COEP (`crossOriginIsolated`) と `SharedArrayBuffer` 検証 |
| `catalog-links.yml` | Catalog links | `schedule` (毎週日曜 `19:17 UTC`), `workflow_dispatch` | `hf-links` | `scripts/check_hf_links.py` による HF カタログ URL 生存確認と自動 Issue 起票/クローズ |
| `quant-quality.yml` | Quantization Quality Regression | `pull_request` (変換/エンジン/カーネル変更時), `workflow_dispatch` | `quant-quality` | 量子化品質リグレッションベンチ・単体テスト (`tests/unit/test_quant_quality.py`) |
| `bench.yml` | Benchmark | `workflow_dispatch` | `site`, `bench`, `bench-quick` | ブラウザ横断ベンチマークおよび `?run=quick` E2E 実行時間しきい値検証 |
| `draft.yml` | Drafts for speculative decoding | `workflow_dispatch` | `draft` | Speculative Decoding のドラフト/ターゲット組合せ計測 |
| `fetch.yml` | Fetch from Hugging Face | `workflow_dispatch` | `fetch` | Hugging Face 分割並列ダウンロード設定ごとの取得・変換・推論計測 |
| `gguf.yml` | GGUF against the originals | `workflow_dispatch` | `gguf`, `plan`, `candidate` | カタログ掲載済み・候補 GGUF と元モデルの出力一致検証 |
| `models.yml` | Models by name | `workflow_dispatch` | `models` | 指定モデル ID / `hf:<repo>` のブラウザ単体 E2E・再読込・オフライン・長時間コンテキスト検証 |
| `preview.yml` | Preview screenshots | `workflow_dispatch` | `screenshots` | ブランチビルドの UI・ベンチマークページ・オフライン動作スクリーンショット取得 |
| `slow.yml` | Slow line | `workflow_dispatch` | `slow` | 低速回線・CDN ストール条件下でのロード耐性検証 |
| `threads.yml` | Threads prototype | `workflow_dispatch` | `threads` | マルチスレッド推論（`threads-check.ts`、wasm64 含む）の OS 横断計測 |

## 共通の障害初動・再実行手順

1. **失敗ジョブの種別切り分け**:
   - **一時的な外部要因**（GitHub Actions ランナー断、Hugging Face 5xx / 429、Playwright ブラウザ取得タイムアウト）は、ログで HTTP ステータスやネットワークエラーを確認のうえジョブ単位で再実行する。
   - **コード・カタログ起因の失敗**は、ローカルで該当コマンドを再現してから修正し、PR / `main` で再検証する。
2. **CLI からの再実行・状態確認**:
   - 失敗ジョブのみ再実行: `gh run rerun <run_id> --failed`
   - 手動トリガー実行: `gh workflow run <workflow.yml> [-f key=value ...]`
   - 失敗ログ取得: `gh run view <run_id> --log-failed`
   - アーティファクト確認（失敗時スクリーンショット・コンソールログ・トレース）: `gh run download <run_id>`

## ワークフロー別詳細・障害対応プレイブック

### 1. `deploy.yml` — Deploy to GitHub Pages
- **トリガー**: `push` (`branches: [main]`, `paths-ignore: ["*.md", "docs/**", "LICENSE", ".gitignore"]`), `workflow_dispatch`
- **主要ジョブ**:
  - `build`: モデル取得・変換、WASM カーネルビルド、ライトテストスイート実行、`npm run build`、Pages アーティファクト生成
  - `deploy`: GitHub Pages へデプロイ後、本番 HTTP 200 と最新バンドルハッシュを検証
  - `again`: デプロイ中の後続 push 取りこぼしを防ぐ再起動ジョブ
- **失敗時の確認・復旧**:
  - `build` 失敗: ローカルで `make models kernels` → `tests/suite.sh` → `npm run build` を実行して原因箇所を特定する。
  - `deploy` の本番検証失敗: GitHub Pages の反映遅延（CDN 伝播待ち）なら数分後に `gh run rerun <run_id> --failed` を実行する。

### 2. `tests.yml` — Tests
- **トリガー**: `schedule` (`17 18 * * *` / 毎日 UTC 18:17), `workflow_dispatch` (`full`, `extra`, `runner`, `only_extra`, `updated`, `minutes`)
- **主要ジョブ**: `tests`（`tests/suite.sh`、naga WGSL 検証、Python カバレッジ下限チェック、`performance.md` 同期、WASM サイズ予算・wasm64 検証、`CHANGELOG.md` 鮮度チェック、夜間ブラウザ更新テスト）
- **失敗時の確認・復旧**:
  - naga WGSL 検証失敗: 変更した `.wgsl` の構文/型を確認し、`python3 scripts/build_wgsl.py` 後に再テストする。
  - カバレッジ / WASM サイズ予算 / CHANGELOG 鮮度失敗: 各チェックの出力を確認し、テスト追加・バイナリ肥大化解消・CHANGELOG 更新を行う。
  - 手動再現: `gh workflow run tests.yml -f full=true`

### 3. `gpu-prompt.yml` — The prompt on the GPU
- **トリガー**: `schedule` (`47 18 * * *` / 毎日 UTC 18:47), `workflow_dispatch` (`full`, `models`, `real`, `forms`, `steps`, `engines`, `text`, `nan`)
- **主要ジョブ**:
  - `gpu`: 各 OS / Chromium 系ブラウザでの GPU 推論 vs CPU/NumPy 数値一致検証
  - `dawn`: `ubuntu-latest` + Dawn (lavapipe) での全 `.wgsl` コンパイル・KV Q8_0・バッチ検証・次世代シェーダ・f16 丸め検証
- **失敗時の確認・復旧**:
  - `dawn` 失敗: シェーダ構文・バッファバインド・精度閾値（NaN/Inf 含む）の退行を疑い、対象モデルまたは `--forms` / `--steps` を絞って `gh workflow run gpu-prompt.yml -f engines=dawn` で切り分ける。
  - SwiftShader タイムアウト（90 分超過）: `real=` 指定時は `-f engines=dawn` で Dawn のみ実行する。

### 4. `browsers.yml` — Browsers
- **トリガー**: `schedule` (`17 3 * * 1` / 毎週月曜 UTC 03:17), `workflow_dispatch` (`url`)
- **主要ジョブ**: `system`（OS×ブラウザでのカーネル・モデル実行）, `huggingface`（HF モデル取得・変換・推論・WebKit 3 モデル・`?bench=1`・出力回帰）
- **失敗時の確認・復旧**:
  - アーティファクトの失敗トレース・スクリーンショット・コンソールログをダウンロードして確認する。
  - 特定モデルのみの失敗は `models.yml` で単体再現（`gh workflow run models.yml -f models=<id> -f browser=<browser>`）する。

### 5. `coi.yml` — Cross-origin isolation
- **トリガー**: `schedule` (`15 4 * * 1` / 毎週月曜 UTC 04:15), `workflow_dispatch` (`url`, `strict`)
- **主要ジョブ**: `isolation`（OS 横断で COOP/COEP・`crossOriginIsolated`・`SharedArrayBuffer` を確認）
- **失敗時の確認・復旧**:
  - `strict=true` で失敗した場合、配信ヘッダ（`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`）または Service Worker (`coi-serviceworker`) の登録状態を確認する。

### 6. `catalog-links.yml` — Catalog links
- **トリガー**: `schedule` (`17 19 * * 0` / 毎週日曜 UTC 19:17), `workflow_dispatch` (`concurrency`)
- **主要ジョブ**: `hf-links`（`python3 scripts/check_hf_links.py` 実行、リダイレクト警告出力、破損リンク検出時の GitHub Issue 自動起票/クローズ）
- **失敗時の確認・復旧**:
  - 404/410（削除）または 401/403（ゲート化）の場合、対象モデルのリビジョン・リポジトリを `catalog/models.json` で更新し、`python3 scripts/build_catalog_split.py` を再実行する。
  - 一時的な 5xx/429 は `gh workflow run catalog-links.yml -f concurrency=6` で並列数を下げて再実行する。

### 7. `quant-quality.yml` — Quantization Quality Regression
- **トリガー**: `pull_request` (`paths`: `src/python/convert/**`, `src/python/engine/**`, `kernels/**`, `tests/eval/**`, `tests/unit/test_quant_quality.py`, `.github/workflows/quant-quality.yml`), `workflow_dispatch`
- **主要ジョブ**: `quant-quality`（量子化品質ベンチおよび `tests/unit/test_quant_quality.py`）
- **失敗時の確認・復旧**:
  - ローカルで `pytest -q tests/unit/test_quant_quality.py` を実行し、コサイン類似度・最大誤差・perplexity 退行の原因となった量子化/カーネル変更を修正する。

### 8. `bench.yml` — Benchmark
- **トリガー**: `workflow_dispatch` (`url`, `model`, `size`, `os`, `browsers`, `run`, `query`, `times`, `build`)
- **主要ジョブ**: `site`（`build` 指定時の単体モデルビルド）, `bench`（OS×ブラウザ計測）, `bench-quick`（`?run=quick` E2E と実行時間しきい値検証）
- **失敗時の確認・復旧**:
  - `bench-quick` 失敗時はアップロードされた失敗スクリーンショットとコンソールログを確認し、単一ブラウザ・OS を指定して再実行する（`-f os=ubuntu-latest -f browsers=chromium`）。

### 9. `draft.yml` — Drafts for speculative decoding
- **トリガー**: `workflow_dispatch`
- **主要ジョブ**: `draft`（小モデル×大モデル×言語マトリクスでのドラフト受容率・速度計測）
- **失敗時の確認・復旧**:
  - トークナイザ/BOS 不一致による異常受容率は `tests/unit/catalog-t2597-speculative-draft-audit.test.ts` でカタログ互換性を確認する。

### 10. `fetch.yml` — Fetch from Hugging Face
- **トリガー**: `workflow_dispatch` (`rounds`, `url`)
- **主要ジョブ**: `fetch`（モデルマトリクスで分割数・並列接続数ごとの取得〜推論時間を計測）
- **失敗時の確認・復旧**:
  - HF 側のレート制限や一時切断で落ちた場合は `rounds=1` に減らして再実行する。

### 11. `gguf.yml` — GGUF against the originals
- **トリガー**: `workflow_dispatch` (`only`, `candidates`, `listed`)
- **主要ジョブ**: `gguf`（指定モデル比較）, `plan`（候補一覧計画）, `candidate`（候補 GGUF と元モデルの比較）
- **失敗時の確認・復旧**:
  - ディスク容量不足や語彙不一致が出た場合は `only` を 1 モデルずつに絞って再実行し、GGUF 量子化・トークナイザ設定を確認する。

### 12. `models.yml` — Models by name
- **トリガー**: `workflow_dispatch` (`models` 必須, `browser`, `os`, `timeout`, `twice`, `offline`, `query`, `swiftshader`, `then`, `bench`, `long`, `url`, `prompt`)
- **主要ジョブ**: `models`（指定モデルをブラウザ上で取得・変換・推論・再読込/オフライン検証）
- **失敗時の確認・復旧**:
  - メモリ超過やタイムアウト時は `timeout` を延長するか、アーティファクトのコンソールログで OOM・WebGPU フォールバック有無を確認する。

### 13. `preview.yml` — Preview screenshots
- **トリガー**: `workflow_dispatch` (`offline`, `model`, `query`)
- **主要ジョブ**: `screenshots`（最小モデル付きサイトビルド、UI・ベンチマーク画面スクリーンショット、必要に応じ 3 エンジンでのオフライン確認）
- **失敗時の確認・復旧**:
  - レイアウト崩れやタイムアウト時は取得済みスクリーンショット・失敗ログを確認し、`npm run build` の出力差分を点検する。

### 14. `slow.yml` — Slow line
- **トリガー**: `workflow_dispatch` (`scenario`, `rate`, `model`, `queue`, `buffer`, `url`)
- **主要ジョブ**: `slow`（帯域制限 `slow` または jsDelivr 途中停止 `stall` 条件でのロード検証）
- **失敗時の確認・復旧**:
  - ストール復帰やリトライ上限超過が起きた場合、プロキシ条件（`rate` / `queue`）とフェッチャのリトライ・タイムアウト設定を確認する。

### 15. `threads.yml` — Threads prototype
- **トリガー**: `workflow_dispatch` (`args`, `os`)
- **主要ジョブ**: `threads`（`ubuntu-latest` / `ubuntu-24.04-arm` / `macos-latest` で `tests/runtime/threads-check.ts` を実行）
- **失敗時の確認・復旧**:
  - 特定アーキテクチャ（ARM64 等）での失敗は `os` 入力を単一ランナー（例: `["ubuntu-24.04-arm"]`）に絞って再実行し、WASM スレッド・カーネル出力を比較する。
