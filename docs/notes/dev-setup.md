# 開発機のセットアップ

ローカル開発・検証環境の準備手順（T2920 照合済み）。CI の手順と迷ったら `.github/actions/setup/action.yml`・`.github/workflows/tests.yml`・`.github/workflows/deploy.yml` を参照する。

コマンド実行前にリポジトリ配下の Node 26 と `.venv` を `PATH` 先頭へ通しておくと、以降の `node` / `npm` / `python3` / `pytest` / `ruff` / `pyright` が一貫して同じ版を参照する:

```sh
export PATH="$PWD/.tmp/node26/bin:$PWD/.venv/bin:$PATH"
```

## 1. 必須ツール

- **git / gh**: `gh auth login` 済み、SSH push は keychain（鍵切れ時は `. ~/.keychain/*-sh`）。
- **Node 26（`.nvmrc`: `26`、`package.json`: `engines.node >=26`）**:
  - ディストリの `nodejs`/`npm` が 26 以上ならそのまま使用する。古い場合は `nvm install` またはリポジトリ配下の `.tmp/node26/bin` を `PATH` 先頭へ通す。
  - Node 26 の組み込み TypeScript 実行を使うため、`node tests/smoke.ts` や `python3 scripts/validate_wgsl.py` は事前ビルドなしで直接実行できる。
- **Python 3.12〜3.14**:
  - `pyproject.toml` のパッケージ下限は `requires-python = ">=3.11"`（`ruff` の対象版も `py311`）、`pyright` の基準は `pythonVersion = "3.12"`、CI（`.github/actions/setup/action.yml`・`.github/workflows/tests.yml`・`deploy.yml`）は **Python 3.14** で検証しているため、ローカル開発機は **Python 3.12〜3.14** を推奨する。
  - テスト・検証用パッケージ: `numpy`, `pytest`, `pytest-cov`, `tokenizers`, `regex`, `sentencepiece`, `jinja2`, `setuptools`, `ruff`, `pyright`。
  - `npm run build` / `npm run dev` / `make kernels` は `scripts/python_facts.py` や `scripts/python_archive.py` を呼ぶため、`PATH` 先頭の `python3` に `numpy` が入っている必要がある。
- **wget**: `make models` でモデルを取得する。
- **naga-cli 31.0.1（任意・WGSL 型検証用）**:
  - CI（`.github/workflows/tests.yml`）では `naga-cli 31.0.1` を `.tmp/naga` に導入してキャッシュしている。Rust / `cargo` がある環境でローカル導入する場合も `$HOME` へは入れず、リポジトリ配下 `.tmp/naga` へ入れる（Rust ツールチェーンが古い場合は事前に `rustup update stable --no-self-update` を実行する）。
  ```sh
  cargo install naga-cli --version 31.0.1 --locked --root .tmp/naga
  NAGA_BIN="$PWD/.tmp/naga/bin/naga" python3 scripts/validate_wgsl.py --strict-naga
  ```
  - 上流 `wgpu` / `naga-cli 31.0.1` は `enable subgroups;` 宣言行を未対応として拒否する仕様（`gfx-rs/wgpu#5555`・`#8202`）だが、宣言行を除いた本体では subgroup 組み込み関数を通常通り型検証できる。`scripts/validate_wgsl.py --strict-naga` は `enable subgroups;` 構文を静的検証した上で全シェーダ本体を `naga` へ通し、スキップ件数 0 件を厳格検証する。

## 2. Python `.venv` セットアップ（Python 3.12〜3.14）

### 2.1 Ubuntu 26.04 LTS（arm64 / OCI Ampere A1）での構成

Ubuntu 26.04 は PEP 668 のため、apt にあるものは apt、無いもの（`tokenizers`・`transformers`・`sentencepiece==0.2.2` やリンタ類）だけをリポジトリ直下の `.venv` に入れる（`.gitignore` 済み）。

```sh
sudo apt update
sudo apt install -y git gh curl wget ca-certificates build-essential \
  python3 python3-venv python3-dev \
  python3-numpy python3-pytest python3-regex python3-jinja2 python3-sentencepiece python3-protobuf

python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-cache-dir \
  tokenizers==0.23.1 transformers==5.16.1 sentencepiece==0.2.2 \
  pytest-cov ruff pyright
```

### 2.2 標準 `.venv` 構成（apt を使わない環境・Linux / macOS）

```sh
python3 -m venv .venv
.venv/bin/pip install --no-cache-dir \
  pytest pytest-cov regex setuptools ruff pyright \
  -r tests/requirements-reference.txt
```

- `transformers==5.16.1` を固定する理由: 5.12.1〜5.15.1 は `tokenizers<=0.23.0` を要求して `ImportError` になる（`tests/requirements-reference.txt` 参照）。PyTorch は不要。
- `protobuf`（Ubuntu では `python3-protobuf`）は `transformers` が `tokenizer.model`（SentencePiece）を読む際に必要。
- PLaMo トークナイザの完全参照テストをローカルで回す場合のみ、NumPy の版を動かさないよう `.tmp/numba-site` へ隔離導入する:
  ```sh
  .venv/bin/pip install --target .tmp/numba-site --no-deps numba llvmlite
  ```

## 3. リポジトリ初期化と生成物

```sh
git clone https://github.com/takano32/pyodide-llm.git
cd pyodide-llm
export PATH="$PWD/.tmp/node26/bin:$PWD/.venv/bin:$PATH"
npm ci
make models-parallel kernels # モデル並列取得・量子化と WASM SIMD カーネル（`make models kernels` も可、バイナリは非コミット）
npm run codegen:check        # 分割カタログ・WGSL 生成物の差分ゼロを確認（再生成は `npm run codegen`）
```

- `pyodide` と `playwright-core` は `package.json` の `devDependencies` に含まれているため、`npm ci` でまとめて導入される（個別の `npm install --no-save pyodide@latest` は不要）。

## 4. Playwright / ブラウザ検証

ブラウザ E2E・ベンチマーク検証には `package.json` の `playwright-core` を使用する。

### 4.1 通常の Linux / CI 相当環境

```sh
npx playwright-core install --with-deps chromium
# クロスブラウザ検証（tests.yml / browsers.yml / coi.yml）まで行う場合:
npx playwright-core install --with-deps chromium firefox webkit
```

### 4.2 Ubuntu 26.04 arm64（既定プラットフォーム未対応環境）

Ubuntu 26.04 arm64 は Playwright の既定プラットフォーム未対応のため、24.04 のバイナリを指定して Chromium を入れる（実行時 `tests/browser/e2e.ts` には環境変数不要）。

```sh
PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-arm64 npx playwright-core install chromium
ldd ~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell | grep "not found"
```

### 4.3 トラブルシューティング・制約

- **Ubuntu 26.04 arm64 では WebKit は動かない**（ICU 74 / `libxml2.so.2` 不在）。WebKit の確認は CI（`.github/workflows/browsers.yml`・`tests.yml`）で行う。
- **メモリ注意**: 実行前に `free -m` で空きを確認する。1B 級で数 GB、3B 級で約 8 GB 消費するため、7B 以上（ヒープ 9.7〜11 GB）はローカルで動かさず CI（`.github/workflows/models.yml`）で検証する。
- **速度評価**: 最終判断はローカル開発機（2 コアデータセンター機）で行わず、CI と実機（[owner-devices.md](owner-devices.md)）で行う。
- **一時ファイルの配置**: 作業ファイルはリポジトリ内 `.tmp/` に置く（`/tmp` は tmpfs でメモリを圧迫する）。`$HOME` 配下へ黙って作成しない。
- **メモリ上限**: 重いコマンドは必要に応じて `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0` で上限をかける。

## 5. 検証ゲート・参照ツール・疎通確認

```sh
# 7 種のプッシュ前ゲートを一括実行（types / silent-check / workflows-check / ledger / validate_wgsl / build / dist-check）
npm run preflight

# 型・Lint・契約・生成物整合・Python テスト一式（types / lint / contracts / test）
npm run check

# TypeScript 単体テスト（Vitest）のみ
npm run test:unit

# ドキュメントリンク整合チェック
pytest -q tests/unit/test_docs_links.py

# 参照書式チェック（transformers + sentencepiece）
.venv/bin/python tests/eval/format_check.py .tmp/format-check hf-qwen3-0.6b

# 最小疎通セット
.venv/bin/python -m pytest tests -q
node tests/smoke.ts
npm run build
```

Chrome DevTools MCP をヘッドレス環境で使う場合:
```sh
claude mcp add chrome-devtools -s local -- bunx -y chrome-devtools-mcp@latest --headless --isolated
```

## 6. ローカル `?run=quick` ベンチマーク E2E 実行（T921）

モバイル安全モード（`?run=quick`: `device`・`cpu`・`gpu`・`nextgen` の 4 セクションのみ）をローカルのビルド済み `dist/` に対して確認する手順:

```bash
npm run build
node tests/bench/bench-check.ts --dist chromium --quick --max-seconds 240 --artifact-dir .tmp/bench-quick-artifacts
```

失敗時は `.tmp/bench-quick-artifacts/` に失敗時スクリーンショット（`*-failure.png`）とコンソールログ（`*-console.log`）が保存される。
