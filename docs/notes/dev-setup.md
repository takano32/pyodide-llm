# 開発機のセットアップ

ローカル開発・検証環境の準備手順。CI の手順と迷ったら `.github/workflows/deploy.yml` を参照する。

## 1. 必須ツール

- **git / gh**: `gh auth login` 済み、SSH push は keychain（鍵切れ時は `. ~/.keychain/*-sh`）。
- **Node 26**: `.nvmrc` の版。ディストリの `nodejs`/`npm` が 26 以上ならそのまま、古ければ `nvm install` またはリポジトリの `.tmp/node26/bin`。
- **Python 3（3.14 確認済み）**: `numpy`, `pytest`, `tokenizers`, `regex`, `sentencepiece`, `jinja2`。
  - `npm run build` / `npm run dev` は `scripts/python_facts.py` 実行のため system の `python3`（または `PATH` 先頭の `python3`）に `numpy` を要求する。
- **wget**: `make models` でモデルを取得する。
- **naga-cli（任意・WGSL 型検証用）**: CI（`.github/workflows/tests.yml`）では `naga-cli 31.0.1` を使用している。Rust / `cargo` がある環境でローカルに導入する場合はリポジトリ配下 `.tmp/naga` へ入れる（`$HOME` へは入れない）。
  ```sh
  cargo install naga-cli --version 31.0.1 --locked --root .tmp/naga
  NAGA_BIN="$PWD/.tmp/naga/bin/naga" node scripts/validate_wgsl.ts --strict-naga
  ```
  - 上流 `wgpu` / `naga-cli 31.0.1` は `enable subgroups;` 宣言行を未対応として拒否する仕様（`gfx-rs/wgpu#5555`・`#8202`）だが、宣言行を除いた本体では subgroup 組み込み関数を通常通り型検証できる。`scripts/validate_wgsl.ts` は `enable subgroups;` 構文を静的検証した上で全シェーダ本体を `naga` へ通し、スキップ件数 0 件を厳格検証する。

## 2. Ubuntu 26.04 LTS（arm64 / OCI Ampere A1）での Python `.venv`

Ubuntu 26.04 は PEP 668 のため、apt にあるものは apt、無いもの（`tokenizers`・`transformers`・`sentencepiece==0.2.2`）だけをリポジトリ直下の `.venv` に入れる（`.gitignore` 済み）。

```sh
sudo apt update
sudo apt install -y git gh curl wget ca-certificates build-essential \
  python3 python3-venv python3-dev \
  python3-numpy python3-pytest python3-regex python3-jinja2 python3-sentencepiece python3-protobuf

python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-cache-dir tokenizers==0.23.1 transformers==5.16.1 sentencepiece==0.2.2
```

- `transformers==5.16.1` を固定する理由: 5.12.1〜5.15.1 は `tokenizers<=0.23.0` を要求して `ImportError` になる。PyTorch は不要。
- `python3-protobuf` は `transformers` が `tokenizer.model`（SentencePiece）を読む際に必要。
- apt を使わない環境では全依存を `.venv` に入れる:
  ```sh
  python3 -m venv .venv
  .venv/bin/pip install pytest regex -r tests/requirements-reference.txt
  ```

## 3. リポジトリ初期化と生成物

```sh
git clone https://github.com/takano32/pyodide-llm.git
cd pyodide-llm
npm ci
make models kernels          # モデル取得・量子化と WASM SIMD カーネル（バイナリは非コミット）
npm install --no-save pyodide@latest
```

## 4. Playwright / ブラウザ検証

Ubuntu 26.04 arm64 は Playwright の既定プラットフォーム未対応のため、24.04 のバイナリを指定して Chromium を入れる（実行時 `tests/browser/e2e.ts` には環境変数不要）。

```sh
PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-arm64 npx playwright-core install chromium
ldd ~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell | grep "not found"
```

- **Ubuntu 26.04 arm64 では WebKit は動かない**（ICU 74 / `libxml2.so.2` 不在）。WebKit の確認は CI で行う。
- **メモリ注意**: 実行前に `free -m` で空きを確認する。1B 級で数 GB、3B 級で約 8 GB 消費するため、7B 以上（ヒープ 9.7〜11 GB）はローカルで動かさず CI（`models.yml`）で検証する。
- 速度の最終判断はローカル開発機（2 コアデータセンター機）で行わず、CI と実機（`owner-devices.md`）で行う。
- 作業ファイルはリポジトリ内 `.tmp/` に置く（`/tmp` は tmpfs でメモリを圧迫する）。`$HOME` 配下へ黙って作成しない。
- 重いコマンドは必要に応じて `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0` で上限をかける。

## 5. 参照ツール・疎通確認

```sh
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

## ローカル `?run=quick` ベンチマーク E2E 実行（T921）

モバイル安全モード（`?run=quick`: `device`・`cpu`・`gpu`・`nextgen` の 4 セクションのみ）をローカルのビルド済み `dist/` に対して確認する手順:

```bash
npm run build
node tests/bench/bench-check.ts --dist chromium --quick --max-seconds 240 --artifact-dir .tmp/bench-quick-artifacts
```

失敗時は `.tmp/bench-quick-artifacts/` に失敗時スクリーンショット（`*-failure.png`）とコンソールログ（`*-console.log`）が保存される。
