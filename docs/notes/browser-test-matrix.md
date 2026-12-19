# ブラウザテスト 3 エンジン対応マトリクス (`tests/browser/`)

`tests/browser/` 配下の全ブラウザテスト（`.ts` / `.sh`）について、**Chromium / Firefox / WebKit** の 3 エンジン対応状況・目的・スキップ条件を整理した一覧表です（T2694, T3158.3.1, T3158.3.2）。

- 同期監査テスト: `tests/unit/test_browser_matrix_t2694.py`（`tests/browser/` の実ファイルと本表の双方向一致を検証）
- 凡例:
  - `✅`: 引数指定またはデフォルトで実行可能
  - `⚠️`: 条件付き対応（機能・環境依存のスキップ、または一部ケースの制限あり）
  - `❌`: 非対応（Chromium 系専用、または他エンジン引数を受け付けない）

## 3 エンジン対応一覧

| ファイル名 | 目的 | Chromium | Firefox | WebKit | スキップ条件・エンジン固有の注意点 |
| --- | --- | --- | --- | --- | --- |
| `blocks-in-browser.ts` | llama.cpp ブロック形式 GGUF のブラウザ内変換・`blockkernel` 実行・再訪ロード検証 | ✅ | ⚠️ | ⚠️ | Playwright の `route` が Service Worker 配下の `huggingface.co` 通信を捕捉できるのは Chromium 系中心。`wide`（Memory64）は 64-bit メモリ対応エンジンのみ、`no-relaxed` は Safari 相当経路を検証。 |
| `branches-templates-e2e.ts` | 会話分岐（`< 1/2 >`）ナビゲーションとシステムプロンプトテンプレートの作成・切替・削除 E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`）。ローカル起動済み URL（既定 `http://127.0.0.1:8080/`）が必要。 |
| `coi-off-in-browser.ts` | 既存 Service Worker（`public/coi.js`）導入済みプロファイルで `?coi=off` が解除・起動できるか検証 | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`launchPersistentContext` を各エンジンで実行）。 |
| `decide-e2e.ts` | `/decide/` のリアルタイム評価、温度パラメータ連動確率バー、JSONL 一括投入、CSV/JSON 出力 E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`、`CHROME_PATH`/`FIREFOX_PATH`/`WEBKIT_PATH` 対応）。 |
| `decide-profiles-e2e.ts` | `/decide/` を 5 種の端末・ブラウザプロファイル（iOS Safari / Android Chrome / Desktop NVIDIA / macOS Safari / Linux Firefox）のモック UA/能力で検証 | ✅ | ❌ | ❌ | 実行エンジンは `playwright.chromium` 固定で、UA・メモリ・WebGPU 有無をモックして各ブラウザ判定を網羅。 |
| `e2e.ts` | 実ブラウザでの総合 E2E（COI、モデル読込・推論ストリーミング、非スクロール、再訪キャッシュ、オフライン、WebGPU/SwiftShader） | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome`/`msedge` 対応。`E2E_GPU=swiftshader` / `?gpuTest=on` は Chromium のみ。Firefox はオフライン設定下でも `localhost` 到達するためサーバ切断を併用。非隔離ペアは `tests/lib/unisolated.ts` で許容。 |
| `embed-e2e.ts` | `<pyodide-llm-chat>` の Shadow DOM スタイル隔離、リアクティブ属性、未許可 Origin `postMessage` 拒否、iframe ストリーミング・中断 E2E | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。事前 `npm run build:embed` が必須。 |
| `gemma4-in-browser.ts` | 最小構成の疑似 Gemma 4（全層埋め込み）を `?hf=` で OPFS 保存・再訪・2 タブ同時開きの各経路で検証 | ✅ | ⚠️ | ⚠️ | 引数で `chromium`/`chrome`/`msedge`/`firefox`/`webkit` を受付。Playwright `route` による `huggingface.co` 応答は Service Worker 経由通信の制約により Chromium 単独検証が基本。 |
| `gemma4_in_browser.sh` | 実モデル Gemma 4 E2B（10.2 GB safetensors）を CI ランナー上の実ブラウザで検証するラッパー | ✅ | ✅ | ✅ | CI 専用（大容量）。`SMALL=none` 未指定時の事前小モデル検証（`gemma4-in-browser.ts`）は Chromium 単独実行。WebKit は `macos-latest` 等の CI ランナー前提。 |
| `history-in-browser.ts` | マルチスレッド履歴の永続化・切替・改名・検索・削除および JSON エクスポート/再インポート整合性 E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`launchPersistentContext` + `acceptDownloads: true` を各エンジンで実行）。 |
| `i18n-shortcuts-e2e.ts` | `ja`/`en` 言語切替のリロード永続化とキーボードショートカットモーダル E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`）。稼働中サーバ URL（既定 `http://127.0.0.1:8080/`）が必要。 |
| `kernels-in-browser.ts` | 各ブラウザの Wasm エンジンで SIMD / Relaxed SIMD / 64-bit / ブロックカーネルを多段階反復実行し JIT 最適化後の数値一致を検証 | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome`/`msedge` 対応。Relaxed SIMD 未対応エンジンは非 relaxed のみ実行。4 GiB 超 64-bit メモリ未対応エンジンは 64-bit 検証を自動スキップ。 |
| `local-mirror-e2e.ts` | `?hf_endpoint=` カスタムミラーバッジ・リセットボタンとローカルフォルダ選択フック E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`、`CHROME_PATH`/`FIREFOX_PATH`/`WEBKIT_PATH` 対応）。 |
| `markdown-in-browser.ts` | 疑似ワーカーを用いた Markdown 描画（`marked` + `DOMPurify`、XSS 無害化、思考折りたたみ、KaTeX 数式、Shiki シンタックスハイライト）E2E | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。Pyodide・実モデル不要。 |
| `mobile-overflow.ts` | `/`・ModelPicker・`/benchmark/`・`/decide/` の 375px / 390px 幅における横溢れゼロと明暗テーマ WCAG AA コントラスト検証 | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。 |
| `multimodal-ux-e2e.ts` | 複数画像添付・並べ替え・削除および不正ファイル拒否・復帰 UI の E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`）。稼働中サーバ URL（既定 `http://127.0.0.1:8080/`）が必要。 |
| `multitab-e2e.ts` | 2 タブ間 `BroadcastChannel` によるアクティブ推論警告バナーと安全なアンロード要求ハンドシェイク E2E | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`）。 |
| `native-zero-pyodide-in-browser.ts` | Pyodide 向けネットワーク URL を全遮断した状態でネイティブ経路が起動・推論完走できるか検証 | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。 |
| `offline-in-browser.ts` | `context.setOffline(true)` による機内モード E2E（Service Worker キャッシュ後のオフライン再読込・バナー・COI・推論） | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応。Firefox の `localhost` 到達対策としてテストサーバ側の接続切断を併用。 |
| `repository_in_browser.sh` | GGUF リポジトリ（`?hf=`）のファイル一覧取得・最適 GGUF 選択・変換・再訪ロードを CI 上で複数ブラウザ検証 | ✅ | ✅ | ✅ | 引数未指定時は `chromium firefox webkit` の 3 エンジンを実行。Hugging Face API への実通信が必要。 |
| `saluki_in_browser.sh` | Underdog Saluki 27B（7.9 GB）の変換・64-bit メモリ推論・OPFS 再訪ロードを CI 上で検証 | ✅ | ✅ | ❌ | CI 専用（8 GiB 超メモリ・大容量ディスク必須）。`$1` で `chromium` / `firefox` を指定（既定 `chromium`）。WebKit は対象外。 |
| `slow_in_browser.sh` | 低速回線・途中停止（`tests/contracts/slow-check.ts`）を現在ブランチと基準コミットで比較する CI ラッパー | ✅ | ❌ | ❌ | スクリプト内で `playwright-core install --with-deps chromium` 固定実行。 |
| `switch-in-browser.ts` | Hugging Face 取得・変換途中のモデル切替中断と、途中中断モデルの再選択による完走検証 | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit` を第 1 引数で切替可能。Hugging Face から SmolLM2 135M GGUF（約 145 MB）を取得。 |
| `ui-smoke.ts` | 大容量モデル不要の UI スモーク E2E（ModelPicker・`Ctrl+K`・検索/フィルタ/ピン・`#cancel-load`・`#settings`・`/decide/`・360px 表示） | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。 |
| `updated-in-browser.ts` | デプロイ跨ぎ（`_astro/` 404/500/切断・オフライン）の更新案内・エラー保持・GPU ワーカー欠落検証 | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`msedge`/`chrome` 対応。`?gpuTest=only` の SwiftShader ケースは Chromium のみ GPU 起動フラグ付与、WebGPU 非対応エンジンでは GPU ワーカー要求なし。 |
| `vision-cancel-in-browser.ts` | マルチモーダル画像添付 → 層ごとの Vision エンコード進捗 → 途中キャンセル → 再実行の UI 整合性 E2E | ✅ | ✅ | ✅ | `chromium`/`firefox`/`webkit`/`chrome` を第 1 引数で切替可能。 |
| `weblock-crash-release-e2e.ts` | 2 タブ間で OPFS / モデル操作中に保持された Web Locks が強制リロード・異常タブ終了時に自動解放されるか検証 | ✅ | ✅ | ✅ | `--browser` で `chromium`/`firefox`/`webkit`/`chrome`/`msedge`/`all` 対応（`tests/lib/browser-engine.ts`）。 |
| `wide-in-browser.ts` | 4 GiB 超 64-bit Wasm メモリ確保・書込の成否・クラッシュ・ハング挙動をプローブ計測 | ✅ | ✅ | ✅ | 任意ブラウザ引数を列挙可能（既定 `chromium`）。WebKit はローカル ARM Linux では動かず CI ランナー実行が前提。 |
| `wllama-in-browser.ts` | 同一 GGUF を本ページと `wllama` で交互実行して速度比較するベンチマークドライバ | ✅ | ❌ | ❌ | Chromium 単独（`WLLAMA_CHROMIUM_ARGS` 対応、`tests/eval/wllama_compare.py` から spec JSON 経由で起動）。 |

## エンジン別の主な制約メモ

- **Chromium**: 全 29 ファイルの基準エンジン。SwiftShader によるヘッドレス WebGPU 検証、Service Worker 配下リクエストの Playwright `route` 捕捉は Chromium を基準とする。
- **Firefox**: `e2e.ts` / `kernels-in-browser.ts` / `ui-smoke.ts` / `offline-in-browser.ts` などのマルチエンジンテストで対応。Playwright 上で `setOffline(true)` でも `localhost` に到達する特性があるため、`e2e.ts` / `offline-in-browser.ts` / `updated-in-browser.ts` ではテストサーバ側の接続切断を併用する。
- **WebKit**: `e2e.ts` / `kernels-in-browser.ts` / `repository_in_browser.sh` などで対応。Wasm Relaxed SIMD や 4 GiB 超 Memory64 の有無は実行環境（Linux Playwright WebKit / macOS）に依存し、未対応機能は `kernels-in-browser.ts` 等で自動スキップされる。
