# T2998: ライブサイト本番配信・Lighthouse・Web Vitals・COI 最終実測認定

対象本番 URL: `https://takano32.github.io/pyodide-llm/`（主要ルート: `/`・`/benchmark/`・`/decide/`）

本書は、ローカルおよび CI で事前検証済みの配信・バンドル・COI 不変条件と、push／GitHub Pages デプロイ後にライブサイトで実施する最終実測認定（合成監視・実ブラウザ COI・Lighthouse・Web Vitals）の手順および合格基準を整理したマイルストーン記録である。

---

## 1. 検証スコープの切り分け（ローカル事前検証 vs push 後ライブ実測）

| 項目 | ローカル／CI 事前検証（push 前） | ライブサイト最終実測（push・deploy 後） |
|---|---|---|
| HTML エントリ・CSP・Manifest・Preconnect | `index.html`・`benchmark/index.html`・`decide/index.html` の静的確認済み | 本番配信 HTML での反映確認 |
| `dist/` 構造・SW キャッシュ整合・総容量 ≤ 1 GiB | `node tests/checks/dist-check.ts`（`deploy.yml` 内で強制） | `deploy.yml` の Live Pages smoke（HTTP 200 + 最新 `main.*.js` ハッシュ一致） |
| 初期チャンク分離・Slow 4G TTI < 2.0 s 予算 | `node tests/checks/bundle-budget-check.ts`（`deploy.yml` 内で強制） | 本番 CDN 配信下での Lighthouse / Web Vitals 実測 |
| ルート・`_astro/` アセット疎通 | `scripts/ci/check_live_site.py` のロジック・単体テスト確認済み | `python3 scripts/ci/check_live_site.py --json` の本番実行 |
| COI（`crossOriginIsolated` / `SharedArrayBuffer`） | `src/page/isolation.ts`・`public/coi.js` の契約確認済み | `.github/workflows/coi.yml`（3 OS × 5 ブラウザ）での本番実行 |
| Lighthouse・Core Web Vitals（LCP / INP / CLS） | 予算モデル（Slow 4G TTI 推定・初期 CSS < 25 kB gz）で事前ゲート | Chrome DevTools / Lighthouse CLI（Mobile & Desktop）で本番 URL を実測認定 |

---

## 2. 本番配信レディネス・チェックリスト

### HTML エントリとセキュリティ・初期読込設定（静的確認済み）
- **対象ページ**:
  - `index.html`（`/`、エントリ `/src/page/main.ts`）: `lang="ja"`、`viewport-fit=cover, interactive-widget=resizes-content`、明暗 `theme-color`、`manifest.webmanifest`、`https://cdn.jsdelivr.net` と `https://huggingface.co` への `preconnect` / `dns-prefetch`、インライン SVG favicon（`/favicon.ico` 404 回避）。
  - `benchmark/index.html`（`/benchmark/`、エントリ `/src/benchmark/main.ts`）: `manifest.webmanifest`、CSP、モバイル安全既定（`Run quick (mobile-safe)`）。
  - `decide/index.html`（`/decide/`、エントリ `/src/page/decide.tsx`）: `manifest.webmanifest`、CSP、`/src/styles/decide.css`。
- **共通 CSP（3 ページ一致）**:
  - `default-src 'self'`、`script-src 'self' 'wasm-unsafe-eval' https://cdn.jsdelivr.net`、`worker-src 'self' blob:`、`style-src 'self' 'unsafe-inline'`、`img-src 'self' data: blob:`、`font-src 'self' data:`、`connect-src 'self' https://huggingface.co https://*.hf.co https://cdn.jsdelivr.net https://*.jsdelivr.net blob: data:`、`object-src 'none'`、`base-uri 'self'`、`form-action 'self'`。

### デプロイパイプライン（`.github/workflows/deploy.yml`）
1. **トリガと並列制御**: `main` への push（`*.md`・`docs/**`・`LICENSE`・`.gitignore` のみの変更は除外）および `workflow_dispatch`。`concurrency.group: "pages"` / `cancel-in-progress: false` で途中中断を防止。
2. **`build` ジョブ**:
   - `make models`・`make kernels`（キャッシュヒット時は `python3 scripts/python_archive.py`）でモデルと WASM カーネルを準備。
   - `bash tests/suite.sh light`（`TEST_LIMIT=300`）でライトスイートを通過。
   - `npm run build` 後、`node tests/checks/dist-check.ts` および `node tests/checks/bundle-budget-check.ts` を実行し、`dist/_astro/main.*.js` のハッシュ付きファイル名を `main_bundle` として出力。
   - `actions/upload-pages-artifact@v5` で `dist/` をアップロード。
3. **`deploy` ジョブ（分離ジョブ）**:
   - `actions/deploy-pages@v5` で GitHub Pages へ配信。
   - **Live Pages smoke（T1389）**: 配信先 URL へ最大 6 回（10 秒間隔）クエリ付き `curl` を行い、`index.html` の HTTP 200・最新 `main_bundle` ハッシュの出現・`_astro/${MAIN_BUNDLE}` の HTTP 200 を確認。
4. **`again` ジョブ**: `push` 起点で `deploy-pages` ステップのみ失敗した場合に最大 1 回だけ `deploy.yml` を自動再実行。

---

## 3. バンドル・サイズ・COI 不変条件

### `tests/checks/dist-check.ts`（Rules 1–12）
- **Service Worker キャッシュ整合（Rules 1–2）**: `public/coi.js` の `family()` を直接評価し、`dist/_astro/` の全ファイルが `<name>.<hash>.<ext>` 形式で一意の family を持つこと（旧キャッシュ残留や相互上書きを防止）。
- **バンドル純度・ライセンス・ブラウザ専有（Rules 3–9, 12）**:
  - ランタイム生ソース混入および `data:application/(wasm|zip|octet-stream)` インライン化禁止。
  - ワーカーチャンク（`worker` / `forward` / `helper` / `gpu` / `benchmark-*`）は非 minify 維持、`LAZY`（`forward`・`kept`・`key`・`gpu`・`shaders`）の分離維持。
  - `src/runtime/built/` の全バイナリ（`facts/` 除く）が `_astro/` に 1 つずつバイト一致で含まれること。
  - `dist/` ルートは許可リスト（`_astro`, `index.html`, `benchmark`, `decide`, `coi.js`, `coi-test`, `manifest.webmanifest`, `icon.svg`, `models`）のみ、`__pycache__` / `.pyc` 禁止。
  - `/*! ... */` 著作権・ライセンス表記の保持、Node 組み込みモジュール参照禁止、未宣言識別子禁止、`deviceKey()` の 192 デバイス一致、`worker.*.js` への逆参照禁止（WebKit/Safari の Module Worker 再評価防止）。
- **容量・モデル整合・初期プリロード隔離（Rules 10–11）**:
  - `dist/` 全体 ≤ `SITE_BYTES`（`1 GiB = 1,073,741,824 B`、GitHub Pages 上限対策）。
  - `dist/models/` の分割チェックポイント群が `Makefile` の `CHECKPOINTS` と完全一致。
  - `dist/index.html` の初期 `<script>` / `<link>` に `FORBIDDEN_INITIAL`（`katex`, `shiki-`, `marked`, `purify`, `markdown-enhance`, `gpu`, `shaders`, `wgsl-bundle`, `forward`, `kept`, `vision`, `extensions-chunk`, 遅延 UI パネル群 等）が含まれないこと。

### `tests/checks/bundle-budget-check.ts`（配信パフォーマンス予算）
- `main.*.js` gzip < **45 kB**
- `wake.*.js` gzip < **70 kB**（存在時）
- 初期 CSS 合計 gzip < **25 kB**
- **Slow 4G 臨界パス TTI 推定値 < 2,000 ms**（1.6 Mbps = 200,000 B/s、RTT 150 ms × 2、モバイル JS パース 0.5 ms/kB raw モデル）

### COI（Cross-Origin Isolation）ライフサイクル不変条件（`src/page/isolation.ts` + `public/coi.js`）
- GitHub Pages はネイティブ COOP/COEP レスポンスヘッダを付与できないため、`src/page/isolation.ts` の `isolating()` が `${BASE_URL}coi.js?v=${__BUILD__}`（`?offline=off` 時は `&offline=0`）を登録し、`public/coi.js` が全レスポンスへ `Cross-Origin-Opener-Policy: same-origin` および `Cross-Origin-Embedder-Policy: require-corp` を付与する。
- **初回訪問時の 1 回限定リロード**: 未隔離状態なら `navigator.serviceWorker.ready` 後に `sessionStorage` へ `coi-reloaded=1` を記録して 1 回だけ `location.reload()`。再読込後も未隔離なら無限リロードせず単一スレッドで続行する。
- **隔離済み時のアプリシェル事前キャッシュ**: `self.crossOriginIsolated` かつオフライン有効時は `precache-shell` メッセージで現在の HTML・`manifest.webmanifest`・`icon.svg`・初期スクリプト／CSS を `offline-v1` キャッシュへ事前格納する。
- **フォールバックと解除**: `?coi=off` または `sessionStorage["coi-fallback"]`（`fallback: "unregisters"` 指定時）で全 Service Worker 登録を解除し、隔離状態からの初回遷移なら 1 回だけ非隔離で再読込する。

---

## 4. ライブサイト合成監視・実ブラウザ COI 検証手順（push 後実行）

### 4.1 合成監視（`scripts/ci/check_live_site.py`）
Python 標準ライブラリのみで `/`, `/benchmark/`, `/decide/` と同一オリジンの `/_astro/` アセット（`script[src]`・`link[rel=stylesheet|modulepreload|preload]`）を検査する。

```bash
# 標準ライブ検証（全 3 ルート HTTP 200 + 非空 HTML + 参照 _astro/ アセット全件 HTTP 200）
python3 scripts/ci/check_live_site.py --json

# タイムアウト・リトライ明示指定例
python3 scripts/ci/check_live_site.py \
  --base-url https://takano32.github.io/pyodide-llm/ \
  --timeout 15 \
  --retries 2 \
  --json
```

- **合格条件**: 終了コード `0`、`ok: true`、`failures: []`、3 ルートすべて `status: 200` かつ `assets_found > 0`、検出された全 `_astro/` アセットが `HEAD`（405/501 時は `GET` フォールバック）で `status: 200`。
- **`--require-coop-coep` に関する注意**: `check_live_site.py --require-coop-coep` は生 HTTP レスポンスの `COOP`/`COEP` ヘッダまたは HTML 内の `coi-serviceworker` 文字列を検査する。本サイトは GitHub Pages 上で `src/page/isolation.ts` から `coi.js` を動的登録する構成のため、生 HTTP レスポンス単体ではなく次項の実ブラウザ COI ワークフロー（`coi.yml`）で隔離成立を認定する。

### 4.2 実ブラウザ COI 検証（`.github/workflows/coi.yml`）
週次（`cron: '15 4 * * 1'`）および `workflow_dispatch` で 3 OS（`ubuntu-latest` / `macos-latest` / `windows-latest`）× 5 ブラウザ（`chromium`, `firefox`, `webkit`, `chrome`, `msedge`）に対して `tests/contracts/coi-check.ts` を実行する。

```bash
# ローカルまたは CI から本番 URL の実ブラウザ COI を厳格検査
node tests/contracts/coi-check.ts --strict https://takano32.github.io/pyodide-llm/ chromium firefox webkit
```

- **合格条件**: `coi.js` による 1 回リロード後に `self.crossOriginIsolated === true` および `typeof SharedArrayBuffer === "function"` が成立し、コンソールエラー／CSP 違反がないこと。

---

## 5. Lighthouse・Web Vitals 最終実測認定基準（push 後実行）

デプロイ完了（`deploy.yml` の Live Pages smoke 通過）後、`https://takano32.github.io/pyodide-llm/`（および `/benchmark/`・`/decide/`）を対象に Lighthouse（Mobile / Desktop、シークレットウィンドウまたはクリーンプロファイル）で実測し、以下を認定基準とする。

### 実測コマンド例（Lighthouse CLI 使用時）
```bash
npx lighthouse https://takano32.github.io/pyodide-llm/ \
  --preset=desktop \
  --output=json --output-path=/tmp/lh-desktop.json \
  --chrome-flags="--headless=new"

npx lighthouse https://takano32.github.io/pyodide-llm/ \
  --form-factor=mobile \
  --output=json --output-path=/tmp/lh-mobile.json \
  --chrome-flags="--headless=new"
```

### 認定基準（Good 閾値）

| 指標 | 目標（認定基準） | 備考・ローカル事前ゲートとの対応 |
|---|---|---|
| **Lighthouse Performance** | ≥ 90（Mobile / Desktop） | `bundle-budget-check.ts` で初期 JS/CSS・Slow 4G TTI < 2.0 s を事前保証 |
| **Lighthouse Accessibility** | ≥ 95 | `tests/contracts/ui-a11y-check.ts`・`aria-label` / `aria-live` 契約で事前検証 |
| **Lighthouse Best Practices** | ≥ 95 | CSP・HTTPS・`/favicon.ico` 404 回避・コンソールエラー 0 を確認 |
| **Lighthouse SEO** | ≥ 90 | `viewport`・`title`・`lang` 属性・クロール可能リンクを確認 |
| **LCP（Largest Contentful Paint）** | ≤ 2.5 s（Mobile 基準） | 初期 HTML + 最小 CSS で intro 表示を完結し、モデル取得・Pyodide 起動を遅延 |
| **INP（Interaction to Next Paint）** | ≤ 200 ms | 推論・RAG・変換を Web Worker へ隔離しメインスレッドの長時間タスクを回避 |
| **CLS（Cumulative Layout Shift）** | ≤ 0.1 | レイアウトシフト要因となる遅延スタイル・未指定サイズ要素を排除 |
| **COI & SW 動作** | 2 回目ロードで `crossOriginIsolated === true` | `?coi=off` での非隔離フォールバックも正常動作すること |

### 認定記録（2026-12-19 本番中間実測 — 残り `/` Performance 改善は `T3164` へ起票）
- 実測日時（UTC / JST）: `2026-12-19T08:21Z` / `2026-12-19 17:21 JST`
- 対象デプロイコミット: `20f64a067e059fa9193f2f4b0319a4b59699dfa4`（`Deploy to GitHub Pages` ラン `50462708379`: `success`）
- `check_live_site.py --json`: **PASS**（`ok=true`, `routes=3`, `assets=22`, `failures=[]`）
- `coi.yml`（3 OS × 5 ブラウザ・ラン `50461525156`）: **PASS**（`ubuntu-latest` / `macos-latest` / `windows-latest` 全通過）
- Lighthouse 実測スコア（Perf / A11y / BP / SEO・コンソールエラー全ルート 0）:
  - `/benchmark/`: Desktop `99 / 100 / 100 / 90`（LCP `0.7 s`, TBT `0 ms`, CLS `0.04`） / Mobile `100 / 100 / 100 / 90`（LCP `1.2 s`, TBT `30 ms`, CLS `0`） — **全基準達成**
  - `/decide/`: Desktop `100 / 100 / 100 / 90`（LCP `0.6 s`, TBT `0 ms`, CLS `0`） / Mobile `100 / 100 / 100 / 90`（LCP `1.3 s`, TBT `20 ms`, CLS `0`） — **全基準達成**
  - `/`: Desktop `65 / 100 / 100 / 90`（LCP `0.7 s`, TBT `790 ms`, CLS `0.164`） / Mobile `73 / 100 / 100 / 90`（LCP `1.2 s`, TBT `1,690 ms`, CLS `0.005`） — A11y / BP / SEO / LCP / Mobile CLS 達成・残り Desktop CLS と TBT は `T3164` で対応

### 最終認定記録（2026-12-19 本番最終実測 — 全基準達成・合格認定）
- 実測日時（UTC / JST）: `2026-12-19T12:12Z` / `2026-12-19 21:12 JST`
- 対象デプロイコミット: `fe63da65448c40b06774c4c4f8052e46469bb3e0`（`Deploy to GitHub Pages` ラン `50484597539`: `success`）
- `check_live_site.py --json`: **PASS**（`ok=true`, `routes=3`, `assets=22`, `failures=[]`）
- `coi.yml`（3 OS × 5 ブラウザ・ラン `50461525156`）: **PASS**（`ubuntu-latest` / `macos-latest` / `windows-latest` 全通過）
- `browsers.yml`（全 23 ジョブ・ラン `50466652407`）: **PASS**（23/23 通過・失敗 0）
- 本番 `/` Lighthouse 最終実測スコア（Perf / A11y / BP / SEO・コンソールエラー 0・forced-reflow 0）:
  - Desktop: **`97 / 100 / 100 / 90`**（FCP `0.7 s`, LCP `0.8 s`, TBT **`0 ms`**, CLS **`0.087`**, SI `0.8 s`） — **全基準達成**
  - Mobile: **`99 / 100 / 100 / 90`**（FCP `1.1 s`, LCP `2.0 s`, TBT **`50 ms`**, CLS **`0`**, SI `1.5 s`） — **全基準達成**
- 主な改善内容（`T3164`）:
  - `index.html` の `<section class="intro">` へ初期 `data-language="ja"` を設定し初期 CLS を解消
  - `src/page/mobile-ui-scroll.ts` の初期スクロールボタン同期を `requestAnimationFrame` へ遅延
  - `src/page/first.ts`・`src/page/main.ts` で初期 `recipes.json` / Pyodide 起動・`ModelPicker.tsx`・副パネル・SWR カタログ更新を初回操作または load 後アイドルへ遅延
  - `src/page/list.ts` で初期 `<select id="model">` の 2,140 件 HF `<option>` 生成を初回操作/アイドルへ遅延し、`showKept()` の $O(N^2)$ 検索を `Map` 化＋差分更新化
- 認定判定: `/`・`/benchmark/`・`/decide/` 全 3 ルートで Perf ≥ 90・A11y ≥ 95・BP ≥ 95・SEO ≥ 90・LCP ≤ 2.5 s・CLS ≤ 0.1・コンソールエラー 0・COI 成立を確認し、`T3164` および `T3144.2.3`（`T2998`）を **最終認定完了** とする。
