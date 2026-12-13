# Benchmark Archives (`docs/notes/benchmarks/`)

`/benchmark/` の JSON エクスポートを保管し [`docs/performance.md`](../../performance.md) の端末横断比較表を自動生成するためのアーカイブディレクトリ。実機計測（`T942`）の標準手順と提出 JSON フォーマット仕様をここに定める（実機マトリクス全体は [`docs/notes/owner-devices.md`](../owner-devices.md) を参照）。

## 保管済みアーカイブ一覧

| 日付 | 端末 / ブラウザ | JSON アーカイブ | 実測レポート |
|---|---|---|---|
| 2026-12-10 | iPhone Safari (Apple GPU, 4c) | [`2026-12-10-ios-safari-apple-gpu-4c.json`](2026-12-10-ios-safari-apple-gpu-4c.json) | [`2026-12-10-iphone-safari.md`](2026-12-10-iphone-safari.md) |
| 2026-12-03 | iPhone Safari (Apple GPU, 4c) | [`2026-12-03-ios-safari-apple-gpu-4c.json`](2026-12-03-ios-safari-apple-gpu-4c.json) | [`2026-12-03-iphone-safari.md`](2026-12-03-iphone-safari.md) |

## 実機計測の共通事前条件

- 計測中はタブをフォアグラウンドのまま維持し、画面スリープや省電力モードをオフにする（画面非表示時間はレポートへ自動記録される）。
- バッテリー残量 30% 以上（可能なら AC 給電）、直前の高負荷アプリ終了後に 1〜2 分ほど放熱してから計測する。
- 初回アクセスで COI（Cross-Origin Isolation）Service Worker が登録されるため、リロード完了後（`crossOriginIsolated: yes`）に計測を開始する。

## OS 別 実機計測手順

### Android（Chrome / Edge / Firefox）

1. 対象 URL: まずモバイル安全な `/benchmark/?run=quick` を実行する（約 15 MB GPU RAM、Jetsam/LMK によるタブ強制終了を回避）。RAM 8 GB 以上かつ `maxBufferSize >= 1024 MiB` の端末では通常モード `/benchmark/` も計測可能。
2. WebGPU が無効またはフォールバックアダプタになる場合は、`chrome://gpu` で Vulkan / WebGPU の状態を確認し、`adapter.fallback` の値をそのまま記録する。
3. 計測完了後、ページ下部の **Export JSON** ボタンから JSON ファイルを保存する。

### Windows（Chrome / Edge / Firefox）

1. 電源プランを「高パフォーマンス」または「バランス（AC 給電）」にし、ノート PC はハイブリッド GPU（dGPU / iGPU）のどちらが選択されたかを `adapter.adapter` で確認する。
2. 対象 URL: 標準計測は `/benchmark/`、全マイクロベンチマーク（帯域・トークン・レイヤ内訳・3 値重み等）は `/benchmark/?gpuFull=1` を実行する。
3. Software Adapter（Microsoft Basic Render Driver / SwiftShader）にフォールバックした場合は、`adapter.fallback: true` となり時間計測が省略されるため、ハードウェア GPU ドライバ有効状態で再計測する。
4. 完了後 **Export JSON** で保存する。

### macOS（Safari / Chrome / Firefox）

1. 低電力モードをオフにし、Apple Silicon / Intel それぞれの Metal WebGPU アダプタで `/benchmark/`（詳細計測は `/benchmark/?gpuFull=1`）を実行する。
2. Safari は `navigator.deviceMemory` を非公開（`null`）とするため、`environment.memory: null` のまま提出してよい。
3. 完了後 **Export JSON** で保存する。

## 提出 JSON フォーマット仕様（`schemaVersion: 1`）

`/benchmark/` の `benchmarkJsonOf()`（[`src/benchmark/tables/export.ts`](../../../src/benchmark/tables/export.ts)）が出力するスキーマに準拠する。セクション定義は [`src/benchmark/tables/sections.ts`](../../../src/benchmark/tables/sections.ts) を参照。

### ファイル命名規則

`YYYY-MM-DD-<deviceKey>.json`（例: `2026-12-10-ios-safari-apple-gpu-4c.json`）。`<deviceKey>` は `deviceKeyOf()` が生成する `<os>-<browser>-<gpuSlug>-<cores>c[-<memory>gb]` 形式を使う（`<os>` は `ios` / `android` / `chromeos` / `macos` / `windows` / `linux`）。

### トップレベルフィールド一覧

| フィールド | 必須 | 型 | 説明 |
|---|---|---|---|
| `schemaVersion` | 必須 | `1` | スキーマバージョン（固定値 `1`） |
| `exportedAt` | 必須 | `string` | ISO 8601 UTC タイムスタンプ（例: `2026-12-12T10:00:00.000Z`） |
| `deviceKey` | 必須 | `string` | 正規化された端末識別子（例: `android-chrome-qualcomm-adreno-750-8c-8gb`） |
| `deviceLabel` | 任意 | `string` | 比較表向けの人間可読ラベル（例: `Pixel 9 Chrome 131 (Android 15, Adreno 750)`） |
| `mode` | 任意 | `"quick" \| "standard" \| "full"` | 実行モード |
| `environment` | 必須 | `object` | `userAgent`・`threads`・`memory`（GB または `null`）・`build`・`site` |
| `adapter` | 任意 | `object \| null` | WebGPU アダプタ情報（`adapter`・`fallback`・`maxBufferSize`・`features`・`packed` 等） |
| `measured` | 任意 | `object` | ラウンド別の実測スループット等（存在する場合のみ出力） |
| `pipelineCompile` | 任意 | `object \| null` | WebGPU パイプラインコンパイル統計（`pipelineCount`・`compileMs`・`layoutHits`・`layoutMisses`、`T1452`） |
| `thermalDrift` | 任意 | `object \| null` | 複数ラウンド実行時のサーマルドリフト評価統計（`evaluateThermalDrift()` の出力） |
| `nextgen` | 任意 | `object \| null` | 次世代カーネル比較（MXFP4 / Ergo MoE / Sparse Attention / ViT） |
| `results` | 必須 | `object` | 各セクション結果（`device`・`cpu`・`model`・`gpu`・`nextgen`・`storage`・`line`・`memory`）。欠損セクションは集計時に `—` として安全に扱われる |

### 最小提出 JSON 例

```json
{
  "schemaVersion": 1,
  "exportedAt": "2026-12-12T10:00:00.000Z",
  "deviceKey": "android-chrome-adreno-750-8c-8gb",
  "deviceLabel": "Android Chrome 131 (8 GB, Adreno 750)",
  "mode": "quick",
  "environment": {
    "userAgent": "Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131.0.0.0 Mobile Safari/537.36",
    "threads": 8,
    "memory": 8
  },
  "adapter": {
    "adapter": "Qualcomm Adreno (TM) 750",
    "fallback": false,
    "maxBufferSize": 1073741824
  },
  "pipelineCompile": {
    "pipelineCount": 14,
    "compileMs": 420.5,
    "layoutHits": 10,
    "layoutMisses": 4
  },
  "thermalDrift": null,
  "nextgen": null,
  "results": {
    "cpu": { "data": { "threads": [{ "threads": 8, "ms_tok": 9.2, "gb_s": 22.9, "tok_s": 108.7 }] } },
    "gpu": { "data": { "layerDecodeMs": 2.4, "layerDecodeGbPerSec": 28.3, "prefillMsPerTok": 2.1, "bridgeRoundTripUs": 180.0 } }
  }
}
```

## 比較表の同期と検証

1. 新規 JSON を `docs/notes/benchmarks/YYYY-MM-DD-<deviceKey>.json` に配置する。
2. [`scripts/summarize_benchmarks.py`](../../../scripts/summarize_benchmarks.py) で [`docs/performance.md`](../../performance.md) の比較表を同期・検証する:

```bash
python3 scripts/summarize_benchmarks.py --write
python3 scripts/summarize_benchmarks.py --check
```

3. 必要に応じてクロスプラットフォーム比較 JSON の生成や関連テストを実行する（[`scripts/build_benchmark_tables.py`](../../../scripts/build_benchmark_tables.py)）:

```bash
python3 scripts/build_benchmark_tables.py --comparison
pytest -q tests/unit/test_summarize_benchmarks.py tests/unit/test_build_benchmark_tables_t2601.py
npx vitest run tests/unit/bench-quant-3axis-audit.test.ts
```

CI（[`.github/workflows/tests.yml`](../../../.github/workflows/tests.yml)）は `python3 scripts/summarize_benchmarks.py --check` を実行し、`docs/performance.md` とのドリフトを自動検出する。
