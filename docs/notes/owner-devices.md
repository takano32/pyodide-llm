# ターゲット実機（持ち主の端末）リファレンス

実機検証・最適化の前提となるターゲット端末一覧、自動検証（Playwright / Vitest）と実機専用項目の切り分け、ベンチマークアーカイブ・`deviceKey` 参照、プラットフォーム別の既知制限、および検証用 URL パラメータをまとめる。

ベンチマーク提出手順・JSON スキーマは [benchmarks/README.md](benchmarks/README.md)、横断実測比較表は [docs/performance.md](../performance.md) を参照。

## ターゲット端末一覧

| 端末 | OS / ブラウザ | 優先度・役割 | メモリ・ハードウェア特性・デバッグ接続 |
|---|---|---|---|
| **Android（Xiaomi 13T Pro）** | Android / Chrome | **最優先ターゲット**（最適化の基準端末） | `deviceMemory` = 8。CPU+GPU 共有物理メモリ（2 重配置は実質 2 倍）。2B 以下は 2 重配置（CPU/GPU 計測選択）、3B 以上は GPU 専用配置（`deviceMemory` 8 の閾値 6.5 GiB）。CPU 帯域は 1 本 12.9〜18.9 GB/s、4 本 27.6〜28.7 GB/s、生成の GPU/CPU 帯域比上限は約 1.39 倍。USB 接続 + `chrome://inspect` でコンソール取得可能。 |
| **iPhone SE** | iOS / Safari | モバイル WebKit・狭画面（375×667pt）・メモリ上限検証 | `deviceMemory` 非公開・4 論理コア・`relaxed SIMD` なし・Apple GPU `max buffer 683 MiB`・`packed int8 dot: yes`・`shader-f16: yes`・`subgroups: none`（2026-12-10 実測: [2026-12-10-iphone-safari.md](benchmarks/2026-12-10-iphone-safari.md)）。Mac Safari「開発」メニュー（Web Inspector）でコンソール取得。 |
| **PC（Windows + NVIDIA）** | Windows / Chrome | デスクトップ主力・大型モデル（7B〜27B）検証 | 16 GB+ 機で 27B（約 6〜8 GB、OPFS 消費 7〜8 GB）を検証。ハイブリッド GPU 機では `adapter.adapter` で dGPU 選択を確認。 |
| **PC（Windows Firefox / Edge）** | Windows / Firefox, Edge | クロスブラウザ・64-bit WASM（`memory64`）検証 | Firefox は `deviceMemory` を返さない（GPU 単独配置にしない）。OPFS 保存はブラウザごとに独立。 |
| **Mac** | macOS / Safari | デスクトップ WebKit・Metal WebGPU 検証 | Apple Silicon / Intel の Metal WebGPU 挙動と WebKit メモリ上限を確認。`deviceMemory` 非公開。 |
| **Chromebook（ARM）** | ChromeOS / Chrome | 低メモリ（`deviceMemory` 4 候補）・ARM Chrome 検証 | `deviceMemory` = 4 時の int6 自動選択・2 GiB 配置枠・16 MiB ステージング・狭容量 eMMC の挙動を確認。 |

## 端末別 動作確認マトリクス（自動検証 vs 実機専用）

> **方針**: CI・ローカルの Playwright / Vitest で模擬検証できる契約項目と、物理端末でのみ確定できる項目（実 GPU 帯域・サーマル・IME・実ストレージ・Jetsam/TDR 等）を明確に分離する。実測 JSON が `docs/notes/benchmarks/` に未配置の端末は **実機未採取** として記録し、数値を推測・補完しない。

| 端末 / 環境 | 実測アーカイブ状態 | 自動検証カバー（Playwright / Vitest） | 実機専用項目（Physical-device-only） |
|---|---|---|---|
| **Android（Xiaomi 13T Pro / Chrome）** | 未採取（JSON 未アーカイブ） | `/decide/` Android 8GB モック E2E（[decide-profiles-e2e.ts](../../tests/browser/decide-profiles-e2e.ts)）、`deviceMemory=8` 配置・6.5 GiB 閾値契約（[device-memory-placement-matrix.test.ts](../../tests/unit/device-memory-placement-matrix.test.ts)）、モバイル幅レイアウト（[mobile-overflow.ts](../../tests/browser/mobile-overflow.ts)）、ブラウザ API 互換 32 スイート（`tests/unit/browser-compat-*.test.ts`） | Arm Mali WebGPU 実測（`/benchmark/?run=quick`・通常モード）と JSON 提出、CPU 8 スレッド vs WebGPU 出力一致、Gboard フリック/IME 確定・`visualViewport`、カメラ 12MP+ 添付メモリピーク、長文生成サーマルスロットリング、バックグラウンド 5 分復帰・`device.lost`、実 OPFS クォータ・機内モード完走、`chrome://inspect` 採取 |
| **iPhone SE（iOS 18.7 / Safari 27.2）** | **実測済み**（2026-12-10 `?run=quick` / 2026-12-03 `all`） | `/decide/` iPhone SE 375×667 モック E2E（[decide-profiles-e2e.ts](../../tests/browser/decide-profiles-e2e.ts)）、375×667 アイドル（ヘッダー ≤ 88px・フッター ≤ 110px・チャット ≥ 60%）および 375×300 キーボード展開レイアウト・コントラスト（[mobile-overflow.ts](../../tests/browser/mobile-overflow.ts)）、`?run=quick`・モバイル OOM 自動除外ガード（[gpuplan.ts](../../tests/bench/gpuplan.ts)・[quick-mobile-check.ts](../../tests/bench/quick-mobile-check.ts)） | iOS Safari 実機 `?run=quick` 継続計測（Jetsam 回避）、実日本語ソフトキーボード展開・下部アドレスバー伸縮と `100dvh` / `safe-area-inset-bottom`、HEIC/Live Photo デコード、`MediaRecorder`（`audio/mp4`）録音、低電力モード時の安定性、プライベートブラウジング時の OPFS/Web Locks フォールバック、Mac Web Inspector 採取 |
| **Windows（NVIDIA Chrome / Edge）** | 未採取（JSON 未アーカイブ） | `/decide/` Desktop NVIDIA 16GB モック E2E（[decide-profiles-e2e.ts](../../tests/browser/decide-profiles-e2e.ts)）、パイプラインコンパイル統計（[bench-pipeline-compile.test.ts](../../tests/unit/bench-pipeline-compile.test.ts)）、後半サーマルドリフト検出（[bench-thermal-drift.test.ts](../../tests/unit/bench-thermal-drift.test.ts)）、WebGPU 端末鍵 16 組合せ（[device-key-16-combos-t1070.test.ts](../../tests/unit/device-key-16-combos-t1070.test.ts)） | 実 NVIDIA dGPU での `/benchmark/`・`?gpuFull=1` 計測と JSON 提出、7B〜27B（Qwen3.5 / Saluki 27B / Gemma 4）実機完走、Direct3D 12 f32→f16 0 方向丸め誤差比較、`timestamp-query` 65.5 µs 粒度プロファイル、GPU ドライバ TDR 回避・長時間 4K 生成、DPI 125〜200%・高コントラスト視認性、10 GiB+ ローカル GGUF 読込 |
| **Windows / Linux（Firefox）** | 未採取（JSON 未アーカイブ） | `/decide/` Firefox モック E2E（[decide-profiles-e2e.ts](../../tests/browser/decide-profiles-e2e.ts)）、`memory64` / `SharedArrayBuffer` / `Atomics.wait` / OPFS / Web Locks 互換ユニットテスト（`tests/unit/browser-compat-*.test.ts`） | Playwright 外（通常ブラウザ）での WASM 実行速度計測（Playwright 経由はデバッガ強制で 8〜15× 遅くなる）、wgpu/naga バックエンドでの全 WebGPU シェーダコンパイル、厳格トラッキング防止（ETP）有効時の CDN/HF 取得、実日本語 IME（MS-IME / Mozc）確定動作 |
| **macOS（Safari / Apple Silicon）** | 未採取（JSON 未アーカイブ） | `/decide/` macOS Safari（Apple M3 モック）E2E（[decide-profiles-e2e.ts](../../tests/browser/decide-profiles-e2e.ts)）、`/decide/` 決定論契約（[decide-device-profiles.test.ts](../../tests/unit/decide-device-profiles.test.ts)）、Shadow DOM・Popover・CSS 互換ユニットテスト | Metal WebGPU 実機 `/benchmark/`・`?gpuFull=1` 計測と JSON 提出、Safari `MemoryPressureHandler` 上限手前の実測挙動、7 日間 ITP 対策 OPFS 永続性、VoiceOver スクリーンリーダー操作、トラックパッド横スワイプ履歴戻り防止、Retina 描画品質 |
| **Chromebook（ARM / ChromeOS Chrome）** | 未採取（JSON 未アーカイブ） | `deviceMemory=4`（2 GiB 配置枠・16 MiB ステージング・1.5B GPU 単独配置・3B CPU 退避）契約テスト（[device-memory-placement-matrix.test.ts](../../tests/unit/device-memory-placement-matrix.test.ts)）、`deviceMemory=2` 低メモリフォールバック契約 | ARM ChromeOS 実機 `/benchmark/?run=quick` 計測と JSON 提出、実 `deviceMemory=4` での int6 選択と 1B〜2B メモリピーク実測、タッチ画面＋物理キーボード併用時の `keyboard-open` 誤発動防止、狭容量 eMMC での OPFS クォータ警告とキャッシュ掃除、低帯域 Wi-Fi レジューム |

## ベンチマークアーカイブと `deviceKey` 参照

### 1. ベンチマーク JSON の `deviceKey`（`deviceKeyOf()`）

`/benchmark/` の **Export JSON**（[src/benchmark/tables/export.ts](../../src/benchmark/tables/export.ts) の `deviceKeyOf()`）は `<os>-<browser>-<gpuSlug>-<cores>c[-<memory>gb]` 形式で端末識別子を生成し、`docs/notes/benchmarks/YYYY-MM-DD-<deviceKey>.json` として保管する。

| 端末 | 想定 / 実測 `deviceKey` | 既存アーカイブ |
|---|---|---|
| **iPhone SE（iOS 18.7 / Safari 27.2）** | `ios-safari-apple-gpu-4c`（実測済み） | [2026-12-10 JSON](benchmarks/2026-12-10-ios-safari-apple-gpu-4c.json) / [2026-12-10 レポート](benchmarks/2026-12-10-iphone-safari.md)、[2026-12-03 JSON](benchmarks/2026-12-03-ios-safari-apple-gpu-4c.json) / [2026-12-03 レポート](benchmarks/2026-12-03-iphone-safari.md) |
| **Android（Xiaomi 13T Pro / Chrome）** | `android-chrome-<gpuSlug>-8c-8gb` | 未採取（[benchmarks/README.md](benchmarks/README.md) の Android 手順で採取予定） |
| **Windows（NVIDIA Chrome / Edge）** | `windows-chrome-<gpuSlug>-<cores>c[-<memory>gb]` / `windows-edge-<gpuSlug>-<cores>c[-<memory>gb]` | 未採取（[benchmarks/README.md](benchmarks/README.md) の Windows 手順で採取予定） |
| **Windows / Linux（Firefox）** | `windows-firefox-<gpuSlug>-<cores>c` / `linux-firefox-<gpuSlug>-<cores>c` | 未採取（`deviceMemory` 非公開のため `-<memory>gb` なし） |
| **macOS（Safari）** | `macos-safari-<gpuSlug>-<cores>c` | 未採取（`deviceMemory` 非公開のため `-<memory>gb` なし。[benchmarks/README.md](benchmarks/README.md) の macOS 手順参照） |
| **Chromebook（ARM / ChromeOS Chrome）** | `chromeos-chrome-<gpuSlug>-<cores>c-4gb` | 未採取（まず `/benchmark/?run=quick` で採取） |

新規 JSON 追加後は [scripts/summarize_benchmarks.py](../../scripts/summarize_benchmarks.py) で [docs/performance.md](../performance.md) の比較表を同期・検証する:

```bash
python3 scripts/summarize_benchmarks.py --write
python3 scripts/summarize_benchmarks.py --check
```

### 2. WebGPU パイプライン / シェーダキャッシュの `deviceKey()`

実行時の WebGPU シェーダ・パイプラインキャッシュ鍵（[src/runtime/shaders/key.ts](../../src/runtime/shaders/key.ts) の `deviceKey()`）は `shader-f16`・`subgroups`・`subgroup_id`・`packed_4x8_integer_dot_product` の 4 フラグ（16 通り）とアダプタのベンダー/アーキテクチャ、`own` モード（`null` / `ternary` / `blocks`）を分離する。衝突ゼロおよびワーカー/GPU 側キー対称性は [device-key-16-combos-t1070.test.ts](../../tests/unit/device-key-16-combos-t1070.test.ts) で自動検証されている。

## プラットフォーム別の既知制限（Known Limitations）

### Android（Xiaomi 13T Pro / Chrome）
- **CPU+GPU 共有メモリ**: 2 重配置は実質 2 倍の物理メモリを消費するため、`deviceMemory` = 8 環境では 6.5 GiB を超える 3B+ モデルを GPU 専用配置へ自動切替する。
- **GPU/CPU 帯域比とサーマル**: 生成の GPU/CPU 帯域比上限は約 1.39 倍。長文連続生成時はサーマルスロットリングによる後半ドリフトが発生しうる（`/benchmark/` の `thermalDrift` 警告で検出）。
- **バックグラウンド・画面消灯**: モデル取得中にアプリ切替・画面消灯すると 30 秒無通信タイムアウト（`got nothing from the network for 30 seconds`）や LMK によるタブ再読込が起きうるため、GB 級取得は Wi-Fi・充電・画面点灯で実施する。
- **WebGPU フォールバック**: Vulkan / WebGPU が無効またはソフトウェアアダプタへ落ちた場合は `chrome://gpu` を確認し、実機計測では `adapter.fallback` を記録する。

### iPhone SE（iOS / Safari）
- **Jetsam タブ上限（2〜3 GB）と `maxBufferSize`（683 MiB）**: `GPU: full breakdown`（19 段階、約 1.24 GB）を実行すると WebKit Jetsam で強制リロードされるため、`/benchmark/?run=quick` を使用する（`T907` で低 `maxBufferSize`・`deviceMemory` 非公開時の自動除外ガード済み）。
- **WASM / WebGPU 機能制約**: `navigator.deviceMemory` 非公開（`null`）、WASM `relaxed SIMD` 非対応（8-bit SIMD 経路を使用）、WebGPU `subgroups: none`（タイル系 prefill より 4 スレッド CPU prefill が速く、方針 9 により CPU 経路が選ばれる）。
- **4 GiB 超チェックポイント非対応**: Safari / WebKit は 64-bit WASM（`memory64`）および 4 GiB 超のモデルチェックポイントを拒否する（[docs/performance.md](../performance.md)）。また取得中の一時配列で JavaScriptCore が数 GB 積むため、モデルサイズより早く上限に達して無言リロードされうる。
- **COEP 要件**: `credentialless` は WebKit で無効のため `require-corp` を使用する。
- **録音形式**: `MediaRecorder` は `audio/mp4` 経路となる（Chrome 系の `audio/webm` と異なる）。

### Windows（NVIDIA Chrome / Edge / Firefox）
- **Direct3D 12 の f16 丸め**: Direct3D は f32→f16 を **0 方向丸め（toward zero）** にするため、CPU の最近接丸め参照値と厳密一致しない点に注意。
- **`timestamp-query` 粒度**: Chrome の `timestamp-query` は 65.5 µs 単位に丸められる。
- **ソフトウェアアダプタ / ハイブリッド GPU**: Microsoft Basic Render Driver / SwiftShader へ落ちた場合は `adapter.fallback: true` となり時間計測が省略される。ノート PC は dGPU が選択されたかを `adapter.adapter` で確認する。
- **Firefox 固有の制限**:
  - `navigator.deviceMemory` を返さないため GPU 単独配置にしない。
  - Firefox 141〜144 は `Atomics.waitAsync` 未対応のため同期は `Atomics.wait` を使用する。
  - Playwright 経由の実行はデバッガ強制で WASM がベースラインコンパイラ（8〜15× 低速）になるため、速度計測は必ず通常ブラウザで行う。
  - Web Speech API 非対応のため音声入力はオフライン ASR 代替導線を使用する。
- **OPFS 独立性**: OPFS 保存領域は Chrome / Edge / Firefox ごとに独立する。

### macOS（Safari / Apple Silicon）
- **WebKit メモリ上限と `deviceMemory` 非公開**: `navigator.deviceMemory` は `null`。16 GB 以下機では取得中の一時配列を含めて WebKit のメモリ上限・`MemoryPressureHandler` に達しやすく、無言リロードに注意する。
- **4 GiB 超モデル・`memory64`**: Safari / WebKit では 4 GiB 超チェックポイントの制約（[docs/performance.md](../performance.md)）に注意し、実機では Apple Silicon Metal WebGPU と Safari 版ごとの対応状況を確認する。
- **File System Access API / ITP**: ローカルディレクトリ選択（`showDirectoryPicker`）非対応のため代替ファイル選択導線を使用する。7 日間 ITP による OPFS 揮発対策を前提とする。
- **COEP**: iOS Safari と同じく `require-corp` を使用。

### Chromebook（ARM / ChromeOS Chrome）
- **低メモリ境界（`deviceMemory` = 4）**: 2 重配置枠は 2 GiB・ステージングは 16 MiB に制限され、1.5B〜2B 級で int6 選択や GPU 単独配置へ遷移し、3B+ は CPU 退避またはメモリ警告対象となる（[device-memory-placement-matrix.test.ts](../../tests/unit/device-memory-placement-matrix.test.ts)）。
- **Chrome 142 以下の 4 GiB 超モデル**: Chrome 142 以下では 4 GiB 超モデルの 64-bit WASM 挙動に注意する。
- **狭容量 eMMC**: OPFS クォータ上限に達しやすいため、大型モデル保存時はクォータ警告とキャッシュ掃除を前提とする。
- **2-in-1 入力切替**: タッチ画面＋物理キーボード併用環境ではソフトキーボード判定（`keyboard-open`）の誤発動に注意する。

## モデル配置とメモリ境界（実行時ルール）

- **2 重配置 vs GPU 専用配置（[src/runtime/forward/alone.ts](../../src/runtime/forward/alone.ts) の `weightsPlace()` / `gpuOnlyUnfit()`）**:
  - `deviceMemory >= 8` では 6.5 GiB まで 2 重配置（プロンプト・生成ともに CPU/GPU を実測して速い方）、超過かつ `gpuOnlyUnfit()` 通過モデルは **GPU 専用**（ステータス行にスレッド数が出ない `prompts and answers on WebGPU`）。
  - `deviceMemory = 4` では 2 GiB 配置枠・16 MiB ステージング、`deviceMemory = 2` では 1 GiB 配置枠・16 MiB ステージング・OPFS 非対応時インメモリ上限 256 MiB（[device-memory-placement-matrix.test.ts](../../tests/unit/device-memory-placement-matrix.test.ts)）。
  - `deviceMemory` 非公開端末（Safari・Firefox）および 6-bit モデルは GPU 専用にしない。
  - Gemma 4 E4B は常に GPU 専用、E2B は OPFS 保存可なら 2 重配置（層別埋め込み表 2.6 GB は OPFS 参照）・保存不可なら GPU 専用。
- **WebKit（iOS / macOS Safari）**:
  - 取得中の一時配列で JavaScriptCore が数 GB 積むため、モデルサイズより早く上限に達して無言リロードされうる。
  - COEP は `require-corp` を使用（`credentialless` は WebKit で無効）。
- **バックグラウンド・画面消灯**:
  - モバイルで取得中に別アプリ切替・画面消灯すると 30 秒無通信タイムアウト（`got nothing from the network for 30 seconds`）やタブ再読込が起きうるため、GB 級取得は Wi-Fi・充電・画面点灯で実施する。

## 実機検証用 URL パラメータとログ採取

- サイト基点: `https://takano32.github.io/pyodide-llm/`（ベンチマーク: `/benchmark/`、端末診断: `/decide/`）
- 主要フラグ:
  - `?model=<ID>`: モデル直接指定
  - `&threads=1`: CPU 単スレッド強制（GPU をオフにして出力品質を比較する用途。GPU 専用モデルには無効）
  - `?gpuTest=on` / `?gpuTest=only`: ソフトウェア GPU 許可・比較抜きで GPU 強制（実 GPU 端末の診断用）
  - `&without=relaxed`: relaxed SIMD 無効化（8-bit 活性値経路の比較、非 relaxed Safari 再現用）
  - `&bits=8` / `&bits=6`: 量子化ビット幅強制（3 値・6-bit モデル等との比較用）
  - `&context=8192`: 長文脈テスト（保存済み 27B の再取得なし起動確認など）
  - `/benchmark/?run=quick`: モバイル安全軽量ベンチマーク（`device`・`cpu`・`gpu` 3 段階〔`check`・`layer`・`prompt` 16 トークン〕・`nextgen` のみ、約 15 MB GPU RAM。通常 `/benchmark/` は `gpu` 5 段階。iPhone SE Safari・Chromebook・Android 初回計測推奨）
  - `/benchmark/?gpuFull=1`: デスクトップ向け全 GPU マイクロベンチマーク（帯域・トークン・レイヤ内訳・3 値重み等）
- 採取対象:
  - ステータス行、答え下部の tok/s・スレッド数・実行モードヒント、コンソール（`gpu:`・`threads:`・`memory:` 行）
  - `/benchmark/` の **Export JSON**（`schemaVersion: 1`、`pipelineCompile` 統計・`thermalDrift` 警告を含む）および「Run all」レポート（7,000 字超は要約＋クリップボード全文）
  - デバッグ接続: Android は USB + `chrome://inspect`（GPU 状態は `chrome://gpu`）、iPhone / macOS は Safari「開発」メニュー（Web Inspector）
