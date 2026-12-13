# モバイル最適化設計ガイド

iPhone SE（375×667pt / iOS Safari）および Android 8GB（Xiaomi 13T Pro / Chrome）を中心としたモバイル端末で、狭画面レイアウト・共有メモリ上限・サーマルスロットリング・OPFS ストレージ制約を安全に乗り切るための設計と実装箇所をまとめる。端末ごとの実測状態と既知制限は [`docs/notes/owner-devices.md`](../owner-devices.md) を参照。

## 1. iPhone SE（375px）レイアウト・ビューポート・長会話ウィンドウ化

### 狭画面レイアウトとセーフエリア（[`src/styles/chat/mobile.css`](../../../src/styles/chat/mobile.css)）

- **コンパクト 2 段ヘッダー（`@media (max-width: 640px)`）**: 装飾要素（`.github-corner`・`.ribbon`・`.badge`・`.open-folder-btn`）を非表示にし、`header .models` を 2 段目（`flex: 1 0 100%`）へ折り返してモデルピッカー幅を確保する。
- **タッチ目標サイズ**: ヘッダーボタン・ブランチ切替・添付チップ削除ボタンは最小 `36×36px`、添付シート（`#attach-sheet`）の主要アクションボタン（`.attach-action-btn`）は最小 `44px` を維持する。
- **動的ビューポート高さ**: `body` は `height: var(--app-height, 100dvh); overflow: hidden;`、`#chat` は `min-height: 0; overscroll-behavior: contain;` とし、iOS Safari のアドレスバー伸縮によるページ全体スクロールを防ぐ。
- **ソフトキーボード展開時の極小化（`body.keyboard-open` / `max-height: 440px`）**: ヘッダー上段（`.brand`・`.history-host`・`.lang-toggle`）およびフッター補助バー（`#status`・`#branch-bar`・`#rag-bar`・`#audio-attach-bar`・`#vision`・`#context-meter` 等）を一時的に非表示にし、`#prompt` の `max-height` を `52px` に抑えて `#chat` の 0px 潰れを防ぐ。
- **横向き短画面と PWA 対応**: `body.landscape-compact` / `@media (orientation: landscape) and (max-height: 500px)` で 667×375 等の横向き表示を `keyboard-open` と誤判定せず `env(safe-area-inset-left/right)` を適用する。`@media (display-mode: standalone)` では PWA スタンドアロン表示向けに `overscroll-behavior: none` と `touch-action: pan-y` を設定する。

### ビューポート・キーボード同期とスクロール制御（[`src/page/mobile-ui.ts`](../../../src/page/mobile-ui.ts)）

- `computeViewportKeyboardState()` / `mountViewportKeyboardUI()`: Android Chrome（`interactive-widget=resizes-content`）と iOS Safari（`window.visualViewport`）の挙動差を吸収し、`--app-height`・`keyboard-open`・`landscape-compact` を `requestAnimationFrame` で集約更新する。画面回転時は `computeScrollAnchorRatio()` / `restoreScrollTopFromRatio()` で `#chat` の読了位置を保持する。
- `mountAttachSheetUI()`: ネイティブ Popover API 非対応環境では `data-popover-fallback="true"` へフォールバックし、`visualViewport` の resize/scroll に追従してシート位置を再計算する。
- `mountChatScrollFollowUI()` / `shouldIgnoreRapidStopTap()`: 最下部から `AUTO_SCROLL_BOTTOM_THRESHOLD_PX = 40` px 以内で自動追従、`SCROLL_TO_BOTTOM_SHOW_THRESHOLD_PX = 120` px 以上離れると最下部復帰ボタンを表示する。停止ボタンは `STOP_TAP_GUARD_MS = 350` ms で誤連打を抑制する。

### 長会話の DOM ウィンドウ化（[`src/page/chat-windowing.ts`](../../../src/page/chat-windowing.ts)）

100 ターン超の会話でモバイル Safari / Chrome のレイアウト負荷とメモリ増加を抑えるため、古いターンを折りたたむ純粋計算ヘルパーを備える。

| パラメータ（`DEFAULT_WINDOW_CONFIG`） | 既定値 | 役割 |
|---|---|---|
| `foldThreshold` | `40` | このターン数を超えると過去ターン折りたたみを有効化 |
| `keepRecent` | `24` | 常に DOM 展開を維持する直近ターン数 |
| `expandStep` | `20` | 「古い履歴を展開」操作ごとの追加展開ターン数 |
| `avgNodesPerTurn` / `placeholderNodes` | `18` / `4` | `measureWindowingBudget()` による DOM 削減率見積もり係数 |

## 2. Android 8GB メモリ予算とモデル配置戦略

### メモリ見積もりと事前警告（[`src/models/memory.ts`](../../../src/models/memory.ts)）

- **基盤マージン**: Pyodide・NumPy・エンジン常駐ヒープとして `PAGE_MEMORY = 300 MB`（`300e6`）を常にモデルサイズへ加算して判定する。
- **`navigator.deviceMemory` 上限の扱い**: Chromium 系は `DEVICE_MEMORY_CAP = 8` で頭打ちになる。`fits()` / `memoryWarning()` は `deviceMemory < 8` の端末では申告容量の半分（例: 4 GB 機なら 2 GiB）を安全上限、`deviceMemory >= 8` では 8 GiB を基準に警告を出す。
- **低メモリ機の自動 int6 圧縮（`weightsFor()`）**: `deviceMemory < 8` で int8 変換後サイズ + `PAGE_MEMORY` が半量枠を超える場合、自動で `int6`（`SIX_OF_EIGHT = 7/9`）を選択する。
- **WebGPU バッファ上限とメモリ階層**: `MEMORY_TIERS_GB = [4, 8, 16]` で推奨階層を分類し、`exceedsMaxBuffer()` でアダプタの `maxBufferSize`（iPhone Safari は `MOBILE_MAX_BUFFER_BYTES = 683 MiB`）超過を事前検出する。

### 2 重配置 vs GPU 専用配置（[`src/runtime/forward/alone.ts`](../../../src/runtime/forward/alone.ts)）

| 端末プロファイル | `weightsPlace()` の配置方針 | 備考 |
|---|---|---|
| **Android 8GB（`deviceMemory = 8`）** | 6.5 GiB 以下（2B 級まで）は CPU+GPU 2 重配置で速い方を実測選択。6.5 GiB 超（3B+ 級）かつ適格モデルは **GPU 専用配置** へ切替 | CPU+GPU 共有物理メモリのため 2 重配置は実質 2 倍消費になる点を回避 |
| **低メモリ機（`deviceMemory = 4` / `2`）** | `4`: 2 GiB 配置枠・16 MiB ステージング / `2`: 1 GiB 配置枠・OPFS 不可時インメモリ上限 256 MiB | ARM Chromebook 等での OOM・タブ強制終了を防止 |
| **iOS / macOS Safari・Firefox** | `deviceMemory` 非公開のため GPU 専用配置にしない | Safari は `memory64` 非対応（4 GiB 超不可）かつ iOS Jetsam 上限（2〜3 GB）に注意。`/benchmark/?run=quick` を使用 |

## 3. サーマルスロットリング検知と WebGPU バックオフ

### 適応的サーマル制御（[`src/python/engine/thermal.py`](../../../src/python/engine/thermal.py) / [`src/page/thermal-badge.ts`](../../../src/page/thermal-badge.ts)）

長文生成時の SoC 発熱による急激な速度低下とバッテリ消耗を抑えるため、`ThermalController` がトークン生成スループット（tok/s）の移動平均を監視する。

- **検知条件**: 初期定常ベースライン（既定 `baseline_window = 6`）に対する直近移動平均（`window = 8`）の比 `ratio` が `throttle_ratio = 0.65` 未満の状態が `sustain_steps = 3` 連続すると `state = "throttled"` へ遷移する。
- **負荷軽減と段階復帰**: スロットル時はスレッド数（`initial_threads = 4` → `min_threads = 1`）とバッチサイズ（`initial_batch = 64` → `min_batch = 16`）を段階的に下げ、`ratio >= recover_ratio (0.82)` が継続すると `"recovering"` を経て徐々に復帰する。
- **UI 通知**: `updateThermalBadgeElement()` が `#thermal-badge` に控えめな状態ラベル（`Thermal throttle: reduced load (NT / BM)` / `Thermal recovering (...)`）を表示する（`nominal` 時は非表示）。
- **ベンチマーク記録**: `/benchmark/` の JSON エクスポート（[`src/benchmark/tables/export.ts`](../../../src/benchmark/tables/export.ts)）では `evaluateThermalDrift()` により後半ドリフトを `thermalDrift` として記録する。

### WebGPU `device.lost` 復旧と CPU フォールバック

モバイルのバックグラウンド切替・サーマル保護・TDR で発生する WebGPU `device.lost` に対し、[`src/runtime/forward/gpu-recovery.ts`](../../../src/runtime/forward/gpu-recovery.ts)・[`src/python/engine/forward_plan.py`](../../../src/python/engine/forward_plan.py)・[`src/runtime/forward/gpuside.ts`](../../../src/runtime/forward/gpuside.ts) が有界復旧を行う。

1. `device.lost` 発火時に待機中の同期 GPU ウェイトを即座に失敗解除する（デッドロック防止）。
2. `GPU_RECOVERY_MAX_RETRIES = 2` の上限内でアダプタ再取得と重み・KV バッファ再構築を試行する。
3. 上限超過または再取得失敗時は CPU 推論経路へフォールバックし、リカバリ導線を表示する。

## 4. OPFS クォータ管理・キャッシュ保全・レジューム

### ストレージ構造とロック管理（[`src/runtime/kept/opfs.ts`](../../../src/runtime/kept/opfs.ts)）

- **原子的な保存構造**: 変換済みモデルは OPFS の `converted-v1/<model>/` 配下に `model.bin`・`tokenizer.bin`・`manifest.json` として保存し、`manifest.json` を最後に書き込むことで不完全キャッシュを判別する。`OpfsManifestCache` により一覧走査の O(N) コストを削減する。
- **`SyncAccessHandle` リーク防止**: すべての同期ハンドルを `openSyncHandles` で追跡し、終了時に `closeAllOpenSyncHandles()` で確実に閉じる（Safari / Firefox での `NoModificationAllowedError` / `InvalidStateError` ロック競合を回避）。

### クォータ超過時のロールバックと LRU 削除提案

- **統一エラー分類（`isQuotaExceededError()`）**: `QuotaExceededError` に加え、空き容量不足時の短縮書き込み（`only part of a write`）やディスク満杯エラーを統一的に検知する。
- **ロールバックと継続実行**: 書き込み中にクォータ超過した場合は不完全ファイルを `truncate` + `removeEntry` で回収し、そのセッション自体はインメモリで継続実行する。
- **ユーザー向け LRU 提案（`formatQuotaEvictionSuggestion()` / `storageRefusedMessage()`）**: 既存キャッシュから古いモデル（最大 3 件＋残数）を解放候補として提示する。

### 途中レジュームと孤立キャッシュ修復（[`src/page/opfs-repair.ts`](../../../src/page/opfs-repair.ts)）

- **30 日間レジューム（`progress.json`）**: ピン留めされたリビジョンでは `progress.json` に進捗を記録し、`validatePartialProgress()` で 4 GiB 超の 64-bit サイズ整合を検証した上で途中再開する（`RESUME_MAX_AGE_MS = 30 日` で自動失効）。
- **孤立キャッシュ GC と UI 修復**: `src/page/opfs-repair.ts` が不完全・孤立エントリの掃除および `#opfs-repair-btn` / `#opfs-refetch-btn` による再取得導線を提供する。
- **プラットフォーム固有の前提**: プライベートブラウジング時は `opfsOpens()` が `false` となり保存をスキップする。iOS / macOS Safari では 7 日間 ITP による OPFS 揮発を前提に再取得可能な設計としている。

## 関連検証コマンド

```bash
# 375px / キーボード展開レイアウト・コントラスト・メモリ配置・OPFS・サーマル関連の自動テスト
npx vitest run \
  tests/unit/device-memory-placement-matrix.test.ts \
  tests/unit/bench-thermal-drift.test.ts
pytest -q tests/unit/test_docs_links.py
```

実機ベンチマークの採取手順は [`docs/notes/benchmarks/README.md`](../benchmarks/README.md) を参照。
