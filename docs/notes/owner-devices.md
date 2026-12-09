# ターゲット実機（持ち主の端末）リファレンス

実機検証・最適化の前提となるターゲット端末一覧と、メモリ制限・ブラウザ固有の挙動・検証用 URL パラメータ。

## ターゲット端末一覧

| 端末 | OS / ブラウザ | 優先度・役割 | メモリ・制約・固有の癖 |
|---|---|---|---|
| **Android（Xiaomi 13T Pro）** | Android / Chrome | **最優先ターゲット**（最適化の基準端末） | `deviceMemory` = 8。CPU+GPU 共有物理メモリ（2 重配置は実質 2 倍）。2B 以下は 2 重配置（CPU/GPU 計測選択）、3B 以上は GPU 専用配置（`deviceMemory` 8 の閾値 6.5 GiB）。CPU 帯域は 1 本 12.9〜18.9 GB/s、4 本 27.6〜28.7 GB/s、生成の GPU/CPU 帯域比上限は約 1.39 倍。USB 接続 + `chrome://inspect` でコンソール取得可能。 |
| **PC（Windows + NVIDIA）** | Windows / Chrome | デスクトップ主力・大型モデル（7B〜27B）検証 | 16 GB+ 機で 27B（約 6〜8 GB、OPFS 消費 7〜8 GB）を検証。Direct3D は f32→f16 を **0 方向丸め（toward zero）** にするため、参照比較で最近接丸めと一致しない点に注意。Chrome `timestamp-query` は 65.5 µs 単位に丸められる。 |
| **PC（Firefox / Edge）** | Windows / Firefox, Edge | クロスブラウザ・64-bit WASM 検証 | Firefox は `deviceMemory` を返さない（GPU 単独配置にしない）。Firefox 141〜144 は `Atomics.waitAsync` 未対応のため同期は `Atomics.wait` を使用。OPFS 保存はブラウザごとに独立。 |
| **iPhone** | iOS / Safari | モバイル WebKit・メモリ上限検証 | `deviceMemory` 非公開・4 論理コア・`relaxed SIMD` なし・Apple GPU `max buffer 683 MiB`・`packed int8 dot: yes`・`shader-f16: yes`・`subgroups: none`（2026-12-10 実測: [2026-12-10-iphone-safari.md](benchmarks/2026-12-10-iphone-safari.md)）。タブ上限 2〜3 GB で `GPU: full breakdown`（約 1.24 GB）は Jetsam OOM 強制リロードされるため `?run=quick` を使用（`T907` で自動ガード済み）。Mac Safari「開発」メニューでコンソール取得。 |
| **Mac** | macOS / Safari | デスクトップ WebKit・64-bit WASM 検証 | Safari の 64-bit WASM メモリ対応（4 GiB 超: Qwen3.5 4B・Saluki 27B）および WebGPU 挙動を確認。16 GB 以下機では WebKit メモリ上限に注意。 |
| **Chromebook（ARM）** | ChromeOS / Chrome | 低メモリ（`deviceMemory` 4 候補）・ARM Chrome 検証 | `deviceMemory` が 4 の場合、1.5B〜2B 級で int6 選択や GPU 単独配置の挙動を確認。Chrome 142 以下では 4 GiB 超モデルの 64-bit 挙動に注意。 |

## モデル配置とメモリ境界（実行時ルール）

- **2 重配置 vs GPU 専用配置（`weightsPlace()`）**:
  - `deviceMemory >= 8` では 6.5 GiB まで 2 重配置（プロンプト・生成ともに CPU/GPU を実測して速い方）、超過かつ `gpuOnlyUnfit()` 通過モデルは **GPU 専用**（ステータス行にスレッド数が出ない `prompts and answers on WebGPU`）。
  - `deviceMemory` 非公開端末（Safari・Firefox）および 6-bit モデルは GPU 専用にしない。
  - Gemma 4 E4B は常に GPU 専用、E2B は OPFS 保存可なら 2 重配置（層別埋め込み表 2.6 GB は OPFS 参照）・保存不可なら GPU 専用。
- **WebKit（iOS / macOS Safari）**:
  - 取得中の一時配列で JavaScriptCore が数 GB 積むため、モデルサイズより早く 8 GB 線に達して無言リロードされうる。
  - COEP は `require-corp` を使用（`credentialless` は WebKit で無効）。
- **バックグラウンド・画面消灯**:
  - モバイルで取得中に別アプリ切替・画面消灯すると 30 秒無通信タイムアウト（`got nothing from the network for 30 seconds`）やタブ再読込が起きうるため、GB 級取得は Wi-Fi・充電・画面点灯で実施する。

## 実機検証用 URL パラメータとログ採取

- サイト基点: `https://takano32.github.io/pyodide-llm/`（ベンチマーク: `/benchmark/`）
- 主要フラグ:
  - `?model=<ID>`: モデル直接指定
  - `&threads=1`: CPU 単スレッド強制（GPU をオフにして出力品質を比較する用途。GPU 専用モデルには無効）
  - `?gpuTest=on` / `?gpuTest=only`: ソフトウェア GPU 許可・比較抜きで GPU 強制（実 GPU 端末の診断用）
  - `&without=relaxed`: relaxed SIMD 無効化（8-bit 活性値経路の比較、非 relaxed Safari 再現用）
  - `&bits=8`: 8-bit 強制（3 値モデル等との比較用）
  - `&context=8192`: 長文脈テスト（保存済み 27B の再取得なし起動確認など）
  - `/benchmark/?run=quick`: モバイル安全軽量ベンチマーク（`device`・`cpu`・`gpu` 5 段階・`nextgen` のみ、iPhone Safari 推奨）
- 採取対象: ステータス行、答え下部の tok/s・スレッド数、コンソール（`gpu:`・`threads:`・`memory:` 行）、`/benchmark/` の「Run all」レポート（7,000 字超は要約＋クリップボード全文）。
