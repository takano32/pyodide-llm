# WebGPU トラブルシューティングガイド（Metal / D3D12 / Vulkan / Mali / Adreno 差異）

本リポジトリの WebGPU 推論経路（`src/runtime/gpu/`・`src/runtime/shaders/`）におけるアダプタ上限、機能フォールバック、バックエンド／GPU 固有の差異、および切り分け手順をまとめた実務ガイドです（T2970）。

## 1. まず確認すべきアダプタ上限と機能フォールバック

`src/runtime/gpu/device.ts` の `openDevice()` / `selectDeviceRequest()` / `evaluateAdapterEligibility()` は初期化時に以下を検査・要求します。

- **要求機能（`requiredFeatures`）**: アダプタが対応している場合のみ `shader-f16` と `subgroups` を要求します。非対応アダプタでは機能要求を省略し、自動的に float32 経路・非 subgroup（ワークグループ共有メモリリダクション）経路へフォールバックします。
- **DP4A（`packed`）必須モデル**: 3 値（`ternary`）や Q4_K 等のブロック量子化（`PACKINGS[packing].dot`）は WGSL DP4A を前提とするため、`features.packed` が無い端末では `evaluateAdapterEligibility()` が GPU 利用を見送り CPU 経路へフォールバックします。
- **要求上限（`requiredLimits`）と単一バッファ上限**:
  - `maxStorageBufferBindingSize` / `maxBufferSize` / `maxComputeWorkgroupStorageSize` / `maxComputeInvocationsPerWorkgroup` / `maxComputeWorkgroupSizeX` をアダプタ上限値で要求します。
  - 実行時の単一バインド上限は `limit = Math.min(maxStorageBufferBindingSize, maxBufferSize)` です。これを超える大きな行列は分割配置され、状態を持つ層（Qwen3.5 / LFM2）は `limit` 単位で束バッファへ分割します（単一層が `limit` を超える場合は `REASONS.aloneState` で CPU へ退避）。
- **ソフトウェアフォールバック拒否**: `isFallbackAdapter`（SwiftShader / lavapipe 等）はシェーダコンパイルだけで 2〜4 分かかり CPU カーネルより遅いため、テストフラグ（`gpuForce` / `?gpuTest=`）指定時以外は自動拒否されます。
- **応答タイムアウト・速度自己検証**:
  - GPU Worker との同期は Firefox 互換のため `Atomics.wait`（`GPU_DONE` / `GPU_FAILED` / `GPU_BEAT`）を使用し、10 秒無応答で CPU へフォールバックします。
  - 2 重配置時・GPU 専用配置時ともに実測で CPU の 0.95 倍未満に短縮できない場合は自動的に CPU 経路へ切り替えます（`src/runtime/forward/alone.ts` の `weightsPlace()` / `aloneHolds()`）。

## 2. バックエンド・GPU ベンダ別の差異と注意点

| 環境 / GPU | 主な挙動・制限 | よくある症状と対処 |
|---|---|---|
| **Metal（macOS / iOS Safari）** | iPhone Safari では WebGPU `maxBufferSize` 上限が **683 MiB**（`src/models/memory.ts` の `MOBILE_MAX_BUFFER_BYTES`）。`deviceMemory` 非公開のため GPU 専用配置は抑止される。 | 1 GB 超モデルで `exceedsMaxBuffer` 警告や `out-of-memory` が発生 → モデルピッカーの軽量候補（iPhone SE 向け 2-bit / 4-bit モデル）を選択するか CPU 経路を使用。 |
| **D3D12（Windows Chrome / Edge）** | `f32 → f16` 変換が **0 方向丸め（round-toward-zero）** になる。サブグループ対応はドライバ世代に依存。 | 参照比較で末尾 1 ULP 差が出ても異常ではない（`heldHalves` / `heldFloats` で隣接値を許容）。TDR（ドライバ応答タイムアウト）で `device.lost` が出る場合はプロンプト長やモデルサイズを下げる。 |
| **Vulkan（Linux / Windows / Android Chrome）** | AMD Mesa（RADV）は `f32 → f16` が 0 方向丸め。lavapipe / SwiftShader は最近接丸めかつ WGSL の `x != x` が最適化で消えうる。 | NaN/Inf 検査はビット比較で実装済み（`SAMPLE` / `SOFTCAP` / DP4A）。Linux で `isFallbackAdapter`（lavapipe）に落ちる場合はブラウザのハードウェア Vulkan 有効化（`--enable-unsafe-webgpu` 等）を確認。 |
| **ARM Mali / Immortalis（Android）** | `maxStorageBufferBindingSize`（例: 128 MiB〜512 MiB）と `maxComputeWorkgroupStorageSize` がデスクトップより狭い。帯域制約が強く 2 重配置時にメモリ圧迫しやすい。 | 大容量モデルで OOM や GPU 速度逆転 → `/benchmark/` で CPU/GPU 速度を確認し、キャッシュ不整合が疑われる場合は `localStorage` の `gpu:<model>` を削除してフォーム再選定を行う。 |
| **Qualcomm Adreno（Android）** | ドライバ世代により `subgroups` や `shader-f16` の有無・ワークグループ上限が分かれる。256 バイト境界アラインメント違反や未初期化バッファに厳しい。 | パイプライン作成エラー（`validation` エラースコープ）が出る場合は `src/page/diagnostics.ts` の `recentErrors` と `webgpu.features` を採取し、`?gpu=0`（CPU 強制）で再現を切り分ける。 |

## 3. 症状別の切り分け手順

1. **環境診断サマリを採取する（`src/page/diagnostics.ts`）**
   - ページの診断パネルから **Environment Diagnostics Summary**（JSON / Markdown コピー）を取得し、以下を確認します。
     - `webgpu.available` / `webgpu.adapter` / `webgpu.features`（`shader-f16`, `subgroups` の有無）
     - `webgpu.maxBufferSizeMiB`（683 MiB 等のモバイル上限に当たっていないか）
     - `coi.crossOriginIsolated` / `coi.sharedArrayBuffer`（マルチスレッド・GPU Worker 同期に必要）
     - `recentErrors`（`out-of-memory` / `validation` / `the GPU was lost` の履歴）
2. **層別異常（NaN / Inf）の有無を確認する**
   - 出力が崩れる・停止する場合は `DiagnosticsReport.layers`（`nan_count` / `inf_count` / `has_anomaly`）を確認し、非有限 logits や f16 オーバーフローが GPU 経路固有かを CPU 経路と比較して切り分けます。
3. **端末記憶キャッシュ（`gpu:<model>`）をリセットする**
   - ドライバ更新やブラウザ更新後に性能低下・不正フォーム選択が起きる場合は、`localStorage` の `gpu:<model>`（`src/runtime/shaders/key.ts` の `deviceKey()` で管理）をクリアして再計測させます。
4. **ローカル WGSL・契約検証を実行する**
   - シェーダや量子化パッキングの変更後にエラーが出る場合は、以下の検証コマンドを順に実行して構文・カタログ・端末鍵の不整合を検出します。

```bash
python3 scripts/build_wgsl.py --check
python3 scripts/validate_wgsl.py
node tests/contracts/shaders-catalogue-check.ts
node tests/contracts/device-key-check.ts
node tests/kernels/kernel-registry-check.ts
```
