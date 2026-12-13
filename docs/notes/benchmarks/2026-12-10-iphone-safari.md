# Pyodide LLM benchmark — iPhone Safari (2026-12-10)

**Run quick (mobile-safe)** · 4 logical cores · site `9edd852` · https://takano32.github.io/pyodide-llm/benchmark/?run=quick

<sub>Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.2 Mobile/15E148 Safari/604.1</sub>

## 実測サマリと環境メタデータ

| 項目 | 実測値 |
|---|---|
| 端末 / OS / ブラウザ | iPhone / iOS 18.7 / Safari 27.2 (WebKit 605.1.15) |
| 論理コア数 | 4 |
| `navigator.deviceMemory` | 非公開 (`not told`) |
| WebAssembly SIMD / relaxed SIMD | SIMD あり / relaxed SIMD なし |
| 64-bit WASM / COI スレッド / OPFS | すべてあり |
| WebGPU Adapter | Apple GPU (`max buffer 683 MiB`, `packed int8 dot: yes`, `shader-f16: yes`, `subgroups: none`) |
| 検証モード | `?run=quick`（`T900` モバイル安全モード、4 セクション: `device`・`cpu`・`gpu`・`nextgen`） |
| ページ起動確認 | `T850` 修正後の `https://takano32.github.io/pyodide-llm/` にて `The model is not ready.` 発生せず正常応答を確認 |

> **モバイルメモリ上限ノート（`T907` の根拠）**: `GPU: full breakdown`（19 段階、`Llama 3.2 1B` フル重み約 1.24 GB 確保）を iPhone Safari（`max buffer 683 MiB`・タブメモリ上限 2〜3 GB）で実行すると WebKit Jetsam によりタブが強制リロードされる。`T907` で低 `maxBufferSize`・`deviceMemory` 非公開時の自動除外ガードを導入した。

## CPU

SIMD kernels, int8, 211 MB/token（Llama 3.2 1B 幅）。

| software threads | ms a token | GB/s | tok/s | 16-tok prefill (ms/tok) | G MAC/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.4 | 25.1 | 119.3 | — | — |
| 4 | 7.9 | 26.5（天井 32.8 GB/s の 81%） | 125.9 | 2.45 | 49.6 |

- **3 値カーネル（1 スレッド・非 relaxed SIMD）**: `matmul_t2` = **`0.518 ms`**（int8 比 `1.2×`、2026-12-03 の `plain.matmul_t2 is not a function` 不具合は `T817` で修正済み・正常完走）。

## GPU

- **Shaders against JavaScript**: 全 30+ WebGPU シェーダ `ok`。
- **1 層デコード（Llama 3.2 1B 幅・68.4 MB）**:
  - 最速: `DP4A, fused (T175), flash_attn_vec`（10 dispatch）= **`3.19 ms`**（`21.4 GB/s`・16 層換算 `51.1 ms` ≈ `19.6 tok/s`・`llama.cpp` 分割比 `2.86×`）
  - アーキテクチャ別 dispatch 増分: Qwen2 `+2` dispatch で `+0.03 ms`、Qwen3 `+3` dispatch で `-0.02 ms`（実質誤差範囲）
- **16 トークン prefill**:
  - 最速: `batched (T135)` = **`3.45 ms/tok`**（71 GFLOPS・4 スレッド CPU `2.45 ms/tok` 比 `0.71×`・熱垂れなし `3.45 → 3.44 ms`）
  - タイル系シェーダ: CPU 比 `0.075×`〜`0.54×`
- **Bridge（`Atomics.wait ↔ Atomics.waitAsync`）**: `615.1 µs/往復`

## Next-gen kernels（GPU ÷ CPU）

| カーネル | GPU (ms) | CPU (ms) | GPU ÷ CPU | 判定（方針 9） |
|---|---:|---:|---:|---|
| MXFP4 decode matvec | 1.02 | 1.74 | **1.71×** | GPU 優位 |
| Ergo Sparse MoE | 1.86 | 2.42 | **1.30×** | GPU 優位 |
| Sparse Attention | — | — | **0.10×** | CPU 優位（`T908` で閾値ルーティング対象） |
| ViT patch + attn | — | — | **0.50×** | CPU 優位（`T908` で閾値ルーティング対象） |

## `2026-12-03-iphone-safari.md` との比較差分

| 指標 | 2026-12-03 (`aa53b74`) | 2026-12-10 (`9edd852`) | 変化・所見 |
|---|---:|---:|---|
| CPU 1 スレッド decode (211 MB) | 79.4 tok/s (12.6 ms, 16.7 GB/s) | **119.3 tok/s** (8.4 ms, 25.1 GB/s) | **+50% 向上** |
| CPU 4 スレッド decode (211 MB) | 80.8 tok/s (12.4 ms, 17.0 GB/s) | **125.9 tok/s** (7.9 ms, 26.5 GB/s) | **+56% 向上**（天井 32.8 GB/s の 81%） |
| CPU 4 スレッド 16-tok prefill | 6.00 ms/tok (20.3 G MAC/s) | **2.45 ms/tok** (49.6 G MAC/s) | **2.45× 高速化** |
| CPU 3 値 `matmul_t2` (1 スレッド) | 失敗 (`plain.matmul_t2` undefined) | **0.518 ms** (int8 比 `1.2×`) | `T817` 修正により正常動作を確認 |
| GPU 1 層 decode (`DP4A, fused, flash_attn_vec`) | 4.50 ms (15.2 GB/s, 16L 72.0 ms) | **3.19 ms** (21.4 GB/s, 16L 51.1 ms) | **+41% 高速化**（`19.6 tok/s` 相当） |
| GPU 16-tok prefill (`batched (T135)`) | 4.10 ms/tok (59 GFLOPS, CPU 比 1.5×) | **3.45 ms/tok** (71 GFLOPS, CPU 比 0.71×) | GPU 自体も 19% 速いが CPU が 2.45× 向上し CPU 優位へ逆転 |
| Next-gen kernels | 未計測 | `MXFP4 1.71×`・`Ergo MoE 1.30×`・`Sparse 0.10×`・`ViT 0.50×` | 初回実機計測完了（`T908` 入力根拠） |

## 保留 GPU 最適化 4 件の見送り確定根拠（`T876.2`）

本実測値に基づき以下の 4 件は [`docs/tasks/wont-do.md`](../../tasks/wont-do.md) にて見送り確定とした。

- **`T566`（状態層読み戻し費用削減）**: Apple Silicon ユニファイドメモリ上で帯域 `21.4〜32.8 GB/s` のため 20 MiB 読み戻しは 4 ステップ毎でも `0.15〜0.23 ms/tok`（16 層デコード `51.1 ms` の `0.5%` 未満）にとどまり 状態整合の複雑化に見合わない。
- **`T551`（1 submit ステップ数・ブロックサイズ動的調整）**: dispatch 増分費用がほぼ 0（`+2` dispatch で `+0.03 ms`）かつ Bridge 往復も `0.615 ms`（`GPU_TOKENS=4` で `0.15 ms/tok` = `0.3%`）のため `GPU_TOKENS=4` / `GPU_BLOCK=64` 固定のまま疎結合を保つのが合理的。
- **`T578`（Q4_K タイル `sum_A` 共有メモリ化）**: iPhone Safari（`subgroups: none`）では全タイル系シェーダ（`0.075×`〜`0.54×`）と `batched`（`0.71×`）のいずれも 4 スレッド CPU（`2.45 ms/tok`）に及ばず 方針 9 により prefill は CPU 経路が使われるため効果が限定的。
- **`T579.2`（`ggml-webgpu` 流 subgroup 削減全面組み直し）**: iPhone Safari が `subgroups: none` のため活かせず 現行 `DP4A` int8（`21.4 GB/s`）と `MXFP4`（CPU 比 `1.71×`）で十分な性能を得ている。主要モバイルブラウザで `subgroups` が標準化された段階で再検討する。

## 鮮度チェック記録（2026-12-14 / `T2917`）

上記 2026-12-10 実測値（site `9edd852`）は履歴記録として原文のまま保持し、現行コードベース・参照先との整合を確認した。

- **比較対象・関連アーカイブ**: [`2026-12-03-iphone-safari.md`](2026-12-03-iphone-safari.md) および機械可読アーカイブ [`2026-12-10-ios-safari-apple-gpu-4c.json`](2026-12-10-ios-safari-apple-gpu-4c.json) の存在を確認済み（集計検証コマンド: `python3 scripts/summarize_benchmarks.py --check`、運用手順は [`README.md`](README.md) を参照）。
- **ベンチマーク実装（`T900` / `T907`）**: `?run=quick` の 4 セクション構成（`device`・`cpu`・`gpu`・`nextgen`）は [`src/benchmark/dom.ts`](../../../src/benchmark/dom.ts) / [`src/benchmark/run.ts`](../../../src/benchmark/run.ts) と一致し、モバイル向け `GPU: full breakdown` 自動除外ガード（`T907`）は [`src/benchmark/tables/gpusection.ts`](../../../src/benchmark/tables/gpusection.ts) にて引き続き有効。
- **ルーティング・見送り記録（`T908` / `T876.2`）**: Sparse Attention / ViT の方針 9 ルーティング実装は [`src/runtime/forward/sparse-attn.ts`](../../../src/runtime/forward/sparse-attn.ts)・[`src/runtime/gpu/extensions.ts`](../../../src/runtime/gpu/extensions.ts)・[`src/runtime/gpu/vision.ts`](../../../src/runtime/gpu/vision.ts) に存在し、`T551`・`T566`・`T578`・`T579.2` の見送り記録も [`docs/tasks/wont-do.md`](../../tasks/wont-do.md) と一致。
