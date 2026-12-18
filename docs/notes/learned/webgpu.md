# WebGPU 実装・保守チートシート

WebGPU パイプライン（`src/runtime/gpu/`）・シェーダ（`src/runtime/shaders/`）・計測・モデル配置の現行不変条件のみ（T2925 で現行パス・塊型数・検証コマンドへ照合更新）。

## アーキテクチャと実行境界

- **プロンプト・生成の GPU 化**:
  - プロンプトは `forwardMany`（最大 64 トークン）を GPU Worker へ `postMessage` し、共有メモリの制御語（`GPU_DONE` / `GPU_FAILED` / `GPU_BEAT`）を `Atomics.wait` で待つ（Firefox 互換のため `Atomics.waitAsync` は使わない）。10 秒無応答で CPU フォールバック。
  - 生成は Python `generate()` から `GPU_TOKENS`（4）ステップまとめて `generateMany` へ渡し、`EMBED → 融合層 → 分類器 → SAMPLE` を 1 submit で実行（乱数は Python 側でステップ数分を先行生成）。Gemma 4 の層別埋め込みは 1 ステップずつ CPU が OPFS から行を供給する。
  - GPU 準備は非同期で行い、準備完了前は CPU で進める。`isFallbackAdapter` はテストフラグ（`gpuForce` / `?gpuTest=`）以外では拒否。`requestAdapter` に `powerPreference` は付けない。
  - モデル切替時は `release()` が GPU Worker の `ended`（最大 5 秒）を待ってから次を読む。

## フォーム選択・端末鍵・計測

- **候補選定と保存**: 公開実装（llama.cpp / ONNX Runtime Web / TensorFlow.js）由来の候補を小行列で JS 参照と比較し、`src/runtime/gpu/timing.ts` の `pairedMs()`（n 回と 2n 回の submit 差）または `roundsMs()` で実測選択する。
- **端末鍵（`localStorage` の `gpu:<model>`）**: 4 項目（`matrices` / `attention` / `tokens` / `tokenAttention`）を記憶。新しい鍵を追加するときは既存記憶を壊さず未記録項目だけ再計測する。モデル固有シェーダは `src/runtime/shaders/key.ts` の `deviceKey(adapter, device, own)`（`own`: `"ternary"` | `"blocks"` | `null`）で分離する。
- **時計の抽象化**: `src/runtime/gpu/` 内に `performance.now()` を直書きせず、`m.now` を使う（偽 GPU 時計での単体テスト用）。

## 配置ルール（2 重配置 vs GPU 専用）

- **`weightsPlace()`（`src/runtime/forward/alone.ts`）**: 2 重配置が `deviceMemory` の半分（`deviceMemory == 8` は 6.5 GiB）に収まれば両方配置して CPU/GPU を実測選択（GPU が CPU の 0.95 倍未満なら GPU）。収まらない場合は `gpuOnlyUnfit()` 通過モデルのみ GPU 専用配置（`deviceMemory` 非公開ブラウザや 6-bit は GPU 専用にしない）。
- **GPU 専用の自己検証**: `/benchmark/` の CPU 計測値から見積もった CPU 時間より GPU が遅ければ（0.95 倍以上）CPU で読み直す（`aloneHolds()`）。3 値・1-bit は `benchmark:cpu` の `ternary` 比を掛ける。
- **アラインメント制約**: 束ねるバッファのオフセットは 256 バイト倍数必須。LayerNorm は行列読みに畳めない。

## 数値安全性と精度検証

- **NaN / Inf 検出**: WGSL で `x != x` は最適化で消えうる（lavapipe 等）ため、`SAMPLE`・`SOFTCAP`・DP4A 量子化はビット表現（符号ビット除去後の整数比較・指数ビット確認）で有限性を検査する。非有限の K/V や語彙外 ID は即拒否。
- **f32 → f16 丸め差**: Direct3D（Windows Chrome）と AMD Mesa は 0 方向丸め、SwiftShader/lavapipe は最近接丸め。参照比較では GPU 出力の丸め値をそのまま受け取り、許容隣接値かを別途検査する（`heldHalves` / `heldFloats`）。
- **`tests/gpu/gpu-check.ts` の許容線**: float32 は E16、f16 タイルは H16（`K_HALF` ×3）、DP4A は Q8（プロンプト `K_PACKED` ×5、ステップ `K_PACKED_STEPS` ×3）。8-bit 活性値は微小バグを隠すため、形非依存のバグは float 経路で検出する。

## 特殊量子化・特殊層の GPU 対応

- **3 値 / 1-bit**: DP4A 経路のみ（シェーダ内で packed int8 へ展開）。外れ値列を持つモデルは別加算。`tiledOff()` 等の比較は NaN を通さないよう「閾値以内なら真」で書く。
- **llama.cpp 塊（`SUPERBLOCKS`）**: Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / IQ2_* / IQ3_* / IQ1_* / IQ4_XS の 13 種を `src/runtime/shaders/superblocks.ts` の 1 表で管理（WGSL 生成と JS 参照読みを併置）。IQ 型の符号表は `codebooks` を 1 回だけ GPU へ上げ binding 1 に束縛。**活性値和は float16 に丸めない**（`d·s·Σqx - dmin·m·Σx` の桁落ち防止）。束ねるのは同一詰め方の行列のみ（層ごとに型が違う束は別々に dispatch）。
  - 新しい塊型を追加するとき: `BLOCK_PACKINGS`（`src/runtime/shaders/common.ts`）, `SUPERBLOCKS`（`src/runtime/shaders/superblocks.ts`）, `PACKED.gpu`, `GpuPacking`, `tests/contracts/shaders-catalogue-check.ts`, `tests/kernels/kernel-registry-check.ts`, `tests/make/made_up.py` の `VALUED`, および新規 WGSL 定数を `tests/contracts/device-key-check.ts` の `Q4K_BRANCHES` へ登録。
- **状態を持つ層（Qwen3.5 / LFM2）**: linear 層の状態は `m.limit`（端末最大バインドサイズ、例 128 MiB）単位の束バッファに分割配置。単一層の状態で `m.limit` を超えるモデルは GPU に置かない（`REASONS.aloneState`）。
- **Gemma 3 / 4**: GPU の K/V は全位置保持（CPU 側の窓リングへは 2 箇所書き戻し）。Gemma 4 のプロンプトブロックは自前 K/V を持つ最後の層（`lastKept()`）で止め、共有層は `CachePlace.row` で参照元バッファを読む。層別埋め込み入力は GPU 上（`PER_LAYER_INPUTS`）で計算する（CPU 側 int8 射影渡しは E16 誤差超過）。
- **Sparse MoE / 次世代 WGSL 層**: `src/runtime/gpu/moe.ts`（`prepareMoe` / `moePasses`）が使う MoE シェーダ（`MOE_ROUTER_TOPK` / `moeExpertGateUpShader` / `MOE_EXPERT_DOWN_ACCUM`）は `src/runtime/shaders/engine.ts` の `ENGINE_SHADERS` に登録し `tests/contracts/shaders-catalogue-check.ts` / `tests/contracts/device-key-check.ts` と整合させる。Sparse Attention・Gated Residuals・Ergo Sigmoid MoE の WGSL も同様に単体検証とパリティを維持。

## WGSL・契約検証コマンド

```bash
python3 scripts/build_wgsl.py --check
python3 scripts/validate_wgsl.py
node tests/contracts/shaders-catalogue-check.ts
node tests/contracts/device-key-check.ts
node tests/kernels/kernel-registry-check.ts
```
