# CPU カーネル・メモリ・サンプリング チートシート

WASM SIMD カーネル（`kernels/`）・スレッド・メモリ見積もり・サンプリングの現行不変条件（T2921 で現行ファイルパス・ビルド手順と照合・最新化）。

## CPU カーネル設計ルール

- **帯域律速**: 1 トークン生成は DRAM 帯域の壁（`matmul_q8r` が読み出し上限の 97% に達する）。プロンプトは 4 行 × 4 トークンタイル（`matmul_q8r_tile`）で計算律速側を詰める（実装: `kernels/relaxed/int8.ts`・`kernels/kernel/matmul.ts`、計測定義: `src/runtime/jobs.ts`・`src/runtime/benchmark/sections-kernels.ts`）。
- **計測はターゲット arm64 で決める**: x86-64 で速い形が arm64 で 0.55〜0.6 倍になることがある。必ず x86-64 と arm64 の両方で測り、arm64 を基準にする。
- **上限ループと最適化防止**: `kernels/ceilings.ts`・`kernels/ceilings_relaxed.ts` は戻り値を捨てない検算付きにし、ループ定数は引数から渡す（即値だと V8 が毎回 splat を生成し、同一引数の積は Binaryen が畳む）。
- **端数テスト**: 4 要素単位ループと残り経路は、余り 0〜3 すべてを通る幅でテストする。ビット一致を謳う変更は `--exact` で検証する（例: `node tests/kernels/attention-compare.ts FETCH_HEAD --exact`、`tests/page/page-27b.ts --exact`）。
- **位置 0 は非丸め（`matmul_q8f`）**: int8 層の最初のトークン（位置 0）は活性値を量子化せず float32 のまま掛ける。後ろの全位置が参照する K/V・状態の系統誤差を防ぐため。
- **3 値（`ternary`）**: 128 値ごとに 32 バイト（2-bit、PQ2_0 順）＋ float16 スケール（`kernels/ternary.ts`）。変換で丸めない（0/±scale 外や float16 表現不可スケールは拒否）。カーネルは 2-bit を展開せず活性値を 1 トークン 1 回 `interleave`（`kernels/kernel/matmul.ts`）し、スケールは 4 グループまとめて `halves4`（`kernels/kernel/halves.ts`）で展開する。

## スレッドとメモリ

- **スレッド分割**: 行列積は行をスレッドあたり 2 塊以上に刻んで取り合う（big.LITTLE の偏り耐性、`src/runtime/forward/threads.ts`）。10 秒無応答で取りまとめ役が自前リトライし 1 スレッドへ縮退。状態を読んで書く段は読み書き領域を分ける。
- **`WebAssembly.Memory` 再利用**: `src/runtime/worker/pool.ts` の `pooledWeights()` で使い回す（Chromium は 1 ページ 3 個目で失敗）。最初から 4 GB 最大で作らない（モバイルで Pyodide 予約と衝突して固まる）。
- **KV キャッシュの型**: `src/runtime/forward/memory.ts` の `footprint()` の 1 箇所で決定（共有かつ非 GQA は float16、GQA は広げコストが大きく float32 優先、ただし 32-bit/16 GiB 上限に収まらない場合や 64-bit 必須モデルは float16）。KV は 256 位置から倍々に `grow()`（`src/runtime/gpu/block.ts`）で拡張する。

## サンプリング不変条件

- **3 実装一致**: WASM カーネル（`kernels/kernel/sample.ts` の `sample` / `penalize`）・NumPy（`src/python/engine/sampler.py`・`sampler_cpu.py`・`sampler_processors.py`）・JS 模型（`tests/lib/likecpu.ts` の `walkLikeCpu`）は完全に同一仕様（`tests/smoke/kernels.ts`・`tests/smoke/options.ts` が検査）。
- **適用順と境界**: `top-k → top-p → min-p`。`top-p` 閾値は最大確率で下限を抑える。`presence penalty` / `repetition penalty` は生成済み直近 64 語（`REPETITION_WINDOW = 64`）のみ対象（プロンプト除外）。
- **同率タイブレーク**: 同じ確率の語は**添字の小さい方**を先にする。
- **非有限 logits**: 最大 logit が非有限なら引かずにエラー停止（カーネル `-1` → Python `src/python/engine/sampler_processors.py` の `ValueError(NOT_FINITE)`）。

## ビルド・検証コマンド

```bash
make kernels  # python3 kernels/build.py src/runtime/built (-> src/runtime/built/simdkernel.so)
node tests/kernels/attention-compare.ts FETCH_HEAD --exact
```
