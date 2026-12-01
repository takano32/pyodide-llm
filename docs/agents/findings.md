# 実装判断に効く確定仕様・境界条件

過去の実測詳細やモデル個別の調査ログは [docs/notes/archive/findings-2026-12-01.md](../notes/archive/findings-2026-12-01.md) および [docs/notes/learned/](../notes/README.md) を参照。

## 量子化・数値・メモリ

- **重み量子化の選択**: 小型モデルでは int8 が最速かつ原本と品質同等。6 ビット（`int6`）は int8 がメモリに入らない場合のみ自動選択（`weightsFor()` / `automaticBits()`）。
- **位置 0 は活性値を丸めない**: BOS（位置 0）は全位置に共通誤差を波及させるため、`matmul_q8f` で float32 のまま掛ける。
- **3 値・1 ビット変換**: 丸めず、表現できない値は拒否する。
- **Gemma 2 attention cap**: 既存 `attention` カーネルを汚さず専用 export（`attention_capped` 等）に分け、GPU シェーダには入れない（端末鍵維持）。
- **KV キャッシュ**: 256 から倍々で拡張。型判定は `footprint()` の 1 か所。64 ビットメモリ上限は 16 GiB（超過モデルは `pastWide()` で取得前に拒否）。
- **`WebAssembly.Memory` 再利用**: モデルごとに新規作成せず `pooledWeights()` で使い回す（Chromium の上限対策）。
- **`navigator.deviceMemory`**: 未提供ブラウザは 4 GB 扱い、`>= 8` を 8 GB 以上と判定する。
- **OPFS 保存名**: `keptName()` は取り込み元から生成しモデル ID に依存させない。古い版の保存は `replaced()` が削除する。

## HF 変換・GGUF・トークナイザ

- **BOS・chat_template 規約**: テンプレートを描けるモデルは本物の `apply_chat_template` と同じトークン ID 列を送る。jinja2 は transformers と同等の環境で描画する。
- **GGUF 追加手順**: 追加前に必ず `tests/gguf_check.py tensors` を実ファイルごとに通す。語彙・config・書式は原本リポジトリ（`hf.vocabulary`）、重みのみ GGUF から読む。
- **config 上書き許可**: `hf.vocabulary.overrides` で許す鍵は `convert/conduct.py` の `OVERRIDES` のみ。
- **Unicode 正規化**: `tokenizer.json` の NFC/NFKC は tokenizers 本物（Unicode 9.0 相当の差分表）に合わせる。
- **トークナイザ境界**: 語彙外の生バイトは落とす。`unknown` 語片はデコードしない。`bpe` の結合閾値は `-1e10` を維持する（sentencepiece 互換）。追加トークン（special でないものも含む）は前分割前に最長一致で切り出す。
- **変換 transform**: `convert/plan.py` の `TRANSFORMS` 登録名以外は拒否する。
- **RoPE yarn**: cos/sin に `0.1 * ln(factor) + 1` を掛ける（`rope_magnitude()`）。

## WebGPU・スレッド・`/benchmark/`

- **GPU 判定とフォールバック**: `isFallbackAdapter` は本番で拒否（`?gpuTest=` のみ許可）。`requestAdapter` に `powerPreference` を付けない。次モデル読み込み前に GPU Worker の `release()` 完了を待つ。
- **有限値判定**: 浮動小数比較（`x != x`）を使わず指数ビットを整数検査する（`finite_f16` / `stagingFinite()`）。
- **float16 丸め検証**: GPU の丸め方向は端末依存のため、参照側で決め打ちせず許容隣接値で検証する。
- **スレッド構成**: 取りまとめ役を Pyodide のメインスレッドに置かない。状態を読み書きする段は読み領域と書き領域を分ける。64 ビット環境でも仕事表は `float64` を使う。
- **`/benchmark/` 制約**: ロジックは `src/benchmark/` に分離。報告 URL は 7,000 文字以内。異常表示には `WRONG` / `failed` / `unsteady` / `skipped` を含める。`deviceMemory` 非公開端末では NumPy ラウンドを飛ばす。
