# 量子化形式選択ガイド（`f16` / `int8` / `int6` / `Q6_K` / `Q4_K` / `IQ` / `ternary` / `binary` / `MXFP4`）

`pyodide-llm` が対応する量子化形式のビット幅・メモリ消費・CPU (WASM SIMD) / WebGPU 対応状況・品質トレードオフ、および端末別・用途別の選択基準と CLI 手順をまとめる。

---

## 1. 対応量子化形式の一覧と仕様比較

実効ビット幅（bpw: bits per weight）は重み本体＋グループスケール／ブロックヘッダを含む 1 パラメータあたりの格納サイズから算出している（実装根拠: `src/python/engine/dtypes.py`・`src/python/engine/packing.py`・`src/python/convert/mxfp4.py`・`src/runtime/shaders/common.ts`・`src/runtime/gpu/weights.ts`）。

| 形式 | 区分 | グループ / ブロック構造 | 実効 bpw | 1B パラメータ目安 | CPU (WASM SIMD) | WebGPU | 主な用途・特徴 |
|---|---|---|---|---|---|---|---|
| **`f16`** (`float16`) | 非量子化 | IEEE 754 half（2 B / 重み） | **16.00** | ~2.0 GB | 対応（`kernels/kernel/halves.ts`） | 重み直接ロード非対応（`shader-f16` は推論中間・shmem 用） | 品質基準・超小型モデル・量子化誤差の比較リファレンス |
| **`int8`** | 独自グループ量子化 | 32 重み + f32 scale（36 B / 32） | **9.00** | ~1.13 GB | 対応（`kernels/kernel/matmul.ts`, `relaxed/int8.ts`） | ネイティブ（DP4A / 4 値 per `u32`） | HF Safetensors 変換の標準。品質劣化極小（stories15M で PPL +0.04%） |
| **`int6`** | 独自グループ量子化 | 32 重み 24 B + f32 scale（28 B / 32） | **7.00** | ~0.88 GB | 対応（`kernels/six.ts`, `relaxed/six.ts`） | 転送時に `int8` へ展開（`weights.ts`） | RAM 制約端末向けの自動フォールバック（`?bits=6`）。ディスク/CPU 約 22% 削減 |
| **`Q6_K`** | llama.cpp K-quant | 256 重み / 210 B superblock | **6.56** | ~0.82 GB | 対応（`kernels/blocks.ts`） | ネイティブ（`BLOCK_PACKINGS`） | GGUF 高品質帯の定番。`int8` に迫る精度でサイズ約 27% 削減 |
| **`Q4_K`** | llama.cpp K-quant | 256 重み / 144 B superblock | **4.50** | ~0.56 GB | 対応（`kernels/blocks.ts`） | ネイティブ（`BLOCK_PACKINGS`） | 速度・サイズ・品質のバランス最良。中〜大型 GGUF（3B〜14B）の第一選択 |
| **`IQ`** 系 (`IQ4_XS`〜`IQ1_S`) | llama.cpp i-quant | 256 重み / 50〜136 B + 33,808 B コードブック | **1.56〜4.25** | ~0.20〜0.53 GB | 対応（`kernels/blocks.ts`） | ネイティブ（`superblocks_iq.wgsl`） | 極限圧縮向け。`IQ4_XS` (4.25 bpw) は `Q4_K` 並み精度、`IQ2`/`IQ1` は大幅劣化に注意 |
| **`MXFP4`** | OCP FP4 ブロック | 32 重み FP4 (E2M1) + 1 B E8M0 共通指数（17 B / 32） | **4.25** | ~0.53 GB | 対応（`kernels/blocks/mxfp4.ts`, `mxfp4_relaxed.ts`） | ネイティブ（`mxfp4.wgsl`, `mxfp4_matmul.wgsl`） | 非線形 FP4 表現で外れ値に強い次世代 4-bit 形式（ggml type 39 互換） |
| **`ternary`** | 3 値専用（PQ2_0 互換） | 128 重み `{-1,0,+1}` 32 B + f16 scale（34 B / 128） | **2.125** | ~0.27 GB | 対応（`kernels/ternary.ts`） | ネイティブ（16 値 per `u32`） | Ternary Bonsai 等 3 値学習済みモデル専用（通常重みの丸め変換は不可） |
| **`binary`** | 1-bit 専用（Q1_0 互換） | 128 重み `{-1,+1}` 16 B + f16 scale（18 B / 128） | **1.125** | ~0.14 GB | 対応（`kernels/binary.ts`） | 転送時に展開（`PACKINGS["binary"]`） | 1-bit Bonsai 等 2 値学習済みモデル専用（通常重みの丸め変換は不可） |

> **補足（その他の K-quant）**: `dtypes.py` の `BLOCKS` と WebGPU `BLOCK_PACKINGS` は `Q5_K`（176 B / 256 = 5.50 bpw）・`Q3_K`（110 B / 256 = 3.44 bpw）・`Q2_K`（84 B / 256 = 2.63 bpw）も同一経路でネイティブ対応している。IQ 系の内訳は `IQ4_XS` (136 B, 4.25 bpw)・`IQ3_S` (110 B, 3.44 bpw)・`IQ3_XXS` (98 B, 3.06 bpw)・`IQ2_S` (82 B, 2.56 bpw)・`IQ2_XS` (74 B, 2.31 bpw)・`IQ2_XXS` (66 B, 2.06 bpw)・`IQ1_M` (56 B, 1.75 bpw)・`IQ1_S` (50 B, 1.56 bpw)。

---

## 2. 端末・VRAM・品質要件別の選択基準

### モバイル端末（iPhone Safari・RAM 4〜8 GB Android）
- **第一選択**: `Q4_K`（GGUF）または `IQ4_XS` / `MXFP4`。タブメモリ上限（iOS WebKit Jetsam 2〜3 GB、`maxBufferSize` ~683 MiB 等）に収まりやすく、WebGPU でもネイティブ実行できる。
- **HF Safetensors 直接変換時**: 既定の自動判定（`src/models/memory.ts` の `weightsFor()`）では、`navigator.deviceMemory < 8` かつ `int8` 推定サイズが端末 RAM の半分を超える場合に自動的に `int6` へ切り替わる。明示指定は URL パラメータ `?bits=6` / `?bits=8`。
- **超省メモリ特化**: 3 値・1-bit 学習済みモデルが利用可能な場合は `ternary`（2.125 bpw）または `binary`（1.125 bpw）。

### デスクトップ・ラップトップ（RAM 16 GB+・WebGPU VRAM 4〜16 GB）
- **品質重視（コード生成・日本語長文・構造化出力）**: `int8`（Safetensors 変換）または `Q6_K`（GGUF）。`scripts/quantize.py --bench-ppl` の既定許容 PPL 増加しきい値は `int8` が **1.0%**、`int6` / `Q6_K` が **2.0%**、`Q4_K` が **10.0%**。
- **大型モデル（7B〜14B）の実用速度重視**: `Q4_K` または `MXFP4`。帯域幅律速の decode フェーズでは bpw が小さいほどトークン生成速度が伸びる。
- **極端な低ビット（`IQ2_*` / `IQ1_*` / `Q2_K`）**: VRAM がどうしても足りない場合の非常手段。日本語や事実精度の劣化が顕著なため、可能な限り `IQ3_S` 以上または小パラメータモデルの `Q4_K` を優先する。

### 精度検証・リファレンス比較
- **`f16`**: 150M 以下の小型モデルや量子化誤差の基準値確認に限定する（`catalog/models.json` でも 237 件中 `float16` 明示は 1 件、`int8` 明示は 24 件、残り 212 件は GGUF 原形式維持または自動判定）。

### 注意点（形式ごとの制約）
- **`int6`**: 行長が 32 の倍数でないテンソルを含むモデルでは拒否される（`dtypes.py`）。WebGPU 転送時は `int8` に展開されるため VRAM 削減効果は CPU/OPFS ほど大きくない。
- **`Q*_K` / `IQ*`**: 行長が 256 の倍数である必要がある。GGUF 由来のブロックをそのまま保持する形式であり、Safetensors からの汎用オンライン量子化ではなく GGUF ファイルの選択（`catalog/models.json` の `hf.weights` または `?file=`）で利用する。
- **`ternary` / `binary`**: `rounds=False` であり、あらかじめ `{-1, 0, +1}` または `{-1, +1}` で学習・量子化されたモデルのみ受け付ける（行長 128 の倍数かつ偶数グループが必要）。
- **`MXFP4`**: 最終次元が 32 の倍数である必要がある（`src/python/convert/mxfp4.py`）。

---

## 3. CLI コマンドと検証手順

### Hugging Face チェックポイントの変換（`scripts/convert_hf.py`）
```bash
# float32 / float16 / int8 を指定して変換
python3 scripts/convert_hf.py <hf_model_dir> <out_prefix> int8 4096
python3 scripts/convert_hf.py <hf_model_dir> <out_prefix> float16

# ドライラン（サイズ・形状の事前確認）
python3 scripts/convert_hf.py --dry-run --json <hf_model_dir> <out_prefix> int8
```

### レガシー FP32 チェックポイントの量子化と imatrix 最適化（`scripts/quantize.py`）
```bash
# int8 または int6 へ量子化
python3 scripts/quantize.py model.f32.bin model.int8.bin int8
python3 scripts/quantize.py model.f32.bin model.int6.bin int6

# llama.cpp 互換 .imatrix を用いた重要度重み付きスケール最適化（T962.2.3）
python3 scripts/quantize.py model.f32.bin model.int6.bin int6 --imatrix model.imatrix
```

### 量子化品質（PPL 劣化）の高速リグレッション検証（`scripts/quantize.py --bench-ppl`）
```bash
# int8 / int6 / Q4_K / Q6_K の FP32 比 PPL 劣化を 1 秒未満で検証
python3 scripts/quantize.py --bench-ppl --json

# 特定形式としきい値を指定して検証
python3 scripts/quantize.py --bench-ppl --bench-formats int8,int6,q4_k,q6_k --max-ppl-delta 5.0
```

### ブラウザ URL からのビット幅切り替え
- `?bits=8`: HF Safetensors モデルを `int8` で変換・読み込み。
- `?bits=6`: HF Safetensors モデルを `int6` で変換・読み込み（省メモリ優先）。
- `?hf=<owner>/<repo>&file=<model.Q4_K_M.gguf>`: GGUF の特定量子化ファイル（`Q4_K` / `Q6_K` / `IQ*` 等）を直接指定。
