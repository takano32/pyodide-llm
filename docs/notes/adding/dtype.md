# dtype（詰め方）を足す

AGENTS.md の「物を足す手順」節から移した（T658、2026-11-12；現行パス・構成照合 T2903）。要点は AGENTS.md に。

> **Python 正本構成（最新）**: 量子化パッキングと型表は `src/python/engine/packing.py`・`src/python/engine/dtypes.py`（現行ファイル dtype: `float32`・`float16`・`int8`・`int6`・`ternary`・`binary`、GGUF ブロック型 `BLOCKS`: `Q2_K`〜`IQ1_M` の 13 種、および `MXFP4` 変換 `src/python/convert/mxfp4.py`）が正本。概要は [quantization.md](../../quantization.md) を参照し、変更後は `PYTHONPATH=src:src/python pytest -q tests/unit/test_dtypes.py`・`node tests/kernels/kernel-registry-check.ts`・`npm run contracts` で検証する。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`KINDS`・`FACTS`・`GPU` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

### dtype（詰め方）を足す

（ファイルの dtype の話。**行だけが持てる塊の型**は「GGUF の型」の項。）

1. `src/python/engine/packing.py` に詰め方と戻し方、`src/python/engine/dtypes.py` の `DTYPES` に 1 行。大きさ・NumPy の読み・断りの文が付き、`src/python/convert/checkpoint.py` の `Writer` と `src/python/engine/checkpoint.py` の `checkpoint_dtype()` 候補にも反映される（**同じ見出しでほかの dtype と大きさが重ならないことを `tests/unit/test_ternary.py` の形で検証する**）。カーネルの詰め手があれば `packer` に export の名前を書く。
2. カーネル（次の項）、`src/runtime/jobs.ts` の `ADDRESSES`、仕事の種類を `WORK` に（relaxed の有無）、**`PACKED` に 1 行**（1 行のバイト数・`scale`・重みを読む式 `value` か 1 行を広げる `row`・仕事の種類・補正のカーネル・活性値の用意とその取り方 `takes`・`xs`・`group`・GPU の `gpu`）。`src/runtime/forward/engine.ts`・`src/runtime/forward/memory.ts`・`src/runtime/forward/gpuside.ts`・`src/runtime/worker/` は触らない。
3. 型: `src/runtime/contracts/plan.ts` の `Stored`、`src/runtime/contracts/form.ts` の `Dtype`。`src/runtime/kept.ts` の `replaced()` の名前の一覧と `src/models/memory.ts` の比は `src/python/engine/dtypes.py` の `QUANTIZED` と `stored_bytes()` から `src/runtime/built/facts/{quantized,weights}.ts` へ書き出される（T628.3: 手で書かず `npm run codegen:check` で照合。比は `src/models/memory.ts` が `int6`・`ternary`・`binary` を名指すので、新しい dtype の比を使うならそこに 1 行）。保存の名前（`src/runtime/kept.ts` の `keptName()`）と、GPU だけに置けるなら `src/runtime/worker/convert.ts` の `mayKeep`（`gpuOnlyPossible(keptDtype) || runsPacked()`）も確認する。GPU だけの判定を覚える端末の鍵（plain・ternary・blocks）は `src/runtime/forward/alone.ts` の `keyKindOf()` が `PACKED` の `gpu.as` から選ぶので、worker は触らない（T641.9。2 つ目の写しは `tests/kernels/kernel-registry-check.ts`）。
4. 試験: `tests/kernels/kernel-registry-check.ts` の `KINDS`・`FACTS`・`GPU`（および `weightBytes` の期待値）、`tests/unit/test_dtypes.py`。`PYTHONPATH=src:src/python pytest -q tests/unit/test_dtypes.py` と `node tests/kernels/kernel-registry-check.ts` で確認する。
5. GPU にも置くなら「ステップの行列の詰め方」と、`src/runtime/gpu/packings.ts` の `PACKINGS` に行の形の 1 行（GPU での行のバイト数・GPU の尺度の数・チェックポイントでのバイト数・尺度のバイト数・値と尺度の上げ方 `up`・`scaleUp`（T642.8: `src/runtime/gpu/weights.ts` の表 `UPLOADS` の行の名前。写す・GPU で広げる・CPU で散らす・float16 を float32 に。共有メモリから上げる `into` と、GPU だけのモデルの届くままの `routed` の 2 つを持ち、新しい上げ方はそこに 1 行。`tests/kernels/kernel-registry-check.ts` が詰め方と突き合わせる）・検査の答えの値。`tests/kernels/kernel-registry-check.ts` が `PACKED` の行と突き合わせる）と `src/runtime/contracts/gpu/protocol.ts` の `GpuPacking` に名前（`tests/kernels/kernel-registry-check.ts` が `PACKED` の `gpu` と突き合わせる）。
