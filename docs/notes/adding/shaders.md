# エンジンのシェーダを足す・ステップの行列に詰め方を足す

AGENTS.md の「物を足す手順」節から移した（T658、2026-11-12／現行パス照合: T2914）。要点は AGENTS.md に。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

### エンジンのシェーダを足す・ステップの行列に詰め方を足す

1. 部品（`src/runtime/shaders/<部品>.ts`、単独 WGSL なら `src/runtime/shaders/wgsl/<名前>.wgsl` を追加して `python3 scripts/build_wgsl.py` または `make wgsl` で `src/runtime/shaders/wgsl-bundle.ts` を再生成）に `export const` で（取った行があれば `/*! */` の許諾文も）。
2. 窓口 `src/runtime/shaders.ts` の import と export（忘れると `tests/contracts/shaders-modules-check.ts`）。
3. 目録 `src/runtime/shaders/engine.ts` に行（作る関数なら枝の組ごとに 1 行。**どこに足しても鍵は 1 回変わる**）。
4. Worker で `ENGINE.<名前>` をコンパイルする。
5. 試験: `tests/contracts/shaders-catalogue-check.ts` の `ORDER`、新しいコンパイルの式なら `tests/contracts/device-key-check.ts` の式の一覧。目録に無い作る関数は `tests/lib/shader-makers.ts`。
6. **ステップの行列に詰め方**: `src/runtime/shaders/common.ts` の `Packing`、`src/runtime/shaders/fuseddp4a.ts` の `DP4A_WEIGHTS`、`src/runtime/shaders/engine.ts` に `FUSED_OUTPUTS.map(…weights: "<名前>")` の行、`src/runtime/gpu/tokens.ts` の `weights:` の式、`ORDER`。プロンプトのタイルは `src/runtime/shaders/prompt.ts` の `TILE_WEIGHTS` に 1 行（束縛・読む関数・行の尺度の workgroup のメモリ・`loadSHMB` の行・トークンの和・レーンの尺度・ステップ 2 の行。塊の型は `tileBlocks()` が `src/runtime/shaders/superblocks.ts` の `SUPERBLOCKS` の行から作る: T642.9）で、`dp4a({ subgroups, weights })` は表を埋めるだけ。新しい表の名前は `tests/contracts/device-key-check.ts` の `TERNARY_BRANCHES`・`Q4K_BRANCHES` にも。`DP4A_WEIGHTS` の行は束縛・読む関数（`unpacking`: SDP8AI も）・行の読み `reads`（int8 と 3 値は `scaledReads(尺度の添字, 語)`、塊は `blockRow()`）で、`fusedDp4aMatVec`（`src/runtime/shaders/fuseddp4a.ts`）は詰め方の名前を比べない（T642.10）。
7. **融合した行列の出力の種類**（`FusedOutput`）は `src/runtime/shaders/fused.ts` の表 `FUSED_WRITES` に 1 行（束縛 5 から・書き出し・読む行列の数。`FUSED_OUTPUTS` は表の鍵の順で、目録が歩く: 足すなら表の最後に。T642.10）。`fusedMatVec`・`fusedDp4aMatVec` は出力の名前を比べない。ほかに足す所は `src/runtime/gpu/tokens.ts` の `tokenCodes()` の役 → 出力と `tests/gpu/gpu_answers.py` の `fused`。**作る関数の局所の名前（引数も）はほかの部品の最上位の名前と違うものに**（T642.10: 引数を `word` と名付けたら `tests/contracts/device-key-check.ts` が `src/runtime/shaders/superblocks.ts` の `word` と取り違えて「did not reach the hash」と落ちた）。
8. 確かめは CI（`.github/workflows/gpu-prompt.yml`）。1 つのシェーダのコンパイルだけなら手元の Dawn で数秒（`getCompilationInfo()`）。WGSL の決まり: 障壁のある呼び出しが続く分岐の条件は `workgroupUniformLoad` で配った値で。NaN と無限大はビットの整数で見る。float32 → float16 の丸めの向きは装置しだい。束ねる範囲の始まりは 256 の倍数。

### `naga` / Dawn による WGSL 検証（T1900）

- `.wgsl` を追加・変更したら `python3 scripts/build_wgsl.py`（または `make wgsl`）で `src/runtime/shaders/wgsl-bundle.ts` を同期し、**必ず `scripts/validate_wgsl.py` で検証する**。
  - 標準チェック: `python3 scripts/validate_wgsl.py`（JSON 出力: `python3 scripts/validate_wgsl.py --json`）
  - 厳格 `naga` チェック: `python3 scripts/validate_wgsl.py --strict-naga`
  - 単体ファイル確認（`naga` CLI 導入時）: `naga src/runtime/shaders/wgsl/<name>.wgsl`
  - 契約チェック: `node tests/contracts/shaders-modules-check.ts` / `node tests/contracts/shaders-catalogue-check.ts` / `node tests/contracts/device-key-check.ts` / `node tests/contracts/validate-wgsl-check.ts`
- Dawn 実機でのコンパイル確認は `device.createShaderModule({ code }).getCompilationInfo()` を使い、警告・エラーが 0 件であることを確かめる。

### `GPUPipelineLayout` の共有

- 同一のバインドグループ構成を持つ複数の計算パイプラインは、可能な限り明示的な `GPUBindGroupLayout` と **`GPUPipelineLayout`（`device.createPipelineLayout({ bindGroupLayouts })`）を共有**する。
- `layout: "auto"` の乱用はパイプラインごとに互換性のない暗黙レイアウトを生み、`GPUBindGroup` の再作成コストやキャッシュ膨張を招く。共有レイアウトを使うことで、異なるカーネル間でも同一の `GPUBindGroup` を安全に再利用できる。

### ストレージポインタ引数（`ptr<storage, ...>`）の禁止

- ヘルパー関数の仮引数に **`ptr<storage, ...>`（ストレージアドレス空間へのポインタ）を渡すことは禁止**する。
- WGSL 仕様の厳格解釈および `naga` / Dawn / Safari WebGPU 実装間の移植性制約により、`ptr<storage, ...>` 引数は検証エラーや未定義挙動の原因になる。
- 代わりに **オフセットや添字（`u32`）を値渡し**し、関数内からモジュールスコープの `var<storage, read>` / `var<storage, read_write>` 配列を直接参照する。
