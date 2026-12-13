# カーネル・仕事の種類を足す

AGENTS.md の「物を足す手順」節から移した（T658、2026-11-12）。要点は AGENTS.md に。

> **最新ビルド・検証導線**: `kernels/` を編集したら `make kernels` で `src/runtime/built/`（全 21 バイナリ + `src/runtime/built/facts/`）を再生成し、`tests/contracts/kernel-exports-parity-check.ts`（`make kernels` 内で実行）・`src/python/engine/kernels.py` の ctypes 署名検査（`python3 tests/kernels/kernel_signatures.py`）・`npm run contracts`・`npm run types` を通す。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

### カーネル・仕事の種類を足す

1. `kernels/` にカーネル。**形の決まり**: 静的データを置けない（数学関数はテーブルなしで）。relaxed SIMD を使うものは別ファイル。内側のループに定数のベクトルを書かず引数から作る。シャッフルを続けた形は疑う（JavaScriptCore が誤って畳んだ）。x86 に 8 ビットのシフトと `f32x4.max` の命令は無い。int8 の積の和を i16 で足すならあふれる組を数える。Makefile の規則は `kernels/` とその下のフォルダの `.ts` を全部 `$(wildcard)` で拾う（`KERNEL_SOURCES`: ファイルを足しても Makefile は触らない。`kernels/` の中に作る物の源でない `.ts` を置かない）。部品が使う共通の関数は末尾の `export { … };` で出す。
2. `src/runtime/jobs.ts` の `ADDRESSES` と `Arguments` に名前と番地の引数（64 ビットのメモリで番地は BigInt、仕事の表は float64。`ADDRESSES` と `Arguments` の 1 対 1 対応は `KERNEL_REGISTRY_EXHAUSTIVE` と `tests/contracts/kernel-exports-parity-check.ts` が検査する。relaxed 版だけ番地引数が異なる場合は `RELAXED_ADDRESSES` にも書く）。段の仕事なら **`WORK` の最後に 1 行**（`from`・`one(k)`（1 トークンの仕事は 9 つ目の引数に out stride の欄を受けられる: T612）・`tile(k, スレッドの番号)`・`rowBytes`・タイルが一度に取る行の数 `tileRows`（プロンプトの塊はこの数ずつに切る: 1 なら書かない）・`warm`）。組む所が `KIND.<名前>` と書く。`runner()`・`src/runtime/helper.ts`・`src/runtime/forward/threads.ts` は触らない。
3. 試験: `tests/kernels/kernel-registry-shared.ts` の `KINDS`（`tests/kernels/kernel-registry-check.ts` が検証）、JavaScript の同じ順の計算と比べる検査（残りが 0〜3 のどれも通る幅で）、**`tests/browser/kernels-in-browser.ts` に足す**、smoke（`tests/smoke/kernels.ts`）。任意の機能の準備は別の `try` に。**Python が ctypes で呼ぶカーネルは `src/python/engine/kernels.py` の `load_kernels()` の署名の表と restype の 1 行**: 引数の型（`usize` は `c_void_p`、`i32`・`f32`・`f64` は `c_int32`・`c_float`・`c_double`）・数・戻り値が `export function` の宣言と違えば、軽い組の `tests/kernels/kernel_signatures.py` が名指して落とす（Python が束ねたのに `kernels/kernel.ts` が出さないカーネルも。出すだけで Python が束ねないもの（`src/runtime/forward.ts` のもの）は一覧に言うだけ）。宣言は 1 行に書き、型は 4 つのどれかで（読めない形は道具が断る）。許容する既知差分があれば道具の `KNOWN`（現在は空 `{}`）に訳つきで置き、解消されたのに残っていれば落ちる。
4. 速さは x86-64 と arm64 で、行列をメモリから読む形で測り、的の arm で決める。int8 は加算順で文が変わる（回帰試験を「前と同じ文」にしない）。
5. **塊の型（`BLOCKS`）のカーネルは別のモジュール**（`kernels/blocks.ts`・`kernels/blocks_relaxed.ts`）。型を足すなら `kernels/blocks/types.ts` に型のクラスと GGUF の番号、塊のバイト数（`bytesOf`・`sizeOf`）、16 個の重みの読み（`magnitudes`・`minuses`）、`scaleOf`・`blockScale`、`bySixteen`・`hasSigns`。`kernels/blocks/row.ts` の `floatScale`。**型の番号で分ける並びが 4 か所**（`rowsOf`・`tileOf`・`matmul_sbw_tile`・`sb_row`: どれも輪の外で型を 1 回選び、型ごとの輪 `rowsOfKind<K, R>`・`tileOfKind<K, R>`・`spread<K>`・`rowOf<K>` に渡す（T644.3: 1 つの塊ごとに 10 段の比べをしない）。並びに 1 行。忘れるとその型は何も書かない。`tests/kernels/blocks-check.ts` が落とす）。試験は `tests/kernels/blocks-model.ts` の `TYPES`。**型と relaxed の有無は型引数で渡す**（`blockOf<XXS2, R>`）。ページの側は `src/runtime/jobs.ts` の `PACKED` に 1 行（`blocks(BLOCK_TYPES.<名前>)`。`BLOCK_TYPES` は `src/python/convert/superblocks.py` の `SUPERBLOCKS` から `scripts/python_facts.py` で書き出される: T628.3）、`src/runtime/contracts/plan.ts` の `Stored`。塊のカーネルは暖機しない。

### WASM64（`memory64` / `usize` ポインタ幅と 4 GiB 境界ルール）

- **ビルド構成**: 4 GiB 超モデル向けの `*_plain64.wasm` / `*_shared64.wasm` は `kernels/build.py` が `kernels/wasm64.ts`（`--transform kernels/wasm64.ts`、`--enable ...,memory64`、最大ページ数 `MAXIMUM_PAGES = 262144`）で生成する。
- **ポインタ幅の厳守**: すべてのメモリアドレス引数・ベースポインタ・バイトオフセット加算は必ず `usize` で宣言し、`i32` や `u32` に狭めない。行ストライドやグループオフセットの乗算・シフト（例: `<usize>i * rowBytes`、`<usize>g << 7`）も乗算・シフト前に `<usize>` へ昇格し、4 GiB（`0x1_0000_0000`）境界での 32-bit 符号付き/符号なしラップアラウンドを防ぐ。静的・バイナリ検査は `node tests/checks/wasm64-pointer-lint-check.ts` で行う。
- **JS / Pyodide 境界**: 64-bit メモリを呼ぶ JS 側は `BigInt` で番地を渡す。Pyodide 用サイドモジュール `simdkernel.so` は 32-bit 固定であり、静的データセクション（section id 11）を持たせてはならない（`kernels/build.py` がビルド時に検査して落とす）。

### `wasm-opt` 最適化とバイナリサイズ予算検証

- **最適化パイプライン**: `kernels/build.py` は `npx asc -O3 --noAssert --runtime stub --importMemory --noExportMemory --initialMemory 1` でコンパイルした後、Binaryen の `wasm-opt`（既定 `-O3`、有効フラグ `--enable-simd`・`--enable-bulk-memory`・`--enable-sign-ext`・`--enable-nontrapping-float-to-int`・`--enable-mutable-globals`、および構成に応じて `--enable-relaxed-simd`・`--enable-threads`・`--enable-memory64`）を適用する。`simdkernel.so` はカスタムセクション `dylink.0` を先頭に付与する**前**に `wasm-opt` を通す（並列ビルドは `python3 kernels/build.py src/runtime/built -j 0`）。
- **サイズ予算検証**: カーネル変更後は必ず予算チェックを実行し、全 21 バイナリの `KERNEL_BUDGETS`（raw / gzip / WASM `code` セクション上限）および全体上限（`TOTAL_RAW_BUDGET = 1,020,000 B`・`TOTAL_GZIP_BUDGET = 230,000 B`）、未予算バイナリ混入なしを確認する。
  - 予算のみ検証: `python3 kernels/build.py src/runtime/built --check-budget`
  - ベースライン比較（回帰検知、既定許容 `+10.0%`）: `python3 kernels/build.py src/runtime/built --check-budget --baseline <baseline.json> --max-delta-pct 10.0`
  - `-O3` と `-Oz` のサイズ/速度比較: `python3 kernels/build.py src/runtime/built --benchmark-opt-levels`

### Relaxed SIMD と標準 SIMD の対称パリティ試験

- **モジュール隔離**: `i32x4.relaxed_dot_i8x16_i7x16_add_s` などの Relaxed SIMD 命令は標準モジュール（`kernels/kernel.ts`・`kernels/blocks.ts`・`kernels/ceilings.ts`）に含めず、必ず対になる `*_relaxed.ts`（`kernels/kernel_relaxed.ts`・`kernels/blocks_relaxed.ts`・`kernels/ceilings_relaxed.ts`）へ隔離する。Safari など Relaxed SIMD 非対応環境で標準モジュールのコンパイルが失敗しないことを保証するため。
- **対称パリティ検証**: 標準 SIMD 実装・Relaxed SIMD 実装・JS リファレンス実装を同一入力で比較し、以下を必ず通す:
  1. 端数テール（グループ数・トークン数・次元幅が 4 の倍数でない場合、`passes <= 0` や長さ 0 の境界）。
  2. 符号付き/7-bit 範囲（`relaxed_dot_i8x16_i7x16_add_s` の第 2 オペランドは `0..127` に収め、アーキテクチャ間で同一の整数和を得ること）および int8/int32 ラップアラウンド。
  3. ユニット契約・実バイナリ検証（`tests/unit/kernels-ceilings-relaxed.test.ts`・`tests/unit/kernels-ternary.test.ts`・`tests/unit/kernels-common-helpers-audit.test.ts`・`tests/kernels/simd-relaxed-parity-check.ts`）とブラウザ検証（`tests/browser/kernels-in-browser.ts`）。
