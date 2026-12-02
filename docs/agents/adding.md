# 物を足す手順

[AGENTS.md](../../AGENTS.md) から切り出した詳細。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

各項の全文は `docs/notes/adding/` にある。**物を足す前に、その項の全文を読む**（ここは索引）。

### モデルを一覧に足す（`catalog/models.json`・`src/models/`）

一覧に項目を足す・書式や BOS を替えるとき。宣言的カタログは `catalog/models.json` に書き、`scripts/build_catalog_split.ts` で `catalog/generated/{index,recipes}.json` を生成する（実行時は `src/models/catalog.ts` と `src/models/listed.ts` が読む）。**`bos` と `template` は組**（片方だけだとエラーにならず文が悪くなる）、GGUF は先に `gguf_check.py tensors` を 1 つずつ、書式は `format_check.py` で本物と突き合わせ、書かせて人が読む。**項目の数（HF・GGUF・Q8_0）は README と `docs/architecture.md` の文にあり、`tests/checks/docs-check.ts` が違えば落とす: 足したら直す**（T309）。全文は [docs/notes/adding/models-list.md](../notes/adding/models-list.md)。

### 家族（config.json の `model_type`）を足す（変換器）

変換器に新しい `model_type` を読ませるとき。`convert/families/` に `Family` を 1 つと `FAMILIES` に 1 行、試験は `test_families.py` の `FACTS` の 1 行。**`_replace` は GGUF の名前も引き継ぐ**。llama.cpp が値や並びを変えて書くテンソルは家族の `gguf_marks(config)` の表（印は `convert/gguf.py` の `MARKS`。名前を `endswith` で選ばない: 書き忘れるとエラーにならず値が違う）。**家族の `title` は訪問者に見える**（T309: `python_facts.py` の `families` が書き出し、ページの一覧の最後の項目 `OTHER_REPOSITORY`（`src/page/repository.ts`）が組む。README の `?hf=` の文は手で書き、`tests/checks/docs-check.ts` が表と違えば落とす: 家族を足したら README にも。README と `docs/architecture.md` の一覧の項目の数（HF・GGUF・Q8_0）も同じ検査が見るので、項目を足したら数も）。全文は [docs/notes/adding/family.md](../notes/adding/family.md)。

### アーキテクチャを足す（`LAYOUTS`）

forward の計算が違うモデルのとき。`engine/layout.py` の `LAYOUTS` に `Layout` を 1 つ、JavaScript は `contracts/form.ts` の `Arch` の 1 か所（`forward/architectures.ts` は書き出し）。新しい事実は計画の鍵まで同じ名前で通す。全文は [docs/notes/adding/architecture.md](../notes/adding/architecture.md)。

### ファイルの形式を変える・行を足す

legacy 形式の行を足す・動かすとき。行は `layout.py` のそのレイアウトの関数だけで、**行を動かしたらファイルの形式の変更: `CONVERTER`**（入れ替えは `ORDER` と本物のファイルだけが落とす）。**層によって形の違う行は、形ごとに別の名前の束にする**（1 層だけの束は変換器が束と読まない）。設定は変換器から `footprint()` まで 1 つの辞書で渡る（`tests/worker/worker-sink-check.ts`）。全文は [docs/notes/adding/file-format.md](../notes/adding/file-format.md)。

### 層の種類（状態を持つ層）を足す

LFM2 の畳み込みや Qwen3.5 の linear のような層のとき。Python は `Stateful` と `STATEFUL_LAYERS`、JavaScript は `forward/<種類>.ts` と `forward/kinds.ts` の表の**最後**に 1 行。状態を読んで書く段をスレッドに出すなら、読む置き場と書く置き場を分ける（`linear.ts` は層の数 + 1 の置き場を回す: T285）。全文は [docs/notes/adding/layer-kind.md](../notes/adding/layer-kind.md)。

### dtype（詰め方）を足す

ファイルの dtype を足すとき（塊の型は「GGUF の型」）。`engine/dtypes.py` の `DTYPES` に 1 行と `jobs.ts` の `PACKED` に 1 行、同じ見出しでほかの dtype と大きさが重ならないこと。全文は [docs/notes/adding/dtype.md](../notes/adding/dtype.md)。

### カーネル・仕事の種類を足す

wasm のカーネルと段の仕事のとき。静的データを置けない、relaxed SIMD は別ファイル、`WORK` の最後に 1 行、**`tests/browser/kernels-in-browser.ts` に足す**、ctypes の署名は `tests/kernels/kernel_signatures.py` が見る。**塊の型（`BLOCKS`）を足すなら、型の番号で分ける並びが 4 か所（`rowsOf`・`tileOf`・`matmul_sbw_tile`・`sb_row`）で、1 行忘れるとその型は何も書かない**（`tests/kernels/blocks-check.ts` が落とす）。全文は [docs/notes/adding/kernel.md](../notes/adding/kernel.md)。

### GGUF の型・取り込み元の種類・トークナイザの候補を足す

GGUF の型・段取りの取り込み元・置き場・トークナイザの候補・語彙の読み手・量子化の札のとき。読み手は変換器の側に置く、同じ番号で塊の大きさが 2 通りある型は読まない、元の実装から写したら許諾文の全文。トークナイザの候補を足すと、ページの `folder.ts` の `TOKENIZERS`（`python_facts.py` が書き出す）の門の文が名前から組まれて変わる: **訪問者に見える文なので持ち主に見せてから**。全文は [docs/notes/adding/gguf-sources-tokenizers.md](../notes/adding/gguf-sources-tokenizers.md)。

### 標本抽出の規則を足す

`Sampling` の欄を足すとき。**既定は「その規則なし」**、kernel・NumPy・`likecpu.ts` の 3 つは同じ形、GPU の SAMPLE に足さない限りその設定の生成は CPU。全文は [docs/notes/adding/sampling.md](../notes/adding/sampling.md)。

### エンジンのシェーダを足す・ステップの行列に詰め方を足す

WGSL を足すとき。目録 `shaders/engine.ts` に行（どこに足しても鍵は 1 回変わる）、作る関数の局所の名前はほかの部品の最上位の名前と違うものに。確かめは CI。全文は [docs/notes/adding/shaders.md](../notes/adding/shaders.md)。

### worker の知らせ・計画の鍵・GPU の計画の鍵を足す

知らせ・計画の鍵のとき。型は `contracts/` の 1 か所、ページは `receiver.ts` の `HEARD` に 1 行と `heard.ts` の `ENDS`（含む一覧）、worker は `REPLIES` に 1 行。全文は [docs/notes/adding/messages-plan-keys.md](../notes/adding/messages-plan-keys.md)。

### 失敗の種類・GPU の訳・黙った catch・後から取るファイル

失敗の種類は `KINDS`（`refused` になりうる `new Failure(` は `again` を書く）、GPU の訳は `REASONS`（文面は持ち主）、黙った catch は `tests/checks/silent-check.ts`、後から取るファイルは `LATER`。全文は [docs/notes/adding/failures.md](../notes/adding/failures.md)。

### 実行時のファイル・Python の部品・ページの部品を足す

部品を足すとき。ページの URL の名前は `parameters.ts` の `NAMES`、ページの保存は `remembered.ts` の `recall`・`keep` だけ、Python を変えたら `make python`。全文は [docs/notes/adding/runtime-python-page-parts.md](../notes/adding/runtime-python-page-parts.md)。

### 試験の作り物・偽物・道具を足す

作り物は `tests/make/made_up.py` から（**値の決め方に手を入れると全部の作り物が変わる**: 新しい関数に）、偽物は `tests/fakes/`、作業のフォルダは `scratch()`、取得は `tests/lib/fetching.*`。全文は [docs/notes/adding/test-fixtures.md](../notes/adding/test-fixtures.md)。
